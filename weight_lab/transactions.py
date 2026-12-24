"""Reversible weight transactions and white-box inspection utilities for any HF CausalLM."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


def tensor_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().to("cpu", non_blocking=False).contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def model_subset_sha256(model: torch.nn.Module, param_names: list[str]) -> str:
    params = dict(model.named_parameters())
    h = hashlib.sha256()
    for name in sorted(param_names):
        h.update(name.encode("utf-8"))
        h.update(tensor_sha256(params[name]).encode("utf-8"))
    return h.hexdigest()


@dataclass
class WeightTransaction:
    """Context manager guaranteeing exact, checksum-verified rollback of in-place weight edits."""

    model: torch.nn.Module
    param_names: list[str]
    auto_rollback: bool = True
    _snapshots: dict[str, torch.Tensor] = field(default_factory=dict, init=False)
    pre_sha256: str = field(default="", init=False)
    edited_sha256: str = field(default="", init=False)
    post_rollback_sha256: str = field(default="", init=False)
    restored_exact: bool = field(default=False, init=False)

    def __enter__(self) -> "WeightTransaction":
        params = dict(self.model.named_parameters())
        for name in self.param_names:
            if name not in params:
                raise KeyError(f"Parameter not found in model: {name}")
            self._snapshots[name] = params[name].detach().to("cpu").clone()
        self.pre_sha256 = model_subset_sha256(self.model, self.param_names)
        return self

    def record_edited_hash(self) -> str:
        self.edited_sha256 = model_subset_sha256(self.model, self.param_names)
        return self.edited_sha256

    def export_overlay(self, out_path: Path) -> str:
        from safetensors.torch import save_file

        params = dict(self.model.named_parameters())
        tensors = {name: params[name].detach().to("cpu").contiguous() for name in self.param_names}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out_path))
        h = hashlib.sha256()
        with out_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def rollback(self) -> bool:
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, snap in self._snapshots.items():
                params[name].copy_(snap.to(device=params[name].device, dtype=params[name].dtype))
        self.post_rollback_sha256 = model_subset_sha256(self.model, self.param_names)
        self.restored_exact = self.post_rollback_sha256 == self.pre_sha256
        return self.restored_exact

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self.edited_sha256:
            self.record_edited_hash()
        if self.auto_rollback:
            ok = self.rollback()
            if not ok:
                raise RuntimeError(
                    f"Exact rollback failed! pre={self.pre_sha256} post={self.post_rollback_sha256}"
                )


def find_mlp_down_proj_names(model: torch.nn.Module) -> list[tuple[int, str]]:
    """Return sorted (layer_idx, param_name) pairs for MLP down-projection weights."""
    import re

    out: list[tuple[int, str]] = []
    for name, _ in model.named_parameters():
        m = re.search(r"layers\.(\d+)\.mlp\.down_proj\.weight$", name)
        if m:
            out.append((int(m.group(1)), name))
    out.sort(key=lambda x: x[0])
    return out


def inspect_layer_weight_stats(model: torch.nn.Module) -> list[dict[str, Any]]:
    """Compute concise per-layer weight statistics across MLP down_proj tensors."""
    params = dict(model.named_parameters())
    stats: list[dict[str, Any]] = []
    for layer_idx, name in find_mlp_down_proj_names(model):
        w = params[name].detach().float()
        rms = float(torch.sqrt(torch.mean(w * w)).item())
        frob = float(torch.linalg.norm(w).item())
        max_abs = float(w.abs().max().item())
        col_norms = torch.linalg.norm(w, dim=0)
        stats.append(
            {
                "layer": layer_idx,
                "param": name,
                "shape": list(w.shape),
                "rms": round(rms, 6),
                "frobenius": round(frob, 4),
                "max_abs": round(max_abs, 5),
                "col_norm_median": round(float(col_norms.median().item()), 5),
                "col_norm_max": round(float(col_norms.max().item()), 5),
                "col_norm_max_ratio": round(
                    float((col_norms.max() / (col_norms.median() + 1e-12)).item()), 3
                ),
            }
        )
    return stats


def resolve_module_by_param(model: torch.nn.Module, param_name: str) -> torch.nn.Module:
    mod_path = param_name.rsplit(".", 1)[0]
    mod: torch.nn.Module = model
    for part in mod_path.split("."):
        mod = getattr(mod, part)
    return mod


@torch.inference_mode()
def collect_mlp_down_proj_io(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    layer_idx: int,
    *,
    max_length: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect last-token (input_k, output_v) activations at layer_idx's mlp.down_proj."""
    mapping = dict(find_mlp_down_proj_names(model))
    if layer_idx not in mapping:
        raise ValueError(f"Layer {layer_idx} has no mlp.down_proj.weight")
    module = resolve_module_by_param(model, mapping[layer_idx])
    device = next(model.parameters()).device

    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []

    def _hook(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        # inp[0]: [B, T, d_inter], out: [B, T, d_hidden] -> capture last non-pad token
        ks.append(inp[0][:, -1, :].detach().float().to("cpu"))
        vs.append(out[:, -1, :].detach().float().to("cpu"))

    handle = module.register_forward_hook(_hook)
    try:
        for text in prompts:
            raw_toks = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            toks = {k: v.to(device) for k, v in raw_toks.items()}
            _ = model(**toks, use_cache=False)
    finally:
        handle.remove()

    return torch.cat(ks, dim=0), torch.cat(vs, dim=0)
