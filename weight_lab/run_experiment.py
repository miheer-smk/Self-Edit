"""One-command CLI to spin up any HF model, run reversible weight edits, and audit paired flips.

Examples:
  # Run full suite (blind self-repair + LASER + AlphaEdit + random control + open self-edit)
  python3 -m weight_lab.run_experiment --model Qwen/Qwen3-4B --device auto --mode full --out results.json

  # Run full evals/ GPQA-Lite(50) + GSM8K-Lite(100) baseline for a model
  python3 -m weight_lab.run_experiment --model Qwen/Qwen3-8B --device auto --mode baseline --out qwen3_8b_base.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from evals.runners.gpqa import load_gpqa_items
from evals.runners.gsm8k import load_gsm8k_items
from weight_lab.open_self_edit import (
    DirectHFBackend,
    eval_slice,
    run_blind_self_repair_suite,
    run_clean_self_edit_suite,
)


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _assign_tensor_to_model(model: torch.nn.Module, key: str, tensor: torch.Tensor) -> None:
    parts = key.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    leaf = parts[-1]
    if leaf in parent._parameters:
        parent._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        setattr(parent, leaf, torch.nn.Parameter(tensor, requires_grad=False))


def load_hf_model_streaming(
    model_id: str,
    device: str,
    torch_dtype: torch.dtype,
    tokenizer: Any,
) -> tuple[torch.nn.Module, Any]:
    """Stream safetensors shards one at a time onto device, keeping peak disk ~1 shard (~4 GB)."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    config = AutoConfig.from_pretrained(model_id)
    with tempfile.TemporaryDirectory(prefix="wlab_stream_") as tmp_dir:
        index_path = hf_hub_download(
            model_id,
            filename="model.safetensors.index.json",
            local_dir=tmp_dir,
        )
        weight_map: dict[str, str] = json.loads(Path(index_path).read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))

        with torch.device("meta"):
            try:
                model = AutoModelForCausalLM.from_config(config, dtype=torch_dtype)
            except TypeError:
                model = AutoModelForCausalLM.from_config(config, torch_dtype=torch_dtype)

        for idx, shard_name in enumerate(shards, 1):
            print(f"[weight_lab] Streaming shard {idx}/{len(shards)}: {shard_name}", flush=True)
            shard_path = Path(
                hf_hub_download(model_id, filename=shard_name, local_dir=tmp_dir)
            )
            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    t = sf.get_tensor(key).to(device=device, dtype=torch_dtype)
                    _assign_tensor_to_model(model, key, t)
            shard_path.unlink(missing_ok=True)
            cache_dir = Path(tmp_dir) / ".cache"
            if cache_dir.exists():
                shutil.rmtree(cache_dir, ignore_errors=True)

        # Re-tie weights (e.g. lm_head <-> embed_tokens) if configured
        if (
            getattr(config, "tie_word_embeddings", False)
            and hasattr(model, "lm_head")
            and hasattr(model, "get_input_embeddings")
        ):
            model.lm_head.weight = model.get_input_embeddings().weight
        model.tie_weights()
        # Materialize non-persistent rotary_emb buffers that started on meta
        for mod in model.modules():
            if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor) and mod.inv_freq.device.type == "meta":
                try:
                    fresh = mod.__class__(config=config, device=device)
                except TypeError:
                    fresh = mod.__class__(config=config)
                mod.register_buffer("inv_freq", fresh.inv_freq.to(device=device), persistent=False)
                if hasattr(mod, "original_inv_freq") and hasattr(fresh, "original_inv_freq"):
                    mod.original_inv_freq = fresh.original_inv_freq.to(device=device)
                if hasattr(mod, "attention_scaling") and hasattr(fresh, "attention_scaling"):
                    mod.attention_scaling = fresh.attention_scaling

        meta_left = [
            n for n, p in list(model.named_parameters()) + list(model.named_buffers())
            if p.device.type == "meta"
        ]
        if meta_left:
            raise RuntimeError(f"Unmaterialized meta tensors remain after streaming: {meta_left[:8]}")

    return model.eval(), tokenizer


def load_hf_model(
    model_id: str,
    device: str,
    dtype_str: str,
    *,
    stream_shards: bool = False,
) -> tuple[torch.nn.Module, Any]:
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[dtype_str]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if stream_shards:
        return load_hf_model_streaming(model_id, device, torch_dtype, tokenizer)

    load_kwargs: dict[str, Any] = {"dtype": torch_dtype}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    model = model.to(device).eval()
    return model, tokenizer


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF model ID or local checkpoint directory.")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument(
        "--stream-shards",
        action="store_true",
        help="Download and load safetensors shards one by one, deleting each after loading to save disk.",
    )
    p.add_argument(
        "--mode",
        default="full",
        choices=("baseline", "blind-repair", "clean-edits", "full"),
    )
    p.add_argument("--dev-n", type=int, default=8)
    p.add_argument("--heldout-n", type=int, default=20)
    p.add_argument("--baseline-gpqa-n", type=int, default=50)
    p.add_argument("--baseline-gsm8k-n", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = pick_device(args.device)
    print(
        f"[weight_lab] Loading {args.model} on {device} ({args.dtype}, stream_shards={args.stream_shards})...",
        flush=True,
    )
    model, tokenizer = load_hf_model(
        args.model, device, args.dtype, stream_shards=args.stream_shards
    )

    report: dict[str, Any] = {
        "schema": "WEIGHT_LAB_EXPERIMENT_V1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": args.model,
        "device": device,
        "dtype": args.dtype,
        "mode": args.mode,
    }

    if args.mode in ("baseline",):
        backend = DirectHFBackend(model, tokenizer, args.model)
        gpqa_rows, gpqa_meta = load_gpqa_items("lite")
        gsm_rows, gsm_meta = load_gsm8k_items("lite")
        res = eval_slice(
            backend,
            gpqa_rows=gpqa_rows[: args.baseline_gpqa_n],
            gsm8k_rows=gsm_rows[: args.baseline_gsm8k_n],
            max_new_tokens=args.max_new_tokens,
        )
        report["datasets"] = {"gpqa": gpqa_meta, "gsm8k": gsm_meta}
        report["baseline"] = res

    if args.mode in ("blind-repair", "full"):
        print("[weight_lab] Running zero-hint blind self-repair suite...", flush=True)
        report["blind_self_repair"] = run_blind_self_repair_suite(model, tokenizer, args.model)

    if args.mode in ("clean-edits", "full"):
        print("[weight_lab] Running clean self-edit & algorithmic baseline suite...", flush=True)
        report["clean_self_edit"] = run_clean_self_edit_suite(
            model,
            tokenizer,
            args.model,
            dev_n=args.dev_n,
            heldout_n=args.heldout_n,
            max_new_tokens=args.max_new_tokens,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[weight_lab] Saved report to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
