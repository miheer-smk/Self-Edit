"""Standardized gradient-free weight-editing primitives from the literature.

Implements:
  1. LASER (Sharma et al., ICLR 2024): Layer-Selective Rank Reduction via truncated SVD.
  2. AlphaEdit-style Null-Space Projected Steering (Fang et al., ICLR 2025 + Arditi et al., 2024):
     Computes a contrastive residual direction from dev prompts and projects the rank-1 update
     onto the null space of preservation-prompt MLP inputs so preserved prompts stay invariant.
  3. Sparse Column Scaling (SELF-EDIT style) + Synthetic Fault Injection.
  4. Norm-Matched Random Control (mandatory scientific baseline).
"""

from __future__ import annotations

from typing import Any

import torch

from weight_lab.transactions import (
    collect_mlp_down_proj_io,
    find_mlp_down_proj_names,
)


@torch.no_grad()
def apply_laser_svd(
    model: torch.nn.Module,
    *,
    layers: list[int],
    rank_fraction: float = 0.85,
) -> dict[str, Any]:
    """Replace selected mlp.down_proj matrices with truncated SVD low-rank approximations."""
    if not (0.05 <= rank_fraction <= 1.0):
        raise ValueError(f"rank_fraction must be in [0.05, 1.0], got {rank_fraction}")
    mapping = dict(find_mlp_down_proj_names(model))
    params = dict(model.named_parameters())

    touched: list[dict[str, Any]] = []
    for layer_idx in layers:
        name = mapping[layer_idx]
        p = params[name]
        orig_dtype = p.dtype
        orig_device = p.device
        # Run SVD in float32 on CPU for MPS/CUDA stability & exact reproducibility
        w = p.detach().to("cpu", dtype=torch.float32)
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        full_rank = int(s.numel())
        keep_rank = max(1, min(full_rank, int(round(full_rank * rank_fraction))))
        w_low = (u[:, :keep_rank] * s[:keep_rank]) @ vh[:keep_rank, :]
        rel_delta = float((torch.linalg.norm(w_low - w) / (torch.linalg.norm(w) + 1e-12)).item())
        energy_kept = float(((s[:keep_rank] ** 2).sum() / ((s ** 2).sum() + 1e-12)).item())
        p.copy_(w_low.to(device=orig_device, dtype=orig_dtype))
        touched.append(
            {
                "layer": layer_idx,
                "param": name,
                "full_rank": full_rank,
                "keep_rank": keep_rank,
                "rank_fraction": rank_fraction,
                "energy_kept": round(energy_kept, 6),
                "relative_l2_delta": round(rel_delta, 6),
            }
        )
    return {"method": "laser_svd", "rank_fraction": rank_fraction, "layers": touched}


@torch.no_grad()
def apply_alphaedit_nullspace_steering(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    layer: int,
    pos_prompts: list[str],
    neg_prompts: list[str],
    preserve_prompts: list[str],
    alpha: float = 0.25,
    preserve_energy_cutoff: float = 0.99,
) -> dict[str, Any]:
    """Compute contrastive MLP output direction and apply a null-space-projected rank-1 edit.

    Given:
      - k_pos, v_pos = MLP down_proj (input, output) on positive/correct dev prompts
      - k_neg, v_neg = MLP down_proj (input, output) on negative/incorrect dev prompts
      - K_0          = MLP down_proj inputs on preservation prompts (shape [N_pres, d_inter])

    Constructs the null-space projector P = I - V_r^T V_r removing the top singular subspace
    of K_0 capturing `preserve_energy_cutoff` of its energy, then sets:
      k_dir  = P @ (mean(k_neg) - mean(k_pos))    # projected onto null space of K_0
      v_dir  = mean(v_pos) - mean(v_neg)          # shifts bad-prompt output toward good-prompt output
      dW     = alpha * outer(v_dir, k_dir) / (||k_dir||^2 + eps)
    so that (dW @ K_0^T) is near-zero by construction.
    """
    mapping = dict(find_mlp_down_proj_names(model))
    name = mapping[layer]
    param = dict(model.named_parameters())[name]

    k_pos, v_pos = collect_mlp_down_proj_io(model, tokenizer, pos_prompts, layer)
    k_neg, v_neg = collect_mlp_down_proj_io(model, tokenizer, neg_prompts, layer)
    k_pres, _ = collect_mlp_down_proj_io(model, tokenizer, preserve_prompts, layer)

    # Compute principal right singular vectors of K_0 (preservation keys)
    _, s_pres, vh_pres = torch.linalg.svd(k_pres, full_matrices=False)
    energy = torch.cumsum(s_pres ** 2, dim=0) / ((s_pres ** 2).sum() + 1e-12)
    keep_pres = int((energy < preserve_energy_cutoff).sum().item()) + 1
    keep_pres = min(keep_pres, vh_pres.shape[0])
    basis = vh_pres[:keep_pres, :]  # [r, d_inter]

    # Contrastive key/value directions
    k_raw = (k_neg.mean(dim=0) - k_pos.mean(dim=0)).float()
    v_dir = (v_pos.mean(dim=0) - v_neg.mean(dim=0)).float()

    # Project k_raw onto the orthogonal complement (null space) of preservation basis
    k_proj = k_raw - basis.T @ (basis @ k_raw)
    proj_norm_sq = float(torch.dot(k_proj, k_proj).item())
    if proj_norm_sq < 1e-10:
        raise ValueError("Contrastive key lies almost entirely inside the preservation subspace.")

    # Rank-1 update bounded conservatively to avoid destabilizing residual stream
    delta_w = alpha * torch.outer(v_dir, k_proj) / (proj_norm_sq + 1e-8)

    # Cap relative Frobenius norm of delta_w to <= 5% of base weight for safety
    w_cpu = param.detach().to("cpu", dtype=torch.float32)
    w_norm = float(torch.linalg.norm(w_cpu).item())
    d_norm = float(torch.linalg.norm(delta_w).item())
    max_norm = 0.05 * w_norm
    clamped = False
    if d_norm > max_norm and d_norm > 0:
        delta_w = delta_w * (max_norm / d_norm)
        d_norm = max_norm
        clamped = True

    # Measure pre-write FP32 preservation leakage and post-write quantized leakage
    pres_leak_fp32 = float(
        (torch.linalg.norm(delta_w @ k_pres.T) / (torch.linalg.norm(w_cpu @ k_pres.T) + 1e-12)).item()
    )
    target_shift = float(
        (torch.linalg.norm(delta_w @ k_neg.T) / (torch.linalg.norm(w_cpu @ k_neg.T) + 1e-12)).item()
    )

    param.add_(delta_w.to(device=param.device, dtype=param.dtype))
    w_after = param.detach().to("cpu", dtype=torch.float32)
    pres_leak_post_cast = float(
        (torch.linalg.norm((w_after - w_cpu) @ k_pres.T) / (torch.linalg.norm(w_cpu @ k_pres.T) + 1e-12)).item()
    )
    return {
        "method": "nullspace_projected_steering",
        "layer": layer,
        "param": name,
        "alpha": alpha,
        "preserve_rank_blocked": keep_pres,
        "relative_l2_delta": round(d_norm / (w_norm + 1e-12), 6),
        "clamped_to_5pct": clamped,
        "preservation_output_leakage_rel": round(pres_leak_post_cast, 6),
        "preservation_output_leakage_fp32_rel": round(pres_leak_fp32, 6),
        "target_output_shift_rel": round(target_shift, 6),
        "delta_frobenius": round(d_norm, 6),
    }


@torch.no_grad()
def apply_column_scale(
    model: torch.nn.Module,
    *,
    layer: int,
    scale: float,
    col_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Scale whole mlp.down_proj.weight or specific neuron columns in-place."""
    mapping = dict(find_mlp_down_proj_names(model))
    name = mapping[layer]
    param = dict(model.named_parameters())[name]
    if col_indices is None:
        param.mul_(scale)
        n_cols = int(param.shape[1])
    else:
        idx = torch.tensor(col_indices, dtype=torch.long, device=param.device)
        param[:, idx] = param[:, idx] * scale
        n_cols = len(col_indices)
    return {
        "method": "column_scale",
        "layer": layer,
        "param": name,
        "scale": scale,
        "n_cols": n_cols,
    }


@torch.no_grad()
def apply_random_norm_matched_control(
    model: torch.nn.Module,
    *,
    layer: int,
    target_relative_l2: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply a deterministic random Gaussian perturbation matching an exact relative L2 norm."""
    mapping = dict(find_mlp_down_proj_names(model))
    name = mapping[layer]
    param = dict(model.named_parameters())[name]
    w_cpu = param.detach().to("cpu", dtype=torch.float32)
    w_norm = float(torch.linalg.norm(w_cpu).item())

    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(w_cpu.shape, generator=gen, dtype=torch.float32)
    noise = noise * ((target_relative_l2 * w_norm) / (float(torch.linalg.norm(noise).item()) + 1e-12))
    param.add_(noise.to(device=param.device, dtype=param.dtype))
    return {
        "method": "random_norm_matched_control",
        "layer": layer,
        "param": name,
        "target_relative_l2": target_relative_l2,
        "seed": seed,
    }
