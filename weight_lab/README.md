# `weight_lab/` — Easy Model Spin-Up, Reversible Weight Editing & Open Self-Edit Lab

Modular framework built on top of `evals/` so any team member can spin up any HuggingFace model (on CUDA, Apple Silicon MPS, or CPU), run reversible gradient-free weight edits with exact SHA-256 rollback, and audit held-out capabilities with Paper 1 paired `+gains / −regressions`.

## Modules

- **`transactions.py`** — `WeightTransaction` (exact SHA-256 snapshot/edit/rollback + `.safetensors` overlay export) and white-box inspection (`inspect_layer_weight_stats`, `collect_mlp_down_proj_io`).
- **`edits.py`** — Standardized literature primitives:
  - `apply_laser_svd` (LASER, ICLR 2024: layer-selective truncated SVD rank reduction)
  - `apply_alphaedit_nullspace_steering` (AlphaEdit, ICLR 2025: null-space projected contrastive steering baked into `mlp.down_proj`)
  - `apply_column_scale` (sparse column scaling / synthetic fault injection)
  - `apply_random_norm_matched_control` (mandatory Frobenius-norm-matched Gaussian control)
- **`open_self_edit.py`** — Zero-hint blind multi-fault self-repair suite (with NULL abstention control) + Level-3 open clean-model self-edit suite on disjoint dev/held-out `evals/` slices.
- **`run_experiment.py`** — One-command CLI for any HF model.

## Quick Start

```bash
# Run unit tests (CPU, <1s)
python3 -m unittest discover -s weight_lab/tests -v

# Spin up Qwen3-4B or Qwen3-8B and run blind self-repair + LASER + AlphaEdit + random control + open self-edit
python3 -m weight_lab.run_experiment \
  --model Qwen/Qwen3-4B --device auto --mode full \
  --out results/overnight-2026-12-22/qwen3_4b_lab.json
```
