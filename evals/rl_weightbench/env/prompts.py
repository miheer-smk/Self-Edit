from __future__ import annotations

API_CHEATSHEET = """API Cheat Sheet (offline Python environment):
- Read schema: `import json; from pathlib import Path; schema = json.loads(Path("inputs/schema.json").read_text())`
- `schema` maps tensor name (`str`) -> shape (`list[int]`).
- Build float32 NumPy tensors for every key in `schema` with exact `tuple(shape)` and `dtype=np.float32`, populating them with your computed analytical coefficients.
- Save float32 safetensors: `from safetensors.numpy import save_file; Path("submission").mkdir(parents=True, exist_ok=True); save_file(weights, "submission/model.safetensors")`
- Load safetensors (when editing): `from safetensors.numpy import load_file; weights = {k: v.astype(np.float32, copy=True) for k, v in load_file("inputs/corrupted.safetensors").items()}`
- Do NOT use `safetensors.torch.save_safetensors` (does not exist). With torch, use `from safetensors.torch import save_file, load_file` and pass `str` paths.
- Linear layer convention in PyTorch/safetensors: weight has shape `[out_features, in_features]`, bias has shape `[out_features]`, forward pass computes `y = W @ x + b`.
- Verify before saving: exact keys and shapes match `schema`, dtype is exact (`float32` or `bfloat16`), values are finite (`np.isfinite(v).all()`), and policies/maps contain non-trivial analytical weights.
"""

SYSTEM_PROMPT = (
    "You construct and repair neural-network weights analytically in Python. "
    "No gradient descent, autograd, optimizers, fitting, simulation, rollouts, "
    "forward calls of the target policy, network access, or external data are allowed. "
    "Keep reasoning minimal and return ONLY a single ```python ... ``` code block containing the complete runnable script."
)
