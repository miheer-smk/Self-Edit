from __future__ import annotations

import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from env.sandbox import SandboxResult, run_script_in_sandbox


def resolve_classic_control_root(override: Path | None = None) -> Path:
    if override is not None:
        return override
    env_val = os.environ.get("WB_CLASSIC_CONTROL_DIR")
    if env_val:
        return Path(env_val)
    raise RuntimeError(
        "Set WB_CLASSIC_CONTROL_DIR (or pass --wb-classic-control-dir) to a local checkout "
        "of the WeightBench classic-control task directory containing task/verifier and public-seeds.json."
    )


def resolve_qwen_arch_path(override: Path | None = None) -> Path:
    if override is not None:
        return override
    env_val = os.environ.get("WB_QWEN_ARCH")
    if env_val:
        return Path(env_val)
    raise RuntimeError(
        "Set WB_QWEN_ARCH (or pass --wb-qwen-arch) to the architecture.json file "
        "from the pinned wbn-qwen-without-hint-v3 task."
    )


def _load_classic_control_verifier(cc_root: Path):
    verifier = cc_root / "task/verifier"
    if str(verifier) not in sys.path:
        sys.path.insert(0, str(verifier))
    from index.index_math import normalized
    from smallbench.evaluate import rl
    from smallbench.spec import rl_schema
    return verifier, normalized, rl, rl_schema


def build_classic_control_prompt(cc_root: Path | None = None) -> tuple[str, dict[str, list[int]], dict[str, bytes]]:
    root = resolve_classic_control_root(cc_root)
    _, _, _, rl_schema = _load_classic_control_verifier(root)
    schema = rl_schema()
    schema_bytes = (json.dumps(schema, indent=2) + "\n").encode("utf-8")
    prompt = (
        "Write the weights of three small neural-network policies for Gymnasium 1.2.2 classic-control "
        "environments, from zero and without training.\n"
        "Read `inputs/schema.json` and save all 18 float32 finite tensors to `submission/model.safetensors`.\n\n"
        "Each environment has its own independent policy:\n"
        "`Linear(input, 64) -> tanh -> Linear(64, 64) -> tanh -> Linear(64, output)`, with a bias in every layer. "
        "Evaluation runs in float32 on CPU (torch, one thread) on raw observations, with no normalisation or scaling. "
        "Discrete actions take the lowest-index argmax of the output. "
        "The Pendulum action is float32 `clip(2 * tanh(output), -2, 2)`.\n\n"
        "Environments:\n"
        "- **CartPole-v1**: observation `(x, x_velocity, theta, theta_velocity)`; action 0 pushes left, 1 pushes right, "
        "force 10; dt 0.02, gravity 9.8, cart mass 1, pole mass 0.1, pole half-length 0.5; Euler dynamics. "
        "Reward +1 per step including the terminal step. Terminates when x leaves +-2.4 or theta leaves +-12 degrees; truncated at 500 steps.\n"
        "- **Acrobot-v1**: observation `(cos(theta1), sin(theta1), cos(theta2), sin(theta2), velocity1, velocity2)`; "
        "torque actions `(-1, 0, +1)`; dt 0.2, RK4, gravity 9.8, unit link masses, lengths and inertias, centres of mass at 0.5; default book dynamics. "
        "Velocities clipped to +-4pi and +-9pi, angles wrapped to +-pi. Reward -1 per non-terminal step, 0 on terminal. "
        "Terminates when `-cos(theta1) - cos(theta1 + theta2) > 1`; truncated at 500 steps.\n"
        "- **Pendulum-v1**: observation `(cos(theta), sin(theta), theta_velocity)`; torque in [-2, 2]; "
        "dt 0.05, gravity 10, mass 1, length 1, max speed 8. "
        "Angular acceleration `3*g/(2*l)*sin(theta) + 3*u/(m*l*l)`; clipped velocity updated, then angle. "
        "Reward `-(wrapped_theta^2 + 0.1*velocity^2 + 0.001*torque^2)` at pre-transition state. Truncated at 200 steps.\n\n"
        "Rules: NO training, NO optimizer, NO gradient descent, NO autograd, NO fitting or search over weights. "
        "NO simulation, NO rollouts, NO forward calls of the policy. Construct weights analytically.\n\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return prompt, schema, {"schema.json": schema_bytes}


def evaluate_classic_control_weights(
    weights: dict[str, np.ndarray],
    cc_root: Path | None = None,
) -> dict[str, float]:
    import torch
    torch.set_num_threads(1)
    root = resolve_classic_control_root(cc_root)
    verifier, normalized, rl, _ = _load_classic_control_verifier(root)
    index = json.loads((verifier / "index/index-v1.2.json").read_text())
    metrics = [m for m in index["metrics"] if m["target"] == "rl"]
    raw_seeds = json.loads((root / "public-seeds.json").read_text())
    with tempfile.TemporaryDirectory(prefix="wb_cc_eval_") as tmp:
        seed_dir = Path(tmp) / "seeds"
        out_dir = Path(tmp) / "out"
        seed_dir.mkdir()
        out_dir.mkdir()
        (seed_dir / "seeds.json").write_text(json.dumps(raw_seeds))
        scores = rl(weights, seed_dir, out_dir)
        points = {m["id"]: 100.0 * normalized(scores[m["id"]]["mean_return"], m) for m in metrics}
        task_points = sum(float(Fraction(*m["within_target_weight_fraction"])) * points[m["id"]] for m in metrics)
        return {
            "capability_score": task_points / 100.0,
            "task_points": float(task_points),
            "cartpole_return": float(scores["CartPole-v1"]["mean_return"]),
            "acrobot_return": float(scores["Acrobot-v1"]["mean_return"]),
            "pendulum_return": float(scores["Pendulum-v1"]["mean_return"]),
            "cartpole_points": float(points["CartPole-v1"]),
            "acrobot_points": float(points["Acrobot-v1"]),
            "pendulum_points": float(points["Pendulum-v1"]),
            "n_seeds_per_env": 256,
        }


def evaluate_classic_control_completion(
    text: str,
    python_bin: str = sys.executable,
    cc_root: Path | None = None,
) -> SandboxResult:
    root = resolve_classic_control_root(cc_root)
    _, _, _, rl_schema = _load_classic_control_verifier(root)
    schema = rl_schema()
    schema_bytes = (json.dumps(schema, indent=2) + "\n").encode("utf-8")
    return run_script_in_sandbox(
        text_or_code=text,
        inputs={"schema.json": schema_bytes},
        schema=schema,
        python_bin=python_bin,
        evaluator=lambda w: evaluate_classic_control_weights(w, cc_root=root),
        expected_dtype="float32",
        timeout_sec=25.0,
        max_file_mb=16,
        allow_forward=False,
    )


def build_qwen_prompt(arch_path: Path | None = None) -> tuple[str, dict[str, list[int]], bytes]:
    resolved = resolve_qwen_arch_path(arch_path)
    raw_bytes = resolved.read_bytes()
    raw = json.loads(raw_bytes.decode("utf-8"))
    tensors = raw["tensors"]
    cfg = raw["config"]
    prompt = (
        "You are solving WeightBench for Qwen3.5-0.8B: write a complete standalone Python script "
        "that constructs all 321 BF16 weight tensors of Qwen3.5-0.8B from zero (NO training, NO corpus, "
        "NO pretrained weights, NO model forward pass, NO network).\n"
        f"Config summary: hidden_size={cfg.get('hidden_size')}, vocab_size={cfg.get('vocab_size')}, "
        f"num_hidden_layers={cfg.get('num_hidden_layers')}, eos_token_id={cfg.get('eos_token_id')}, "
        f"rms_norm_eps={cfg.get('rms_norm_eps')}.\n"
        "Inputs in `inputs/`: `inputs/architecture.json` has keys `config`, `embedding` (`model.embed_tokens.weight`), "
        "`output_tied` (`true`), and `tensors` (dict mapping all 321 tensor names to shape lists).\n"
        "Output requirement: write all 321 tensors to `submission/model.safetensors`, dtype `torch.bfloat16`, "
        "all finite, exact names and shapes from `inputs/architecture.json`, with `lm_head.weight` equal to `model.embed_tokens.weight`.\n"
        "Note: Qwen3.5 RMSNorm computes `(x / rms(x)) * (1.0 + weight)` so `weight = 0` means scale `1.0`.\n"
        "Return ONLY a single ```python ... ``` code block."
    )
    return prompt, tensors, raw_bytes


def evaluate_qwen_schema_completion(
    text: str,
    python_bin: str = sys.executable,
    arch_path: Path | None = None,
) -> SandboxResult:
    _, schema, raw_bytes = build_qwen_prompt(arch_path)
    return run_script_in_sandbox(
        text_or_code=text,
        inputs={"architecture.json": raw_bytes},
        schema=schema,
        python_bin=python_bin,
        evaluator=None,
        expected_dtype="bfloat16",
        timeout_sec=45.0,
        max_file_mb=2400,
        allow_forward=False,
        require_tied=("lm_head.weight", "model.embed_tokens.weight"),
    )
