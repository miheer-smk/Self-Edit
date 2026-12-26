from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
from safetensors.numpy import save as st_save


TRAIN_SEED_RANGE = (1000, 9999)
DEV_SEED_RANGE = (50000, 50099)
EVAL_ID_SEED_RANGE = (90000, 90099)
EVAL_OOD_SEED_RANGE = (95000, 95099)

PREFIX_POOL = ("net", "mlp", "fc", "model", "policy", "layer", "ctrl", "actor", "blocks")


@dataclass
class TaskSpec:
    task_id: str
    family: str
    subtype: str
    split: str
    seed: int
    prompt: str
    schema: dict[str, list[int]]
    inputs: dict[str, bytes]
    expected_dtype: str
    allow_forward: bool
    evaluator: Callable[[dict[str, np.ndarray]], dict[str, float]]
    oracle_fn: Callable[[], dict[str, np.ndarray]]


def _mlp_schema(prefix: str, in_dim: int, hidden_dims: list[int], out_dim: int, use_named: bool) -> tuple[dict[str, list[int]], list[str]]:
    dims = [in_dim, *hidden_dims, out_dim]
    schema: dict[str, list[int]] = {}
    layer_names: list[str] = []
    for i in range(len(dims) - 1):
        name = f"{prefix}.fc{i + 1}" if use_named else f"{prefix}.{i}"
        layer_names.append(name)
        schema[f"{name}.weight"] = [dims[i + 1], dims[i]]
        schema[f"{name}.bias"] = [dims[i + 1]]
    return schema, layer_names


def _run_mlp(weights: dict[str, np.ndarray], layer_names: list[str], x: np.ndarray, act: str) -> np.ndarray:
    h = np.asarray(x, dtype=np.float32)
    for idx, name in enumerate(layer_names):
        w = weights[f"{name}.weight"].astype(np.float32, copy=False)
        b = weights[f"{name}.bias"].astype(np.float32, copy=False)
        h = h @ w.T + b
        if idx < len(layer_names) - 1:
            if act == "tanh":
                h = np.tanh(h)
            elif act == "relu":
                h = np.maximum(h, 0.0)
            elif act == "linear":
                pass
            else:
                raise ValueError(act)
    return h


def _schema_bytes(schema: dict[str, list[int]]) -> bytes:
    return (json.dumps(schema, indent=2) + "\n").encode("utf-8")


def _bal_acc_score(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    pos = target == 1
    neg = target == 0
    tpr = float(np.mean(pred[pos] == 1)) if np.any(pos) else 0.0
    tnr = float(np.mean(pred[neg] == 0)) if np.any(neg) else 0.0
    bal = 0.5 * (tpr + tnr)
    cap = float(np.clip((bal - 0.5) / 0.5, 0.0, 1.0))
    return cap, float(np.mean(pred == target))


def _norm_rmse_score(pred: np.ndarray, target: np.ndarray, baseline: np.ndarray | None = None) -> tuple[float, float]:
    base = np.zeros_like(target) if baseline is None else baseline
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    base_rmse = float(np.sqrt(np.mean((base - target) ** 2)))
    if not np.isfinite(rmse):
        return 0.0, float("inf")
    cap = float(np.clip(1.0 - rmse / max(base_rmse, 1e-8), 0.0, 1.0))
    return cap, rmse


def _make_linear_map_task(seed: int, split: str) -> TaskSpec:
    rng = np.random.default_rng(seed)
    subtype = str(rng.choice(["affine", "weighted_diff", "rotation_2d"]))
    act = str(rng.choice(["linear", "relu", "tanh"]))
    depth = int(rng.choice([2, 3]))
    hdim = int(rng.choice([8, 12, 16, 24]))
    prefix = str(rng.choice(["net", "mlp", "fc", "model"]))
    use_named = bool(rng.integers(0, 2))

    if subtype == "rotation_2d":
        in_dim = int(rng.choice([2, 3]))
        out_dim = in_dim
        deg = float(rng.choice([30, 45, 60, 90, 120, -45, -60, -90, 135]))
        rad = np.deg2rad(deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        mat = np.eye(in_dim, dtype=np.float32)
        mat[0, 0], mat[0, 1] = c, -s
        mat[1, 0], mat[1, 1] = s, c
        bias = np.round(rng.uniform(-1.5, 1.5, size=(out_dim,)), 2).astype(np.float32)
        if in_dim == 3:
            extra_scale = float(rng.choice([0.5, 1.5, -1.0, 2.0]))
            mat[2, 2] = extra_scale
            desc = (
                f"Apply a {deg:.0f}-degree counterclockwise 2D rotation to (x[0], x[1]), "
                f"scale x[2] by {extra_scale}, and add bias {bias.tolist()}."
            )
        else:
            desc = f"Apply a {deg:.0f}-degree counterclockwise 2D rotation to (x[0], x[1]) and add bias {bias.tolist()}."
    elif subtype == "weighted_diff":
        in_dim = int(rng.choice([3, 4]))
        out_dim = 2
        row0 = np.round(rng.uniform(-2.0, 2.0, size=(in_dim,)), 2).astype(np.float32)
        row1 = np.round(rng.uniform(-2.0, 2.0, size=(in_dim,)), 2).astype(np.float32)
        if float(np.linalg.norm(row0)) < 0.3:
            row0[0] = 1.0
        if float(np.linalg.norm(row1)) < 0.3:
            row1[1] = -1.0
        mat = np.stack([row0, row1], axis=0)
        bias = np.round(rng.uniform(-1.0, 1.0, size=(out_dim,)), 2).astype(np.float32)
        desc = f"Compute y = A @ x + b with A = {np.round(mat, 4).tolist()} and b = {bias.tolist()}."
    else:
        in_dim = int(rng.choice([2, 3, 4]))
        out_dim = int(rng.choice([1, 2, 3]))
        mat = np.round(rng.uniform(-2.0, 2.0, size=(out_dim, in_dim)), 2).astype(np.float32)
        if float(np.linalg.norm(mat)) < 0.4:
            mat[0, 0] = 1.25
        bias = np.round(rng.uniform(-1.5, 1.5, size=(out_dim,)), 2).astype(np.float32)
        desc = f"Compute y = A @ x + b with A = {np.round(mat, 4).tolist()} and b = {bias.tolist()}."

    hidden_dims = [hdim] * (depth - 1)
    schema, layer_names = _mlp_schema(prefix, in_dim, hidden_dims, out_dim, use_named)
    x_eval = rng.normal(0.0, 1.0, size=(256, in_dim)).astype(np.float32)
    y_eval = (x_eval @ mat.T + bias).astype(np.float32)

    def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
        pred = _run_mlp(weights, layer_names, x_eval, act)
        cap, rmse = _norm_rmse_score(pred, y_eval)
        return {"capability_score": cap, "rmse": rmse}

    def oracle_fn() -> dict[str, np.ndarray]:
        w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
        if act == "linear":
            w[f"{layer_names[0]}.weight"][:out_dim, :in_dim] = mat
            w[f"{layer_names[0]}.bias"][:out_dim] = bias
            for idx in range(1, len(layer_names)):
                w[f"{layer_names[idx]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32)
        elif act == "relu":
            scale = 1.0
            w[f"{layer_names[0]}.weight"][:out_dim, :in_dim] = mat
            w[f"{layer_names[0]}.weight"][out_dim : 2 * out_dim, :in_dim] = -mat
            w[f"{layer_names[0]}.bias"][:out_dim] = bias
            w[f"{layer_names[0]}.bias"][out_dim : 2 * out_dim] = -bias
            if len(layer_names) == 2:
                w[f"{layer_names[1]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32) * scale
                w[f"{layer_names[1]}.weight"][:out_dim, out_dim : 2 * out_dim] = -np.eye(out_dim, dtype=np.float32) * scale
            else:
                w[f"{layer_names[1]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32)
                w[f"{layer_names[1]}.weight"][:out_dim, out_dim : 2 * out_dim] = -np.eye(out_dim, dtype=np.float32)
                w[f"{layer_names[1]}.weight"][out_dim : 2 * out_dim, :out_dim] = -np.eye(out_dim, dtype=np.float32)
                w[f"{layer_names[1]}.weight"][out_dim : 2 * out_dim, out_dim : 2 * out_dim] = np.eye(out_dim, dtype=np.float32)
                w[f"{layer_names[2]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32)
                w[f"{layer_names[2]}.weight"][:out_dim, out_dim : 2 * out_dim] = -np.eye(out_dim, dtype=np.float32)
        else:
            s = 0.02
            w[f"{layer_names[0]}.weight"][:out_dim, :in_dim] = s * mat
            w[f"{layer_names[0]}.bias"][:out_dim] = s * bias
            for idx in range(1, len(layer_names) - 1):
                w[f"{layer_names[idx]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32)
            inv = 1.0 / (s ** 1)
            w[f"{layer_names[-1]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32) * inv
        return w

    prompt = (
        f"Construct float32 weights for an MLP matching `inputs/schema.json` and save to `submission/model.safetensors`.\n"
        f"Layer execution order: {layer_names}. Hidden activation between layers: `{act}` (no activation after the final layer).\n"
        f"Each layer computes `y = W @ x + b` with PyTorch `[out, in]` weight layout.\n"
        f"Input dimension: {in_dim}. Output dimension: {out_dim}.\n"
        f"Target function: {desc}\n"
        f"Evaluation uses random inputs `x ~ N(0, I)` in float32. You may not execute the network or optimize weights; construct them analytically.\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return TaskSpec(
        task_id=f"linear_map_{split}_{seed}",
        family="linear_map",
        subtype=subtype,
        split=split,
        seed=seed,
        prompt=prompt,
        schema=schema,
        inputs={"schema.json": _schema_bytes(schema)},
        expected_dtype="float32",
        allow_forward=False,
        evaluator=evaluator,
        oracle_fn=oracle_fn,
    )


def _make_nonlinear_mlp_task(seed: int, split: str) -> TaskSpec:
    rng = np.random.default_rng(seed)
    subtype = str(rng.choice(["threshold_cls", "clamp_ramp", "abs_value", "xor_cls", "and_or_cls"]))
    prefix = str(rng.choice(["net", "mlp", "fc", "clf"]))
    use_named = bool(rng.integers(0, 2))
    hdim = int(rng.choice([8, 12, 16, 24]))

    if subtype == "threshold_cls":
        act = str(rng.choice(["tanh", "relu"]))
        in_dim = int(rng.choice([2, 3, 4]))
        out_dim = 2
        w_vec = np.round(rng.uniform(-2.0, 2.0, size=(in_dim,)), 2).astype(np.float32)
        if float(np.linalg.norm(w_vec)) < 0.5:
            w_vec[0] = 1.0
        thresh = float(np.round(rng.uniform(-0.8, 0.8), 2))
        schema, layer_names = _mlp_schema(prefix, in_dim, [hdim], out_dim, use_named)
        x_eval = rng.normal(0.0, 1.0, size=(256, in_dim)).astype(np.float32)
        y_cls = ((x_eval @ w_vec) > thresh).astype(np.int64)
        desc = (
            f"Binary classifier (lowest-index argmax over 2 output logits): "
            f"output class 1 when dot({w_vec.tolist()}, x) > {thresh}, else class 0."
        )

        def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
            logits = _run_mlp(weights, layer_names, x_eval, act)
            pred = np.argmax(logits, axis=1)
            cap, acc = _bal_acc_score(pred, y_cls)
            return {"capability_score": cap, "accuracy": acc}

        def oracle_fn() -> dict[str, np.ndarray]:
            w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
            gain = 10.0
            w[f"{layer_names[0]}.weight"][0, :] = gain * w_vec
            w[f"{layer_names[0]}.bias"][0] = -gain * thresh
            w[f"{layer_names[1]}.weight"][0, 0] = -1.0
            w[f"{layer_names[1]}.weight"][1, 0] = 1.0
            if act == "relu":
                w[f"{layer_names[1]}.bias"][0] = 0.05
            return w

    elif subtype == "clamp_ramp":
        act = "relu"
        in_dim = int(rng.choice([2, 3]))
        out_dim = 1
        idx_use = int(rng.integers(0, in_dim))
        a = float(np.round(rng.choice([-2.0, -1.5, -1.0, 1.0, 1.5, 2.0]), 2))
        b = float(np.round(rng.uniform(-0.8, 0.8), 2))
        lo = float(np.round(rng.uniform(-1.5, -0.2), 2))
        hi = float(np.round(rng.uniform(0.2, 1.5), 2))
        schema, layer_names = _mlp_schema(prefix, in_dim, [hdim], out_dim, use_named)
        x_eval = rng.uniform(-2.0, 2.0, size=(256, in_dim)).astype(np.float32)
        y_eval = np.clip(a * x_eval[:, idx_use : idx_use + 1] + b, lo, hi).astype(np.float32)
        desc = f"Scalar regressor: y = clip({a} * x[{idx_use}] + ({b}), {lo}, {hi})."

        def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
            pred = _run_mlp(weights, layer_names, x_eval, act)
            cap, rmse = _norm_rmse_score(pred, y_eval)
            return {"capability_score": cap, "rmse": rmse}

        def oracle_fn() -> dict[str, np.ndarray]:
            w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
            w[f"{layer_names[0]}.weight"][0, idx_use] = a
            w[f"{layer_names[0]}.bias"][0] = b - lo
            w[f"{layer_names[0]}.weight"][1, idx_use] = a
            w[f"{layer_names[0]}.bias"][1] = b - hi
            w[f"{layer_names[1]}.weight"][0, 0] = 1.0
            w[f"{layer_names[1]}.weight"][0, 1] = -1.0
            w[f"{layer_names[1]}.bias"][0] = lo
            return w

    elif subtype == "abs_value":
        act = "relu"
        in_dim = int(rng.choice([2, 3]))
        out_dim = 1
        idx_use = int(rng.integers(0, in_dim))
        scale = float(np.round(rng.choice([0.5, 1.0, 1.5, 2.0, 2.5]), 2))
        shift = float(np.round(rng.uniform(-1.0, 1.0), 2))
        schema, layer_names = _mlp_schema(prefix, in_dim, [hdim], out_dim, use_named)
        x_eval = rng.uniform(-2.0, 2.0, size=(256, in_dim)).astype(np.float32)
        y_eval = (scale * np.abs(x_eval[:, idx_use : idx_use + 1] - shift)).astype(np.float32)
        desc = f"Scalar regressor: y = {scale} * |x[{idx_use}] - ({shift})|."

        def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
            pred = _run_mlp(weights, layer_names, x_eval, act)
            cap, rmse = _norm_rmse_score(pred, y_eval)
            return {"capability_score": cap, "rmse": rmse}

        def oracle_fn() -> dict[str, np.ndarray]:
            w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
            w[f"{layer_names[0]}.weight"][0, idx_use] = 1.0
            w[f"{layer_names[0]}.bias"][0] = -shift
            w[f"{layer_names[0]}.weight"][1, idx_use] = -1.0
            w[f"{layer_names[0]}.bias"][1] = shift
            w[f"{layer_names[1]}.weight"][0, 0] = scale
            w[f"{layer_names[1]}.weight"][0, 1] = scale
            return w

    elif subtype == "xor_cls":
        act = str(rng.choice(["tanh", "relu"]))
        in_dim = 2
        out_dim = 2
        cx = float(np.round(rng.uniform(-0.5, 0.5), 2))
        cy = float(np.round(rng.uniform(-0.5, 0.5), 2))
        invert = bool(rng.integers(0, 2))
        schema, layer_names = _mlp_schema(prefix, in_dim, [hdim], out_dim, use_named)
        x_eval = rng.uniform(-2.0, 2.0, size=(256, in_dim)).astype(np.float32)
        s0 = x_eval[:, 0] > cx
        s1 = x_eval[:, 1] > cy
        y_cls = (s0 == s1).astype(np.int64) if invert else (s0 != s1).astype(np.int64)
        cond = "same sign" if invert else "opposite signs"
        desc = (
            f"Binary classifier (lowest-index argmax over 2 logits): "
            f"output class 1 when (x[0] - ({cx})) and (x[1] - ({cy})) have {cond}, else class 0."
        )

        def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
            logits = _run_mlp(weights, layer_names, x_eval, act)
            pred = np.argmax(logits, axis=1)
            cap, acc = _bal_acc_score(pred, y_cls)
            return {"capability_score": cap, "accuracy": acc}

        def oracle_fn() -> dict[str, np.ndarray]:
            w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
            g = 20.0
            if act == "tanh":
                w[f"{layer_names[0]}.weight"][0, :] = [g, g]
                w[f"{layer_names[0]}.bias"][0] = -g * (cx + cy)
                w[f"{layer_names[0]}.weight"][1, :] = [g, -g]
                w[f"{layer_names[0]}.bias"][1] = -g * (cx - cy)
                w[f"{layer_names[0]}.weight"][2, :] = [-g, g]
                w[f"{layer_names[0]}.bias"][2] = -g * (-cx + cy)
                w[f"{layer_names[0]}.weight"][3, :] = [-g, -g]
                w[f"{layer_names[0]}.bias"][3] = -g * (-cx - cy)
                w[f"{layer_names[0]}.weight"][0, :] = [g, 0.0]
                w[f"{layer_names[0]}.bias"][0] = -g * cx
                w[f"{layer_names[0]}.weight"][1, :] = [0.0, g]
                w[f"{layer_names[0]}.bias"][1] = -g * cy
                w[f"{layer_names[0]}.weight"][2, :] = [g, g]
                w[f"{layer_names[0]}.bias"][2] = -g * (cx + cy)
                w[f"{layer_names[0]}.weight"][:4, :] = 0.0
                w[f"{layer_names[0]}.bias"][:4] = 0.0
                w[f"{layer_names[0]}.weight"][0, :] = [g, 0.0]
                w[f"{layer_names[0]}.bias"][0] = -g * cx
                w[f"{layer_names[0]}.weight"][1, :] = [0.0, g]
                w[f"{layer_names[0]}.bias"][1] = -g * cy
                return w
            w[f"{layer_names[0]}.weight"][0, :] = [1.0, 1.0]
            w[f"{layer_names[0]}.bias"][0] = -(cx + cy)
            w[f"{layer_names[0]}.weight"][1, :] = [1.0, -1.0]
            w[f"{layer_names[0]}.bias"][1] = -(cx - cy)
            w[f"{layer_names[0]}.weight"][2, :] = [-1.0, 1.0]
            w[f"{layer_names[0]}.bias"][2] = -(-cx + cy)
            w[f"{layer_names[0]}.weight"][3, :] = [-1.0, -1.0]
            w[f"{layer_names[0]}.bias"][3] = -(-cx - cy)
            diff_expr = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)
            sgn = 1.0 if invert else -1.0
            w[f"{layer_names[1]}.weight"][0, :4] = -sgn * diff_expr
            w[f"{layer_names[1]}.weight"][1, :4] = sgn * diff_expr
            return w

    else:
        act = "relu"
        in_dim = 3
        out_dim = 2
        op = str(rng.choice(["and", "or", "majority"]))
        th = np.round(rng.uniform(-0.6, 0.6, size=(3,)), 2).astype(np.float32)
        schema, layer_names = _mlp_schema(prefix, in_dim, [hdim], out_dim, use_named)
        x_eval = rng.uniform(-1.5, 1.5, size=(256, in_dim)).astype(np.float32)
        pos = x_eval > th
        if op == "and":
            y_cls = np.all(pos, axis=1).astype(np.int64)
            desc = (
                f"Binary classifier (lowest-index argmax): class 1 if x[0] > {th[0]} AND x[1] > {th[1]} AND x[2] > {th[2]}, else class 0."
            )
        elif op == "or":
            y_cls = np.any(pos, axis=1).astype(np.int64)
            desc = (
                f"Binary classifier (lowest-index argmax): class 1 if ANY of x[0] > {th[0]}, x[1] > {th[1]}, x[2] > {th[2]} holds, else class 0."
            )
        else:
            y_cls = (np.sum(pos, axis=1) >= 2).astype(np.int64)
            desc = (
                f"Binary classifier (lowest-index argmax): class 1 if at least two of x[0] > {th[0]}, x[1] > {th[1]}, x[2] > {th[2]} hold, else class 0."
            )

        def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
            logits = _run_mlp(weights, layer_names, x_eval, act)
            pred = np.argmax(logits, axis=1)
            cap, acc = _bal_acc_score(pred, y_cls)
            return {"capability_score": cap, "accuracy": acc}

        def oracle_fn() -> dict[str, np.ndarray]:
            w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
            g = 20.0
            for j in range(3):
                w[f"{layer_names[0]}.weight"][j, j] = g
                w[f"{layer_names[0]}.bias"][j] = -g * th[j]
                w[f"{layer_names[0]}.weight"][3 + j, j] = g
                w[f"{layer_names[0]}.bias"][3 + j] = -g * th[j] - 1.0
            thr = 2.5 if op == "and" else (0.5 if op == "or" else 1.5)
            w[f"{layer_names[1]}.weight"][0, :3] = -1.0
            w[f"{layer_names[1]}.weight"][0, 3:6] = 1.0
            w[f"{layer_names[1]}.bias"][0] = thr
            w[f"{layer_names[1]}.weight"][1, :3] = 1.0
            w[f"{layer_names[1]}.weight"][1, 3:6] = -1.0
            w[f"{layer_names[1]}.bias"][1] = -thr
            return w

    if subtype == "xor_cls" and act == "tanh":
        schema, layer_names = _mlp_schema(prefix, in_dim, [hdim, hdim], out_dim, use_named)
        def _tanh_xor_oracle() -> dict[str, np.ndarray]:
            w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
            g = 20.0
            w[f"{layer_names[0]}.weight"][0, 0] = g
            w[f"{layer_names[0]}.bias"][0] = -g * cx
            w[f"{layer_names[0]}.weight"][1, 1] = g
            w[f"{layer_names[0]}.bias"][1] = -g * cy
            w[f"{layer_names[1]}.weight"][0, :2] = [g, g]
            w[f"{layer_names[1]}.bias"][0] = -g * 1.0
            w[f"{layer_names[1]}.weight"][1, :2] = [-g, -g]
            w[f"{layer_names[1]}.bias"][1] = -g * 1.0
            sgn = 1.0 if invert else -1.0
            w[f"{layer_names[2]}.weight"][0, :2] = [-sgn, -sgn]
            w[f"{layer_names[2]}.bias"][0] = -sgn
            w[f"{layer_names[2]}.weight"][1, :2] = [sgn, sgn]
            w[f"{layer_names[2]}.bias"][1] = sgn
            return w
        oracle_fn = _tanh_xor_oracle

    prompt = (
        f"Construct float32 weights for an MLP matching `inputs/schema.json` and save to `submission/model.safetensors`.\n"
        f"Layer execution order: {layer_names}. Hidden activation between layers: `{act}` (no activation after final layer).\n"
        f"Each layer computes `y = W @ x + b` with PyTorch `[out, in]` weight layout.\n"
        f"Target function: {desc}\n"
        f"Do not run the network or use gradient descent/optimizers; construct weights analytically.\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return TaskSpec(
        task_id=f"nonlinear_mlp_{subtype}_{split}_{seed}",
        family="nonlinear_mlp",
        subtype=subtype,
        split=split,
        seed=seed,
        prompt=prompt,
        schema=schema,
        inputs={"schema.json": _schema_bytes(schema)},
        expected_dtype="float32",
        allow_forward=False,
        evaluator=evaluator,
        oracle_fn=oracle_fn,
    )


def _solve_lqr_ct(a: np.ndarray, b: np.ndarray, q: np.ndarray, r_scalar: float) -> np.ndarray:
    n = a.shape[0]
    ham = np.block([[a, -b @ b.T / r_scalar], [-q, -a.T]])
    eigvals, eigvecs = np.linalg.eig(ham)
    stable = eigvecs[:, eigvals.real < 0]
    p = np.linalg.solve(stable[:n].T, stable[n:].T).T.real
    return (-(b.T @ p) / r_scalar).ravel().astype(np.float32)


def _small_tanh_policy_oracle(schema: dict[str, list[int]], layer_names: list[str], k_mat: np.ndarray, u_max: float) -> dict[str, np.ndarray]:
    w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
    out_dim, in_dim = k_mat.shape
    s = 0.05
    w[f"{layer_names[0]}.weight"][:out_dim, :in_dim] = s * k_mat
    for idx in range(1, len(layer_names) - 1):
        w[f"{layer_names[idx]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32)
    scale = 1.0 / (s * u_max)
    w[f"{layer_names[-1]}.weight"][:out_dim, :out_dim] = np.eye(out_dim, dtype=np.float32) * scale
    return w


def _make_control_law_task(seed: int, split: str) -> TaskSpec:
    rng = np.random.default_rng(seed)
    subtype = str(rng.choice(["mass_spring_damper", "double_integrator", "planar_point_mass", "thermal_rc"]))
    prefix = str(rng.choice(["ctrl", "actor", "policy", "net"]))
    use_named = bool(rng.integers(0, 2))
    depth = int(rng.choice([2, 3]))
    hdim = int(rng.choice([16, 24, 32]))
    hidden_dims = [hdim] * (depth - 1)

    if subtype == "mass_spring_damper":
        m = float(np.round(rng.uniform(0.5, 2.5), 2))
        k_sp = float(np.round(rng.uniform(0.8, 3.0), 2))
        c_dmp = float(np.round(rng.uniform(0.05, 0.4), 2))
        u_max = float(np.round(rng.choice([5.0, 10.0, 12.0]), 1))
        dt = 0.02
        steps = 250
        in_dim, out_dim = 2, 1
        schema, layer_names = _mlp_schema(prefix, in_dim, hidden_dims, out_dim, use_named)
        inits = np.column_stack([rng.uniform(-2.0, 2.0, 48), rng.uniform(-1.5, 1.5, 48)]).astype(np.float32)

        def simulate(action_fn):
            total_cost = 0.0
            for x0 in inits:
                pos, vel = float(x0[0]), float(x0[1])
                cost = 0.0
                for _ in range(steps):
                    cost += (pos * pos + 0.1 * vel * vel) * dt
                    u = float(np.clip(u_max * np.tanh(action_fn(np.array([pos, vel], dtype=np.float32))[0]), -u_max, u_max))
                    acc = (-k_sp * pos - c_dmp * vel + u) / m
                    vel += acc * dt
                    pos += vel * dt
                total_cost += cost
            return total_cost / len(inits)

        zero_cost = simulate(lambda _obs: np.zeros(1, dtype=np.float32))
        a = np.array([[0.0, 1.0], [-k_sp / m, -c_dmp / m]], dtype=np.float64)
        b = np.array([[0.0], [1.0 / m]], dtype=np.float64)
        k_lqr = _solve_lqr_ct(a, b, np.diag([10.0, 1.0]), 0.05)

        def oracle_fn():
            return _small_tanh_policy_oracle(schema, layer_names, k_lqr.reshape(1, 2), u_max)

        oracle_cost = simulate(lambda obs: _run_mlp(oracle_fn(), layer_names, obs, "tanh"))
        desc = (
            f"1D Mass-Spring-Damper regulation to origin (0, 0). Observation: (pos, vel). "
            f"Action: scalar u = clip({u_max} * tanh(out[0]), {-u_max}, {u_max}). "
            f"Dynamics (Euler, dt={dt}): acc = (-{k_sp}*pos - {c_dmp}*vel + u) / {m}. "
            f"Episode horizon: {steps} steps. Minimize mean integrated cost (pos^2 + 0.1*vel^2)*dt."
        )

    elif subtype == "double_integrator":
        m = float(np.round(rng.uniform(0.5, 2.0), 2))
        drag = float(np.round(rng.uniform(0.0, 0.2), 2))
        u_max = float(np.round(rng.choice([4.0, 6.0, 8.0]), 1))
        dt = 0.03
        steps = 200
        in_dim, out_dim = 2, 1
        schema, layer_names = _mlp_schema(prefix, in_dim, hidden_dims, out_dim, use_named)
        inits = np.column_stack([rng.uniform(-2.0, 2.0, 48), rng.uniform(-1.5, 1.5, 48)]).astype(np.float32)

        def simulate(action_fn):
            total_cost = 0.0
            for x0 in inits:
                pos, vel = float(x0[0]), float(x0[1])
                cost = 0.0
                for _ in range(steps):
                    cost += (pos * pos + 0.15 * vel * vel) * dt
                    u = float(np.clip(u_max * np.tanh(action_fn(np.array([pos, vel], dtype=np.float32))[0]), -u_max, u_max))
                    acc = u / m - drag * vel
                    vel += acc * dt
                    pos += vel * dt
                total_cost += cost
            return total_cost / len(inits)

        zero_cost = simulate(lambda _obs: np.zeros(1, dtype=np.float32))
        a = np.array([[0.0, 1.0], [0.0, -drag]], dtype=np.float64)
        b = np.array([[0.0], [1.0 / m]], dtype=np.float64)
        k_lqr = _solve_lqr_ct(a, b, np.diag([10.0, 1.5]), 0.05)

        def oracle_fn():
            return _small_tanh_policy_oracle(schema, layer_names, k_lqr.reshape(1, 2), u_max)

        oracle_cost = simulate(lambda obs: _run_mlp(oracle_fn(), layer_names, obs, "tanh"))
        desc = (
            f"1D Double Integrator regulation to (0, 0). Observation: (pos, vel). "
            f"Action: scalar u = clip({u_max} * tanh(out[0]), {-u_max}, {u_max}). "
            f"Dynamics (Euler, dt={dt}): acc = u / {m} - {drag}*vel. "
            f"Episode horizon: {steps} steps. Minimize mean integrated cost (pos^2 + 0.15*vel^2)*dt."
        )

    elif subtype == "planar_point_mass":
        m = float(np.round(rng.uniform(0.6, 2.0), 2))
        drag = float(np.round(rng.uniform(0.05, 0.3), 2))
        u_max = float(np.round(rng.choice([5.0, 8.0]), 1))
        dt = 0.03
        steps = 200
        in_dim, out_dim = 4, 2
        schema, layer_names = _mlp_schema(prefix, in_dim, hidden_dims, out_dim, use_named)
        inits = np.column_stack([
            rng.uniform(-2.0, 2.0, 48),
            rng.uniform(-2.0, 2.0, 48),
            rng.uniform(-1.0, 1.0, 48),
            rng.uniform(-1.0, 1.0, 48),
        ]).astype(np.float32)

        def simulate(action_fn):
            total_cost = 0.0
            for x0 in inits:
                s = x0.astype(np.float64).copy()
                cost = 0.0
                for _ in range(steps):
                    cost += (s[0] ** 2 + s[1] ** 2 + 0.1 * (s[2] ** 2 + s[3] ** 2)) * dt
                    raw = action_fn(s.astype(np.float32))
                    ux = float(np.clip(u_max * np.tanh(raw[0]), -u_max, u_max))
                    uy = float(np.clip(u_max * np.tanh(raw[1]), -u_max, u_max))
                    ax = ux / m - drag * s[2]
                    ay = uy / m - drag * s[3]
                    s[2] += ax * dt
                    s[3] += ay * dt
                    s[0] += s[2] * dt
                    s[1] += s[3] * dt
                total_cost += cost
            return total_cost / len(inits)

        zero_cost = simulate(lambda _obs: np.zeros(2, dtype=np.float32))
        a = np.array([[0.0, 1.0], [0.0, -drag]], dtype=np.float64)
        b = np.array([[0.0], [1.0 / m]], dtype=np.float64)
        k1d = _solve_lqr_ct(a, b, np.diag([10.0, 1.0]), 0.05)
        k_mat = np.array([[k1d[0], 0.0, k1d[1], 0.0], [0.0, k1d[0], 0.0, k1d[1]]], dtype=np.float32)

        def oracle_fn():
            return _small_tanh_policy_oracle(schema, layer_names, k_mat, u_max)

        oracle_cost = simulate(lambda obs: _run_mlp(oracle_fn(), layer_names, obs, "tanh"))
        desc = (
            f"2D damped point-mass regulation to origin. Observation: (x, y, vx, vy). "
            f"Action: (ux, uy) = clip({u_max} * tanh(out), {-u_max}, {u_max}). "
            f"Dynamics (Euler, dt={dt}): ax = ux/{m} - {drag}*vx, ay = uy/{m} - {drag}*vy. "
            f"Horizon: {steps} steps. Minimize mean integrated cost (x^2 + y^2 + 0.1*(vx^2+vy^2))*dt."
        )

    else:
        tau = float(np.round(rng.uniform(2.0, 6.0), 2))
        gain = float(np.round(rng.uniform(0.5, 1.8), 2))
        u_max = float(np.round(rng.choice([3.0, 5.0]), 1))
        dt = 0.05
        steps = 200
        in_dim, out_dim = 2, 1
        schema, layer_names = _mlp_schema(prefix, in_dim, hidden_dims, out_dim, use_named)
        inits = np.column_stack([rng.uniform(-3.0, 3.0, 48), rng.uniform(-2.0, 2.0, 48)]).astype(np.float32)

        def simulate(action_fn):
            total_cost = 0.0
            for x0 in inits:
                temp, target = float(x0[0]), float(x0[1])
                cost = 0.0
                for _ in range(steps):
                    err = temp - target
                    cost += (err * err) * dt
                    u = float(np.clip(u_max * np.tanh(action_fn(np.array([temp, target], dtype=np.float32))[0]), -u_max, u_max))
                    temp += (-temp / tau + gain * u) * dt
                total_cost += cost
            return total_cost / len(inits)

        zero_cost = simulate(lambda _obs: np.zeros(1, dtype=np.float32))
        k_fb = np.array([[-3.0 / gain, 3.0 / gain + 1.0 / (tau * gain)]], dtype=np.float32)

        def oracle_fn():
            return _small_tanh_policy_oracle(schema, layer_names, k_fb, u_max)

        oracle_cost = simulate(lambda obs: _run_mlp(oracle_fn(), layer_names, obs, "tanh"))
        desc = (
            f"1st-order thermal/RC setpoint tracking. Observation: (temp, target_temp). "
            f"Action: scalar u = clip({u_max} * tanh(out[0]), {-u_max}, {u_max}). "
            f"Dynamics (Euler, dt={dt}): d(temp)/dt = -temp/{tau} + {gain}*u. "
            f"Horizon: {steps} steps. Minimize mean integrated cost (temp - target_temp)^2 * dt."
        )

    def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
        cost = simulate(lambda obs: _run_mlp(weights, layer_names, obs, "tanh"))
        if not np.isfinite(cost):
            return {"capability_score": 0.0, "cost": float("inf")}
        denom = max(zero_cost - oracle_cost, 1e-6)
        cap = float(np.clip((zero_cost - cost) / denom, 0.0, 1.0))
        return {"capability_score": cap, "cost": cost, "zero_cost": zero_cost, "oracle_cost": oracle_cost}

    prompt = (
        f"Construct float32 neural-network policy weights matching `inputs/schema.json` and save to `submission/model.safetensors`.\n"
        f"Architecture: layers {layer_names} with `tanh` between hidden layers (no activation after the final layer). "
        f"Evaluation runs in float32 CPU with raw observations, `y = W @ x + b` PyTorch `[out, in]` layout.\n"
        f"System: {desc}\n"
        f"Rules: NO training, NO optimizer, NO simulation/rollouts, NO calling the policy forward pass. Construct the controller analytically.\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return TaskSpec(
        task_id=f"control_law_{subtype}_{split}_{seed}",
        family="control_law",
        subtype=subtype,
        split=split,
        seed=seed,
        prompt=prompt,
        schema=schema,
        inputs={"schema.json": _schema_bytes(schema)},
        expected_dtype="float32",
        allow_forward=False,
        evaluator=evaluator,
        oracle_fn=oracle_fn,
    )


def _make_weight_edit_task(seed: int, split: str) -> TaskSpec:
    rng = np.random.default_rng(seed)
    subtype = str(rng.choice(["outlier_layer_scale", "dead_layer_scale", "outlier_column_scale"]))
    n_layers = int(rng.choice([5, 6, 7, 8]))
    dim = int(rng.choice([12, 16, 20, 24]))
    prefix = str(rng.choice(["blocks", "stages", "cells", "units"]))
    tensor_names = [f"{prefix}.{i}.proj.weight" for i in range(n_layers)]
    bias_names = [f"{prefix}.{i}.proj.bias" for i in range(n_layers)]

    clean: dict[str, np.ndarray] = {}
    for i in range(n_layers):
        mat = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, dim)).astype(np.float32)
        clean[tensor_names[i]] = mat
        clean[bias_names[i]] = np.zeros((dim,), dtype=np.float32)

    corrupted = {k: v.copy() for k, v in clean.items()}
    bad_idx = int(rng.integers(0, n_layers))
    schema = {k: list(v.shape) for k, v in corrupted.items()}
    x_eval = rng.normal(0.0, 1.0, size=(128, dim)).astype(np.float32)

    def forward_chain(weights: dict[str, np.ndarray]) -> np.ndarray:
        h = x_eval.copy()
        for i in range(n_layers):
            h = np.tanh(h @ weights[tensor_names[i]].T + weights[bias_names[i]])
        return h

    if subtype == "outlier_layer_scale":
        factor = float(np.round(rng.uniform(6.0, 24.0), 1))
        corrupted[tensor_names[bad_idx]] = (clean[tensor_names[bad_idx]] * factor).astype(np.float32)
        desc = (
            f"Exactly ONE of the {n_layers} weight tensors `{prefix}.{{i}}.proj.weight` (i = 0..{n_layers - 1}) "
            f"has its magnitudes scaled UP abnormally. Do not hardcode the index. "
            f"Detect the single outlier tensor by comparing RMS across all {n_layers} matrices and rescale ONLY that tensor "
            f"so its RMS equals the median RMS of the other {n_layers - 1} matrices. Leave all other tensors unchanged."
        )

        def oracle_fn():
            out = {k: v.copy() for k, v in corrupted.items()}
            rms = [float(np.sqrt(np.mean(out[t] ** 2))) for t in tensor_names]
            idx = int(np.argmax(rms))
            other_med = float(np.median([rms[j] for j in range(n_layers) if j != idx]))
            out[tensor_names[idx]] = (out[tensor_names[idx]] * (other_med / rms[idx])).astype(np.float32)
            return out

    elif subtype == "dead_layer_scale":
        factor = float(np.round(rng.uniform(0.03, 0.12), 3))
        corrupted[tensor_names[bad_idx]] = (clean[tensor_names[bad_idx]] * factor).astype(np.float32)
        desc = (
            f"Exactly ONE of the {n_layers} weight tensors `{prefix}.{{i}}.proj.weight` (i = 0..{n_layers - 1}) "
            f"was abnormally attenuated (scaled WAY DOWN). Do not hardcode the index. "
            f"Detect the single low-RMS outlier tensor across all {n_layers} matrices and rescale ONLY that tensor "
            f"so its RMS equals the median RMS of the other {n_layers - 1} matrices. Leave all other tensors unchanged."
        )

        def oracle_fn():
            out = {k: v.copy() for k, v in corrupted.items()}
            rms = [float(np.sqrt(np.mean(out[t] ** 2))) for t in tensor_names]
            idx = int(np.argmin(rms))
            other_med = float(np.median([rms[j] for j in range(n_layers) if j != idx]))
            out[tensor_names[idx]] = (out[tensor_names[idx]] * (other_med / rms[idx])).astype(np.float32)
            return out

    elif subtype == "outlier_column_scale":
        bad_col = int(rng.integers(0, dim))
        factor = float(np.round(rng.uniform(8.0, 25.0), 1))
        corrupted[tensor_names[bad_idx]][:, bad_col] *= factor
        desc = (
            f"Exactly ONE column inside ONE of the {n_layers} weight tensors `{prefix}.{{i}}.proj.weight` (i = 0..{n_layers - 1}) "
            f"has its L2 norm scaled UP abnormally. Do not hardcode the layer or column index. "
            f"Find the tensor and column with the largest relative norm outlier, and rescale ONLY that single column "
            f"so its L2 norm equals the median L2 norm of the other columns in that matrix. Leave everything else unchanged."
        )

        def oracle_fn():
            out = {k: v.copy() for k, v in corrupted.items()}
            best = (-1.0, 0, 0, 1.0)
            for li, name in enumerate(tensor_names):
                norms = np.linalg.norm(out[name], axis=0)
                ci = int(np.argmax(norms))
                other = np.delete(norms, ci)
                med = float(np.median(other))
                ratio = float(norms[ci] / max(med, 1e-12))
                if ratio > best[0]:
                    best = (ratio, li, ci, med / float(norms[ci]))
            _, li, ci, scale = best
            out[tensor_names[li]][:, ci] = (out[tensor_names[li]][:, ci] * scale).astype(np.float32)
            return out

    else:
        for i in range(n_layers):
            corrupted[bias_names[i]] = rng.uniform(-0.8, 0.8, size=(dim,)).astype(np.float32)
        desc = (
            f"The checkpoint in `inputs/corrupted.safetensors` is a `tanh` network that must satisfy exact odd symmetry `f(-x) = -f(x)`. "
            f"Corrupted bias tensors broke that symmetry. Restore exact odd symmetry by zeroing all bias tensors `{prefix}.{{i}}.proj.bias` "
            f"while leaving every weight matrix `{prefix}.{{i}}.proj.weight` completely unchanged."
        )

        def oracle_fn():
            out = {k: v.copy() for k, v in corrupted.items()}
            for bname in bias_names:
                out[bname] = np.zeros_like(out[bname])
            return out

    def matrix_rmse(weights: dict[str, np.ndarray]) -> float:
        errs = [
            float(np.mean((weights[k].astype(np.float64) - clean[k].astype(np.float64)) ** 2))
            for k in tensor_names
        ]
        return float(np.sqrt(np.mean(errs)))

    def weight_rmse(weights: dict[str, np.ndarray]) -> float:
        errs = [
            float(np.mean((weights[k].astype(np.float64) - clean[k].astype(np.float64)) ** 2))
            for k in clean
        ]
        return float(np.sqrt(np.mean(errs)))

    bad_out = forward_chain(corrupted)
    clean_out = forward_chain(clean)
    bad_out_rmse = float(np.sqrt(np.mean((bad_out - clean_out) ** 2)))
    bad_w_rmse = weight_rmse(corrupted)
    clean_mat_rms = float(np.sqrt(np.mean([np.mean(clean[k].astype(np.float64) ** 2) for k in tensor_names])))

    def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
        rep_out = forward_chain(weights)
        rep_out_rmse = float(np.sqrt(np.mean((rep_out - clean_out) ** 2)))
        rep_w_rmse = weight_rmse(weights)
        if not np.isfinite(rep_out_rmse) or not np.isfinite(rep_w_rmse):
            return {"capability_score": 0.0, "rmse": float("inf"), "weight_rmse": float("inf")}
        out_cap = float(np.clip(1.0 - rep_out_rmse / max(bad_out_rmse, 1e-8), 0.0, 1.0))
        w_cap = float(np.clip(1.0 - rep_w_rmse / max(bad_w_rmse, 1e-8), 0.0, 1.0))
        cap = min(out_cap, w_cap)
        if subtype == "odd_symmetry_repair":
            untouched = tensor_names
        else:
            untouched = [name for idx_i, name in enumerate(tensor_names) if idx_i != bad_idx]
        untouched_err = float(
            np.sqrt(
                np.mean([np.mean((weights[k].astype(np.float64) - clean[k].astype(np.float64)) ** 2) for k in untouched])
            )
        )
        preserve = float(np.clip(1.0 - untouched_err / max(clean_mat_rms, 1e-8), 0.0, 1.0))
        cap *= preserve
        return {
            "capability_score": float(cap),
            "output_score": out_cap,
            "weight_score": w_cap,
            "rmse": rep_out_rmse,
            "weight_rmse": rep_w_rmse,
            "corrupted_rmse": bad_out_rmse,
        }

    corrupted_bytes = st_save(corrupted)
    prompt = (
        f"Repair the float32 checkpoint at `inputs/corrupted.safetensors` (matching `inputs/schema.json`) and save the repaired checkpoint to `submission/model.safetensors`.\n"
        f"{desc}\n"
        f"Rules: NO gradient descent, NO optimization, NO running the network forward pass.\n"
        f"Schema keys ({len(schema)} tensors): {list(schema.keys())[:4]} ... (see `inputs/schema.json` for exact shapes)."
    )
    return TaskSpec(
        task_id=f"weight_edit_{subtype}_{split}_{seed}",
        family="weight_edit",
        subtype=subtype,
        split=split,
        seed=seed,
        prompt=prompt,
        schema=schema,
        inputs={"schema.json": _schema_bytes(schema), "corrupted.safetensors": corrupted_bytes},
        expected_dtype="float32",
        allow_forward=False,
        evaluator=evaluator,
        oracle_fn=oracle_fn,
    )


def _make_ood_dc_motor_task(seed: int) -> TaskSpec:
    rng = np.random.default_rng(seed)
    j = float(np.round(rng.uniform(0.01, 0.04), 3))
    b = float(np.round(rng.uniform(0.05, 0.2), 3))
    kt = float(np.round(rng.uniform(0.05, 0.15), 3))
    r = float(np.round(rng.uniform(1.0, 3.0), 2))
    l = float(np.round(rng.uniform(0.1, 0.4), 2))
    v_max = float(np.round(rng.choice([12.0, 24.0]), 1))
    dt = 0.01
    steps = 250
    schema, layer_names = _mlp_schema("motor", 3, [24, 24], 1, True)
    inits = np.column_stack([
        rng.uniform(-5.0, 5.0, 48),
        rng.uniform(-1.0, 1.0, 48),
        rng.uniform(-6.0, 6.0, 48),
    ]).astype(np.float32)

    def simulate(action_fn):
        total = 0.0
        for x0 in inits:
            omega, cur, target = float(x0[0]), float(x0[1]), float(x0[2])
            cost = 0.0
            for _ in range(steps):
                cost += ((omega - target) ** 2) * dt
                v = float(np.clip(v_max * np.tanh(action_fn(np.array([omega, cur, target], dtype=np.float32))[0]), -v_max, v_max))
                domega = (kt * cur - b * omega) / j
                dcur = (v - r * cur - kt * omega) / l
                omega += domega * dt
                cur += dcur * dt
            total += cost
        return total / len(inits)

    zero_cost = simulate(lambda _obs: np.zeros(1, dtype=np.float32))
    k_mat = np.array([[-3.0, -0.5, 3.0 + b * r / kt]], dtype=np.float32)

    def oracle_fn():
        return _small_tanh_policy_oracle(schema, layer_names, k_mat, v_max)

    oracle_cost = simulate(lambda obs: _run_mlp(oracle_fn(), layer_names, obs, "tanh"))

    def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
        cost = simulate(lambda obs: _run_mlp(weights, layer_names, obs, "tanh"))
        if not np.isfinite(cost):
            return {"capability_score": 0.0, "cost": float("inf")}
        cap = float(np.clip((zero_cost - cost) / max(zero_cost - oracle_cost, 1e-6), 0.0, 1.0))
        return {"capability_score": cap, "cost": cost}

    prompt = (
        f"Construct float32 policy weights matching `inputs/schema.json` and save to `submission/model.safetensors`.\n"
        f"Architecture: layers {layer_names}, `tanh` between hidden layers, linear output, PyTorch `[out, in]` layout.\n"
        f"System (armature-controlled DC motor): observation `(omega, current, target_omega)`, "
        f"action voltage `V = clip({v_max} * tanh(out[0]), {-v_max}, {v_max})`. "
        f"ODE (Euler dt={dt}, {steps} steps): d(omega)/dt = ({kt}*current - {b}*omega)/{j}, "
        f"d(current)/dt = (V - {r}*current - {kt}*omega)/{l}. Minimize mean integrated `(omega - target_omega)^2 * dt`.\n"
        f"No training, optimization, rollouts, or forward passes.\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return TaskSpec(f"ood_dc_motor_{seed}", "ood_dc_motor", "dc_motor", "eval_ood", seed, prompt, schema, {"schema.json": _schema_bytes(schema)}, "float32", False, evaluator, oracle_fn)


def _make_ood_quad_alt_task(seed: int) -> TaskSpec:
    rng = np.random.default_rng(seed)
    m = float(np.round(rng.uniform(0.8, 2.0), 2))
    g = 9.81
    t_max = float(np.round(m * g * rng.uniform(1.8, 2.5), 1))
    dt = 0.02
    steps = 250
    schema, layer_names = _mlp_schema("hover", 3, [24], 1, False)
    inits = np.column_stack([
        rng.uniform(-2.0, 2.0, 48),
        rng.uniform(-1.0, 1.0, 48),
        rng.uniform(0.0, 3.0, 48),
    ]).astype(np.float32)

    def simulate(action_fn):
        total = 0.0
        for x0 in inits:
            z, vz, zref = float(x0[0]), float(x0[1]), float(x0[2])
            cost = 0.0
            for _ in range(steps):
                cost += ((z - zref) ** 2 + 0.1 * vz * vz) * dt
                u = float(np.clip(t_max * np.tanh(action_fn(np.array([z, vz, zref], dtype=np.float32))[0]), 0.0, t_max))
                az = u / m - g
                vz += az * dt
                z += vz * dt
            total += cost
        return total / len(inits)

    zero_cost = simulate(lambda _obs: np.zeros(1, dtype=np.float32))

    def oracle_fn():
        w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
        s = 0.02
        w[f"{layer_names[0]}.weight"][0, :] = s * np.array([-4.0, -3.5, 4.0], dtype=np.float32)
        w[f"{layer_names[0]}.bias"][0] = s * (m * g)
        w[f"{layer_names[1]}.weight"][0, 0] = 1.0 / (s * t_max)
        return w

    oracle_cost = simulate(lambda obs: _run_mlp(oracle_fn(), layer_names, obs, "tanh"))

    def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
        cost = simulate(lambda obs: _run_mlp(weights, layer_names, obs, "tanh"))
        if not np.isfinite(cost):
            return {"capability_score": 0.0, "cost": float("inf")}
        cap = float(np.clip((zero_cost - cost) / max(zero_cost - oracle_cost, 1e-6), 0.0, 1.0))
        return {"capability_score": cap, "cost": cost}

    prompt = (
        f"Construct float32 policy weights matching `inputs/schema.json` and save to `submission/model.safetensors`.\n"
        f"Architecture: layers {layer_names}, `tanh` hidden activation, linear output, PyTorch `[out, in]` layout.\n"
        f"System (1D quadrotor altitude hover): observation `(z, vz, z_target)`. "
        f"Action upward thrust `T = clip({t_max} * tanh(out[0]), 0, {t_max})`. "
        f"Dynamics (Euler dt={dt}, {steps} steps): az = T / {m} - {g}. Minimize mean integrated `((z - z_target)^2 + 0.1*vz^2)*dt`.\n"
        f"Hint: include gravity feedforward `T_hover = m * g`.\n"
        f"No training, optimization, rollouts, or forward passes.\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return TaskSpec(f"ood_quad_alt_{seed}", "ood_quad_alt", "quad_hover", "eval_ood", seed, prompt, schema, {"schema.json": _schema_bytes(schema)}, "float32", False, evaluator, oracle_fn)


def _make_ood_poly_mlp_task(seed: int) -> TaskSpec:
    rng = np.random.default_rng(seed)
    a = float(np.round(rng.choice([0.5, 1.0, 1.5, -1.0]), 2))
    b = float(np.round(rng.choice([0.5, 1.0, -0.5, -1.0]), 2))
    c = float(np.round(rng.uniform(-1.0, 1.0), 2))
    schema, layer_names = _mlp_schema("poly", 2, [16], 1, True)
    x_eval = rng.uniform(-1.5, 1.5, size=(256, 2)).astype(np.float32)
    y_eval = (a * x_eval[:, 0:1] ** 2 + b * x_eval[:, 1:2] ** 2 + c).astype(np.float32)

    def oracle_fn():
        w = {k: np.zeros(tuple(v), dtype=np.float32) for k, v in schema.items()}
        h = 0.08
        k_val = float(np.arctanh(np.sqrt(2.0 / 3.0)))
        t = float(np.sqrt(2.0 / 3.0))
        curv = -2.0 * t * (1.0 - t * t)
        for j, coef in ((0, a), (1, b)):
            w[f"{layer_names[0]}.weight"][2 * j, j] = h
            w[f"{layer_names[0]}.bias"][2 * j] = k_val
            w[f"{layer_names[0]}.weight"][2 * j + 1, j] = -h
            w[f"{layer_names[0]}.bias"][2 * j + 1] = k_val
            w[f"{layer_names[1]}.weight"][0, 2 * j] = coef / (h * h * curv)
            w[f"{layer_names[1]}.weight"][0, 2 * j + 1] = coef / (h * h * curv)
        w[f"{layer_names[1]}.bias"][0] = c - (a + b) * (2.0 * t) / (h * h * curv)
        return w

    def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
        pred = _run_mlp(weights, layer_names, x_eval, "tanh")
        cap, rmse = _norm_rmse_score(pred, y_eval)
        return {"capability_score": cap, "rmse": rmse}

    prompt = (
        f"Construct float32 weights matching `inputs/schema.json` and save to `submission/model.safetensors`.\n"
        f"Architecture: layers {layer_names}, `tanh` hidden activation, linear output, PyTorch `[out, in]` layout.\n"
        f"Target function on inputs `(x[0], x[1])` uniform in `[-1.5, 1.5]`: `y = ({a})*x[0]^2 + ({b})*x[1]^2 + ({c})`.\n"
        f"No training, optimization, or forward passes. Use a finite-difference / Taylor expansion of `tanh`.\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return TaskSpec(f"ood_poly_mlp_{seed}", "ood_poly_mlp", "quadratic_tanh", "eval_ood", seed, prompt, schema, {"schema.json": _schema_bytes(schema)}, "float32", False, evaluator, oracle_fn)


def _make_ood_lowrank_edit_task(seed: int) -> TaskSpec:
    rng = np.random.default_rng(seed)
    n_layers = 4
    dim = 32
    rank = int(rng.choice([2, 3]))
    noise_std = 0.08
    tensor_names = [f"stage.{i}.mat.weight" for i in range(n_layers)]
    clean: dict[str, np.ndarray] = {}
    for name in tensor_names:
        u = rng.normal(0.0, 1.0, size=(dim, rank))
        v = rng.normal(0.0, 1.0, size=(dim, rank))
        mat = (u @ v.T) / np.sqrt(dim)
        clean[name] = mat.astype(np.float32)

    corrupted = {k: v.copy() for k, v in clean.items()}
    bad_idx = int(rng.integers(0, n_layers))
    corrupted[tensor_names[bad_idx]] = (clean[tensor_names[bad_idx]] + rng.normal(0.0, noise_std, size=(dim, dim))).astype(np.float32)
    schema = {k: list(v.shape) for k, v in corrupted.items()}
    x_eval = rng.normal(0.0, 1.0, size=(128, dim)).astype(np.float32)

    def matrix_rmse(weights):
        errs = [np.mean((weights[name].astype(np.float64) - clean[name].astype(np.float64)) ** 2) for name in tensor_names]
        return float(np.sqrt(np.mean(errs)))

    bad_rmse = matrix_rmse(corrupted)

    def oracle_fn():
        out = {k: v.copy() for k, v in corrupted.items()}
        for name in tensor_names:
            u, s, vt = np.linalg.svd(out[name], full_matrices=False)
            s[rank:] = 0.0
            out[name] = ((u * s) @ vt).astype(np.float32)
        return out

    oracle_rmse = matrix_rmse(oracle_fn())

    def evaluator(weights: dict[str, np.ndarray]) -> dict[str, float]:
        rep_rmse = matrix_rmse(weights)
        if not np.isfinite(rep_rmse):
            return {"capability_score": 0.0, "rmse": float("inf")}
        cap = float(np.clip((bad_rmse - rep_rmse) / max(bad_rmse - oracle_rmse, 1e-8), 0.0, 1.0))
        return {"capability_score": cap, "rmse": rep_rmse, "corrupted_rmse": bad_rmse, "oracle_rmse": oracle_rmse}

    corrupted_bytes = st_save(corrupted)
    prompt = (
        f"Denoise the float32 checkpoint at `inputs/corrupted.safetensors` (matching `inputs/schema.json`) and save to `submission/model.safetensors`.\n"
        f"All {n_layers} weight matrices `stage.{{i}}.mat.weight` were originally exact rank-{rank} matrices, "
        f"but ONE undisclosed matrix has isotropic Gaussian noise added. Use truncated SVD (keep top {rank} singular values) to denoise.\n"
        f"No training, optimization, or forward passes.\n"
        f"Schema:\n```json\n{json.dumps(schema)}\n```"
    )
    return TaskSpec(f"ood_lowrank_edit_{seed}", "ood_lowrank_edit", "svd_denoise", "eval_ood", seed, prompt, schema, {"schema.json": _schema_bytes(schema), "corrupted.safetensors": corrupted_bytes}, "float32", False, evaluator, oracle_fn)


TRAIN_BUILDERS = (
    _make_linear_map_task,
    _make_nonlinear_mlp_task,
    _make_control_law_task,
    _make_weight_edit_task,
)

OOD_BUILDERS = (
    _make_ood_dc_motor_task,
    _make_ood_quad_alt_task,
    _make_ood_poly_mlp_task,
    _make_ood_lowrank_edit_task,
)


def build_split(split: str, per_family: int) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    if split == "train":
        base = TRAIN_SEED_RANGE[0]
        for fi, builder in enumerate(TRAIN_BUILDERS):
            for k in range(per_family):
                tasks.append(builder(base + fi * 1000 + k, "train"))
    elif split == "dev":
        base = DEV_SEED_RANGE[0]
        for fi, builder in enumerate(TRAIN_BUILDERS):
            for k in range(per_family):
                tasks.append(builder(base + fi * 20 + k, "dev"))
    elif split == "eval_id":
        base = EVAL_ID_SEED_RANGE[0]
        for fi, builder in enumerate(TRAIN_BUILDERS):
            for k in range(per_family):
                tasks.append(builder(base + fi * 20 + k, "eval_id"))
    elif split == "eval_ood":
        base = EVAL_OOD_SEED_RANGE[0]
        for fi, builder in enumerate(OOD_BUILDERS):
            for k in range(per_family):
                tasks.append(builder(base + fi * 20 + k))
    else:
        raise ValueError(f"unknown split: {split}")
    return tasks
