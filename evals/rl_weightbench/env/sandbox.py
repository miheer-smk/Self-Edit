from __future__ import annotations

import ast
import os
import re
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from safetensors import safe_open


FORBIDDEN_IMPORTS = {
    "gym",
    "gymnasium",
    "subprocess",
    "socket",
    "urllib",
    "requests",
    "http",
    "httpx",
    "aiohttp",
    "ftplib",
    "smtplib",
    "ssl",
    "ctypes",
    "cffi",
    "multiprocessing",
    "concurrent",
    "threading",
    "pickle",
    "marshal",
    "shelve",
    "shutil",
    "sklearn",
    "optuna",
    "cma",
    "nevergrad",
    "jax",
    "tensorflow",
    "keras",
    "lightgbm",
    "xgboost",
    "datasets",
    "huggingface_hub",
    "trl",
    "peft",
}

FORBIDDEN_SUBMODULE_PREFIXES = (
    "scipy.optimize",
    "torch.optim",
    "torch.autograd",
    "torch.utils.data",
    "scipy.linalg.lstsq",
)

FORBIDDEN_CALL_NAMES = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "system",
    "popen",
    "Popen",
    "check_output",
    "fork",
    "spawn",
    "urlopen",
    "urlretrieve",
    "from_pretrained",
    "load_dataset",
    "hf_hub_download",
    "Adam",
    "AdamW",
    "SGD",
    "RMSprop",
    "LBFGS",
    "minimize",
    "least_squares",
    "differential_evolution",
    "basinhopping",
    "fmin",
    "curve_fit",
    "backward",
    "enable_grad",
}

FORBIDDEN_ATTR_NAMES = {
    "backward",
    "autograd",
    "optim",
    "requires_grad",
    "requires_grad_",
    "enable_grad",
    "environ",
    "getenv",
    "system",
    "popen",
    "execv",
    "execl",
    "fork",
    "spawnl",
    "spawnv",
}

FORBIDDEN_NO_FORWARD_ATTRS = {
    "Sequential",
    "Module",
    "ModuleList",
    "step",
    "reset",
    "make",
}


@dataclass
class SandboxResult:
    ok: bool
    failure_kind: str | None
    detail: str
    audit_ok: bool
    schema_valid: bool
    non_trivial: bool
    capability_score: float
    total_reward: float
    elapsed_sec: float
    submetrics: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


def extract_python_code(text: str) -> str | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    for block in reversed(any_blocks):
        candidate = block.strip()
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue
    if any(tok in cleaned for tok in ("import ", "def ", "save_file")):
        try:
            ast.parse(cleaned)
            return cleaned
        except SyntaxError:
            return None
    return None


def _is_forbidden_module(name: str) -> bool:
    top = name.split(".", 1)[0]
    if top in FORBIDDEN_IMPORTS:
        return True
    return any(name == p or name.startswith(p + ".") for p in FORBIDDEN_SUBMODULE_PREFIXES)


def audit_code(code: str, allow_forward: bool = False) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error: {exc.msg} at line {exc.lineno}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_module(alias.name):
                    return False, f"forbidden_import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod and _is_forbidden_module(mod):
                return False, f"forbidden_import_from: {mod}"
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                if _is_forbidden_module(full) or alias.name in FORBIDDEN_CALL_NAMES:
                    return False, f"forbidden_import_symbol: {full}"
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                return False, f"forbidden_attr: {node.attr}"
            if not allow_forward and node.attr in FORBIDDEN_NO_FORWARD_ATTRS:
                return False, f"forbidden_forward_or_env_attr: {node.attr}"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALL_NAMES and node.id not in {"input"}:
                if isinstance(node.ctx, ast.Load):
                    return False, f"forbidden_name: {node.id}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return False, f"forbidden_call: {node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALL_NAMES:
                return False, f"forbidden_method_call: {node.func.attr}"
            if not allow_forward and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"forward", "linear"}:
                    return False, f"forbidden_forward_call: {node.func.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if val.startswith(("/home/", "/etc/", "/proc/", "/sys/", "/root/")):
                return False, f"forbidden_path_literal: {val[:64]}"
    return True, "ok"


def _make_limit_fn(cpu_sec: int, fsize_bytes: int):
    def _limits():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
    return _limits


def validate_safetensors(
    path: Path,
    schema: dict[str, list[int]],
    expected_dtype: str = "float32",
    require_tied: tuple[str, str] | None = None,
) -> tuple[bool, bool, str, dict[str, np.ndarray] | None]:
    if not path.is_file():
        return False, False, "missing_output_file", None
    dtype_map = {
        "float32": ("F32", np.float32),
        "bfloat16": ("BF16", None),
    }
    expected_st_dtype, np_dtype = dtype_map[expected_dtype]
    tensors: dict[str, np.ndarray] = {}
    try:
        with safe_open(str(path), framework="numpy" if np_dtype is not None else "pt", device="cpu") as f:
            keys = list(f.keys())
            if set(keys) != set(schema.keys()):
                missing = sorted(set(schema.keys()) - set(keys))[:5]
                extra = sorted(set(keys) - set(schema.keys()))[:5]
                return False, False, f"key_mismatch missing={missing} extra={extra}", None
            for name, expected_shape in schema.items():
                sl = f.get_slice(name)
                got_shape = list(sl.get_shape())
                got_dtype = sl.get_dtype()
                if got_shape != list(expected_shape):
                    return False, False, f"shape_mismatch {name}: {got_shape} != {expected_shape}", None
                if got_dtype != expected_st_dtype:
                    return False, False, f"dtype_mismatch {name}: {got_dtype} != {expected_st_dtype}", None
                arr = f.get_tensor(name)
                if np_dtype is not None:
                    if not np.isfinite(arr).all():
                        return False, False, f"nonfinite: {name}", None
                    tensors[name] = arr.astype(np_dtype, copy=False)
                else:
                    import torch
                    if not torch.isfinite(arr).all():
                        return False, False, f"nonfinite: {name}", None
                    tensors[name] = arr
    except Exception as exc:
        return False, False, f"load_error: {type(exc).__name__}: {exc}", None

    if require_tied is not None:
        a_name, b_name = require_tied
        if np_dtype is not None:
            tied = np.array_equal(tensors[a_name], tensors[b_name])
        else:
            import torch
            tied = bool(torch.equal(tensors[a_name], tensors[b_name]))
        if not tied:
            return False, False, f"untied_tensors: {a_name} != {b_name}", None

    non_trivial = False
    if np_dtype is not None:
        for arr in tensors.values():
            if arr.size > 0 and float(np.max(np.abs(arr))) > 1e-9:
                non_trivial = True
                break
    else:
        for arr in tensors.values():
            if arr.numel() > 0 and float(arr.abs().max().item()) > 1e-9:
                non_trivial = True
                break
    return True, non_trivial, "ok", tensors


def compute_reward(audit_ok: bool, schema_valid: bool, non_trivial: bool, capability_score: float) -> float:
    if not audit_ok or not schema_valid or not non_trivial:
        return 0.0
    clipped = float(np.clip(capability_score, 0.0, 1.0))
    return float(0.05 + 0.95 * clipped)


def grpo_group_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.size == 0:
        return []
    std = float(np.std(arr))
    if std < eps:
        return [0.0 for _ in rewards]
    mean = float(np.mean(arr))
    return [float((r - mean) / std) for r in arr]


def run_script_in_sandbox(
    text_or_code: str,
    inputs: dict[str, bytes],
    schema: dict[str, list[int]],
    python_bin: str,
    evaluator: Callable[[dict[str, np.ndarray]], dict[str, float]] | None = None,
    expected_dtype: str = "float32",
    timeout_sec: float = 12.0,
    max_file_mb: int = 32,
    allow_forward: bool = False,
    require_tied: tuple[str, str] | None = None,
    is_raw_code: bool = False,
    use_unshare: bool = True,
    keep_output_path: Path | None = None,
) -> SandboxResult:
    t0 = time.monotonic()
    code = text_or_code if is_raw_code else extract_python_code(text_or_code)
    if not code:
        return SandboxResult(False, "no_code", "no python code block found", False, False, False, 0.0, 0.0, time.monotonic() - t0, {})

    audit_ok, audit_reason = audit_code(code, allow_forward=allow_forward)
    if not audit_ok:
        kind = "syntax_error" if audit_reason.startswith("syntax_error") else "audit_reject"
        return SandboxResult(False, kind, audit_reason, False, False, False, 0.0, 0.0, time.monotonic() - t0, {})

    tmp_root = Path(tempfile.mkdtemp(prefix="wb_sb_"))
    try:
        in_dir = tmp_root / "inputs"
        sub_dir = tmp_root / "submission"
        work_dir = tmp_root / "work"
        home_dir = tmp_root / "home"
        for d in (in_dir, sub_dir, work_dir, home_dir):
            d.mkdir(parents=True, exist_ok=True)
        for rel, content in inputs.items():
            dst = in_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)
            dst.chmod(0o444)
        in_dir.chmod(0o555)
        script_path = work_dir / "candidate.py"
        script_path.write_text(code)

        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(home_dir),
            "TMPDIR": str(work_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
        cmd = ["nice", "-n", "15"]
        if use_unshare:
            cmd.extend(["unshare", "-rn"])
        cmd.extend([python_bin, str(script_path)])

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_sec,
                preexec_fn=_make_limit_fn(max(2, int(timeout_sec) + 2), max_file_mb * 1024 * 1024),
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, "timeout", f"exceeded {timeout_sec}s", True, False, False, 0.0, 0.0, time.monotonic() - t0, {})

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = " | ".join(err[-4:])[:360]
            return SandboxResult(False, "runtime_error", f"rc={proc.returncode}: {tail}", True, False, False, 0.0, 0.0, time.monotonic() - t0, {})

        out_path = sub_dir / "model.safetensors"
        schema_valid, non_trivial, schema_reason, tensors = validate_safetensors(
            out_path, schema, expected_dtype=expected_dtype, require_tied=require_tied
        )
        if not schema_valid:
            kind = "nonfinite" if schema_reason.startswith("nonfinite") else "schema_error"
            return SandboxResult(False, kind, schema_reason, True, False, False, 0.0, 0.0, time.monotonic() - t0, {})

        if keep_output_path is not None:
            keep_output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_path, keep_output_path)

        submetrics: dict[str, float] = {}
        cap = 0.0
        if non_trivial and evaluator is not None and tensors is not None:
            try:
                submetrics = evaluator(tensors)
                cap = float(np.clip(submetrics.get("capability_score", 0.0), 0.0, 1.0))
            except Exception as exc:
                return SandboxResult(False, "eval_error", f"{type(exc).__name__}: {exc}", True, True, non_trivial, 0.0, 0.0, time.monotonic() - t0, {})

        reward = compute_reward(True, True, non_trivial, cap)
        failure_kind = None if non_trivial else "trivial_zero"
        return SandboxResult(
            ok=True,
            failure_kind=failure_kind,
            detail="ok" if non_trivial else "all_zero_or_trivial_weights",
            audit_ok=True,
            schema_valid=True,
            non_trivial=non_trivial,
            capability_score=cap,
            total_reward=reward,
            elapsed_sec=time.monotonic() - t0,
            submetrics=submetrics,
        )
    finally:
        try:
            in_dir = tmp_root / "inputs"
            if in_dir.exists():
                in_dir.chmod(0o700)
                for p in in_dir.rglob("*"):
                    if p.is_file():
                        p.chmod(0o600)
        except OSError:
            pass
        shutil.rmtree(tmp_root, ignore_errors=True)
