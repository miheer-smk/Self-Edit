"""Exclusive, single-use CUDA transaction. No public low-level mutation dispatcher."""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from selfedit.r1.evidence import digest, encode, publish
from selfedit.r1.operator import Permit
from .protocol import SCHEMA, authorize, plan, reference, sha, validate

_lock = threading.Lock()
_poisoned = False


class RollbackError(RuntimeError):
    """Discard the process and all its live tensors. Recovery could not be proven."""


def torch_api():
    import torch
    return torch


def _sync(device):
    torch_api().cuda.synchronize(device)


def _bytes(tensor):
    # Only unsigned bytes cross the CPU boundary. No BF16 to FP32 snapshot conversion.
    return tensor.detach().contiguous().reshape(-1).view(torch_api().uint8).cpu().numpy().tobytes()


def _resolve(module, name, scope):
    torch = torch_api()
    if not isinstance(module, torch.nn.Module) or torch.is_inference_mode_enabled():
        raise ValueError("exclusive ordinary module required")
    params = list(module.named_parameters(remove_duplicate=False))
    targets = [p for n, p in params if n == name]
    if len(targets) != 1 or module.get_parameter(name) is not targets[0]:
        raise ValueError("missing or ambiguous named parameter")
    t = targets[0]
    if (type(t) is not torch.nn.Parameter or t.requires_grad or t.grad is not None
            or t.device != torch.device("cuda:0") or t.dtype != torch.bfloat16
            or t.layout != torch.strided or t.ndim != 2 or t.is_inference()
            or t.is_neg() or t.is_conj() or t.storage_offset() != 0
            or tuple(t.stride()) != (t.size(1), 1) or not t.is_contiguous()):
        raise ValueError("detached contiguous native CUDA:0 BF16 Parameter required")
    rows, width = t.shape
    if scope == "disposable":
        if type(module) is not torch.nn.Module:
            raise ValueError("disposable module wrapper required")
        if not 1 <= rows <= 32 or not 1 <= width <= 64:
            raise ValueError("disposable size limit")
    elif (scope not in ("canary", "development24") or (rows, width) != (896, 4864)
          or type(module).__name__ != "Qwen2ForCausalLM"):
        raise ValueError("wrong real target shape or scope")
    with torch.cuda.device(t.device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("native BF16 unavailable")
    storage = t.untyped_storage()
    lo, size = storage.data_ptr(), storage.nbytes()
    if not lo or t.data_ptr() != lo or size != 2 * t.numel():
        raise ValueError("target must occupy its entire storage")
    others = [p for n, p in params if n != name]
    others.extend(b for _, b in module.named_buffers(remove_duplicate=False))
    for other in others:
        if other.device != t.device:
            continue
        if other.layout != torch.strided:
            raise ValueError("cannot certify storage separation")
        s = other.untyped_storage()
        if max(lo, s.data_ptr()) < min(lo + size, s.data_ptr() + s.nbytes()):
            raise ValueError("registered parameter or buffer aliases the target")
    return t, storage, (lo, size, tuple(t.shape), tuple(t.stride()), t.device, t.dtype)


@dataclass
class _Binding:
    module: object
    tensor: object
    storage: object  # keep allocation alive across revalidation
    identity: tuple
    plan: dict
    bound_sha: str
    used: bool = False


def _bind(module, scope, permit, request):
    if type(permit) is not Permit:
        raise ValueError("missing permit")
    t, storage, identity = _resolve(module, permit.name, scope)
    _sync(t.device)
    p = plan(scope, permit, request, tuple(t.shape), _bytes(t))
    return _Binding(module, t, storage, identity, p, digest(p))


def fixture(module, permit, request):
    """Only tiny registered disposable parameters are supported by this entry point."""
    return _bind(module, "disposable", permit, request)


def _check(binding, p):
    t, _, identity = _resolve(binding.module, p["name"], p["scope"])
    if (t is not binding.tensor or identity != binding.identity
            or binding.storage.data_ptr() != identity[0] or binding.storage.nbytes() != identity[1]):
        raise ValueError("parameter or native storage identity changed")


def _write(t, column, values):
    t[:, column].copy_(values)


def _restore(t, backup):
    t.copy_(backup)


def _rescue(t, original):
    # Independent second copy path, from immutable bytes, after an interrupted restore.
    torch = torch_api()
    host = torch.frombuffer(bytearray(original), dtype=torch.uint8)
    t.view(torch.uint8).reshape(-1).copy_(host)


def _rollback(binding, p, live, backup, original, events):
    global _poisoned
    device = live.device

    def verify():
        _sync(device)
        _check(binding, p)
        if _bytes(live) != original or _bytes(binding.tensor) != original:
            raise RuntimeError("restore byte mismatch")

    try:
        _sync(device)  # drain all streams even if an observer raised
        _restore(live, backup)
        verify()
    except BaseException as first:
        try:
            _rescue(live, original)
            verify()
        except BaseException as second:
            _poisoned = True
            events.append({"event": "rollback_unverified"})
            raise RollbackError("unverified rollback, discard process") from second
        events.append({"event": "restored_after_retry", "sha256": sha(original)})
        raise RuntimeError("initial restore failed, rescue verified, trial aborted") from first
    events.append({"event": "restored", "sha256": sha(original)})


def _trial(binding, p, original, column, factor, events, observe):
    torch = torch_api()
    t = binding.tensor
    device = t.device
    # A detached handle keeps the original allocation reachable even after an invalid rebind.
    live = t.detach()
    backup = live.clone()
    expected = reference(original, p["shape"], column, factor)
    if expected == original:
        raise ValueError("ineffective native intervention")
    values = (backup[:, column].float() * factor).to(dtype=torch.bfloat16)
    _sync(device)
    if not torch.isfinite(values).all().item():
        raise FloatingPointError("nonfinite CUDA candidate")
    _check(binding, p)
    if _bytes(backup) != original or _bytes(live) != original:
        raise RuntimeError("snapshot or target drifted before write")
    stride = 2 * t.size(1)
    expected_column = b"".join(expected[i:i+2] for i in range(2 * column, len(expected), stride))
    if _bytes(values) != expected_column:
        raise RuntimeError("CUDA rounding disagrees with independent reference")
    try:
        _write(live, column, values)
        _sync(device)
        _check(binding, p)
        if _bytes(live) != expected:
            raise RuntimeError("wrong candidate bytes or changed region")
        events.append({"event": "written", "after": sha(expected)})
        passed = observe()  # trusted operator callback receives no tensor or storage
        if type(passed) is not bool or (p["scope"] == "canary" and not passed):
            raise ValueError("invalid engineering observation")
        _sync(device)
        _check(binding, p)
        if _bytes(live) != expected:
            raise RuntimeError("unexpected change during observation")
        events.append({"event": "observed", "passed": passed})
        return passed
    finally:
        _rollback(binding, p, live, backup, original, events)


def _run(binding, approval, folder: Path, observe, *, release=None, acceptance=None):
    """Trusted operator only. Permanent output is evidence, never a retained parameter."""
    if not _lock.acquire(blocking=False):
        raise RuntimeError("concurrent or nested native transaction")
    try:
        if _poisoned:
            raise RollbackError("discard quarantined process")
        if type(binding) is not _Binding or binding.used:
            raise RuntimeError("fresh binding required")
        p = json.loads(encode(binding.plan))
        authorize(p, approval)
        if p["scope"] == "canary":
            from .canary import _release
            _release(release, acceptance, p)
            if release.approval != approval:
                raise PermissionError("operator and owner approval records disagree")
        if digest(p) != binding.bound_sha:
            raise ValueError("binding plan changed")
        _check(binding, p)
        _sync(binding.tensor.device)
        original = _bytes(binding.tensor)
        column, factor = validate(p, original)
        if p["scope"] == "development24":
            from ..development.design import consume
            consume(release, approval, p, original, folder)
        binding.used = True
        folder.mkdir(exist_ok=False)
        start = {"schema": SCHEMA, "plan": p, "approval": asdict(approval)}
        receipt = publish(folder / "started.json", start)
        events = [{"event": "requested", "request": p["request"]}]
        record = {**start, "start_sha256": receipt, "events": events}
        try:
            events.append({"event": "attempted", "before": sha(original)})
            with torch_api().no_grad():
                passed = _trial(binding, p, original, column, factor, events, observe)
        except BaseException as exc:
            events.append({"event": "rejected", "reason": type(exc).__name__})
            publish(folder / "terminal.json", {**record, "status": "aborted",
                                                "error": type(exc).__name__})
            raise
        status = "accepted" if passed else "rejected"
        events.append({"event": status, "retained": False})
        return publish(folder / "terminal.json", {**record, "status": status})
    finally:
        _lock.release()
