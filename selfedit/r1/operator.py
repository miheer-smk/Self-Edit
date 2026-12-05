"""Trusted CPU fixture operator. There is deliberately no tool dispatcher."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .evidence import digest

NAME = re.compile(r"model\.layers\.(?:[0-9]|1[0-9]|2[0-3])\.mlp\.down_proj\.weight")
DTYPES = ("<f2", "<f4", "<f8")


def _array(tensor) -> np.ndarray:
    if type(tensor) is np.ndarray:
        a = tensor
    else:
        # Import only when the operator explicitly supplies a CPU PyTorch fixture.
        import torch
        if (type(tensor) not in (torch.Tensor, torch.nn.Parameter)
                or tensor.device.type != "cpu" or tensor.requires_grad
                or tensor.layout != torch.strided or not tensor.is_contiguous()
                or tensor.dtype not in (torch.float16, torch.float32, torch.float64)):
            raise ValueError("detached contiguous CPU float fixture required")
        a = tensor.detach().numpy()
    if (a.ndim != 2 or not 1 <= a.shape[0] <= 32 or not 1 <= a.shape[1] <= 64
            or a.dtype.str not in DTYPES or not a.flags.c_contiguous
            or not a.flags.writeable or not np.isfinite(a).all()):
        raise ValueError("expected a small, finite, writable, contiguous 2D float fixture")
    return a


def snapshot(tensor) -> dict:
    a = _array(tensor)
    return {"dtype": a.dtype.str, "shape": list(a.shape), "hex": a.tobytes().hex()}


def restore_image(image: dict) -> np.ndarray:
    if set(image) != {"dtype", "shape", "hex"} or image["dtype"] not in DTYPES:
        raise ValueError("unsupported tensor image")
    shape = image["shape"]
    if len(shape) != 2 or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError("invalid shape")
    a = np.frombuffer(bytes.fromhex(image["hex"]), dtype=image["dtype"]).reshape(shape).copy()
    if snapshot(a) != image:
        raise ValueError("noncanonical image")
    return a


@dataclass(frozen=True)
class Permit:
    name: str
    columns: tuple[int, ...]
    max_requests: int

    def __post_init__(self):
        if type(self.name) is not str or NAME.fullmatch(self.name) is None:
            raise ValueError("exact dense down projection required")
        if (type(self.columns) is not tuple or not self.columns
                or any(type(c) is not int or c < 0 for c in self.columns)
                or len(set(self.columns)) != len(self.columns)):
            raise ValueError("explicit unique column allowlist required")
        if type(self.max_requests) is not int or not 1 <= self.max_requests <= 32:
            raise ValueError("invalid request budget")

    def resolve(self, request: dict, width: int) -> tuple[int, float]:
        if (type(request) is not dict or set(request) != {"tool", "name", "column", "factor"}
                or request["tool"] != "propose" or request["name"] != self.name):
            raise ValueError("only an exact allowlisted proposal is supported")
        c, f = request["column"], request["factor"]
        if type(c) is not int or c not in self.columns or not 0 <= c < width:
            raise ValueError("invalid or unauthorized column")
        if type(f) not in (float, int) or not 0.05 <= f <= 20.0:
            raise ValueError("invalid or out-of-bounds factor")
        return c, float(f)


def _copy(tensor, values: np.ndarray) -> None:
    if type(tensor) is np.ndarray:
        np.copyto(tensor, values, casting="no")
    else:
        import torch
        with torch.no_grad():
            tensor.copy_(torch.from_numpy(values))


def _trial(tensor, permit: Permit, request: dict, observe: Callable[[np.ndarray], dict],
           event: dict) -> dict:
    """Operator internal. All branches, even development passes, leave parent intact."""
    live = _array(tensor)
    column, factor = permit.resolve(request, live.shape[1])
    old = live.copy()
    before = digest(snapshot(old))
    event.update({"name": permit.name, "column": column, "factor": factor,
                  "before": before, "written": False})
    try:
        expected = old.copy()
        with np.errstate(over="raise", invalid="raise"):
            expected[:, column] *= factor
        if not np.isfinite(expected).all():
            raise FloatingPointError("nonfinite product")
        _copy(tensor, expected)
        event["written"] = True
        if live.tobytes() != expected.tobytes():
            raise RuntimeError("unexpected changed region")
        event["state"] = snapshot(live)
        event["after"] = digest(event["state"])
        # The trusted scorer gets a detached copy, never an editable view.
        outcome = observe(live.copy())
        if live.tobytes() != expected.tobytes():
            raise RuntimeError("state changed while scoring")
        return outcome
    finally:
        _copy(tensor, old)
        event["restored"] = digest(snapshot(tensor))
        if live.tobytes() != old.tobytes() or event["restored"] != before:
            raise RuntimeError("rollback failed")
