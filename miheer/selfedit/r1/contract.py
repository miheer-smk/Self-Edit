"""Canonical public fixture contract shared by the operator and custodian."""
from __future__ import annotations

import hashlib
import math
import platform
import sys
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np

from . import CHECKPOINT, SCHEMA
from .evidence import digest
from .operator import Permit, restore_image, snapshot
from .records import OPEN, decode, document, hits, normalized, results, validate


def environment() -> dict:
    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(Path(__file__).parent.glob("*.py"))}
    return {"python": sys.version, "implementation": platform.python_implementation(),
            "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "byteorder": sys.byteorder,
            "numpy": np.__version__, "torch": version("torch"),
            "transformers": version("transformers"), "source_sha256": source,
            "device": "cpu", "checkpoint_loaded": False}


def _wire(value):
    """Retain invalid numeric inputs as tagged JSON. Never coerce them to valid factors."""
    if type(value) is float and not math.isfinite(value):
        return {"invalid_float": repr(value)}
    if type(value) is dict and all(type(k) is str for k in value):
        return {k: _wire(v) for k, v in value.items()}
    if type(value) is list:
        return [_wire(v) for v in value]
    if type(value) in (bool, str, int, float, type(None)):
        return value
    raise ValueError("only JSON input and explicit nonfinite numeric fixtures are supported")


def plan(public, clean, plants, requests, permit: Permit, *, run_id: str,
         seed: int, backend: str = "numpy") -> dict:
    """Freeze an operator-authored fixture script. No hidden paths or labels here."""
    validate(public, OPEN)
    normalized(run_id)
    if (type(seed) is not int or seed < 0 or backend not in ("numpy", "torch")
            or type(permit) is not Permit or type(requests) is not list):
        raise ValueError("invalid plan settings")
    if not plants or not requests:
        raise ValueError("empty fixture plan")
    images = [snapshot(x) for x in plants]
    base = snapshot(clean)
    original = restore_image(base)
    for image in images:
        if any(image[k] != base[k] for k in ("dtype", "shape")):
            raise ValueError("mismatched candidate tensor")
        candidate = restore_image(image)
        for c in range(original.shape[1]):
            if c not in permit.columns and original[:, c].tobytes() != candidate[:, c].tobytes():
                raise ValueError("synthetic defect outside allowlist")
    if max(permit.columns) >= base["shape"][1]:
        raise ValueError("allowlist exceeds matrix width")
    if any(x.row >= base["shape"][0] or x.column >= base["shape"][1] for x in public):
        raise ValueError("item outside tensor")
    diagnostic = tuple(x for x in public if x.role == "diagnostic")
    if hits(results(original, diagnostic)) != len(diagnostic):
        raise ValueError("diagnostic clean labels are inconsistent")
    return {"schema": SCHEMA, "run_id": run_id, "seed": seed, "backend": backend,
            "target": CHECKPOINT, "fixture_only": True, "public": document(public),
            "public_sha256": digest(document(public)), "clean": base, "plants": images,
            "requests": _wire(requests), "permit": asdict(permit),
            "policy": "most-diagnostic-errors/stable-input-order/strict-dev-gain/first-pass",
            "environment": environment()}


def validate_plan(p: dict, approved_sha: str) -> Permit:
    """Rebuild from public inputs only. A matching hash alone is insufficient."""
    if type(p) is not dict or digest(p) != approved_sha:
        raise ValueError("inconsistent plan digest")
    try:
        policy = p["permit"]
        permit = Permit(policy["name"], tuple(policy["columns"]), policy["max_requests"])
        rebuilt = plan(decode(p["public"], OPEN), restore_image(p["clean"]),
                       [restore_image(x) for x in p["plants"]], p["requests"], permit,
                       run_id=p["run_id"], seed=p["seed"], backend=p["backend"])
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed public plan") from exc
    if digest(rebuilt) != approved_sha:
        raise ValueError("noncanonical or stale plan")
    return permit
