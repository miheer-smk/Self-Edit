"""Canonical one-column contract and independent CPU reconstruction. No torch import."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from selfedit.r1 import CHECKPOINT
from selfedit.r1.decide import Approval
from selfedit.r1.evidence import digest, encode, read_bound
from selfedit.r1.operator import Permit
from selfedit.r1.records import normalized

SCHEMA = "selfedit.native.bf16.v1"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHTS = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
CONFIG = "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
CANARY = "model.layers.0.mlp.down_proj.weight"


def canary_request():
    return {"tool": "propose", "name": CANARY, "column": 0, "factor": 0.5}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sources():
    root = Path(__file__).resolve().parents[1]
    paths = [root / "__init__.py"]
    for folder in ("native", "inspection", "r1"):
        paths.extend((root / folder).glob("*.py"))
    return {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in sorted(paths)}


def plan(scope, permit, request, shape, original):
    if type(permit) is not Permit or type(request) is not dict:
        raise ValueError("explicit permit and request required")
    rows, width = shape
    if any(type(n) is not int or n < 1 for n in (rows, width)):
        raise ValueError("invalid dimensions")
    c, factor = permit.resolve(request, width)
    if (permit.columns != (c,) or permit.max_requests != 1 or not math.isfinite(factor)
            or type(original) is not bytes or len(original) != 2 * rows * width):
        raise ValueError("one permitted column and one native matrix required")
    if scope == "disposable":
        if rows > 32 or width > 64:
            raise ValueError("disposable tensors must be small")
        subject = None
    elif scope == "canary":
        if (rows, width) != (896, 4864) or digest(request) != digest(canary_request()):
            raise ValueError("only the fixed Qwen canary is supported")
        subject = {"id": CHECKPOINT, "revision": REVISION, "weights": WEIGHTS, "config": CONFIG}
    elif scope == "development24":
        from ..development.design import check_address
        check_address(permit.name, c, factor, (rows, width), sha(original))
        subject = {"id": CHECKPOINT, "revision": REVISION, "weights": WEIGHTS, "config": CONFIG}
    else:
        raise ValueError("unknown transaction scope")
    if not np.isfinite(_floats(original)).all():
        raise ValueError("nonfinite parent")
    return json.loads(encode({
        "schema": SCHEMA, "scope": scope, "subject": subject,
        "name": permit.name, "permit": asdict(permit), "request": request,
        "shape": [rows, width], "stride": [width, 1], "offset": 0, "dtype": "bfloat16",
        "device": "cuda:0", "before": sha(original), "source": sources(),
        "arithmetic": "FP32 multiply then BF16 nearest-even", "retention": "rollback-only",
    }))


def validate(p, original):
    try:
        a = p["permit"]
        permit = Permit(a["name"], tuple(a["columns"]), a["max_requests"])
        canonical = plan(p["scope"], permit, p["request"], p["shape"], original)
    except (TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("malformed native plan") from exc
    if digest(p) != digest(canonical):
        raise ValueError("stale or noncanonical native plan")
    return permit.resolve(canonical["request"], canonical["shape"][1])


def authorize(p, approval):
    if type(approval) is not Approval or approval.plan_sha256 != digest(p):
        raise PermissionError("exact operator approval required")
    normalized(approval.operator)
    normalized(approval.ticket)


def _floats(raw):
    return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")


def reference(raw: bytes, shape, column, factor) -> bytes:
    """Independent BF16 reference using integer rounding, preserving both zero signs."""
    matrix = np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
    x = _floats(matrix[:, column].tobytes())
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        product = np.multiply(x, np.float32(factor), dtype=np.float32)
    if not np.isfinite(product).all():
        raise FloatingPointError("nonfinite FP32 product")
    bits = product.view("<u4")
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    if not np.isfinite(_floats(rounded.tobytes())).all():
        raise FloatingPointError("nonfinite BF16 candidate")
    matrix[:, column] = rounded
    return matrix.tobytes()


def replay(path: Path, anchored_sha: str, approval: Approval, original: bytes) -> str:
    """Verify an externally anchored terminal record without any worker or CUDA calls."""
    doc = read_bound(path, anchored_sha)
    try:
        p = doc["plan"]
        authorize(p, approval)
        column, factor = validate(p, original)
        candidate = reference(original, p["shape"], column, factor)
        result = doc["events"][3]["passed"]
        if type(result) is not bool or candidate == original:
            raise ValueError("missing observation or ineffective intervention")
        if p["scope"] == "canary" and not result:
            raise ValueError("canary did not verify")
        status = "accepted" if result else "rejected"
        start = {"schema": SCHEMA, "plan": p, "approval": asdict(approval)}
        # The external observation is an input. Reconstruct all consequences independently.
        expected = {**start, "start_sha256": digest(start), "status": status,
                    "events": [{"event": "requested", "request": p["request"]},
                               {"event": "attempted", "before": sha(original)},
                               {"event": "written", "after": sha(candidate)},
                               {"event": "observed", "passed": result},
                               {"event": "restored", "sha256": sha(original)},
                               {"event": status, "retained": False}]}
        if digest(expected) != anchored_sha:
            raise ValueError("inconsistent transaction record")
        if read_bound(path.with_name("started.json"), digest(start)) != start:
            raise ValueError("invalid start receipt")
        return status
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("incomplete transaction record") from exc
