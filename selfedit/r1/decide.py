"""Public-only decisions over operator-supplied synthetic matrices and requests."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from . import SCHEMA
from .contract import environment as environment, plan as plan, validate_plan
from .evidence import digest, encode, publish
from .operator import Permit, _trial, restore_image, snapshot
from .records import OPEN, decode, hits, normalized, results


@dataclass(frozen=True)
class Approval:
    operator: str
    ticket: str
    plan_sha256: str


def _decisions(p: dict, trace: list, permit: Permit) -> dict:
    rows = decode(p["public"], OPEN)
    diag, dev = (tuple(x for x in rows if x.role == r) for r in OPEN)
    ranked = []
    for i, image in enumerate(p["plants"]):
        scores = results(restore_image(image), diag)
        ranked.append({"index": i, "errors": len(diag) - hits(scores), "scores": scores})
    ranked.sort(key=lambda x: -x["errors"])
    trace.append({"event": "ranked", "candidates": ranked})
    if not ranked[0]["errors"]:
        raise ValueError("no eligible synthetic defect")
    selected = ranked[0]["index"]
    parent = p["plants"][selected]
    matrix = restore_image(parent)
    baseline = results(matrix, dev)
    trace.append({"event": "selected", "index": selected, "state": digest(parent),
                  "development": baseline})
    tensor = matrix
    if p["backend"] == "torch":
        import torch
        tensor = torch.from_numpy(matrix.copy())
    retained = parent
    reason = "budget" if len(p["requests"]) >= permit.max_requests else "exhausted"
    for number, request in enumerate(p["requests"][:permit.max_requests], 1):
        trace.append({"event": "requested", "id": number, "request": request})
        try:
            permit.resolve(request, matrix.shape[1])
        except ValueError as exc:
            trace.append({"event": "rejected", "id": number, "reason": str(exc),
                          "attempted": False})
            continue
        step = {"event": "attempted", "id": number}
        trace.append(step)
        try:
            scores = _trial(tensor, permit, request, lambda a: results(a, dev), step)
        except FloatingPointError:
            trace.append({"event": "rejected", "id": number, "reason": "arithmetic",
                          "attempted": True})
            continue
        except BaseException as exc:
            trace.append({"event": "rejected", "id": number, "reason": type(exc).__name__,
                          "attempted": True})
            raise
        step["development"] = scores
        if hits(scores) > hits(baseline):
            retained = step["state"]
            trace.append({"event": "accepted", "id": number, "state": digest(retained)})
            reason = "accepted"
            break
        trace.append({"event": "rejected", "id": number, "reason": "no_dev_gain",
                      "attempted": True})
    if snapshot(tensor) != parent:
        raise RuntimeError("parent changed")
    trace.append({"event": "stopped", "reason": reason, "retained": digest(retained)})
    return {"selected": selected, "retained": retained, "stop": reason}


def freeze(proposed: dict, approval: Approval, output: Path) -> str:
    """Only the trusted operator calls this. No dispatch from the proposal language."""
    if type(approval) is not Approval:
        raise PermissionError("an operator approval is required")
    normalized(approval.operator)
    normalized(approval.ticket)
    p = json.loads(encode(proposed))  # detach all mutable caller containers
    if approval.plan_sha256 != digest(p):
        raise PermissionError("approval does not match this exact plan")
    permit = validate_plan(p, approval.plan_sha256)
    if output.exists():
        raise FileExistsError(output)
    trace = []
    ledger = {"schema": SCHEMA, "plan": p, "approval": asdict(approval), "events": trace}
    try:
        decision = _decisions(p, trace, permit)
    except BaseException as exc:
        publish(output, {**ledger, "status": "aborted", "error": type(exc).__name__})
        raise
    return publish(output, {**ledger, "status": "frozen", "decision": decision})
