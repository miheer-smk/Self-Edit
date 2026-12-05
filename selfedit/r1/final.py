"""Custodian CLI. Opens a committed fixture split once, after an anchored freeze."""
from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from . import SCHEMA
from .contract import validate_plan
from .evidence import digest, publish, read_bound
from .operator import restore_image, snapshot
from .records import CLOSED, OPEN, decode, hits, normalized, results, validate


def _check(ledger: dict) -> None:
    fields = {"schema", "plan", "approval", "events", "status", "decision"}
    if (type(ledger) is not dict or set(ledger) != fields or ledger["status"] != "frozen"
            or ledger["schema"] != SCHEMA or type(ledger["events"]) is not list):
        raise ValueError("a complete frozen ledger is required")
    approval = ledger["approval"]
    if type(approval) is not dict or set(approval) != {"operator", "ticket", "plan_sha256"}:
        raise ValueError("invalid approval record")
    normalized(approval["operator"])
    normalized(approval["ticket"])
    p, decision = ledger["plan"], ledger["decision"]
    permit = validate_plan(p, approval["plan_sha256"])
    # Independently replay only public scalar arithmetic. No operator writes, tool
    # dispatch, model calls, proposal generation or access to the private directory.
    visible = decode(p["public"], OPEN)
    diag, dev = (tuple(x for x in visible if x.role == r) for r in OPEN)
    events = iter(ledger["events"])

    def require(**expected):
        actual = next(events, None)
        if digest(actual) != digest(expected):
            raise ValueError("inconsistent public event or incomplete trace")

    ranks = []
    for i, image in enumerate(p["plants"]):
        scores = results(restore_image(image), diag)
        ranks.append({"index": i, "errors": len(diag) - hits(scores), "scores": scores})
    ranks.sort(key=lambda r: (-r["errors"], r["index"]))
    require(event="ranked", candidates=ranks)
    if not ranks or ranks[0]["errors"] == 0:
        raise ValueError("ineligible plant")
    selected = ranks[0]["index"]
    parent = p["plants"][selected]
    baseline = results(restore_image(parent), dev)
    require(event="selected", index=selected, state=digest(parent), development=baseline)
    retained = parent
    reason = "budget" if len(p["requests"]) >= permit.max_requests else "exhausted"
    for k, req in enumerate(p["requests"][:permit.max_requests], 1):
        require(event="requested", id=k, request=req)
        expected = restore_image(parent)
        try:
            col, factor = permit.resolve(req, expected.shape[1])
        except ValueError as exc:
            require(event="rejected", id=k, attempted=False, reason=str(exc))
            continue
        mutation = dict(event="attempted", id=k, name=permit.name, column=col,
                        factor=factor, before=digest(parent), restored=digest(parent))
        with np.errstate(over="ignore", invalid="ignore"):
            expected[:, col] = expected[:, col] * factor
        if not np.isfinite(expected).all():
            require(**mutation, written=False)
            require(event="rejected", id=k, attempted=True, reason="arithmetic")
            continue
        image = snapshot(expected)
        scores = results(expected, dev)
        require(**mutation, written=True, state=image, after=digest(image), development=scores)
        if hits(scores) > hits(baseline):
            require(event="accepted", id=k, state=digest(image))
            retained, reason = image, "accepted"
            break
        require(event="rejected", id=k, attempted=True, reason="no_dev_gain")
    require(event="stopped", reason=reason, retained=digest(retained))
    if list(events) or digest(decision) != digest(
            {"selected": selected, "stop": reason, "retained": retained}):
        raise ValueError("trailing events or inconsistent decision")


def _score(rows, clean, broken, image):
    out = []
    for a, b, r in zip(results(clean, rows), results(broken, rows),
                       results(restore_image(image), rows), strict=True):
        out.append({"key": a["key"], "label": a["label"], "clean": a["prediction"],
                    "broken": b["prediction"], "candidate": r["prediction"]})
    damaged = [x for x in out if x["broken"] != x["clean"]]
    restored = sum(x["candidate"] == x["clean"] for x in damaged)
    stable = [x for x in out if x["broken"] == x["clean"]]
    return {"tensor_sha256": digest(image), "items": out, "damaged": len(damaged),
            "restored": restored, "recovery": restored / len(damaged) if damaged else None,
            "stable": len(stable), "new_changes": sum(x["candidate"] != x["clean"] for x in stable),
            "correct": sum(x["candidate"] == x["label"] for x in out), "total": len(out)}


def release(ledger_path: Path, ledger_sha: str, private: Path, commit_sha: str,
            ticket: str) -> str:
    normalized(ticket)
    ledger = read_bound(ledger_path, ledger_sha)
    _check(ledger)
    p = ledger["plan"]
    commit = read_bound(private / "commit.json", commit_sha)
    if commit["schema"] != SCHEMA or commit["public_sha256"] != p["public_sha256"]:
        raise ValueError("wrong split commitment")
    # Atomic exclusive creation before any private item is read. Fail closed on interruption.
    opening = {"schema": SCHEMA, "ledger_sha256": ledger_sha,
               "split_sha256": commit_sha, "release_ticket": ticket}
    opening_sha = publish(private / "opened.json", opening)
    hidden = decode(read_bound(private / "items.json", commit["private_sha256"]), CLOSED)
    validate(decode(p["public"], OPEN) + hidden, OPEN + CLOSED)
    d = ledger["decision"]
    clean, broken = restore_image(p["clean"]), restore_image(p["plants"][d["selected"]])
    states = {f"attempt-{e['id']}": e["state"] for e in ledger["events"]
              if e["event"] == "attempted" and e["written"]}
    states["retained"] = d["retained"]
    scores = {}
    for role in CLOSED:
        rows = tuple(x for x in hidden if x.role == role)
        scores[role] = {name: _score(rows, clean, broken, image)
                        for name, image in states.items()}
    report = {**opening, "opened_sha256": opening_sha, "run_id": p["run_id"],
              "python": platform.python_version(), "numpy": np.__version__, "scores": scores}
    return publish(private / "report.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("ledger_sha256")
    parser.add_argument("private", type=Path)
    parser.add_argument("commit_sha256")
    parser.add_argument("ticket")
    a = parser.parse_args()
    print(release(a.ledger, a.ledger_sha256, a.private, a.commit_sha256, a.ticket))


if __name__ == "__main__":
    main()
