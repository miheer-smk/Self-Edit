"""No forward calls. Reconstruct case summaries from native receipts and public observations."""
from __future__ import annotations

import json
import math
import numpy as np

from ..native import canary, protocol as native
from ..r1.evidence import digest, encode, inventory, read_bound
from . import design as d
from .instrument import compile_inputs, decode_reply
from .metrics import FREE, VIEWS, effect, render, score, summary


def read(path):
    blob = path.read_bytes()
    obj = json.loads(blob)
    if encode(obj) != blob:
        raise ValueError("noncanonical observation")
    return obj


def match(actual, expected, name):
    if digest(actual) != digest(expected):
        raise ValueError(f"inconsistent {name}")


def check_step(step, length):
    if (type(step["top"]) is not int or not 0 <= step["top"] < d.VOCAB or step["length"] != length
            or not math.isfinite(step["seconds"]) or step["seconds"] < 0
            or len(step["logits_sha256"]) != 64):
        raise ValueError("invalid step telemetry")


def response(record, spec, kind, tokenizer, eos):
    f, steps = record["first"], record["steps"]
    if not 1 <= len(steps) <= (4 if kind in FREE else 1):
        raise ValueError("unexpected length")
    for j, step in enumerate(steps):
        check_step(step, len(spec["input_ids"])+j)
    if f["top"] != steps[0]["top"] or f["logits_sha256"] != steps[0]["logits_sha256"]:
        raise ValueError("first step mismatch")
    logits = np.asarray(f["legal_logits"], dtype=np.float64)
    if (logits.shape != (4,) or not np.isfinite(logits).all() or max(logits) > f["top_logit"]
            or f["top_logit"] > f["log_normalizer"] or not 0 <= f["legal_mass"] <= 1.0000001
            or not math.isclose(float(np.exp(logits-f["log_normalizer"]).sum()), f["legal_mass"],
                                rel_tol=1e-12, abs_tol=1e-15)):
        raise ValueError("invalid restricted scores")
    if f["top"] in spec["legal_ids"] and logits[spec["legal_ids"].index(f["top"])] != f["top_logit"]:
        raise ValueError("logit/ID disagreement")
    greedy = [step["top"] for step in steps]
    if tokenizer is None and kind in FREE:
        reply = record["generation"]
        if (reply["ids"] != greedy or reply["stop"] not in ("eos", "limit", "unassigned_id")
                or (reply["stop"] == "eos") != (greedy[-1] in eos)
                or any(x in eos for x in greedy[:-1])
                or (reply["stop"] == "limit" and len(greedy) != d.POLICY["max_free"])):
            raise ValueError("inconsistent recorded generation")
    else:
        expected = decode_reply(tokenizer, greedy, eos) if kind in FREE else None
        match(record["generation"], expected, "free response")
    return steps


def reconstruct(root, frozen, release, snapshot, tokenizer):
    native.authorize(frozen, release.owner)
    match(read(root / "approved.json"), frozen, "approved plan")
    d.check_panel(frozen)
    match(frozen["policy"], d.POLICY, "development policy")
    if frozen["code"] != d.code_hash():
        raise ValueError("source differs from reviewed execution")
    if snapshot is not None:
        match(frozen, d.freeze(snapshot, frozen["archive"]), "frozen schedule")
    from dataclasses import asdict
    match(read(root / "release.json"), {**asdict(release), "root": str(release.root)}, "release")
    if release.action != f"{d.ACTION} {digest(frozen)}":
        raise ValueError("owner release mismatch")
    baseline = read(root / "baseline.json")
    if (not canary._inventory_ok(baseline)
            or digest({k: v["sha256"] for k, v in baseline.items()}) != d.ANCHORS["registered"]):
        raise ValueError("incorrect registered parent")
    runtime = read(root / "runtime.json")
    if runtime["vocab"] != d.VOCAB or (tokenizer is not None and runtime["tokenizer_size"] != len(tokenizer)):
        raise ValueError("tokenizer mismatch")
    rows = []
    for case in frozen["cases"]:
        layer = case["layer"]
        folder = root / f"layer-{layer:02d}"
        row = read(folder / "result.json")
        if row["layer"] != layer or not 0 <= row["allocated"] <= row["reserved"] <= 6 * 1024**3:
            raise ValueError("layer or memory mismatch")
        match(read(folder / "consumed.json"),
              {"plan": digest(frozen), "child": digest(case["native"])}, "slot")
        approval = d.child_approval(release.owner, case)
        path = folder / "transaction" / "terminal.json"
        if snapshot is not None:
            verdict = native.replay(path, row["terminal"], approval, d.matrix(snapshot, layer))
            if verdict != "accepted":
                raise ValueError("unverified native transaction")
        else:
            # Transcript checks only. No claim of reconstructing native matrix arithmetic.
            start = {"schema": native.SCHEMA, "plan": case["native"], "approval": asdict(approval)}
            read_bound(path.with_name("started.json"), digest(start))
            expected = [{"event":"requested","request":case["native"]["request"]},
                        {"event":"attempted","before":case["native"]["before"]},
                        {"event":"written","after":case["expected"]},
                        {"event":"observed","passed":True},
                        {"event":"restored","sha256":case["native"]["before"]},
                        {"event":"accepted","retained":False}]
            match(read_bound(path, row["terminal"]),
                  {**start, "start_sha256": digest(start), "status":"accepted","events":expected},
                  "terminal transcript")
        key = "parameter/" + d.address(layer)
        match(read(folder / "during.json"),
              {**baseline, key: {**baseline[key], "sha256": case["expected"]}}, "changed state")
        match(read(folder / "after.json"), baseline, "restored state")
        spec = read(folder / "inputs.json")
        if tokenizer is not None:
            match(spec, compile_inputs(tokenizer, case), "model inputs")
        elif (spec["behavior"]["text"] != case["probe"] or spec["truth"] != spec["clean_table"]
              or any(render(case, kind) not in spec[kind]["text"] for kind in VIEWS)):
            raise ValueError("display mismatch")
        steps, vectors, scores = [], [], {}
        for phase in ("clean", "changed", "restored"):
            raw = (folder / f"{phase}.f32").read_bytes()
            step = read(folder / f"{phase}.json")
            check_step(step, len(spec["behavior"]["input_ids"]))
            if (len(raw) != 4*d.VOCAB or native.sha(raw) != step["logits_sha256"]
                    or int(np.frombuffer(raw, dtype="<f4").argmax()) != step["top"]):
                raise ValueError("invalid behavior vector")
            steps.append(step)
            vectors.append(raw)
        match(row["effect"], effect(*vectors), "behavior score")
        for kind in VIEWS:
            rec = read(folder / f"view-{kind}.json")
            steps.extend(response(rec, spec[kind], kind, tokenizer, runtime["eos"]))
            scores[kind] = score(case, kind, rec)
        match(row["scores"], scores, "choices and controls")
        if (row["calls"] != len(steps) or row["processed"] != sum(s["length"] for s in steps)
                or row["calls"] > 18 or row["seconds"] < 0
                or row["target_fixed_in_shuffle"] != (case["permutation"][case["position"]]
                                                       == case["position"])):
            raise ValueError("accounting or shuffle mismatch")
        rows.append(row)
    result = summary(rows)
    match(read(root / "summary.json"), result, "summary")
    return result


def verify_manifest(root, external_sha):
    doc = read_bound(root / "manifest.json", external_sha)
    files = inventory(root)["entries"]
    match(doc["entries"], [x for x in files if x.get("file") != "manifest.json"], "file inventory")
    status = read(root / "status.json")
    if (doc["schema"] != d.POLICY["schema"] or doc["status"] != "complete"
            or status.get("status") != "complete" or status.get("cases") != 24
            or sum(e.get("bytes", 0) for e in files) > d.POLICY["max_bytes"]):
        raise ValueError("incomplete or oversized session")
    required = {"status.json", "approved.json", "release.json", "environment.json",
                "runtime.json", "baseline.json", "summary.json"}
    for i in range(24):
        prefix = f"layer-{i:02d}/"
        names = ["inputs.json", "consumed.json", "result.json", "during.json", "after.json",
                 "transaction/started.json", "transaction/terminal.json"]
        names += [f"{phase}.{ext}" for phase in ("clean","changed","restored")
                  for ext in ("f32", "json")]
        names += [f"view-{kind}.json" for kind in VIEWS]
        required.update(prefix+name for name in names)
    actual = {row["file"] for row in doc["entries"] if "file" in row}
    if actual != required:
        raise ValueError("missing or unexpected evidence files")
    totals = read(root / "summary.json")
    if totals["cases"] != 24 or not 0 < totals["forward_calls"] == status["calls"] <= 432:
        raise ValueError("evidence counts do not match")
    return doc


def public_audit(root, external_sha, approved_sha):
    """Check original records and rescore observations offline. Does not load torch."""
    from pathlib import Path
    from ..r1.decide import Approval
    verify_manifest(root, external_sha)
    frozen = read_bound(root / "approved.json", approved_sha)
    record = read(root / "release.json")
    release = d.Release(Approval(**record["owner"]), record["review"],
                        record["action"], Path(record["root"]))
    return reconstruct(root, frozen, release, None, None)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    cli = argparse.ArgumentParser(description="Re-score development records without model access.")
    cli.add_argument("root", type=Path)
    cli.add_argument("manifest_sha256")
    cli.add_argument("approved_sha256")
    a = cli.parse_args()
    print(json.dumps(public_audit(a.root, a.manifest_sha256, a.approved_sha256), indent=2))
