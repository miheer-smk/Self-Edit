"""Single-process, development-only integration with the reviewed native operator."""
from __future__ import annotations

import time
from pathlib import Path

from ..native import canary, protocol as native, transaction as tx
from ..r1.evidence import digest, encode, inventory, publish
from ..r1.operator import Permit
from . import design as d
from .instrument import Instrument, compile_inputs
from .metrics import VIEWS, score, effect, summary


def disk_bytes(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def reserve(root, calls):
    # 1.83 MB of vectors per case. Leave 10 MB for all other records and finalization.
    if disk_bytes(root) > 90_000_000 or calls + 18 > d.POLICY["max_calls"]:
        raise RuntimeError("insufficient remaining evidence or decision budget")


def state(model, baseline=None, case=None):
    actual = canary._state(model)
    if not canary._inventory_ok(actual):
        raise ValueError("registered names differ from G4B")
    if baseline is None:
        if digest({k: v["sha256"] for k, v in actual.items()}) != d.ANCHORS["registered"]:
            raise ValueError("registered values differ from G4B")
    else:
        expected = dict(baseline)
        if case is not None:
            key = "parameter/" + case["native"]["name"]
            expected[key] = {**expected[key], "sha256": case["expected"]}
        if actual != expected:
            raise RuntimeError("registered state or identity mismatch")
    return actual


def one(engine, case, release, snapshot, baseline, folder, spec):
    torch = engine.torch
    torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    calls, processed = engine.calls, engine.processed
    layer, p = case["layer"], case["native"]
    publish(folder / "inputs.json", spec)
    original = d.matrix(snapshot, layer)
    if digest(d.case_plan(layer, original)) != digest(case):
        raise ValueError("changed case or display")
    before = engine.behavior(folder, spec["behavior"], "clean")
    views = {"clean_table": engine.view(folder, spec["clean_table"], "clean_table")}
    changed = []
    permit = Permit(p["name"], (case["target"],), 1)
    binding = tx._bind(engine.model, d.SCOPE, permit, p["request"])
    approval = d.child_approval(release.owner, case)
    if digest(binding.plan) != digest(p):
        raise PermissionError("live binding does not match approval")

    def observe():
        # Respond only to the displayed values actually read from the temporary state.
        actual = tx._bytes(binding.tensor)
        if d.units(d.norms(actual), case["columns"]) != case["display"]:
            raise ValueError("live displayed norms differ from plan")
        changed.append(engine.behavior(folder, spec["behavior"], "changed"))
        for kind in VIEWS[1:]:
            views[kind] = engine.view(folder, spec[kind], kind)
        publish(folder / "during.json", state(engine.model, baseline, case))
        return True  # observation integrity only, irrespective of hit rate or effect

    terminal = tx._run(binding, approval, folder / "transaction", observe, release=release)
    if native.replay(folder / "transaction" / "terminal.json", terminal,
                     approval, original) != "accepted":
        raise ValueError("incomplete native observation")
    restored = engine.behavior(folder, spec["behavior"], "restored")
    publish(folder / "after.json", state(engine.model, baseline))
    measurement = effect(before, changed[0], restored)
    torch.cuda.synchronize(0)
    row = {"layer": layer, "terminal": terminal, "effect": measurement,
           "scores": {v: score(case, v, views[v]) for v in VIEWS},
           "target_fixed_in_shuffle": case["permutation"][case["position"]] == case["position"],
           "calls": engine.calls - calls, "processed": engine.processed - processed,
           "seconds": time.perf_counter() - start,
           "allocated": torch.cuda.max_memory_allocated(0),
           "reserved": torch.cuda.max_memory_reserved(0)}
    if row["calls"] > 18 or row["reserved"] > 6 * 1024**3:
        raise RuntimeError("per-case resource ceiling exceeded")
    publish(folder / "result.json", row)
    return row


def finish(root, status, details):
    # The receipt binds every existing artifact. Verify absence of unexpected files on review.
    publish(root / "status.json", {"status": status, **details})
    entries = inventory(root)["entries"]
    receipt = {"schema": d.POLICY["schema"], "status": status, "entries": entries}
    size = disk_bytes(root) + len(encode(receipt))
    if size > d.POLICY["max_bytes"]:
        raise RuntimeError("log cap, do not issue receipt")
    key = publish(root / "manifest.json", receipt)
    print("Evidence bytes", size, "manifest SHA-256", key, flush=True)
    return key


def execute(frozen, release, snapshot, torch, tokenizer, environment, final_source_check):
    root = release.root
    completed, engine, current, phase = [], None, None, "startup"
    begin = time.perf_counter()
    try:
        native.authorize(frozen, release.owner)
        if frozen["code"] != d.code_hash() or d.POLICY != frozen["policy"]:
            raise PermissionError("development code or settings changed")
        specs = [compile_inputs(tokenizer, c) for c in frozen["cases"]]
        if len(specs) != 24 or [c["layer"] for c in frozen["cases"]] != list(range(24)):
            raise ValueError("incomplete development panel")
        publish(root / "environment.json", environment)
        phase = "offline_load"
        model = canary._load(snapshot)
        engine = Instrument(model, tokenizer, torch)
        baseline = state(model)
        publish(root / "baseline.json", baseline)
        publish(root / "runtime.json", {"eos": engine.eos, "tokenizer_size": len(tokenizer),
                "vocab": model.config.vocab_size, "startup_seconds": time.perf_counter() - begin,
                "startup_peak_reserved": torch.cuda.max_memory_reserved(0),
                "startup_peak_allocated": torch.cuda.max_memory_allocated(0)})
        if model.config.vocab_size != d.VOCAB or torch.cuda.max_memory_reserved(0) > 6 * 1024**3:
            raise RuntimeError("unreviewed vocabulary or load peak")
        phase = "measurement"
        for case, spec in zip(frozen["cases"], specs, strict=True):
            current = case["layer"]
            folder = root / f"layer-{current:02d}"
            folder.mkdir(exist_ok=False)
            reserve(root, engine.calls)
            row = one(engine, case, release, snapshot, baseline, folder, spec)
            completed.append(row)
            print("Completed layer", current, "cumulative calls", engine.calls, flush=True)
        current, phase = None, "reconstruction"
        final_source_check()
        totals = summary(completed)
        if engine.calls != totals["forward_calls"] or engine.calls > d.POLICY["max_calls"]:
            raise RuntimeError("forward accounting mismatch")
        publish(root / "summary.json", totals)
        from .review import reconstruct
        reconstruct(root, frozen, release, snapshot, tokenizer)
        final_source_check()
    except BaseException as exc:
        details = {"phase": phase, "failed_layer": current, "error": type(exc).__name__,
                   "reason": str(exc)[:1500], "completed": [r["layer"] for r in completed],
                   "uncompleted": [i for i in range(24) if i not in {r["layer"] for r in completed}],
                   "calls": engine.calls if engine else 0, "seconds": time.perf_counter()-begin}
        finish(root, "aborted", details)
        raise
    return finish(root, "complete", {"cases": 24, "calls": engine.calls,
                                     "seconds": time.perf_counter() - begin})
