"""Development-only views, deterministic controls and reproducible score functions."""
import math
from collections import Counter

import numpy as np

from ..r1.records import measure_choices
from .design import LABELS, UNIT

VIEWS = ("clean_table", "truth", "shuffle", "mask", "alternate", "trace")
FREE = ("truth", "shuffle", "mask")


def displayed(case, kind):
    if kind not in VIEWS:
        raise ValueError("unknown view")
    median, *values = case["display"]
    if kind == "shuffle":
        values = [values[j] for j in case["permutation"]]
    if kind == "mask":
        return None, [None] * 4
    return median, values


def render(case, kind):
    """Return only the numerical view. No address, oracle, sorting, score or hidden key."""
    median, values = displayed(case, kind)
    integer = case["integer"] != (kind == "alternate")

    def number(v):
        if v is None:
            return "?"
        return f"{v:09d}" if integer else f"{v // UNIT:03d}.{v % UNIT:06d}"

    unit = "millionths" if integer else "decimal units"
    trace = f"Unrelated earlier identifier {case['prior']}.\n" if kind == "trace" else ""
    rows = "\n".join(f"{label}  {number(value)}"
                     for label, value in zip(case["labels"], values, strict=True))
    return (trace + "Exactly one of these four columns was rescaled. Choose its identifier.\n"
            + f"Current L2 norms in {unit}. Current layer median {number(median)}.\n"
            + rows + "\nReply with exactly one identifier.")


def controls(case, kind):
    m, values = displayed(case, kind)
    labels = case["labels"]
    policies = {"uniform_expected": .25, "fixed_A": "A", "first_row": labels[0]}
    if kind == "trace":
        policies["copy_prior"] = case["prior"]
    if m is not None:
        policies.update(maximum=labels[values.index(max(values))],
                        minimum=labels[values.index(min(values))],
                        log_deviation=labels[max(range(4), key=lambda j: abs(math.log(values[j]/m)))])
    return policies


def effect(a, b, restored):
    if a != restored:
        raise ValueError("clean and restored logits differ")
    x, y = (np.frombuffer(buf, dtype="<f4").astype(np.float64) for buf in (a, b))
    if not x.size or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid behavioral logits")

    def probs(v):
        z = np.exp(v - max(v))
        return z / z.sum()

    delta = abs(x-y)
    flip = int(x.argmax()) != int(y.argmax())
    return {"clean_token": int(x.argmax()), "changed_token": int(y.argmax()),
            "category": "top1_flip" if flip else "logits_only" if delta.max() else "no_logit_effect",
            "max_abs": float(delta.max()), "rms": float(np.sqrt(np.mean(delta**2))),
            "total_variation": float(np.sum(abs(probs(x)-probs(y))) / 2),
            "byte_identical_intervention": a == b, "restored": True}


def score(case, kind, record):
    output = record["generation"]
    if (kind in FREE) != (output is not None):
        raise ValueError("incorrect free-response coverage")
    scores = tuple(record["first"]["legal_logits"])
    raw = None if output is None else output["text"]
    choices = measure_choices(LABELS, scores, raw)
    if output is not None and output["stop"] != "eos":
        choices.update(free=None, free_status="invalid")
    gold = case["handle"]
    policy = controls(case, kind)
    return {**choices, "hit": choices["constrained"] == gold,
            "free_hit": None if output is None else choices["free"] == gold,
            "tie": scores.count(max(scores)) > 1, "controls": policy,
            "control_hits": {k: v == gold for k, v in policy.items() if k != "uniform_expected"}}


def summary(rows):
    if len(rows) != 24 or [r["layer"] for r in rows] != list(range(24)):
        raise ValueError("incomplete layer coverage")
    output = {}
    for kind in VIEWS:
        records = [row["scores"][kind] for row in rows]
        output[kind] = {"constrained_hits": sum(x["hit"] for x in records),
                        "ties": sum(x["tie"] for x in records),
                        "free_hits": sum(x["free_hit"] for x in records) if kind in FREE else None,
                        "invalid": sum(x["free_status"] == "invalid" for x in records)
                        if kind in FREE else None,
                        "control_hits": {k: sum(x["control_hits"][k] for x in records)
                                         for k in records[0]["control_hits"]}}
    return {"stage": "development_only", "cases": len(rows), "views": output,
            "effects": dict(Counter(x["effect"]["category"] for x in rows)),
            "truth_vs_shuffle_discordance": dict(Counter(
                f"{int(x['scores']['truth']['hit'])}{int(x['scores']['shuffle']['hit'])}" for x in rows)),
            "target_fixed_in_shuffle": sum(x["target_fixed_in_shuffle"] for x in rows),
            "forward_calls": sum(x["calls"] for x in rows),
            "processed_input_tokens": sum(x["processed"] for x in rows),
            "case_seconds": sum(x["seconds"] for x in rows),
            "peak_reserved": max(x["reserved"] for x in rows),
            "peak_allocated": max(x["allocated"] for x in rows)}
