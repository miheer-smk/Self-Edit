"""Deterministic parsers, exact graders, and Paper 1 paired-flip audit helpers."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any


_GPQA_PATTERNS = [
    re.compile(r"(?:final\s+answer|the\s+correct\s+answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?\b", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", re.IGNORECASE),
    re.compile(r"(?:option|choice)\s*\(?([A-D])\)?\b", re.IGNORECASE),
    re.compile(r"^\s*\(?([A-D])\)?[\.\)]?\s*$", re.MULTILINE),
]


def extract_gpqa_answer(text: str) -> str | None:
    """Extract canonical choice letter A/B/C/D from model output, or None if unparseable."""
    if not text or not text.strip():
        return None
    for pat in _GPQA_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return matches[-1].upper()
    # Final fallback: standalone letter at very end of response
    tail = re.search(r"\b([A-D])\s*[\.\)]?\s*$", text.strip())
    return tail.group(1).upper() if tail else None


def normalize_number(raw: str) -> str | None:
    """Normalize a numeric string using exact Decimal arithmetic (strips $, commas, trailing zeros)."""
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    if not cleaned:
        return None
    # Handle simple integer/decimal fractions like 3/4
    if re.fullmatch(r"-?\d+\s*/\s*-?\d+", cleaned):
        num_s, den_s = [p.strip() for p in cleaned.split("/", 1)]
        try:
            den = Decimal(den_s)
            if den == 0:
                return None
            val = Decimal(num_s) / den
        except InvalidOperation:
            return None
    else:
        try:
            val = Decimal(cleaned)
        except InvalidOperation:
            return None
    # Canonicalize: -0 -> 0, 18.00 -> 18, 0.50 -> 0.5
    if val == 0:
        return "0"
    norm = format(val.normalize(), "f")
    if "." in norm:
        norm = norm.rstrip("0").rstrip(".")
    return norm


_GSM8K_PATTERNS = [
    re.compile(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)"),
    re.compile(r"\\boxed\{\s*([-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)\s*\}"),
    re.compile(
        r"(?:final\s+answer|the\s+answer)\s*(?:is|:)\s*([-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)",
        re.IGNORECASE,
    ),
]


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract canonical numeric answer from GSM8K response."""
    if not text or not text.strip():
        return None
    for pat in _GSM8K_PATTERNS:
        matches = pat.findall(text)
        if matches:
            val = normalize_number(matches[-1])
            if val is not None:
                return val
    # Fallback: last number appearing in the response
    nums = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return normalize_number(nums[-1])
    return None


def gsm8k_exact_match(predicted: str | None, gold: str) -> bool:
    if predicted is None:
        return False
    p_norm = normalize_number(predicted)
    g_norm = normalize_number(gold)
    return p_norm is not None and g_norm is not None and p_norm == g_norm


def summarize_binary_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    correct = sum(1 for r in items if r.get("correct"))
    parsed = sum(1 for r in items if r.get("parsed", True))
    capped = sum(1 for r in items if r.get("finish_reason") == "length")
    total_sec = sum(float(r.get("elapsed_sec", 0.0)) for r in items)
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 6) if n else 0.0,
        "parsed": parsed,
        "unparsed": n - parsed,
        "capped": capped,
        "elapsed_sec": round(total_sec, 3),
    }


def compare_eval_runs(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Paper 1 paired-flip audit comparing baseline vs. weight-edited evaluation JSON outputs."""
    base_benches = baseline.get("benchmarks", {})
    cand_benches = candidate.get("benchmarks", {})
    shared = sorted(set(base_benches.keys()) & set(cand_benches.keys()))

    report: dict[str, Any] = {
        "baseline_model": baseline.get("model_meta", {}),
        "candidate_model": candidate.get("model_meta", {}),
        "benchmarks": {},
        "overall": {},
    }

    total_n = 0
    total_before = 0
    total_after = 0
    total_gains = 0
    total_regressions = 0

    for name in shared:
        b_items = {r["id"]: r for r in base_benches[name].get("items", [])}
        c_items = {r["id"]: r for r in cand_benches[name].get("items", [])}
        common_ids = sorted(set(b_items.keys()) & set(c_items.keys()))
        gains: list[str] = []
        regressions: list[str] = []
        before_ok = 0
        after_ok = 0
        for item_id in common_ids:
            b_ok = bool(b_items[item_id].get("correct"))
            c_ok = bool(c_items[item_id].get("correct"))
            before_ok += int(b_ok)
            after_ok += int(c_ok)
            if not b_ok and c_ok:
                gains.append(item_id)
            elif b_ok and not c_ok:
                regressions.append(item_id)

        n = len(common_ids)
        flips = len(gains) + len(regressions)
        report["benchmarks"][name] = {
            "n_paired": n,
            "before_correct": before_ok,
            "after_correct": after_ok,
            "before_accuracy": round(before_ok / n, 6) if n else 0.0,
            "after_accuracy": round(after_ok / n, 6) if n else 0.0,
            "net_delta": after_ok - before_ok,
            "gains": gains,
            "regressions": regressions,
            "n_gains": len(gains),
            "n_regressions": len(regressions),
            "total_flips": flips,
            "churn_rate": round(flips / n, 6) if n else 0.0,
            "zero_regression_gate": len(regressions) == 0,
        }
        total_n += n
        total_before += before_ok
        total_after += after_ok
        total_gains += len(gains)
        total_regressions += len(regressions)

    report["overall"] = {
        "n_paired": total_n,
        "before_correct": total_before,
        "after_correct": total_after,
        "net_delta": total_after - total_before,
        "n_gains": total_gains,
        "n_regressions": total_regressions,
        "total_flips": total_gains + total_regressions,
        "zero_regression_gate": total_regressions == 0,
    }
    return report
