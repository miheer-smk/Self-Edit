from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_mean_ci(values: Sequence[float], seed: int = 42, reps: int = 10000) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    mean = float(np.mean(arr))
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        return {"mean": mean, "lo": mean, "hi": mean, "n": int(arr.size)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(reps, arr.size))
    boots = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": mean, "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def bootstrap_diff_ci(a: Sequence[float], b: Sequence[float], seed: int = 42, reps: int = 10000) -> dict[str, float]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.size == 0 or xb.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "na": int(xa.size), "nb": int(xb.size)}
    rng = np.random.default_rng(seed)
    ba = np.mean(xa[rng.integers(0, xa.size, size=(reps, xa.size))], axis=1)
    bb = np.mean(xb[rng.integers(0, xb.size, size=(reps, xb.size))], axis=1)
    d = ba - bb
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {
        "diff": float(np.mean(xa) - np.mean(xb)),
        "lo": float(lo),
        "hi": float(hi),
        "na": int(xa.size),
        "nb": int(xb.size),
    }


def permutation_test(a: Sequence[float], b: Sequence[float], seed: int = 2026, reps: int = 100000) -> dict[str, float]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.size == 0 or xb.size == 0:
        return {"diff": float("nan"), "p_value": float("nan"), "na": int(xa.size), "nb": int(xb.size), "reps": 0}
    obs = float(np.mean(xa) - np.mean(xb))
    pool = np.concatenate([xa, xb])
    na = int(xa.size)
    rng = np.random.default_rng(seed)
    chunk = 5000
    exceed = 0
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        idx = np.argsort(rng.random((m, pool.size)), axis=1)
        perm = pool[idx]
        diffs = np.mean(perm[:, :na], axis=1) - np.mean(perm[:, na:], axis=1)
        exceed += int(np.sum(np.abs(diffs) >= abs(obs) - 1e-12))
        done += m
    return {
        "diff": obs,
        "p_value": float((exceed + 1) / (reps + 1)),
        "na": int(xa.size),
        "nb": int(xb.size),
        "reps": reps,
    }


def summarize_records(records: list[dict], score_key: str = "capability_score", scale: float = 100.0) -> dict:
    n = len(records)
    valid = [r for r in records if r.get("schema_valid")]
    non_trivial = [r for r in records if r.get("schema_valid") and r.get("non_trivial")]
    k = len(valid)
    k_nt = len(non_trivial)
    v_lo, v_hi = wilson_ci(k, n)
    nt_lo, nt_hi = wilson_ci(k_nt, n)
    all_scores = [float(r.get(score_key, 0.0)) * scale if r.get("schema_valid") and r.get("non_trivial") else 0.0 for r in records]
    valid_scores = [float(r.get(score_key, 0.0)) * scale for r in valid]
    nt_scores = [float(r.get(score_key, 0.0)) * scale for r in non_trivial]
    failures: dict[str, int] = {}
    for r in records:
        fk = r.get("failure_kind")
        if fk:
            failures[fk] = failures.get(fk, 0) + 1
    return {
        "n": n,
        "valid_k": k,
        "valid_rate": k / n if n else 0.0,
        "valid_ci95": [v_lo, v_hi],
        "nontrivial_k": k_nt,
        "nontrivial_rate": k_nt / n if n else 0.0,
        "nontrivial_ci95": [nt_lo, nt_hi],
        "score_all": bootstrap_mean_ci(all_scores),
        "score_valid_only": bootstrap_mean_ci(valid_scores),
        "score_nontrivial_only": bootstrap_mean_ci(nt_scores),
        "failures": failures,
    }
