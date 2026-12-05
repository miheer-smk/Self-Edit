"""Inspect already captured CPU arrays. No model access, hooks or forward calls."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog


@dataclass(frozen=True)
class Route:
    layer: int
    position: tuple[int, ...]
    logits: tuple[float, ...]
    expert_ids: tuple[int, ...]
    weights: tuple[float, ...]
    source: str
    boundary_tie: bool


def _array(x, shape, kinds):
    if (type(x) is not np.ndarray or x.shape != shape or x.dtype.kind not in kinds
            or not np.isfinite(x).all()):
        raise ValueError("invalid router array, dtype, shape or values")


def inspect_router(catalog: Catalog, layer: int, logits: np.ndarray, *,
                   mask: np.ndarray | None = None, ids: np.ndarray | None = None,
                   weights: np.ndarray | None = None) -> tuple[Route, ...]:
    """Compare optional observed top-k pairs to a deterministic FP32 CPU reference."""
    a = catalog.architecture
    e, k = a.experts, a.top_k
    if not e or type(layer) is not int or not 0 <= layer < a.layers:
        raise ValueError("expected an MoE layer")
    if type(logits) is not np.ndarray or logits.ndim not in (2, 3) or not logits.size:
        raise ValueError("expected [tokens,E] or [batch,sequence,E] logits")
    shape = logits.shape[:-1]
    _array(logits, (*shape, e), "f")
    if mask is not None:
        _array(mask, shape, "b")
    if (ids is None) != (weights is None):
        raise ValueError("observed expert IDs and weights must be supplied together")
    if ids is not None:
        _array(ids, (*shape, k), "iu")
        _array(weights, (*shape, k), "f")
        if (np.any(ids < 0) or np.any(ids >= e) or np.any(weights < 0)
                or np.any(weights > 1) or np.any(np.diff(np.sort(ids, axis=-1)) == 0)):
            raise ValueError("invalid observed routing")
    result = []
    for pos in np.ndindex(shape):
        if mask is not None and not mask[pos]:
            continue
        with np.errstate(over="ignore", under="ignore"):
            row = logits[pos].astype(np.float32)
            if not np.isfinite(row).all():
                raise ValueError("logits outside FP32 range")
            probs = np.exp(row - row.max())
            probs /= probs.sum()
        order = np.argsort(-probs, kind="stable")
        tied = k < e and bool(probs[order[k - 1]] == probs[order[k]])
        chosen = order[:k] if ids is None else ids[pos]
        # Accept alternative permutations at equal probabilities, including cutoff ties.
        if not np.array_equal(np.sort(probs[chosen]), np.sort(probs[order[:k]])):
            raise ValueError("observed expert set disagrees with reference top-k")
        expected = probs[chosen]
        if a.renormalize:
            expected = expected / expected.sum()
        if weights is not None and not np.allclose(weights[pos], expected, rtol=1e-5, atol=1e-7):
            raise ValueError("observed weights disagree with reference normalization")
        values = expected if weights is None else weights[pos]
        result.append(Route(layer, pos, tuple(map(float, logits[pos])), tuple(map(int, chosen)),
                            tuple(map(float, values)), "derived" if ids is None else "observed",
                            tied))
    return tuple(result)
