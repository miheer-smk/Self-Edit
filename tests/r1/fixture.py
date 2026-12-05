"""Tiny deterministic fixtures. No historical prompts, model loaders or inference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from selfedit.r1.decide import Approval, freeze, plan
from selfedit.r1.evidence import digest
from selfedit.r1.operator import Permit
from selfedit.r1.records import Item, load_public

NAME = "model.layers.0.mlp.down_proj.weight"
PERMIT = Permit(NAME, (0, 1), 4)


def items(flip=False):
    roles = ("diagnostic",) * 3 + ("development",) * 2 + ("sealed",) * 2 + ("guard",)
    out = []
    for i, role in enumerate(roles):
        out.append(Item(f"id-{i}", role, (f"family-{i}", f"template-{role}"),
                        f"artificial input {i}", i, int(i in (2, 4, 6, 7)),
                        0.65 if i == 5 else 0.5, int(flip and role in ("sealed", "guard"))))
    return tuple(out)


def proposal(factor, column=0, **extra):
    return {"tool": "propose", "name": NAME, "column": column,
            "factor": factor, **extra}


def matrices():
    base = np.full((8, 3), 0.2, dtype="<f4")
    base[0, 2] = -0.0
    weak, strong = base.copy(), base.copy()
    weak[:, 1] *= 4
    strong[:, 0] *= 4
    return base, [weak, strong]


def make(public, requests=None, permit=PERMIT, backend="numpy"):
    if requests is None:
        requests = [proposal(0.75), proposal(0.25), proposal(0.5)]
    return plan(public, *matrices(), requests, permit, run_id="synthetic-only-01",
                seed=17, backend=backend)


def approve(p):
    return Approval("test-operator", "fixture-only", digest(p))


if __name__ == "__main__":
    # Deliberately accepts only public bytes and a public digest.
    visible = load_public(Path("items.json"), sys.argv[1])
    script = make(visible)
    print(freeze(script, approve(script), Path("frozen.json")))
