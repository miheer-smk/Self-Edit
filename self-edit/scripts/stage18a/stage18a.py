import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def metrics(raw, spec):
    require(len(raw) == 151936 * 4, "Vector size")
    v = np.frombuffer(raw, dtype="<f4").astype(np.float64)

    require(np.isfinite(v).all(), "Nonfinite vector")

    labels = v[spec["legal"]]
    target = spec["order"].index(0)

    shifted = labels - labels.max()
    logz = np.log(np.exp(shifted).sum())
    probabilities = np.exp(shifted - logz)

    expected = np.zeros(4)
    expected[target] = 1

    return {
        "log_loss": float(logz - shifted[target]),
        "correct_probability": float(probabilities[target]),
        "brier": float(
            ((probabilities - expected) ** 2).sum()
        ),
        "correct": bool(
            np.count_nonzero(labels == labels.max()) == 1
            and np.argmax(labels) == target
        )
    }


conditions = ("original", "ablated", "restored")
rows = []

with zipfile.ZipFile(sys.argv[1]) as z:

    manifest = json.loads(z.read("manifest.json"))
    plan = json.loads(z.read("plan.json"))

    require(
        len(z.namelist()) == len(set(z.namelist()))
        and set(z.namelist()) == set(manifest) | {"manifest.json"},
        "Inventory mismatch"
    )

    for name, expected in manifest.items():
        require(sha(z.read(name)) == expected, name)

    require(
        z.read("before.json") == z.read("after.json"),
        "State restoration mismatch"
    )

    require(len(plan["specs"]) == 96, "Unexpected scope")

    for i, spec in enumerate(plan["specs"]):
        row = {"view": i, "case": spec["case"]}

        original = z.read(f"view-{i:03d}-original.f32")
        restored = z.read(f"view-{i:03d}-restored.f32")

        require(original == restored, "Restoration mismatch")

        for condition in conditions:
            raw = z.read(f"view-{i:03d}-{condition}.f32")
            row[condition] = metrics(raw, spec)

        rows.append(row)

summary = {}

for condition in conditions:
    summary[condition] = {
        "correct": sum(r[condition]["correct"] for r in rows),
        "mean_log_loss": float(np.mean([
            r[condition]["log_loss"] for r in rows
        ])),
        "mean_correct_probability": float(np.mean([
            r[condition]["correct_probability"] for r in rows
        ])),
        "mean_brier": float(np.mean([
            r[condition]["brier"] for r in rows
        ]))
    }

delta = np.array([
    r["ablated"]["log_loss"] - r["original"]["log_loss"]
    for r in rows
])

case_delta = {
    str(case): float(np.mean([
        delta[i] for i, r in enumerate(rows)
        if r["case"] == case
    ]))
    for case in sorted({r["case"] for r in rows})
}

report = {
    "views": len(rows),
    "summary": summary,
    "log_loss_worsened": int((delta > 0).sum()),
    "log_loss_improved": int((delta < 0).sum()),
    "mean_log_loss_difference": float(delta.mean()),
    "mean_difference_excluding_case_9": float(np.mean([
        delta[i] for i, r in enumerate(rows)
        if r["case"] != 9
    ])),
    "task_level_differences": case_delta,
    "exact_restoration": True,
    "retrospective_analysis": True,
    "independent_self_repair_demonstrated": False
}

out = Path(sys.argv[2])

(out / "report.json").write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

(out / "per_view.json").write_text(
    json.dumps(rows, indent=2, allow_nan=False),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
