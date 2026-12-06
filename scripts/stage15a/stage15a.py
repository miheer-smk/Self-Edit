import hashlib
import json
import math
import struct
import sys
import zipfile

from pathlib import Path


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


path = Path(sys.argv[1])

with path.open("rb") as f:
    need(
        hashlib.file_digest(f, "sha256").hexdigest()
        == "dd9bb007b1d87f29d63652aceaff33018f96631dcc4656348cd10ac44ab6f3e0",
        "Archive hash mismatch"
    )

with zipfile.ZipFile(path) as z:

    plan = json.loads(z.read("plan.json"))
    pairs = {}

    for s in plan["specs"]:

        case = plan["cases"][s["group"]]

        raw = z.read(f"view-{s['id']:03d}.f32")

        need(
            len(raw) == 151936 * 4,
            "Bad vector length"
        )

        vals = [
            struct.unpack_from("<f", raw, 4*t)[0]
            for t in s["legal"]
        ]

        need(
            len(vals) == 2
            and all(map(math.isfinite, vals)),
            "Bad logits"
        )

        top = max(vals)

        correct = int(
            vals.count(top) == 1
            and s["order"][vals.index(top)]
            == s["target"]
        )

        key = (
            case["record"],
            s["variant"],
            s["layout"]
        )

        bucket = pairs.setdefault(key, {})

        need(
            case["condition"] not in bucket,
            "Duplicate condition"
        )

        bucket[case["condition"]] = correct


need(
    len(pairs) == 24
    and all(
        set(v) == {
            "counts_only",
            "reported_percentage"
        }
        for v in pairs.values()
    ),
    "Pair scope"
)

observed = [
    (v["counts_only"], v["reported_percentage"])
    for _, v in sorted(pairs.items())
]

need(
    all(y == 1 for x,y in observed),
    "Reported condition not all correct"
)

need(
    sum(x for x,y in observed) == 13,
    "Counts result mismatch"
)

# Hypothetical binary explanations.
# These are not models of actual Qwen internals.

ambiguous = [
    i for i,(x,y) in enumerate(observed)
    if x == 0
]

possible_counts = set()

for mask in range(1 << len(ambiguous)):

    derivation = [1] * len(observed)
    readout = [1] * len(observed)

    for bit, i in enumerate(ambiguous):

        if mask & (1 << bit):
            derivation[i] = 0
        else:
            readout[i] = 0

    predicted = [
        (d*r, 1)
        for d,r in zip(derivation,readout)
    ]

    need(
        predicted == observed,
        "Counterexample mismatch"
    )

    possible_counts.add(derivation.count(0))


report = {
    "matched_presentations": len(observed),
    "counts_correct": sum(x for x,y in observed),
    "reported_correct": sum(y for x,y in observed),
    "counts_failures": len(ambiguous),
    "compatible_assignments_in_toy_model":
        1 << len(ambiguous),
    "possible_derivation_failure_counts_in_toy_model":
        sorted(possible_counts),
    "direct_latent_derivation_measurement": False,
    "failure_specific_neural_cause_identified": False,
    "interpretation": (
        "Binary response outcomes alone cannot "
        "distinguish derivation failure from "
        "readout failure in this hypothetical model."
    )
}

print(json.dumps(report, indent=2))
