import hashlib
import json
import struct
import sys
import zipfile
import random

from collections import defaultdict
from pathlib import Path

groups = defaultdict(list)

with zipfile.ZipFile(sys.argv[1]) as z:
    manifest = json.loads(z.read("manifest.json"))
    assert len(z.namelist()) == len(set(z.namelist()))
    assert set(z.namelist()) == set(manifest) | {"manifest.json"}

    for name, expected in manifest.items():
        assert hashlib.sha256(z.read(name)).hexdigest() == expected

    assert z.read("before.json") == z.read("after.json")

    plan = json.loads(z.read("plan.json"))

    for s in plan["specs"]:
        i = s["id"]

        a = z.read(f"view-{i:03d}-original.f32")
        b = z.read(f"view-{i:03d}-ablated.f32")
        c = z.read(f"view-{i:03d}-restored.f32")

        assert a == c

        def score(raw):
            x, y = [
                struct.unpack_from("<f", raw, 4*j)[0]
                for j in s["legal"]
            ]

            pred = (
                s["order"][0] if x > y else
                s["order"][1] if y > x else None
            )

            return pred == s["target"]

        groups[s["group"]].append((score(a), score(b)))

assert len(groups) == 24
assert all(len(v) == 4 for v in groups.values())

pairs = [
    (
        sum(x and not y for x, y in rows),
        sum(not x and y for x, y in rows)
    )
    for rows in groups.values()
]

rng = random.Random(1920)

samples = sorted(
    sum(gain-loss for loss, gain in rng.choices(pairs, k=24))/96
    for _ in range(20000)
)

report = {
    "groups": 24,
    "views": 96,
    "groups_with_regressions": sum(l > 0 for l, g in pairs),
    "groups_with_improvements": sum(g > 0 for l, g in pairs),
    "groups_with_both": sum(l > 0 and g > 0 for l, g in pairs),
    "net_accuracy_change": sum(g-l for l, g in pairs)/96,
    "bootstrap_interval": [samples[499], samples[19499]],
    "bootstrap_seed": 1920,
    "bootstrap_samples": 20000,
    "exact_restoration": True,
    "capability_preservation_established": False,
    "retrospective": True
}

output = json.dumps(report, indent=2)

Path(sys.argv[2], "report.json").write_text(
    output, encoding="utf-8"
)

print(output)
