import hashlib
import json
import math
import struct
import sys
import zipfile

from pathlib import Path
from collections import Counter


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def open_verified(path, archive, plan_hash, manifest_hash):

    with path.open("rb") as f:
        actual = hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

    need(actual == archive, "Archive hash mismatch")

    z = zipfile.ZipFile(path)

    need(
        sha(z.read("plan.json")) == plan_hash,
        "Plan mismatch"
    )

    need(
        sha(z.read("manifest.json")) == manifest_hash,
        "Manifest mismatch"
    )

    m = json.loads(z.read("manifest.json"))
    names = z.namelist()

    need(
        len(names) == len(set(names))
        and set(names) == set(m) | {"manifest.json"},
        "Inventory mismatch"
    )

    for name, expected in m.items():
        need(
            sha(z.read(name)) == expected,
            "Member mismatch: " + name
        )

    need(
        z.read("before.json") == z.read("after.json"),
        "State mismatch"
    )

    return z, json.loads(z.read("plan.json"))


def correct(z, s, suffix=""):

    raw = z.read(
        f"view-{s['id']:03d}{suffix}.f32"
    )

    need(len(raw) == 151936 * 4, "Vector size")

    vals = [
        struct.unpack_from("<f", raw, 4*i)[0]
        for i in s["legal"]
    ]

    need(
        all(map(math.isfinite, vals)),
        "Nonfinite legal logits"
    )

    return (
        vals.count(max(vals)) == 1
        and s["order"][vals.index(max(vals))]
        == s["target"]
    )


z9, p9 = open_verified(
    Path(sys.argv[1]),
    "59467302d2f9bbc91dd53182a537044d4e3756a908c9d91304e49efa6f4a7e40",
    "e3743669f6811a1b0ddb7b1a47304cf96d7911377098f4112a7d67d438362f2c",
    "61cb682c51d0cbe07ad47f91a618d875f43c98ecede6b61ac73aa719d4fbbbff"
)

z13, p13 = open_verified(
    Path(sys.argv[2]),
    "dd9bb007b1d87f29d63652aceaff33018f96631dcc4656348cd10ac44ab6f3e0",
    "dd848e523ae71d40eeeaa1b98d0fe49b946410d3574c9f810d56d72f61ca9f58",
    "5ae0ef4fd5ae26f5328429d77d5fb523931c4285e2fdc3ae49f99553a9a014cd"
)

with z9, z13:

    need(
        len(p9["specs"]) == 32
        and len(p13["specs"]) == 48,
        "Scope mismatch"
    )

    need(
        p9["checkpoint_hashes"]
        == p13["checkpoint_hashes"]
        and p9["expected_parameters"]
        == p13["expected_parameters"],
        "Checkpoint mismatch"
    )

    prompts9 = {
        tuple(s["ids"]) for s in p9["specs"]
    }

    prompts13 = {
        tuple(s["ids"]) for s in p13["specs"]
    }

    overlap = len(prompts9 & prompts13)

    sham = sum(
        z9.read(
            f"view-{s['id']:03d}-baseline.f32"
        )
        == z9.read(
            f"view-{s['id']:03d}-sham.f32"
        )
        for s in p9["specs"]
    )

    need(sham == 32, "Sham mismatch")

    strata = {}

    for role in ("primary", "control"):
        for condition in ("bypass10", "bypass21"):

            c = Counter()

            for s in p9["specs"]:

                if s["role"] != role:
                    continue

                x = correct(z9, s, "-baseline")
                y = correct(z9, s, "-" + condition)

                c[f"{int(x)}->{int(y)}"] += 1

            strata[role + "_" + condition] = {
                k: c[k]
                for k in ("0->0","0->1","1->0","1->1")
            }

    pairs = {}

    for s in p13["specs"]:

        case = p13["cases"][s["group"]]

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

        bucket[case["condition"]] = correct(z13, s)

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

    c = Counter(
        f"{int(v['counts_only'])}->{int(v['reported_percentage'])}"
        for v in pairs.values()
    )

    report = {
        "same_checkpoint": True,
        "exact_input_overlap": overlap,
        "stage9a_sham_full_vector_parity": sham,
        "stage9a_transitions_by_role": strata,
        "stage13b_transitions": {
            k: c[k]
            for k in ("0->0","0->1","1->0","1->1")
        },
        "stage13b_independent_arithmetic_readout": False,
        "stage13b_internal_intervention": False,
        "decision": (
            "Recorded condition effects supported; "
            "cross-experiment failure-specific "
            "mechanism not identified."
        )
    }

    print(json.dumps(report, indent=2))
