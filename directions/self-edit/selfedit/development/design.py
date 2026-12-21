"""Pre-inference construction and owner-bound development authority. No model access."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import json
from pathlib import Path
import random

import numpy as np

from ..native import protocol as native
from ..r1 import CHECKPOINT
from ..r1.decide import Approval
from ..r1.evidence import digest, publish, read_bound
from ..r1.operator import Permit
from ..r1.records import normalized

HERE = Path(__file__).resolve().parent
ANCHORS = json.loads((HERE / "g4b.json").read_bytes())
SCOPE = "development24"
ACTION = "APPROVE DEVELOPMENT24"
LABELS = ("A", "B", "C", "D")
BANNED = (0, 1, 2, 1633, 2290, 2822, 2887, 3499, 3868, 4317)
SHAPE = (896, 4864)
UNIT = 1_000_000
VOCAB = 151936
POLICY = {"schema": "selfedit.dev24.v1", "role": "development", "model": CHECKPOINT,
          "revision": native.REVISION, "checkpoint": native.WEIGHTS,
          "prior_receipt": ANCHORS["receipt"], "seeds": [11, 12], "labels": list(LABELS),
          "format_units": UNIT, "batch": 1, "cache": False, "max_input": 252,
          "max_free": 4, "decoder": "greedy-full-vocab", "precision": "bfloat16",
          "attention": "eager", "tf32": False, "max_calls": 432, "max_bytes": 100_000_000,
          "excluded_columns": list(BANNED), "retention": "rollback-only", "retry": False}

# Newly authored continuation probes. No reference answer or eligibility screening.
PROBES = (
    "At the pottery workshop, the apprentice centered the clay on the",
    "To silence the buzzing alarm, Mira pressed the red",
    "The lighthouse keeper checked the lens before the fog rolled",
    "A violinist tightens the bow by turning a small",
    "The library receipt listed the date the novels were",
    "Our hiking trail split into two paths beside a wooden",
    "The theatre audience waited for the velvet curtain to",
    "After docking, the sailor coiled the rope on the",
    "The mechanic opened the toolbox to find a socket",
    "For the picnic, Farah packed the sandwiches in a wicker",
    "The astronomer adjusted the focus of the",
    "The carpenter measured the plank twice before making a",
    "A recipe for soup begins by chopping the",
    "The photographer mounted the camera on a",
    "The florist wrapped the bouquet in brown",
    "A bicycle tire slowly lost air through a small",
    "At the museum entrance the attendant scanned my",
    "The tailor threaded a needle and stitched the loose",
    "We waited on platform five for the next",
    "A sleepy camper zipped up the tent before falling",
    "The ceramic cup cracked when it fell onto the tiled",
    "The archivist sorted the letters in chronological",
    "After the last rehearsal the conductor lowered the",
    "The parcel carrier left a note under the front",
)


def code_hash():
    code = {p.name: native.sha(p.read_bytes()) for p in HERE.glob("*.py")}
    return digest({"development": code, "anchors": ANCHORS, "core": native.sources(),
                   "runner": native.sha((HERE.parents[1] / "stage5.py").read_bytes())})


def rng(seed, purpose, layer=-1):
    return random.Random(int(digest([SCOPE, seed, purpose, layer]), 16))


def schedule():
    layers = list(range(24))
    rng(11, "layer-assignment").shuffle(layers)
    positions, handles = list(range(4)) * 6, list(LABELS) * 6
    rng(12, "positions").shuffle(positions)
    rng(12, "handles").shuffle(handles)
    out = [None] * 24
    # Each scale gets 3 of each format, seed and construction. Do not let a
    # fixed seed determine the format within a scale.
    formats, seeds, tails = [], [], []
    for group in range(4):
        order = list(range(6))
        rng(12, "format-assignment", group).shuffle(order)
        formats.extend(bool(k % 2) for k in order)
        tails.extend(bool((k // 2 + k % 2 + group) % 2) for k in order)
        randomizer = rng(11, "site-seed", group)
        # Stratify on both crossed margins without inspecting any weight or behavior.
        options = [idx for idx in combinations(range(6), 3)
                   if 0 < sum(formats[-6+j] for j in idx) < 3
                   and 0 < sum(tails[-6+j] for j in idx) < 3]
        chosen = randomizer.choice(options)
        seeds.extend(11 if k in chosen else 12 for k in range(6))
    for j, layer in enumerate(layers):
        group = j // 6
        out[layer] = dict(layer=layer, seed=seeds[j],
                          factor=(.25, .5, 2., 4.)[group],
                          integer=formats[j], tails=tails[j],
                          position=positions[layer], handle=handles[layer])
    return out


def address(layer):
    return f"model.layers.{layer}.mlp.down_proj.weight"


def check_address(name, column, factor, shape, parent):
    layer = int(name.split(".")[2])
    if (type(layer) is not int or layer not in range(24) or name != address(layer)
            or shape != SHAPE or type(column) is not int or not 0 <= column < SHAPE[1]
            or column in BANNED or factor != schedule()[layer]["factor"]
            or parent != ANCHORS["parents"][layer]):
        raise ValueError("unapproved development target, direction or parent")
    return layer


def matrix(snapshot, layer):
    """Call only after verifying the complete fixed snapshot via the Stage 4 reader."""
    with (snapshot / "model.safetensors").open("rb") as src:
        size = int.from_bytes(src.read(8), "little")
        if not 0 < size < 10_000_000:
            raise ValueError("invalid safetensors header")
        entry = json.loads(src.read(size))[address(layer)]
        start, end = entry["data_offsets"]
        if (entry["dtype"] != "BF16" or tuple(entry["shape"]) != SHAPE
                or end - start != SHAPE[0] * SHAPE[1] * 2):
            raise ValueError("wrong layer metadata")
        src.seek(8 + size + start)
        raw = src.read(end - start)
    if native.sha(raw) != ANCHORS["parents"][layer]:
        raise ValueError("G4B parent hash mismatch")
    return raw


def norms(raw, shape=None):
    shape = SHAPE if shape is None else shape
    x = native._floats(raw).reshape(shape).astype(np.float64)
    result = np.sqrt(np.sum(x * x, axis=0, dtype=np.float64))
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("unsupported zero or nonfinite column norm")
    return result


def select(spec, clean):
    layer, seed = spec["layer"], spec["seed"]
    sites = rng(seed, "site", layer)
    med = float(np.median(clean))
    ordered = sorted(range(len(clean)), key=lambda x: (clean[x], x))
    width = len(ordered) // 20
    low, high = ordered[:width], ordered[-width:]
    excluded = set(BANNED)
    if spec["tails"]:
        excluded.update(low + high)
    middle = [i for i in ordered if i not in excluded and abs(clean[i] - med) <= .1 * med]
    if len(middle) < 4 or width == 0:
        raise ValueError("insufficient fixed development pool")
    columns = sites.sample(middle, 2 if spec["tails"] else 4)
    if spec["tails"]:
        columns.extend(sites.choice([i for i in pool if i not in BANNED]) for pool in (low, high))
    target = columns.pop(0)
    rng(seed, "row-order", layer).shuffle(columns)
    columns.insert(spec["position"], target)
    labels = [v for v in LABELS if v != spec["handle"]]
    rng(seed, "label-order", layer).shuffle(labels)
    labels.insert(spec["position"], spec["handle"])
    perm = list(range(4))
    rng(seed, "sham", layer).shuffle(perm)
    return {"columns": columns, "labels": labels, "target": target, "permutation": perm,
            "prior": rng(seed, "trace", layer).choice(LABELS)}


def units(values, columns):
    out = [int(round(float(x) * UNIT)) for x in (np.median(values), *(values[c] for c in columns))]
    if min(out) <= 0:
        raise ValueError("insufficient display precision")
    return out


def case_plan(layer, raw):
    spec = schedule()[layer]
    chosen = select(spec, norms(raw))
    col, factor = chosen["target"], spec["factor"]
    name = address(layer)
    req = {"name": name, "tool": "propose", "column": col, "factor": factor}
    child = native.plan(SCOPE, Permit(name, (col,), 1), req, SHAPE, raw)
    changed = native.reference(raw, SHAPE, col, factor)
    if changed == raw or native.reference(changed, SHAPE, col, 1. / factor) != raw:
        raise ValueError("ineffective or noninvertible scripted reference")
    return {**spec, **chosen, "native": child, "expected": native.sha(changed),
            "display": units(norms(changed), chosen["columns"]),
            "probe": PROBES[layer], "group": f"dev24-continuation-{layer:02d}"}


def freeze(snapshot, archive_sha):
    if len(set(map(normalized, PROBES))) != 24:
        raise ValueError("duplicate development item")
    # Enumerate and commit every layer before the first forward. No replacement sampling.
    cases = [case_plan(i, matrix(snapshot, i)) for i in range(24)]
    return {"policy": POLICY, "archive": archive_sha, "code": code_hash(), "cases": cases,
            "exclusions": {"groups": [x["group"] for x in cases],
                           "probe_hashes": [digest(normalized(x)) for x in PROBES],
                           "sites": [[c["layer"], col] for c in cases for col in c["columns"]]}}


@dataclass(frozen=True)
class Release:
    owner: Approval
    review: str
    action: str
    root: Path


def check_panel(frozen):
    cases = frozen["cases"]
    if type(cases) is not list or len(cases) != 24 or len(frozen["archive"]) != 64:
        raise ValueError("invalid development coverage")
    for s, c in zip(schedule(), cases, strict=True):
        i = s["layer"]
        if (type(c) is not dict or any(c.get(k) != v for k, v in s.items())
                or c["probe"] != PROBES[i] or c["group"] != f"dev24-continuation-{i:02d}"
                or c["native"]["scope"] != SCOPE or c["native"]["name"] != address(i)
                or c["native"]["before"] != ANCHORS["parents"][i]
                or c["native"]["request"]["column"] != c["target"]
                or c["native"]["request"]["factor"] != s["factor"]
                or sorted(c["labels"]) != list(LABELS) or sorted(c["permutation"]) != list(range(4))
                or len(c["columns"]) != 4 or len(set(c["columns"])) != 4
                or any(type(x) is not int or x in BANNED or not 0 <= x < SHAPE[1] for x in c["columns"])
                or c["columns"][s["position"]] != c["target"]
                or c["labels"][s["position"]] != s["handle"]):
            raise ValueError("invalid layer or scope in aggregate approval")
    expected = {"groups": [x["group"] for x in cases],
                "probe_hashes": [digest(normalized(x)) for x in PROBES],
                "sites": [[c["layer"], col] for c in cases for col in c["columns"]]}
    if digest(expected) != digest(frozen["exclusions"]):
        raise ValueError("development exclusion mismatch")


def confirm(frozen, root, operator, review, ticket, action):
    for value in (operator, review, ticket):
        normalized(value)
    key = digest(frozen)
    if action != f"{ACTION} {key}" or frozen.get("policy") != POLICY or frozen["code"] != code_hash():
        raise PermissionError("exact Stage 5 development approval required")
    check_panel(frozen)
    owner = Approval(operator, ticket, key)
    release = Release(owner, review, action, root)
    root.mkdir(exist_ok=False)
    publish(root / "approved.json", frozen)
    publish(root / "release.json", {**asdict(release), "root": str(root)})
    return release


def child_approval(owner, case):
    return Approval(owner.operator, f"{owner.ticket}/dev24/{case['layer']:02d}", digest(case["native"]))


def consume(release, approval, p, original, folder):
    """Require a separately anchored aggregate approval and consume one exact layer slot."""
    if type(release) is not Release:
        raise PermissionError("Stage 5 release required")
    normalized(release.review)
    root = release.root
    frozen = read_bound(root / "approved.json", release.owner.plan_sha256)
    native.authorize(frozen, release.owner)
    receipt = {**asdict(release), "root": str(root)}
    read_bound(root / "release.json", digest(receipt))
    if (release.action != f"{ACTION} {digest(frozen)}" or digest(frozen["policy"]) != digest(POLICY)
            or frozen["code"] != code_hash() or len(frozen["cases"]) != 24):
        raise PermissionError("development approval mismatch")
    check_panel(frozen)
    layer = int(p["name"].split(".")[2])
    case = frozen["cases"][layer]
    if (folder != root / f"layer-{layer:02d}" / "transaction"
            or digest(case) != digest(case_plan(layer, original))
            or digest(case["native"]) != digest(p)
            or child_approval(release.owner, case) != approval):
        raise PermissionError("request differs from approved development slot")
    publish(folder.parent / "consumed.json", {"plan": digest(frozen), "child": digest(p)})
