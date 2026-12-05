"""Preassigned groups, public-only decision input, and deterministic fixture scoring."""
from __future__ import annotations

import math
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import SCHEMA
from .evidence import publish, read_bound

OPEN = ("diagnostic", "development")
CLOSED = ("sealed", "guard")


def normalized(text: str) -> str:
    if type(text) is not str:
        raise ValueError("text required")
    value = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    if not value:
        raise ValueError("blank identifier or text")
    return value


@dataclass(frozen=True)
class Item:
    key: str
    role: str
    groups: tuple[str, ...]  # all known links, e.g. fact and template family
    text: str
    row: int
    column: int
    cutoff: float
    label: int

    def __post_init__(self):
        normalized(self.key)
        normalized(self.text)
        if self.role not in OPEN + CLOSED:
            raise ValueError("unknown partition")
        if type(self.groups) is not tuple or not self.groups:
            raise ValueError("at least one group is required")
        for group in self.groups:
            normalized(group)
        if any(type(i) is not int or i < 0 for i in (self.row, self.column)):
            raise ValueError("invalid fixture index")
        if type(self.cutoff) not in (int, float) or not math.isfinite(self.cutoff):
            raise ValueError("nonfinite cutoff")
        if type(self.label) is not int or self.label not in (0, 1):
            raise ValueError("expected one binary fixture label")

    def record(self) -> dict:
        return {**asdict(self), "groups": list(self.groups)}


def validate(items: tuple[Item, ...], required: tuple[str, ...]) -> None:
    if type(items) is not tuple or any(type(x) is not Item for x in items):
        raise ValueError("immutable item tuple required")
    if {x.role for x in items} != set(required):
        raise ValueError("missing or forbidden partition")
    keys, texts, owners = set(), set(), {}
    for x in items:
        key, text = normalized(x.key), normalized(x.text)
        if key in keys or text in texts:
            raise ValueError("duplicate item ID or normalized text")
        keys.add(key)
        texts.add(text)
        links = [("group", normalized(g)) for g in x.groups]
        links.append(("predicate", x.row, x.column, x.cutoff))
        for link in links:
            if owners.setdefault(link, x.role) != x.role:
                raise ValueError("cross-partition group or duplicate fixture predicate")


def document(items: tuple[Item, ...]) -> dict:
    return {"schema": SCHEMA, "items": [x.record() for x in items]}


def decode(doc: dict, roles: tuple[str, ...]) -> tuple[Item, ...]:
    if set(doc) != {"schema", "items"} or doc["schema"] != SCHEMA:
        raise ValueError("bad item schema")
    rows = []
    for row in doc["items"]:
        if type(row.get("groups")) is not list:
            raise ValueError("bad group list")
        rows.append(Item(**{**row, "groups": tuple(row["groups"])}))
    result = tuple(rows)
    validate(result, roles)
    return result


def prepare(items: tuple[Item, ...], root: Path) -> tuple[str, str]:
    """Custodian only, before decisions. Keep the second receipt private."""
    validate(items, OPEN + CLOSED)
    root.mkdir(exist_ok=False)
    public, private = root / "public", root / "private"
    public.mkdir()
    private.mkdir(mode=0o700)
    ordered = sorted(items, key=lambda x: x.key)
    visible = document(tuple(x for x in ordered if x.role in OPEN))
    sealed = document(tuple(x for x in ordered if x.role in CLOSED))
    pub = publish(public / "items.json", visible)
    secret = publish(private / "items.json", sealed)
    receipt = publish(private / "commit.json", {
        "schema": SCHEMA, "public_sha256": pub, "private_sha256": secret,
    })
    return pub, receipt


def load_public(path: Path, public_sha: str) -> tuple[Item, ...]:
    return decode(read_bound(path, public_sha), OPEN)


def results(matrix: np.ndarray, rows: tuple[Item, ...]) -> list[dict]:
    """An indexed scalar comparison, never a model forward pass."""
    return [{"key": x.key, "prediction": int(matrix[x.row, x.column] > x.cutoff),
             "label": x.label} for x in rows]


def hits(scores: list[dict]) -> int:
    return sum(x["prediction"] == x["label"] for x in scores)


def measure_choices(labels: tuple[str, ...], scores: tuple[float, ...] | None,
                    reply: str | None) -> dict:
    """Keep forced ranking and strict free response separate, including missingness."""
    if (not labels or len(set(labels)) != len(labels)
            or any(type(x) is not str or not x.strip() or x != x.strip() for x in labels)):
        raise ValueError("unique nonempty handles required")
    choice = None
    if scores is not None:
        if (len(labels) != len(scores) or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in scores)):
            raise ValueError("invalid score vector")
        choice = labels[scores.index(max(scores))]  # first in declared order on ties
    if reply is not None and type(reply) is not str:
        raise ValueError("expected raw text")
    free = reply.strip() if reply is not None and reply.strip() in labels else None
    return {"labels": list(labels), "scores": None if scores is None else list(scores),
            "constrained": choice, "raw": reply, "free": free,
            "free_status": "missing" if reply is None else "valid" if free else "invalid"}
