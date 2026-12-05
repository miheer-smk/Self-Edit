"""Separate owner-only one-shot canary. No CLI, import-time loading or forward pass."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from selfedit.inspection import describe
from selfedit.r1.decide import Approval
from selfedit.r1.evidence import digest, publish, read_bound
from selfedit.r1.operator import Permit
from selfedit.r1.records import normalized
from . import transaction as tx
from .protocol import (CANARY, CONFIG, REVISION, WEIGHTS, authorize, canary_request,
                       plan, reference, replay, sha, sources)

PERMIT = Permit(CANARY, (0,), 1)
OWNER_ACTION = "AUTHORIZE ONE OFFLINE QWEN BF16 COLUMN CANARY"
REPORT_SHA = "31edd8b56f8887ddce75c960382377992a7844fbc635f870bdc0ecc8e89f8af5"


@dataclass(frozen=True)
class Release:
    approval: Approval
    coordinator_ticket: str
    acceptance_sha256: str
    action: str


def _checkpoint(snapshot: Path) -> bytes:
    """Validate the pinned artifacts and extract the target's original raw BF16 bytes."""
    if snapshot.name != REVISION:
        raise ValueError("wrong revision directory")
    files = {
        "config.json": CONFIG, "model.safetensors": WEIGHTS,
        "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
        "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    }
    if {entry.name for entry in snapshot.iterdir()} != set(files):
        raise ValueError("checkpoint snapshot membership differs from G3.1")
    for name, expected in files.items():
        with (snapshot / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("unverified local checkpoint artifact")
    with (snapshot / "model.safetensors").open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < 10_000_000:
            raise ValueError("unexpected safetensors header")
        entry = json.loads(f.read(n))[CANARY]
        start, end = entry["data_offsets"]
        if (entry["dtype"] != "BF16" or entry["shape"] != [896, 4864]
                or end - start != 896 * 4864 * 2):
            raise ValueError("unexpected pinned target")
        f.seek(8 + n + start)
        raw = f.read(end - start)
        if len(raw) != end - start:
            raise ValueError("truncated target")
        return raw


def proposal(snapshot: Path):
    """For later review only. No model construction, no torch, no self-approval."""
    return plan("canary", PERMIT, canary_request(), (896, 4864), _checkpoint(snapshot))


def _release(release, acceptance, proposed):
    if type(release) is not Release or release.action != OWNER_ACTION:
        raise PermissionError("explicit owner release required")
    normalized(release.coordinator_ticket)
    authorize(proposed, release.approval)
    gate = read_bound(acceptance, release.acceptance_sha256)
    log = acceptance.with_name("unittest.txt")
    if (gate.get("gate") != "G4A" or gate.get("status") != "PASS"
            or gate.get("source") != sources() or gate.get("skipped") != 0
            or gate.get("gpu") != "NVIDIA GeForce RTX 4060 Laptop GPU"
            or gate.get("torch") != "2.10.0+cu128" or gate.get("cuda_tests") != 12
            or gate.get("failures") != 0 or gate.get("errors") != 0
            or gate.get("total") != 35 or gate.get("native_bf16") is not True
            or gate.get("test_log_sha256") != sha(log.read_bytes())):
        raise PermissionError("matching G4A evidence required")


def _load(snapshot):
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise PermissionError("offline process required")
    import torch
    import transformers
    if (sys.version_info[:3] != (3, 13, 5) or torch.__version__ != "2.10.0+cu128"
            or transformers.__version__ != "4.57.6" or not torch.cuda.is_available()
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4060 Laptop GPU"):
        raise ValueError("unreviewed runtime")
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, device_map={"": "cuda:0"}, output_loading_info=True,
        attn_implementation="eager")
    if (type(model).__name__ != "Qwen2ForCausalLM"
            or any(info.get(k) for k in ("missing_keys", "unexpected_keys",
                                         "mismatched_keys", "error_msgs"))):
        raise ValueError("unexpected checkpoint loading result")
    model.eval().requires_grad_(False)
    params = list(model.named_parameters(remove_duplicate=False))
    catalog = describe(model.config.to_dict(), params)
    if (catalog.layout != "dense" or catalog.architecture.layers != 24
            or catalog.architecture.family != "qwen2" or len(params) != 291
            or catalog.projection(0, "down").parameter.name != CANARY
            or dict(params)["lm_head.weight"] is not dict(params)["model.embed_tokens.weight"]
            or any(t.device != torch.device("cuda:0") or t.dtype != torch.bfloat16
                   for _, t in params)):
        raise ValueError("runtime catalog or tied weight mismatch")
    return model


def _state(model):
    torch = tx.torch_api()
    tx._sync(torch.device("cuda:0"))
    result = {}
    for kind, named in (("parameter", model.named_parameters), ("buffer", model.named_buffers)):
        for name, t in named(remove_duplicate=False):
            key = kind + "/" + name
            if key in result:
                raise ValueError("duplicate registered name")
            h = hashlib.sha256()
            raw = t.detach().contiguous().reshape(-1).view(torch.uint8)
            for block in raw.split(4 * 1024 * 1024):
                h.update(block.cpu().numpy().tobytes())
            result[key] = {"sha256": h.hexdigest(), "shape": list(t.shape),
                           "dtype": str(t.dtype), "device": str(t.device),
                           "stride": list(t.stride()), "offset": t.storage_offset(),
                           "pointer": t.data_ptr(), "identity": id(t)}
    return result


def _inventory_ok(state):
    # Exact sorted names from the owner's G3.1 report, including both tied names.
    params = sorted(k[10:] for k in state if k.startswith("parameter/"))
    buffers = sorted(k[7:] for k in state if k.startswith("buffer/"))
    return (len(state) == 292
            and digest(params) == "920c150aea3f472593cc1f2e59d17a386c840780103317636cf38dfc7a5a38d0"
            and buffers == ["model.rotary_emb.inv_freq"])


def _expected(before, original):
    key = "parameter/" + CANARY
    if not _inventory_ok(before) or before[key]["sha256"] != sha(original):
        raise ValueError("live matrix differs from pinned bytes")
    raw = reference(original, (896, 4864), 0, .5)
    return {**before, key: {**before[key], "sha256": sha(raw)}}


def run_once(snapshot: Path, acceptance: Path, release: Release, evidence_root: Path):
    """Only in a fresh, exclusive process following independent review and owner approval."""
    if type(release) is not Release or release.action != OWNER_ACTION:
        raise PermissionError("owner approval required before checkpoint access")
    original = _checkpoint(snapshot)
    proposed = plan("canary", PERMIT, canary_request(), (896, 4864), original)
    _release(release, acceptance, proposed)
    folder = evidence_root / ("canary-" + digest(proposed))
    folder.mkdir(exist_ok=False)
    release_sha = publish(folder / "release.json", asdict(release))
    model = _load(snapshot)
    binding = tx._bind(model, "canary", PERMIT, canary_request())
    if binding.plan != proposed:
        raise ValueError("model does not match the released plan")
    before = _state(model)
    expected = _expected(before, original)
    before_sha = publish(folder / "before.json", before)
    during = {}

    def observe():
        during.update(_state(model))
        return during == expected

    try:
        terminal = tx._run(binding, release.approval, folder / "transaction", observe,
                           release=release, acceptance=acceptance)
    finally:
        try:
            after = _state(model)
            after_sha = publish(folder / "after.json", after)
            if after != before:
                raise RuntimeError("model state mismatch")
        except BaseException as exc:
            tx._poisoned = True
            raise tx.RollbackError("whole-model restoration unverified, discard process") from exc
    during_sha = publish(folder / "during.json", during)
    if replay(folder / "transaction" / "terminal.json", terminal,
              release.approval, original) != "accepted":
        raise ValueError("independent transaction reconstruction failed")
    receipt = {"gate": "G4B", "status": "PASS", "g31_report": REPORT_SHA,
               "release": release_sha, "before": before_sha, "during": during_sha,
               "after": after_sha, "terminal": terminal, "forward_calls": 0}
    return publish(folder / "receipt.json", receipt)


def verify_receipt(folder: Path, anchor: str, release: Release, snapshot: Path, acceptance: Path):
    """Public evidence and pinned local bytes only. Never loads the model."""
    r = read_bound(folder / "receipt.json", anchor)
    original = _checkpoint(snapshot)
    p = plan("canary", PERMIT, canary_request(), (896, 4864), original)
    _release(release, acceptance, p)
    if (read_bound(folder / "release.json", r["release"]) != asdict(release)
            or set(r) != {"gate", "status", "g31_report", "release", "before", "during",
                          "after", "terminal", "forward_calls"}
            or (r["gate"], r["status"], r["g31_report"], r["forward_calls"])
            != ("G4B", "PASS", REPORT_SHA, 0)):
        raise ValueError("invalid release or receipt")
    before = read_bound(folder / "before.json", r["before"])
    if (not _inventory_ok(before)
            or read_bound(folder / "after.json", r["after"]) != before
            or read_bound(folder / "during.json", r["during"]) != _expected(before, original)):
        raise ValueError("incorrect state inventory")
    return replay(folder / "transaction" / "terminal.json", r["terminal"],
                  release.approval, original)
