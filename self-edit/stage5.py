"""Owner-run offline development calibration. No historical gate execution."""
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
DEV = Path(r"E:\SELF-EDIT-Dev")
PYTHON = DEV / ".venv" / "Scripts" / "python.exe"
sys.path.insert(0, str(ROOT))
from selfedit.development import design as d
from selfedit.development.run import execute
from selfedit.development.instrument import compile_inputs
from selfedit.development.review import verify_manifest
from selfedit.native import canary
from selfedit.r1.evidence import digest, inventory


def check_source(archive, anchor, root=ROOT):
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != anchor:
            raise ValueError("archive mismatch")
    prefix = "SELF-EDIT_Stage5/"
    with zipfile.ZipFile(archive) as src:
        names = [n for n in src.namelist() if not n.endswith("/")]
        if any(not n.startswith(prefix) for n in names) or len(names) != len(set(names)):
            raise ValueError("unexpected ZIP membership")
        expected = {n[len(prefix):]: hashlib.sha256(src.read(n)).hexdigest() for n in names}
    actual = {e["file"]: e["sha256"] for e in inventory(root)["entries"] if "file" in e}
    if actual != expected:
        raise ValueError("source bytes or membership changed")


def settings():
    if (sys.platform != "win32" or sys.version_info[:3] != (3, 13, 5)
            or Path(sys.executable).resolve() != PYTHON.resolve() or not sys.dont_write_bytecode
            or not sys.flags.isolated or sys.flags.optimize):
        raise RuntimeError("use the reviewed laptop interpreter with -I -B")
    packages = {k: importlib.metadata.version(k) for k in
                ("torch", "transformers", "numpy", "accelerate", "safetensors", "huggingface-hub")}
    if packages != {"torch": "2.10.0+cu128", "transformers": "4.57.6", "numpy": "2.3.5",
                    "accelerate": "1.12.0", "safetensors": "0.8.0", "huggingface-hub": "0.36.0"}:
        raise RuntimeError(f"version drift {packages}")
    return packages


def preflight_tokenizer(snapshot, frozen):
    # Offline tokenizer only: check the existing boundary/length contract before
    # consuming the single-use owner approval or constructing a model.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True,
                                        trust_remote_code=False, use_fast=True)
    for case in frozen["cases"]:
        compile_inputs(tok, case)
    return tok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      TOKENIZERS_PARALLELISM="false")
    check_source(args.archive, args.sha256)
    versions = settings()
    snapshot = (DEV / "cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
                / "snapshots" / d.native.REVISION)
    out = DEV / "evidence" / "SELF-EDIT-Stage5-development24-v1"
    if out.exists():
        raise FileExistsError("Stage 5 already started. Preserve prior evidence and stop.")
    review = input("Independent coordinator approval reference (blank cancels): ").strip()
    d.normalized(review)
    # Existing offline artifact verifier only. No G4B approval, transaction or model load.
    canary._checkpoint(snapshot)
    frozen = d.freeze(snapshot, args.sha256)
    key = digest(frozen)
    tok = preflight_tokenizer(snapshot, frozen)
    print("Offline tokenizer admission: PASS for all 24 cases; no model loaded.", flush=True)
    print("Development only. 24 temporary columns. Rollback after every case. No repair.")
    for c in frozen["cases"]:
        print(f"Layer {c['layer']:02d}  column {c['target']:4d}  scale {c['factor']:4g}  "
              f"seed {c['seed']}  tail foils {c['tails']}  integer {c['integer']}")
    print("Plan SHA-256", key)
    print("Retain the plan digest externally before approving. Maximum 432 calls and 100 MB.")
    operator = input("Owner/operator identity: ").strip()
    ticket = input("New Stage 5 owner authorization reference: ").strip()
    phrase = input(f"Only if explicitly authorized, enter {d.ACTION} {key}\n> ").strip()
    out.parent.mkdir(exist_ok=True)
    release = d.confirm(frozen, out, operator, review, ticket, phrase)
    print("Reserved evidence folder", out, flush=True)
    try:
        import torch
        import numpy as np
        import random
        random.seed(11)
        np.random.seed(12)
        torch.manual_seed(11)
        torch.cuda.set_device(0)
        if (torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4060 Laptop GPU"
                or not torch.cuda.is_bf16_supported(including_emulation=False)):
            raise RuntimeError("unexpected device or BF16 unavailable")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.75, device=0)
        torch.cuda.reset_peak_memory_stats(0)
        env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
               "packages": versions, "device": torch.cuda.get_device_name(0),
               "capability": list(torch.cuda.get_device_capability(0)), "cuda": torch.version.cuda,
               "memory_total": torch.cuda.get_device_properties(0).total_memory,
               "initial_free": torch.cuda.mem_get_info(0)[0], "allocator_fraction": .75,
               "tokenizer": type(tok).__name__, "workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
               "deterministic": torch.are_deterministic_algorithms_enabled(), "seed_torch": 11,
               "seed_numpy": 12, "source_zip": args.sha256, "policy": d.POLICY}
    except BaseException as exc:
        from selfedit.development.run import finish
        finish(out, "aborted", {"phase": "setup", "error": type(exc).__name__,
                                "reason": str(exc)[:1500], "uncompleted": list(range(24))})
        raise
    anchor = execute(frozen, release, snapshot, torch, tok, env,
                     lambda: check_source(args.archive, args.sha256))
    verify_manifest(out, anchor)
    print("DEVELOPMENT ONLY. All 24 records reconstructed. Stop for review.")


if __name__ == "__main__":
    main()
