"""Targeted G4A acceptance. Never runs a model. A missing GPU or skip is a hold."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import stat
import sys
import unittest
import zipfile

ROOT = Path(__file__).resolve().parent


def check_tree(root, archive, anchor):
    """Validate exact archive membership and bytes before importing project code."""
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != anchor:
            raise ValueError("source ZIP anchor mismatch")
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        prefix = "SELF-EDIT_Stage4/"
        if (len(set(names)) != len(names) or not all(n.startswith(prefix) for n in names)):
            raise ValueError("ambiguous source archive")
        expected = {n[len(prefix):]: hashlib.sha256(z.read(n)).hexdigest() for n in names}
    found = {}

    def visit(path):
        info = path.lstat()
        if (path.is_symlink() or path.is_junction()
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"source link or reparse point {path}")
        if stat.S_ISDIR(info.st_mode):
            for child in path.iterdir():
                visit(child)
        elif stat.S_ISREG(info.st_mode):
            found[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            raise ValueError(f"nonregular source entry {path}")
    visit(root)
    if found != expected:
        raise ValueError("extracted source membership or bytes differ from the reviewed ZIP")
    return len(found)


def targeted():
    sys.path[:0] = [str(ROOT), str(ROOT / "tests/native"), str(ROOT / "tests/r1")]
    import test_cuda
    import test_protocol
    from test_boundaries import InventoryTests
    from test_plan_parity import Parity
    classes = (test_protocol.PublicContract, InventoryTests, Parity, test_cuda.DisposableCUDA)
    groups = [unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes]
    counts = [s.countTestCases() for s in groups]
    if counts != [10, 5, 8, 12]:
        raise RuntimeError(f"incorrect G4A test selection {counts}")
    return unittest.TestSuite(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if sys.flags.optimize or not sys.dont_write_bytecode:
        raise RuntimeError("use python -I -B without optimization")
    if args.output.resolve().is_relative_to(ROOT):
        raise ValueError("evidence must be outside the source")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    count = check_tree(ROOT, args.archive, args.sha256)
    print("Verified source files", count)
    args.output.mkdir(exist_ok=False)
    suite = targeted()
    from selfedit.native.protocol import sources
    from selfedit.r1.evidence import publish
    import torch
    import numpy as np

    if not torch.cuda.is_available():
        raise RuntimeError("HOLD, CUDA unavailable")
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_name(0)
    native = torch.cuda.is_bf16_supported(including_emulation=False)
    versions = {k: importlib.metadata.version(k) for k in
                ("transformers", "safetensors", "accelerate", "huggingface-hub")}
    if (sys.platform != "win32" or sys.version_info[:3] != (3, 13, 5)
            or device != "NVIDIA GeForce RTX 4060 Laptop GPU" or not native
            or str(torch.__version__) != "2.10.0+cu128" or np.__version__ != "2.3.5"
            or versions != {"transformers": "4.57.6", "safetensors": "0.8.0",
                            "accelerate": "1.12.0", "huggingface-hub": "0.36.0"}):
        raise RuntimeError("HOLD, environment differs from reviewed laptop")
    package = sources()
    log = args.output / "unittest.txt"
    with log.open("x", encoding="utf-8") as out, contextlib.redirect_stdout(out):
        print(platform.platform(), sys.version, torch.__version__, np.__version__, device, versions)
        result = unittest.TextTestRunner(stream=out, verbosity=2).run(suite)
    print(log.read_text(encoding="utf-8"))
    if (not result.wasSuccessful() or result.skipped or result.testsRun != 35
            or result.expectedFailures or result.unexpectedSuccesses):
        raise RuntimeError("HOLD, required clean G4A results absent")
    if check_tree(ROOT, args.archive, args.sha256) != count or sources() != package:
        raise RuntimeError("HOLD, source changed")
    receipt = {"gate": "G4A", "status": "PASS", "source": package, "archive": args.sha256,
               "gpu": device, "native_bf16": native, "torch": str(torch.__version__),
               "cuda": torch.version.cuda, "numpy": np.__version__, "versions": versions,
               "python": sys.version, "system": platform.platform(), "total": result.testsRun,
               "cuda_tests": 12, "skipped": 0, "errors": 0, "failures": 0,
               "test_log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    anchor = publish(args.output / "G4A.json", receipt)
    print("PASS G4A only. No model loaded. Stop for review.")
    print("Retain G4A.json SHA-256 separately", anchor)


if __name__ == "__main__":
    main()
