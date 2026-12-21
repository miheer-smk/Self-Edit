"""Content-addressed JSON and a standard-library-only historical inventory CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path
from typing import Any

from . import SCHEMA


def encode(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"),
                       ensure_ascii=True) + "\n").encode("ascii")


def digest(obj: Any) -> str:
    return hashlib.sha256(encode(obj)).hexdigest()


def publish(path: Path, obj: Any) -> str:
    """New paths only. A partial write never receives a digest from this call."""
    blob = encode(obj)
    with path.open("xb") as out:
        out.write(blob)
        out.flush()
        os.fsync(out.fileno())
    path.chmod(0o444)
    return hashlib.sha256(blob).hexdigest()


def read_bound(path: Path, expected: str) -> Any:
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"untrusted or changed bytes in {path.name}")
    obj = json.loads(blob)
    if encode(obj) != blob:
        raise ValueError("noncanonical document")
    return obj


def _regular(path: Path) -> os.stat_result:
    info = path.lstat()
    if (path.is_symlink() or getattr(path, "is_junction", lambda: False)()
            or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))):
        raise ValueError(f"links and special files are not evidence inputs: {path}")
    return info


def inventory(root: Path) -> dict:
    """Hash a quiescent directory tree, including hidden files and empty folders."""
    if not stat.S_ISDIR(_regular(root).st_mode):
        raise ValueError("a directory is required")
    entries = []

    def walk(folder: Path) -> None:
        for path in sorted(folder.iterdir(), key=lambda x: x.name):
            before = _regular(path)
            name = path.relative_to(root).as_posix()
            if stat.S_ISDIR(before.st_mode):
                entries.append({"dir": name})
                walk(path)
                continue
            with path.open("rb") as src:
                sha = hashlib.file_digest(src, "sha256").hexdigest()
            after = _regular(path)
            fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
            if any(getattr(before, f) != getattr(after, f) for f in fields):
                raise ValueError(f"source changed while hashing {name}")
            entries.append({"file": name, "bytes": after.st_size, "sha256": sha})

    walk(root)
    return {"schema": SCHEMA, "kind": "tree", "entries": entries}


def preserve(root: Path, destination: Path) -> str:
    """Make a new verified snapshot. Never write into the original tree."""
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("choose a new destination outside the source")
    manifest = inventory(root)
    destination.mkdir(parents=True, exist_ok=False)
    copy = destination / "files"
    shutil.copytree(root, copy, symlinks=True, copy_function=shutil.copyfile)
    if inventory(copy) != manifest or inventory(root) != manifest:
        raise ValueError("unstable or incomplete snapshot, no manifest issued")
    for row in manifest["entries"]:
        if "file" in row:
            (copy / row["file"]).chmod(0o444)
    return publish(destination / "inventory.json", manifest)


def verify(root: Path, manifest_path: Path, trusted_sha: str) -> None:
    if inventory(root) != read_bound(manifest_path, trusted_sha):
        raise ValueError("tree differs from the anchored inventory")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="mode", required=True)
    save = subs.add_parser("preserve")
    save.add_argument("source", type=Path)
    save.add_argument("destination", type=Path)
    check = subs.add_parser("verify")
    check.add_argument("tree", type=Path)
    check.add_argument("inventory", type=Path)
    check.add_argument("sha256")
    args = cli.parse_args()
    if args.mode == "preserve":
        print(preserve(args.source, args.destination))
    else:
        verify(args.tree, args.inventory, args.sha256)
        print("VERIFIED")


if __name__ == "__main__":
    main()
