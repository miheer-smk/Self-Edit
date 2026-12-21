"""Download, freeze, and verify pinned light benchmarks for the evals/ suite.

Sources (all public, ungated, pinned by exact revision SHA):
  - GPQA Diamond (198) & GPQA-Diamond-Lite (50, seed=42):
      fingertap/GPQA-Diamond @ 68be7564497676e07a77a042fdb587deb88c51c3
  - GSM8K-Lite (100, seed=42) & optional full GSM8K (1,319):
      openai/gsm8k @ 740312add88f781978c0658806c59bc2815b9866
  - Terminal-Bench-Lite (10 curated lightweight tasks):
      harbor-framework/terminal-bench-2 @ 2fd12b88aafdd04a52c298e3940bcb189f9766d6
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = EVAL_DIR / "benchmarks"
MANIFEST_PATH = EVAL_DIR / "manifest.json"

GPQA_REPO = "fingertap/GPQA-Diamond"
GPQA_REV = "68be7564497676e07a77a042fdb587deb88c51c3"
GPQA_FILE = "test/gpqa_diamond.parquet"

GSM8K_REPO = "openai/gsm8k"
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_FILE = "main/test-00000-of-00001.parquet"

TB2_REPO = "harbor-framework/terminal-bench-2"
TB2_REV = "2fd12b88aafdd04a52c298e3940bcb189f9766d6"

TB_LITE_TASKS: list[dict[str, Any]] = [
    {"id": "fix-git", "difficulty": "easy", "category": "software-engineering", "timeout_sec": 300},
    {"id": "git-leak-recovery", "difficulty": "medium", "category": "software-engineering", "timeout_sec": 300},
    {"id": "sanitize-git-repo", "difficulty": "medium", "category": "security", "timeout_sec": 300},
    {"id": "regex-log", "difficulty": "medium", "category": "data-processing", "timeout_sec": 300},
    {"id": "log-summary-date-ranges", "difficulty": "medium", "category": "data-processing", "timeout_sec": 300},
    {"id": "multi-source-data-merger", "difficulty": "medium", "category": "data-processing", "timeout_sec": 420},
    {"id": "sqlite-db-truncate", "difficulty": "medium", "category": "debugging", "timeout_sec": 300},
    {"id": "db-wal-recovery", "difficulty": "medium", "category": "file-operations", "timeout_sec": 300},
    {"id": "large-scale-text-editing", "difficulty": "medium", "category": "file-operations", "timeout_sec": 300},
    {"id": "openssl-selfsigned-cert", "difficulty": "medium", "category": "security", "timeout_sec": 300},
]

SEED = 42
GPQA_LITE_COUNT = 50
GSM8K_LITE_COUNT = 100


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "self-edit-eval/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _read_parquet_bytes(data: bytes) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(data))
    return table.to_pylist()


def _fetch_hf_dataset_server_rows(repo: str, config: str, split: str) -> list[dict[str, Any]]:
    """Pure-stdlib fallback via HuggingFace datasets-server rows API when pyarrow is unavailable."""
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while True:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={repo}&config={config}&split={split}&offset={offset}&length={page_size}"
        )
        payload = json.loads(_http_get(url, timeout=30).decode("utf-8"))
        batch = payload.get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        total = int(payload.get("num_rows_total", len(rows)))
        offset += len(batch)
        if offset >= total:
            break
    return rows


def _fetch_hf_parquet_rows(
    repo: str,
    revision: str,
    filepath: str,
    *,
    config: str = "default",
    split: str = "test",
) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filepath}"
    try:
        return _read_parquet_bytes(_http_get(url, timeout=60))
    except ImportError:
        return _fetch_hf_dataset_server_rows(repo, config, split)


def _extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if not m:
        raise ValueError(f"Could not find #### gold answer in GSM8K row: {answer_text[:80]}")
    return m.group(1).strip().replace(",", "")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def prepare_gpqa() -> dict[str, Any]:
    raw_rows = _fetch_hf_parquet_rows(GPQA_REPO, GPQA_REV, GPQA_FILE)
    full_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        ans = str(r["answer"]).strip().upper()
        if ans not in {"A", "B", "C", "D"}:
            raise ValueError(f"Unexpected GPQA answer at row {idx}: {ans!r}")
        full_rows.append(
            {
                "id": f"gpqa_diamond_{idx:03d}",
                "index": idx,
                "question": str(r["question"]).strip(),
                "answer": ans,
            }
        )

    rng = random.Random(SEED)
    picked_indices = sorted(rng.sample(range(len(full_rows)), GPQA_LITE_COUNT))
    lite_rows = [full_rows[i] for i in picked_indices]

    full_path = BENCHMARKS_DIR / "gpqa_diamond.jsonl"
    lite_path = BENCHMARKS_DIR / "gpqa_diamond_lite.jsonl"
    _write_jsonl(full_path, full_rows)
    _write_jsonl(lite_path, lite_rows)

    return {
        "gpqa_diamond": {
            "file": "benchmarks/gpqa_diamond.jsonl",
            "count": len(full_rows),
            "sha256": sha256_file(full_path),
            "source_repo": GPQA_REPO,
            "source_revision": GPQA_REV,
            "source_file": GPQA_FILE,
        },
        "gpqa_diamond_lite": {
            "file": "benchmarks/gpqa_diamond_lite.jsonl",
            "count": len(lite_rows),
            "seed": SEED,
            "sha256": sha256_file(lite_path),
            "source_repo": GPQA_REPO,
            "source_revision": GPQA_REV,
            "source_file": GPQA_FILE,
        },
    }


def prepare_gsm8k(include_full: bool = False) -> dict[str, Any]:
    raw_rows = _fetch_hf_parquet_rows(GSM8K_REPO, GSM8K_REV, GSM8K_FILE, config="main", split="test")
    all_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        ans_full = str(r["answer"]).strip()
        all_rows.append(
            {
                "id": f"gsm8k_test_{idx:04d}",
                "index": idx,
                "question": str(r["question"]).strip(),
                "answer": _extract_gsm8k_gold(ans_full),
                "solution": ans_full,
            }
        )

    rng = random.Random(SEED)
    picked_indices = sorted(rng.sample(range(len(all_rows)), GSM8K_LITE_COUNT))
    lite_rows = [all_rows[i] for i in picked_indices]

    lite_path = BENCHMARKS_DIR / "gsm8k_lite.jsonl"
    _write_jsonl(lite_path, lite_rows)
    meta: dict[str, Any] = {
        "gsm8k_lite": {
            "file": "benchmarks/gsm8k_lite.jsonl",
            "count": len(lite_rows),
            "total_upstream": len(all_rows),
            "seed": SEED,
            "sha256": sha256_file(lite_path),
            "source_repo": GSM8K_REPO,
            "source_revision": GSM8K_REV,
            "source_file": GSM8K_FILE,
        }
    }
    if include_full:
        full_path = BENCHMARKS_DIR / "gsm8k_test.jsonl"
        _write_jsonl(full_path, all_rows)
        meta["gsm8k_test"] = {
            "file": "benchmarks/gsm8k_test.jsonl",
            "count": len(all_rows),
            "sha256": sha256_file(full_path),
            "source_repo": GSM8K_REPO,
            "source_revision": GSM8K_REV,
            "source_file": GSM8K_FILE,
        }
    return meta


def prepare_terminal_bench_metadata() -> dict[str, Any]:
    tasks_out: list[dict[str, Any]] = []
    for spec in TB_LITE_TASKS:
        tid = spec["id"]
        base = f"https://raw.githubusercontent.com/{TB2_REPO}/{TB2_REV}/{tid}"
        instruction = _http_get(f"{base}/instruction.md", timeout=20).decode("utf-8").strip()
        task_toml = _http_get(f"{base}/task.toml", timeout=20).decode("utf-8").strip()
        dockerfile = _http_get(f"{base}/environment/Dockerfile", timeout=20).decode("utf-8").strip()
        tasks_out.append(
            {
                **spec,
                "repo": TB2_REPO,
                "revision": TB2_REV,
                "instruction": instruction,
                "instruction_sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
                "dockerfile_preview": dockerfile,
                "task_toml": task_toml,
            }
        )

    tb_path = BENCHMARKS_DIR / "terminal_bench_lite.json"
    tb_path.parent.mkdir(parents=True, exist_ok=True)
    tb_path.write_text(
        json.dumps(
            {
                "name": "terminal-bench-lite",
                "source_repo": TB2_REPO,
                "source_revision": TB2_REV,
                "count": len(tasks_out),
                "tasks": tasks_out,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "terminal_bench_lite": {
            "file": "benchmarks/terminal_bench_lite.json",
            "count": len(tasks_out),
            "sha256": sha256_file(tb_path),
            "source_repo": TB2_REPO,
            "source_revision": TB2_REV,
            "task_ids": [t["id"] for t in tasks_out],
        }
    }


def fetch_terminal_bench_task_dirs(dest_dir: Path | None = None, task_ids: list[str] | None = None) -> Path:
    """Download the pinned Terminal-Bench 2.0 tarball and extract only selected light task directories."""
    target = dest_dir or (BENCHMARKS_DIR / "terminal_bench_lite_tasks")
    target.mkdir(parents=True, exist_ok=True)
    wanted = set(task_ids or [t["id"] for t in TB_LITE_TASKS])
    missing = [tid for tid in wanted if not (target / tid / "environment" / "Dockerfile").exists()]
    if not missing:
        return target

    tarball_url = f"https://codeload.github.com/{TB2_REPO}/tar.gz/{TB2_REV}"
    raw_tar = _http_get(tarball_url, timeout=90)
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:gz") as tf:
        for member in tf.getmembers():
            parts = Path(member.name).parts
            if len(parts) < 2:
                continue
            task_name = parts[1]
            if task_name not in wanted:
                continue
            rel = Path(*parts[1:])
            out_path = (target / rel).resolve()
            if not str(out_path).startswith(str(target.resolve())):
                raise ValueError(f"Blocked unsafe tar path: {member.name}")
            if member.isdir():
                out_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is not None:
                    out_path.write_bytes(extracted.read())
                    out_path.chmod(member.mode & 0o777)
    return target


def verify_manifest() -> dict[str, bool]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    results: dict[str, bool] = {}
    for key, info in manifest["benchmarks"].items():
        path = EVAL_DIR / info["file"]
        results[key] = path.exists() and sha256_file(path) == info["sha256"]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify stored benchmark SHA-256 digests.")
    parser.add_argument("--include-full-gsm8k", action="store_true", help="Also materialize full 1,319-item GSM8K test.")
    parser.add_argument(
        "--fetch-tb-tasks",
        action="store_true",
        help="Also download pinned Terminal-Bench 2.0 Docker/test directories into evals/benchmarks/terminal_bench_lite_tasks/.",
    )
    args = parser.parse_args()

    if args.verify:
        checks = verify_manifest()
        print(json.dumps(checks, indent=2))
        if not all(checks.values()):
            raise SystemExit(1)
        return

    benchmarks: dict[str, Any] = {}
    benchmarks.update(prepare_gpqa())
    benchmarks.update(prepare_gsm8k(include_full=args.include_full_gsm8k))
    benchmarks.update(prepare_terminal_bench_metadata())

    manifest = {
        "schema": "SELF_EDIT_EVAL_MANIFEST_V1",
        "seed": SEED,
        "benchmarks": benchmarks,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(benchmarks)} frozen benchmark files.")

    if args.fetch_tb_tasks:
        dest = fetch_terminal_bench_task_dirs()
        print(f"Extracted Terminal-Bench Lite task directories to {dest}")


if __name__ == "__main__":
    main()
