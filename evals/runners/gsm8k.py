"""Standardized GSM8K / GSM8K-Lite runner."""

from __future__ import annotations

import json
from typing import Any

from evals.backends import ModelBackend
from evals.prepare_benchmarks import EVAL_DIR, MANIFEST_PATH, sha256_file
from evals.scoring import extract_gsm8k_answer, gsm8k_exact_match, summarize_binary_items

SYSTEM_PROMPT = (
    "You are a careful math solver. Solve the word problem step by step and end your "
    "response on the last line with `#### <number>` containing only the final numeric answer."
)


def load_gsm8k_items(preset: str = "lite") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    key = "gsm8k_lite" if preset == "lite" else "gsm8k_test"
    if key not in manifest["benchmarks"]:
        raise FileNotFoundError(
            f"Benchmark '{key}' is not materialized yet. Run: python3 -m evals.prepare_benchmarks --include-full-gsm8k"
        )
    info = manifest["benchmarks"][key]
    path = EVAL_DIR / info["file"]
    actual_sha = sha256_file(path)
    if actual_sha != info["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}: expected {info['sha256']}, got {actual_sha}")
    with path.open("r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return items, {"dataset_key": key, "sha256": actual_sha, "source_revision": info["source_revision"]}


def run_gsm8k(
    backend: ModelBackend,
    *,
    preset: str = "lite",
    limit: int | None = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> dict[str, Any]:
    items, ds_meta = load_gsm8k_items(preset=preset)
    if limit is not None and limit > 0:
        items = items[:limit]

    results: list[dict[str, Any]] = []
    for row in items:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {row['question']}\n\nShow your work briefly, then finish with `#### <number>`.",
            },
        ]
        gen = backend.chat(messages, max_new_tokens=max_new_tokens, temperature=temperature)
        pred = extract_gsm8k_answer(gen.text)
        gold = str(row["answer"]).strip()
        results.append(
            {
                "id": row["id"],
                "gold": gold,
                "predicted": pred,
                "parsed": pred is not None,
                "correct": gsm8k_exact_match(pred, gold),
                "finish_reason": gen.finish_reason,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "elapsed_sec": round(gen.elapsed_sec, 4),
                "response": gen.text,
            }
        )

    return {
        "benchmark": "gsm8k",
        "preset": preset,
        "dataset": ds_meta,
        "summary": summarize_binary_items(results),
        "items": results,
    }
