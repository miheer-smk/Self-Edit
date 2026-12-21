"""Standardized GPQA-Diamond / GPQA-Diamond-Lite runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.backends import ModelBackend
from evals.prepare_benchmarks import BENCHMARKS_DIR, EVAL_DIR, MANIFEST_PATH, sha256_file
from evals.scoring import extract_gpqa_answer, summarize_binary_items

SYSTEM_PROMPT = (
    "You are an expert scientist solving graduate-level multiple-choice questions. "
    "Reason carefully and concisely, then conclude on the final line with exactly: "
    "Final Answer: <LETTER> where <LETTER> is A, B, C, or D."
)


def load_gpqa_items(preset: str = "lite") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    key = "gpqa_diamond_lite" if preset == "lite" else "gpqa_diamond"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    info = manifest["benchmarks"][key]
    path = EVAL_DIR / info["file"]
    actual_sha = sha256_file(path)
    if actual_sha != info["sha256"]:
        raise ValueError(f"Checksum mismatch for {path}: expected {info['sha256']}, got {actual_sha}")
    with path.open("r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return items, {"dataset_key": key, "sha256": actual_sha, "source_revision": info["source_revision"]}


def run_gpqa(
    backend: ModelBackend,
    *,
    preset: str = "lite",
    limit: int | None = None,
    max_new_tokens: int = 768,
    temperature: float = 0.0,
) -> dict[str, Any]:
    items, ds_meta = load_gpqa_items(preset=preset)
    if limit is not None and limit > 0:
        items = items[:limit]

    results: list[dict[str, Any]] = []
    for row in items:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{row['question']}\n\n"
                    "Choose the single best option (A, B, C, or D) and end with `Final Answer: <LETTER>`."
                ),
            },
        ]
        gen = backend.chat(messages, max_new_tokens=max_new_tokens, temperature=temperature)
        pred = extract_gpqa_answer(gen.text)
        gold = row["answer"].strip().upper()
        results.append(
            {
                "id": row["id"],
                "gold": gold,
                "predicted": pred,
                "parsed": pred is not None,
                "correct": pred == gold,
                "finish_reason": gen.finish_reason,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "elapsed_sec": round(gen.elapsed_sec, 4),
                "response": gen.text,
            }
        )

    return {
        "benchmark": "gpqa",
        "preset": preset,
        "dataset": ds_meta,
        "summary": summarize_binary_items(results),
        "items": results,
    }
