"""Unified CLI for running models on frozen light benchmarks (GPQA, GSM8K, Terminal-Bench).

Examples:
  # Local HF model (with optional weight-edited .safetensors overlay)
  python3 -m evals.run_eval --backend hf --model Qwen/Qwen3.5-4B \
      --benchmarks gpqa,gsm8k --preset lite --out evals/results/qwen4b_base.json

  # OpenAI-compatible local server (vLLM / llama.cpp / Ollama)
  python3 -m evals.run_eval --backend openai --base-url http://127.0.0.1:8080/v1 \
      --model qwen3.5-4b --benchmarks gpqa,gsm8k,terminal-bench --preset lite

  # Offline smoke test with mock backend
  python3 -m evals.run_eval --backend mock --benchmarks gpqa,gsm8k,terminal-bench \
      --tb-runner dry-run --limit 5
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

from evals.backends import build_backend
from evals.prepare_benchmarks import MANIFEST_PATH, verify_manifest
from evals.runners.gpqa import run_gpqa
from evals.runners.gsm8k import run_gsm8k
from evals.runners.terminal_bench import run_terminal_bench

VALID_BENCHMARKS = ("gpqa", "gsm8k", "terminal-bench")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standardized SELF-EDIT / WeightBench eval runner.")
    p.add_argument("--backend", choices=("hf", "openai", "mock"), required=True)
    p.add_argument("--model", default="", help="HF repo/path or OpenAI model name.")
    p.add_argument(
        "--benchmarks",
        default="gpqa,gsm8k,terminal-bench",
        help="Comma-separated subset of: gpqa,gsm8k,terminal-bench",
    )
    p.add_argument(
        "--preset",
        choices=("lite", "full"),
        default="lite",
        help="lite = GPQA-Lite(50), GSM8K-Lite(100), TB-Lite(10); full = GPQA-Diamond(198), GSM8K(1319), TB-Lite(10).",
    )
    p.add_argument("--limit", type=int, default=None, help="Optional per-benchmark item cap for fast smoke runs.")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)

    # HF backend options
    p.add_argument("--device", default="auto", help="HF device (auto, cuda, cuda:0, cpu).")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument(
        "--weights-override",
        type=Path,
        default=None,
        help="Optional weight-edited .safetensors file to overlay onto the HF model.",
    )
    p.add_argument("--no-chat-template", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")

    # OpenAI-compatible backend options
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--timeout", type=int, default=180)

    # Terminal-Bench options
    p.add_argument("--tb-runner", choices=("docker", "harbor", "dry-run"), default="docker")
    p.add_argument("--tb-tasks", default="", help="Optional comma-separated Terminal-Bench task IDs.")
    p.add_argument("--tb-max-turns", type=int, default=12)

    # Mock backend option
    p.add_argument("--mock-mode", choices=("constant", "cycle"), default="constant")

    # Output
    p.add_argument("--out", type=Path, default=None, help="Path to write full JSON result artifact.")
    p.add_argument("--verify-only", action="store_true", help="Only verify frozen benchmark SHA-256 manifest.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    checks = verify_manifest()
    if not all(checks.values()):
        print(f"Benchmark manifest verification failed: {checks}", file=sys.stderr)
        return 1
    if args.verify_only:
        print(json.dumps({"manifest_verified": checks}, indent=2))
        return 0

    if args.backend in ("hf", "openai") and not args.model:
        print(f"--model is required for --backend {args.backend}", file=sys.stderr)
        return 2

    selected = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    unknown = [b for b in selected if b not in VALID_BENCHMARKS]
    if unknown:
        print(f"Unknown benchmarks: {unknown}. Valid: {VALID_BENCHMARKS}", file=sys.stderr)
        return 2

    backend = build_backend(args)
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    run_report: dict[str, Any] = {
        "schema": "SELF_EDIT_EVAL_RUN_V1",
        "timestamp_utc": started,
        "preset": args.preset,
        "limit": args.limit,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "manifest_path": str(MANIFEST_PATH.name),
        "model_meta": backend.metadata(),
        "benchmarks": {},
    }

    for bench in selected:
        if bench == "gpqa":
            run_report["benchmarks"]["gpqa"] = run_gpqa(
                backend,
                preset=args.preset,
                limit=args.limit,
                max_new_tokens=max(args.max_new_tokens, 512),
                temperature=args.temperature,
            )
        elif bench == "gsm8k":
            run_report["benchmarks"]["gsm8k"] = run_gsm8k(
                backend,
                preset=args.preset,
                limit=args.limit,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
        elif bench == "terminal-bench":
            tb_ids = [t.strip() for t in args.tb_tasks.split(",") if t.strip()] or None
            run_report["benchmarks"]["terminal-bench"] = run_terminal_bench(
                backend,
                tb_runner=args.tb_runner,
                limit=args.limit,
                task_ids=tb_ids,
                max_turns=args.tb_max_turns,
                max_new_tokens=max(args.max_new_tokens, 768),
                temperature=args.temperature,
            )

    summary_table = {
        name: data.get("summary", {})
        for name, data in run_report["benchmarks"].items()
    }
    run_report["summary"] = summary_table

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(run_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({"model": run_report["model_meta"], "preset": args.preset, "summary": summary_table}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
