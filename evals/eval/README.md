# `eval/` — Standardized Lightweight Benchmark Suite (GPQA, GSM8K, Terminal-Bench)

Deterministic, SHA-256-verified evaluation harness designed to benchmark **base checkpoints**, **weight-edited `.safetensors` checkpoints** (WeightBench / SELF-EDIT), and **OpenAI-compatible model servers** with Paper 1 paired-flip auditing (`+gains / -regressions / churn`).

## Stored Frozen Light Benchmarks (`eval/benchmarks/`)

All datasets are pinned by exact upstream commit SHA and verified against [manifest.json](manifest.json) before every run:

| Benchmark | Stored File | Items | Upstream Source (Pinned Revision) | Notes |
| --- | --- | ---: | --- | --- |
| **GPQA-Diamond-Lite** | `benchmarks/gpqa_diamond_lite.jsonl` | 50 | `fingertap/GPQA-Diamond @ 68be7564` | Seed-42 deterministic slice of GPQA Diamond |
| **GPQA-Diamond (Full)** | `benchmarks/gpqa_diamond.jsonl` | 198 | `fingertap/GPQA-Diamond @ 68be7564` | Complete curated 198-question GPQA Diamond |
| **GSM8K-Lite** | `benchmarks/gsm8k_lite.jsonl` | 100 | `openai/gsm8k @ 740312ad` (`main/test`) | Seed-42 deterministic slice of 1,319 test items |
| **Terminal-Bench-Lite** | `benchmarks/terminal_bench_lite.json` | 10 | `harbor-framework/terminal-bench-2 @ 2fd12b88` | 10 lightweight CLI/Docker tasks (`fix-git`, `git-leak-recovery`, `sanitize-git-repo`, `regex-log`, `log-summary-date-ranges`, `multi-source-data-merger`, `sqlite-db-truncate`, `db-wal-recovery`, `large-scale-text-editing`, `openssl-selfsigned-cert`) |

## Quick Start

Run every command below from the repository's `evals/` directory. The suite is imported as the `eval` package, and the `eval/...` paths are relative to `evals/`.

### 1. Verify frozen benchmark integrity
```bash
python3 -m eval.prepare_benchmarks --verify
```

### 2. Evaluate a HuggingFace model (and compare against weight-edited `.safetensors`)
```bash
# Baseline pretrained model
python3 -m eval.run_eval \
  --backend hf --model Qwen/Qwen3.5-4B \
  --benchmarks gpqa,gsm8k --preset lite \
  --out eval/results/qwen35_4b_base.json

# Weight-edited candidate overlay (exact SHA-256 logged)
python3 -m eval.run_eval \
  --backend hf --model Qwen/Qwen3.5-4B \
  --weights-override path/to/edited_model.safetensors \
  --benchmarks gpqa,gsm8k --preset lite \
  --out eval/results/qwen35_4b_edited.json

# Paper 1 paired-flip audit (+gains, -regressions, churn, ICML LaTeX table)
python3 -m eval.compare_runs \
  eval/results/qwen35_4b_base.json eval/results/qwen35_4b_edited.json --latex
```

### 3. Evaluate via an OpenAI-compatible server (vLLM / llama.cpp / Ollama / API)
```bash
python3 -m eval.run_eval \
  --backend openai --base-url http://127.0.0.1:8080/v1 --model qwen3.5-4b \
  --benchmarks gpqa,gsm8k,terminal-bench --preset lite \
  --tb-runner docker --out eval/results/server_lite.json
```

### 4. Terminal-Bench Lite execution modes
- `--tb-runner docker` (default): fetches pinned task Docker contexts into `eval/benchmarks/terminal_bench_lite_tasks/`, runs a standardized multi-turn `bash` ReAct loop inside each container, runs the official `/tests/test.sh` verifier, and removes containers cleanly.
- `--tb-runner harbor`: delegates to `harbor run -p eval/benchmarks/terminal_bench_lite_tasks ...` when `harbor` is installed.
- `--tb-runner dry-run`: validates manifest & task definitions without launching Docker containers.

### 5. Run tests
```bash
python3 -m unittest discover -s eval/tests -v
```
