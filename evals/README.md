# evals: benchmarks and how to run them

**Owner:** Tom. Any research direction can use these benchmarks to score a model before and after a weight edit. See [PROVENANCE.md](PROVENANCE.md) for where each file came from.

## Benchmarks

| Benchmark | Items | Source (pinned revision) | What it measures |
| --- | ---: | --- | --- |
| GPQA-Diamond-Lite | 50 | `fingertap/GPQA-Diamond @ 68be7564`, seed-42 slice | Graduate-level multiple choice |
| GPQA-Diamond (full) | 198 | `fingertap/GPQA-Diamond @ 68be7564` | The full Diamond set |
| GSM8K-Lite | 100 | `openai/gsm8k @ 740312ad` (`main/test`), seed-42 slice of 1,319 | Grade-school maths, exact match |
| Terminal-Bench-Lite | 10 tasks | `harbor-framework/terminal-bench-2 @ 2fd12b88` | Shell tasks in Docker: `fix-git`, `git-leak-recovery`, `sanitize-git-repo`, `regex-log`, `log-summary-date-ranges`, `multi-source-data-merger`, `sqlite-db-truncate`, `db-wal-recovery`, `large-scale-text-editing`, `openssl-selfsigned-cert` |
| [WeightBench](weightbench/README.md) (Qwen task) | Held out: 32 + 32 texts, 268 BLiMP pairs, 64 LAMBADA items | BenchFlow `wbn-qwen-without-hint-v3`; reference `Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17` | A checkpoint written without training: bits per byte on WikiText-103 and TinyStories, BLiMP, LAMBADA |

**Related, outside this repo:** [weightbench-community](https://github.com/C-K-Loan/weightbench-community) collects, checks and shows community runs of the other WeightBench, the 21 small-network tasks from [arXiv 2611.18553](https://arxiv.org/abs/2611.18553). It is not the BenchFlow Qwen task in the table above.

The GPQA, GSM8K and Terminal-Bench files live in [`benchmarks/`](benchmarks/). Every run checks them against the SHA-256 hashes in [`manifest.json`](manifest.json). The runner code is the Python package `evals` in this folder: `run_eval.py`, `compare_runs.py`, `backends.py`, `scoring.py` and `runners/`.

## Run GPQA, GSM8K and Terminal-Bench

Run every command from the repository root.

These need only Python 3 and its standard library, and download nothing:

```sh
python3 -m evals.prepare_benchmarks --verify            # check the four frozen benchmark files
python3 -m unittest evals.tests.test_eval_suite         # 6 tests
python3 -m evals.run_eval --backend mock \
  --benchmarks gpqa,gsm8k,terminal-bench --tb-runner dry-run --limit 5
```

Score a Hugging Face model, then the same model with edited weights, then compare the two runs item by item:

```sh
python3 -m evals.run_eval --backend hf --model Qwen/Qwen3.5-4B \
  --benchmarks gpqa,gsm8k --preset lite --out evals/results/qwen35_4b_base.json

python3 -m evals.run_eval --backend hf --model Qwen/Qwen3.5-4B \
  --weights-override path/to/edited_model.safetensors \
  --benchmarks gpqa,gsm8k --preset lite --out evals/results/qwen35_4b_edited.json

python3 -m evals.compare_runs \
  evals/results/qwen35_4b_base.json evals/results/qwen35_4b_edited.json --latex
```

`compare_runs` counts the items each run gained and lost, and the change in the total score. `--latex` also prints a table.

Score a model behind an OpenAI-compatible server, such as vLLM, llama.cpp or Ollama:

```sh
python3 -m evals.run_eval --backend openai --base-url http://127.0.0.1:8080/v1 --model qwen3.5-4b \
  --benchmarks gpqa,gsm8k,terminal-bench --preset lite --tb-runner docker --out evals/results/server_lite.json
```

What each option needs:

- `--backend hf` loads the model with `torch`, `transformers` and `safetensors`. Qwen3.5 needs Transformers 5.x. There is no requirements file for this suite; the pinned set in [`weightbench/requirements.txt`](weightbench/requirements.txt) covers it. The first run downloads the model unless it is already cached.
- `--backend openai` uses only the standard library.
- `--tb-runner docker`, the default, needs Docker and network access. It fetches the pinned task contexts into `evals/benchmarks/terminal_bench_lite_tasks/`, runs a multi-turn `bash` loop in each container, then runs the task's `/tests/test.sh` verifier.
- `--tb-runner harbor` hands the tasks to the `harbor` CLI, which must be installed.
- `--tb-runner dry-run` checks the manifest and task definitions without starting containers.

Run outputs go to `evals/results/`, which git ignores.

## Run WeightBench

Follow [`weightbench/README.md`](weightbench/README.md), from inside `evals/weightbench/`. The evaluator needs:

- the packages in `weightbench/requirements.txt`: `torch==2.14.0`, `transformers==5.17.0`, `safetensors==0.8.0` and `pyarrow==23.0.1`;
- a CUDA GPU, because `--device` defaults to `cuda`;
- the public BenchFlow `wbn-qwen-without-hint-v3` task folder, for its `architecture.json`;
- Hugging Face access on the first run. It downloads the reference model and pinned revisions of WikiText-103, TinyStories, BLiMP and LAMBADA. Later runs can set `HF_HUB_OFFLINE=1`.

Without those packages, only the scoring-formula test runs: `cd evals/weightbench && python3 -m unittest` (1 test).

The `weightbench/` folder also holds the tools and results of earlier runs:

- `write_candidate.sh`, which needs Docker, `llama-cli` and a local GGUF writer model;
- a dev-split hillclimbing harness: `fast_eval.py`, `hillclimb.py`, `export_construct.py` and `weight_compiler.py`;
- the Qwen3.5 self-edit driver, `run_qwen_self_edit_eval.py`;
- dated results in [`weightbench/results/`](weightbench/results/).

## Known gaps

- `weightbench/run_qwen_self_edit_eval.py` hardcodes absolute paths on big-machine-1 (`/home/...`) for the harness, virtual environment, task folder and model snapshots. It will not run elsewhere until those constants are edited.
- `fast_eval.py` and `hillclimb.py` default their caches and outputs to `/tmp`.
- There is no lockfile, lint, format or type-check configuration, and no CI.
- Security: run Terminal-Bench and the self-edit driver only on a disposable machine. The Docker runner in `runners/terminal_bench.py` runs model-written shell commands in containers that keep the default network, capabilities and root user. Its pass check is not tamper-proof: a missing `/logs/verifier/reward.txt` counts as a pass when `test.sh` exits 0, and the agent's container can write that path. `weightbench/run_qwen_self_edit_eval.py` does not check whether the `model.safetensors` written by untrusted code is a symlink before mounting or loading it. These issues come from the imported code and are documented, not fixed, here.
- `weightbench/results/` holds recorded outputs. They were not rerun during this reorganisation.
