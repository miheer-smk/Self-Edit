# evals: benchmarks for weight edits

**Owner:** Tom. These benchmarks are shared: any research direction can use them. They ask two questions: can a model or coding agent build or repair transformer weights directly, and what does an edit do to a model's measured capabilities? See [PROVENANCE.md](PROVENANCE.md) for where each file came from.

| Folder | What it does | Model it uses |
| --- | --- | --- |
| [`eval/`](eval/README.md) | A frozen, SHA-256-checked suite: GPQA-Diamond (Lite and full), GSM8K-Lite and Terminal-Bench-Lite. It scores a base model and a weight-edited copy on the same items. `compare_runs` then counts the items each run gained and lost. | Any Hugging Face causal LM, a `.safetensors` override, or an OpenAI-compatible server. The examples use `Qwen/Qwen3.5-4B`. |
| [`weightbench/`](weightbench/README.md) | An independent local evaluator for BenchFlow's WeightBench Qwen task, where the candidate checkpoint is written without training. It also holds a dev-split hillclimbing harness, an analytical weight compiler, a Qwen3.5 self-edit driver and dated results. | Reference `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`. The self-edit runs also use `Qwen/Qwen3.5-4B`. |

## Run the eval suite

Run these commands from this `evals/` directory. The suite is the Python package `eval`, so `python3 -m eval...` only resolves from here.

The commands below need only Python 3 and its standard library. They download nothing:

```sh
cd evals
python3 -m eval.prepare_benchmarks --verify            # check the four frozen benchmark files
python3 -m unittest discover -s eval/tests -v          # 6 tests
python3 -m eval.run_eval --backend mock \
  --benchmarks gpqa,gsm8k,terminal-bench --tb-runner dry-run --limit 5
```

To score a real model:

- `--backend hf` loads the model with `torch`, `transformers` and `safetensors`. Qwen3.5 needs Transformers 5.x. The suite has no requirements file of its own. The pinned set in [`weightbench/requirements.txt`](weightbench/requirements.txt) covers it. The first run downloads the model from Hugging Face unless it is already cached.
- `--backend openai` only uses the standard library. Point `--base-url` at a running vLLM, llama.cpp or Ollama server.
- Terminal-Bench with `--tb-runner docker` (the default) needs Docker. It also needs network access to fetch the pinned task contexts. `--tb-runner harbor` needs the `harbor` CLI.

[`eval/README.md`](eval/README.md) has full command lines for a base run, an edited run and the paired comparison. Run outputs go to `eval/results/`, which git ignores.

## Run WeightBench

Follow [`weightbench/README.md`](weightbench/README.md) from inside `evals/weightbench/`. The evaluator needs:

- the packages in `requirements.txt`: `torch==2.14.0`, `transformers==5.17.0`, `safetensors==0.8.0` and `pyarrow==23.0.1`;
- a CUDA GPU, because `--device` defaults to `cuda`;
- the public BenchFlow `wbn-qwen-without-hint-v3` task folder, for its `architecture.json`;
- Hugging Face access on the first run. It downloads the reference model and pinned revisions of WikiText-103, TinyStories, BLiMP and LAMBADA. Later runs can set `HF_HUB_OFFLINE=1`.

`write_candidate.sh` also needs Docker, `llama-cli` and a local GGUF writer model. Without the packages above, only the scoring-formula test runs: `python3 -m unittest` (1 test).

## Known gaps

- `weightbench/run_qwen_self_edit_eval.py` hardcodes absolute paths on big-machine-1 (`/home/...`) for the harness, virtual environment, task folder and model snapshots. It will not run elsewhere until those constants are edited.
- `fast_eval.py` and `hillclimb.py` default their caches and outputs to `/tmp`.
- Neither folder has a lockfile, lint, format or type-check configuration, or CI.
- Security: run Terminal-Bench and the self-edit driver only on a disposable machine. The Docker runner in `eval/runners/terminal_bench.py` runs model-written shell commands in containers that keep the default network, capabilities and root user. Its pass check is not tamper-proof: a missing `/logs/verifier/reward.txt` counts as a pass when `test.sh` exits 0, and the agent's container can write that path. `weightbench/run_qwen_self_edit_eval.py` does not check whether the `model.safetensors` written by untrusted code is a symlink before mounting or loading it. These issues come from the imported code and are documented, not fixed, here.
- `weightbench/results/` holds recorded outputs. They were not rerun during this reorganisation.
