# Self-Edit

Self-Edit studies one question: can a language model, or an agent working on one, read and change neural network weights directly, without gradient training, and get a measurable, verifiable improvement?

The repository holds two related lines of work, each in its own folder.

## Who works where

| Folder | Owner | What lives there | Research directions |
| --- | --- | --- | --- |
| [`directions/self-edit/`](directions/self-edit/README.md) | Miheer Kulkarni | SELF-EDIT: the `selfedit` package, stage runners, evidence, results and audits. Read-only: published checksums cover its contents. | 1. SELF-EDIT |
| [`evals/weightbench/`](evals/weightbench/README.md) | Tom | WeightBench evaluator, construction harness and compiler, the Qwen3.5 self-edit driver, dated results | 2. Weights from zero, 3. Qwen3.5 direct edits |
| [`evals/eval/`](evals/eval/README.md) | Tom | Frozen GPQA, GSM8K and Terminal-Bench suite. It can score an edit from any direction. | 4. Capability after an edit |
| Repository root | Shared | This README, [`RESEARCH_DIRECTIONS.md`](RESEARCH_DIRECTIONS.md), `.gitignore`, `.gitattributes` | All |

A new research direction gets its own folder under `directions/`, with a README that names its owner. Shared benchmarks go under `evals/`.

[RESEARCH_DIRECTIONS.md](RESEARCH_DIRECTIONS.md) is the shared overview. It covers each direction, how open-ended each task is, and, kept separate, what is established, what limits it and what remains open.

## Research directions

**SELF-EDIT: weight introspection and model-directed editing** ([`directions/self-edit/`](directions/self-edit/README.md), Miheer Kulkarni)

This work asks whether a model can inspect its own weights, find a fault, repair it, and eventually improve itself. It keeps those claims apart: introspection, self-repair, self-improvement and bounded recursive self-improvement (RSI). It builds the measurement and safety tooling that such claims need: read-only weight inspection, reversible CUDA BF16 weight transactions with exact restoration, controlled interventions and pre-registered gates. It records every stage, including the negative results.

Current status, from [`directions/self-edit/RESEARCH_STATUS.md`](directions/self-edit/RESEARCH_STATUS.md): controlled weight modification and restoration have been shown within the tested scope. Independent diagnosis, independent repair, above-original improvement and closed-loop RSI are not established. Stages 7A to 19B are summarised in [`directions/self-edit/docs/Stage7A-19B_Publication.md`](directions/self-edit/docs/Stage7A-19B_Publication.md).

**Benchmarks for weight construction and edits** ([`evals/`](evals/README.md), Tom; shared by all directions)

This work measures weight editing from outside the model. It has two parts:

- [`evals/weightbench/`](evals/weightbench/README.md) is an independent local evaluator for BenchFlow's WeightBench Qwen task. A coding agent writes every tensor of a Qwen3.5-0.8B checkpoint without training. The folder also holds a hillclimbing harness, an analytical weight compiler, a Qwen3.5-0.8B vs 4B self-repair run and dated results.
- [`evals/eval/`](evals/eval/README.md) is a frozen, checksummed capability suite: GPQA-Diamond, GSM8K and Terminal-Bench, all Lite. It runs a model before and after an edit, then counts the items each run gained and lost, as well as the change in the total score.

## Repository layout

```
directions/              one folder per research direction
  self-edit/             Miheer: SELF-EDIT research (formerly the whole of main), unchanged inside
    selfedit/            Python package: inspection, native transactions, interventions, protocols
    tests/               unittest suites (r1, inspection, native, development, diagnostic, comparison, interface)
    stage*.py, scripts/  stage runners as frozen at each research stage
    docs/ results/ evidence/ audits/ reproducibility/ historical/
                         protocols, machine-readable results, raw evidence, audits, environment records
    RELOCATION.md        what moved, how to verify checksums, path caveats
evals/                   Tom: benchmarks shared by all directions
  eval/                  frozen GPQA / GSM8K / Terminal-Bench suite (Python package `eval`)
  weightbench/           WeightBench evaluator, harness, compiler and results
  PROVENANCE.md          source branches and commits for every imported file
RESEARCH_DIRECTIONS.md   shared overview: directions, task open-endedness, results, limits, open questions
```

## Getting started

Clone the repository. Every command below runs from inside `directions/self-edit/` or `evals/`. Nothing runs from the repository root.

### Check the install without a model or GPU

These checks need Python 3.10 or newer and NumPy. They download nothing, and each was run for this layout on Python 3.14 with NumPy 2.4:

```sh
# SELF-EDIT test suites: 107 tests; 13 skip without PyTorch or CUDA
cd directions/self-edit
for suite in tests/*/; do python3 -B -m unittest discover -s "$suite"; done
shasum -a 256 -c reproducibility/PUBLICATION_SHA256SUMS.txt     # 620 OK (or: sha256sum -c ...)

# Eval suite: standard library only
cd ../../evals
python3 -m eval.prepare_benchmarks --verify
python3 -m unittest discover -s eval/tests
python3 -m eval.run_eval --backend mock --benchmarks gpqa,gsm8k,terminal-bench --tb-runner dry-run --limit 5

# WeightBench scoring formula
cd weightbench && python3 -m unittest
```

### Install SELF-EDIT

`directions/self-edit/pyproject.toml` declares the `selfedit` package. It needs `torch>=2.2` and `transformers>=4.44` and Python 3.10 or newer. `directions/self-edit/uv.lock` pins the full set, NumPy included:

```sh
cd directions/self-edit
uv sync                                  # creates directions/self-edit/.venv from uv.lock
# or: python3 -m venv .venv && .venv/bin/pip install -e . numpy
```

The original experiments used Python 3.13.5, PyTorch 2.10.0+cu128, Transformers 4.57.6 and an NVIDIA RTX 4060 Laptop GPU. They are recorded in [`directions/self-edit/reproducibility/`](directions/self-edit/reproducibility/README.md).

**Models.** The default is `Qwen/Qwen2.5-0.5B-Instruct`. Later stages also use `Qwen/Qwen2.5-1.5B-Instruct`. The pinned revisions are `7ae557604adf67be50417f59c2c2f167def9a775` and `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Hugging Face downloads them on first use. In the `selfedit` CLI, `--device auto` chooses Apple MPS when it is available and the CPU otherwise. Pass `--device cuda` to use an NVIDIA GPU. The native BF16 weight transactions (`selfedit/native`, Stage 4 onward) require CUDA.

**Run.** Run these from `directions/self-edit/` with the environment active. `python -m selfedit selftest` checks the harness on a tiny map; it is the same as `run E1`. `python -m selfedit run E2 --model Qwen/Qwen2.5-0.5B-Instruct` plants a scaled column inside a live language model. The other subcommands are `run <E1-E37|all>`, `m3`, `e3e4` and `programme`; they are defined in [`directions/self-edit/selfedit/run.py`](directions/self-edit/selfedit/run.py). Outputs go to `directions/self-edit/runs/`, which git ignores.

### Run the evals

See [`evals/README.md`](evals/README.md) for details. In short:

- **Capability suite.** Use `--backend hf --model <hf-id>`, optionally with `--weights-override edited.safetensors`, or `--backend openai --base-url <server>`. The HF backend needs `torch`, `transformers` 5.x and `safetensors`. Terminal-Bench needs Docker. The examples use `Qwen/Qwen3.5-4B`.
- **WeightBench.** Install `evals/weightbench/requirements.txt` (`torch==2.14.0`, `transformers==5.17.0`, `safetensors==0.8.0`, `pyarrow==23.0.1`). The evaluator needs a CUDA GPU and the public BenchFlow task folder. It scores against `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`.

## Limitations and gaps

- **Not checked here.** The checks above ran on a machine with no PyTorch, GPU, model weights or Docker. Nothing that loads a model, including `python -m selfedit selftest`, was run for this layout.
- **Historical runners.** Most `directions/self-edit/stage*.py` and `directions/self-edit/scripts/stage*/` runners only start at their recorded git commit, or need the original Windows `E:\SELF-EDIT-Dev` layout. That was already true before this reorganisation. See [`directions/self-edit/RELOCATION.md`](directions/self-edit/RELOCATION.md).
- **Machine-specific paths.** `evals/weightbench/run_qwen_self_edit_eval.py` hardcodes big-machine-1 paths. `fast_eval.py` and `hillclimb.py` default to `/tmp`.
- **Run tool-using evals on a disposable machine.** Terminal-Bench and the self-edit driver execute model-written code. [`evals/README.md`](evals/README.md#known-gaps) lists the sandboxing gaps.
- **No shared tooling.** There is no repository-wide environment, CI, lint, format or type-check configuration. `directions/self-edit/pyproject.toml` lists only PyTorch and Transformers. NumPy reaches the environment through the lockfile.
- **Research status.** Results are development-stage research records, not sealed confirmatory or peer-reviewed findings. Third-party material and original evidence may need release authorisation before redistribution; see [`directions/self-edit/README.md`](directions/self-edit/README.md#publication-status).
