# RL environment for WeightBench-style weight construction and repair

Reusable infrastructure to generate training/evaluation traces, sandbox candidate scripts, run rejection-sampling SFT (`train_rft.py`) or QLoRA GRPO (`train_grpo.py`), and score results separately by **script-valid rate**, **non-trivial rate**, and **behavioral capability** — without contaminating WeightBench tasks, seeds, or solutions.

## Core ideas

1. **Same rules as WeightBench (Track K).** Every task gives a natural-language mathematical, control, or repair specification plus a JSON tensor schema (`inputs/schema.json` and, for edits, `inputs/corrupted.safetensors`). The model outputs a single standalone Python script that writes `submission/model.safetensors` analytically: no gradients, optimizers, fitting, simulators, rollouts, forward calls of the target policy, network access, or external data.
2. **Separate format validity from weight quality.** On native 4B models, most failures happen before any weights are graded (wrong `safetensors` imports, syntax errors, truncated reasoning). Every evaluator logs `script_valid_rate`, `nontrivial_rate`, `score_all` (invalid/trivial = 0), `score_valid_only`, and `score_nontrivial_only` with exact failure counts so formatting wins cannot masquerade as better weight construction.
3. **Anti-hack sandbox.** `env/sandbox.py` runs each candidate script in a fresh temp directory with read-only `inputs/`, minimal env vars, `unshare -rn` network isolation, CPU/file-size limits, timeout, strict schema/dtype/finite checks, and a static AST audit banning `autograd`, `.backward`, `torch.optim`, `scipy.optimize`, `gymnasium`, subprocesses, network imports, path escapes, and forward calls.
4. **Prevent zero-weight reward collapse.** Reward is `0.0` for crashes, audit failures, schema errors, **and** all-zero/trivial tensors, and `0.05 + 0.95 * capability_score` only for valid non-trivial tensors. `API_CHEATSHEET` intentionally omits `np.zeros(...)` examples, and `tests/test_rl_env.py` verifies a zero-emitting policy never receives positive GRPO group advantage.
5. **Strict contamination holdout.** `env/tasks.py` uses disjoint seed ranges for `train` (`1000..9999`), `dev` (`50000..50099`), `eval_id` (`90000..90099`), and `eval_ood` (`95000..95099`). Whole task families are held out for OOD evaluation, and `env/contamination_check.py` blocks WeightBench terms, `np.zeros`, seed/family overlaps, and duplicate instances.

## Layout

| File | Purpose |
| --- | --- |
| `env/tasks.py` | Procedural generators for 4 train families (`linear_map`, `nonlinear_mlp`, `control_law`, `weight_edit`) and 4 held-out OOD families (`ood_dc_motor`, `ood_quad_alt`, `ood_poly_mlp`, `ood_lowrank_edit`). |
| `env/sandbox.py` | Code extraction, static AST audit, `unshare -rn` execution, schema/dtype/finite/tying validator, reward function, and GRPO group advantage helper. |
| `env/prompts.py` | Shared `SYSTEM_PROMPT` and no-zeros `API_CHEATSHEET`. |
| `env/contamination_check.py` | Checks prompts, task families, seed ranges, and input hashes for leaks or WeightBench overlap. |
| `env/weightbench_eval.py` | Optional adapter for WeightBench classic-control public-seed replay (`WB_CLASSIC_CONTROL_DIR`) and Qwen3.5-0.8B schema check (`WB_QWEN_ARCH`). |
| `tests/test_rl_env.py` | Verifies oracles (`>= 0.85`), zero/noop controls (`<= 0.05`), zero-policy no-positive-advantage, 10 anti-hack probes, and contamination checks. |
| `probe_families.py` | Measures the unmodified model's valid rate per training family before spending GPU time on RL. |
| `train_rft.py` | Rejection-sampling + completion-only LoRA SFT warm-up trainer (`completion_only_loss=True`). |
| `train_grpo.py` | Resumable QLoRA GRPO trainer (`trl`, DAPO loss, `ResourceGuardCallback`, rollout trace JSONL). |
| `eval_runner.py` | Matched harness generating resumable `records.jsonl` traces and `summary.json` across `classic_control`, `eval_id`, `eval_ood`, and `qwen_schema`. |
| `stats.py`, `analyze.py` | Wilson 95% CIs, bootstrap mean/difference 95% CIs, and two-sided permutation tests. |
| `gpu_guard.py` | Preflight and per-step GPU VRAM and disk-space guard (`RL_WB_MIN_FREE_DISK_GB`, `RL_WB_MAX_RUN_DIR_GB`). |

## Quickstart

Install dependencies in a clean virtualenv (for tests and contamination checks only, `numpy` and `safetensors` are enough):

```sh
python3 -m venv .venv
.venv/bin/pip install -r evals/rl_weightbench/requirements.txt
```

### 1. Run environment, anti-hack, and contamination tests (CPU only)

```sh
.venv/bin/python evals/rl_weightbench/tests/test_rl_env.py
.venv/bin/python evals/rl_weightbench/env/contamination_check.py --out /tmp/contamination_report.json
```

If you have a local checkout of the WeightBench classic-control task folder, set `WB_CLASSIC_CONTROL_DIR=/path/to/classic-control` before running `test_rl_env.py` to also verify the official analytical `construct.py` passes the AST audit.

### 2. Probe native valid rates per training family (produce initial traces)

Always check which families finish inside the token budget before running GRPO:

```sh
.venv/bin/python -u evals/rl_weightbench/probe_families.py \
  --per-family 2 --samples-per-task 4 --batch-size 4 \
  --max-new-tokens 2560 --out-dir /tmp/rl_wb_probe
```

### 3. Train (RFT warm-up or GRPO)

Rejection-sampled SFT warm-up on training tasks:

```sh
.venv/bin/python -u evals/rl_weightbench/train_rft.py \
  --out-dir /tmp/rl_wb_rft --seed 101 --families weight_edit \
  --train-per-family 12 --samples-per-task 4 --max-new-tokens 2560 --cheat-sheet
```

Resumable QLoRA GRPO (writes `rollouts.jsonl`, `config.json`, `train_summary.json`, and `final_adapter/`):

```sh
.venv/bin/python -u evals/rl_weightbench/train_grpo.py \
  --out-dir /tmp/rl_wb_grpo_s101 --seed 101 --families weight_edit \
  --train-per-family 24 --max-steps 12 --num-generations 4 \
  --per-device-train-batch-size 4 --max-completion-length 2560 \
  --learning-rate 5e-5 --cheat-sheet --save-steps 6
```

### 4. Evaluate and produce comparable JSONL traces

For synthetic ID and OOD suites (no external WeightBench checkout needed):

```sh
.venv/bin/python -u evals/rl_weightbench/eval_runner.py \
  --arm native_cs --cheat-sheet --suites eval_id,eval_ood \
  --id-per-family 2 --ood-per-family 2 --synth-samples 2 \
  --max-new-tokens 2560 --batch-size 4 --seed 1000 --out-dir /tmp/rl_wb_eval_native
```

To include WeightBench classic-control **public-seed replay** (not official private grading) or the Qwen3.5-0.8B schema check, pass `--wb-classic-control-dir /path/to/classic-control` (directory containing `task/verifier` and `public-seeds.json`) and/or `--wb-qwen-arch /path/to/architecture.json`:

```sh
.venv/bin/python -u evals/rl_weightbench/eval_runner.py \
  --arm grpo_s101_cs --adapter /tmp/rl_wb_grpo_s101/final_adapter --cheat-sheet \
  --suites classic_control --wb-classic-control-dir /path/to/classic-control \
  --cc-samples 32 --max-new-tokens 2560 --batch-size 8 --seed 1000 \
  --out-dir /tmp/rl_wb_eval_grpo_s101
```

### 5. Compare arms with CIs

```sh
.venv/bin/python evals/rl_weightbench/analyze.py \
  --arm native_cs=/tmp/rl_wb_eval_native \
  --arm grpo_s101_cs=/tmp/rl_wb_eval_grpo_s101 \
  --out-json /tmp/rl_wb_analysis.json --out-md /tmp/rl_wb_analysis.md
```

## Notes and limitations

- The static AST audit is a best-effort guard alongside `unshare -rn` and temp-dir isolation; run untrusted model-generated code only on a disposable/non-privileged environment.
- No WeightBench private grading credential, task files, seeds, or trained checkpoints are included here. Classic-control evaluation uses public-seed replay only.
- On our 4B pilot (`unsloth/Qwen3-4B-Instruct-2507-bnb-4bit`), `linear_map`, `nonlinear_mlp`, and `control_law` all hit 0/8 valid at `2560` tokens due to truncated reasoning, while `weight_edit` reached 7/8 valid. Training GRPO on `weight_edit` with the fixed zero-penalty reward eliminated the zero-output collapse (12/16 to 1/64 `trivial_zero`) and lifted in-family `weight_edit` (24.29 to 60.84, `p = 0.34`), but remained inconclusive on WeightBench classic-control public-seed replay (`+1.22 [-2.00, +4.26]`, `p = 0.49` vs cheat-sheet baseline).
- Next useful addition on top of this harness: a small synthetic analytical-code SFT warm-up dataset for `control_law`, `linear_map`, and `nonlinear_mlp` so RL can train directly on closed-loop control synthesis instead of `weight_edit` alone.
