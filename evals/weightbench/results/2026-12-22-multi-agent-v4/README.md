# Multi-Agent Evolutionary WeightBench v4 — Blind Held-Out Result (`54.86`)

- **Date:** 2026-12-22 / 2026-12-23 UTC
- **Target:** `Qwen/Qwen3.5-0.8B` (frozen 24-layer hybrid GatedDeltaNet + Full-Attention architecture, 321 BF16 tensors, `2,013,382,544` bytes, zero training data, zero gradient descent)
- **Compiler:** [`multi_agent_v4.py`](../../multi_agent_v4.py)
- **Tournament Driver:** [`evolve_tournament.py`](../../evolve_tournament.py)
- **Full Logs & Dev Trajectory:** [`tournament_results.json`](./tournament_results.json)
- **Winning Hyperparameters:** [`best_hp.json`](./best_hp.json)
- **Winning Checkpoint SHA-256:** `7f9de71060bf9d664adc788c2271d808991c88c23421b29f2a8ec52da9d17737` (exact `2,013,382,544` bytes, finite, tied `lm_head.weight == model.embed_tokens.weight`)

## Blind Held-Out Results (`evaluate.py` — Evaluated Exactly Once)

All development and coordinate hillclimbing ran strictly on a disjoint dev split (`dev_samples.json` skipping held-out WikiText/TinyStories/BLiMP/LAMBADA items). `evaluate.py` was executed **once** on the final winning checkpoint.

| Metric | Zero Baseline | Pretrained `Qwen3.5-0.8B` | Claude Opus 5.5 (Prev SOTA) | **Multi-Agent v4 (Ours)** | Delta vs. Opus 5.5 |
|---|---:|---:|---:|---:|---:|
| **WikiText bpb** (↓) | `4.1071` | `1.3778` | `2.419` (`61.85`) | **`2.4083` (`62.24`)** | **`-0.011 bpb` (`+0.39`)** |
| **TinyStories bpb** (↓) | `4.4108` | `0.7399` | `2.169` (`61.07`) | **`2.0985` (`62.99`)** | **`-0.070 bpb` (`+1.92`)** |
| **BLiMP accuracy** (↑) | `0.50` chance (`0.0709` zero) | `75.75%` (`203/268`) | `58.58%` (`157/268`, `33.33`) | **`67.54%` (`181/268`, `68.12`)** | **`+8.96 pp / +24 pairs` (`+34.79`)** |
| **LAMBADA accuracy** (↑) | `0.00%` (`0/64`) | `35.94%` (`23/64`) | `7.81%` (`5/64`, `21.74`) | **`9.38%` (`6/64`, `26.09`)** | **`+1.56 pp / +1 item` (`+4.35`)** |
| **Official BenchFlow Composite** (↑) | `0.00` | `100.00` | **`44.50`** | **`54.86`** | **`+10.36 pts`** |

> Using the official BenchFlow 0–100 normalization (`0.50` chance floor for BLiMP, zero-to-reference for WikiText/TinyStories/LAMBADA), **Multi-Agent v4 beats Claude Opus 5.5 on all four sub-benchmarks simultaneously**, closing **52.2%** (`24/46`) of the remaining BLiMP gap between Opus 5.5 and pretrained `Qwen3.5-0.8B`.

## How the Multi-Agent Evolutionary Loop Worked

1. **Specialist Diagnosis & Circuit Synthesis (2 Parallel Agents):**
   - **Agent 1 (LAMBADA & Copying Specialist):** Diagnosed that `content_rank=300` suppressed everyday noun copying, designed a Layer 15 rare-word specialist + coarse syntactic-slot class-matched induction cache (`rare_on`), Layer 6–7 2-gram/skip induction (`ind2_on`), Layer 11 entity cache (`ent_on`), and Layer 2 self-repetition penalty (`self_rep_pen`) + `copy_kappa`.
   - **Agent 2 (LM & BLiMP Specialist):** Diagnosed a critical `nonascii` tokenizer bug in the prior compiler (Qwen's space prefix `Ġ` is non-ASCII, so `not t.isascii()` unintentionally boosted >100K multilingual tokens by `+0.833`), fixed plural/singular/gender lexicons (`lex_fix_on`), and engineered Layer 4–5 ballast-stabilized GatedDeltaNet syntactic state circuits (`PP_MOD`, `AUX_STATE`, `THERE_S`, PP-masked `SUBJ_NUM`, PP-masked `NEG_STATE`, plus BLiMP syntax/argument-structure/`a-an` rules in `l45_state_on`).
2. **Round 1 Tournament (Disjoint Dev Split):**
   - Parent Opus 5.5: `52.30` dev composite (`reg=54.86`)
   - Agent 1 Full LAMBADA: reached `21/96` dev LAMBADA (`+9` over parent), but degraded WT/TS (`2.66 / 2.57 bpb`) → `reg=51.19`
   - Agent 2 Full LM+BLiMP: improved TS (`2.124 → 2.072`) and BLiMP (`174 → 179/268`) → `52.88` composite, **`reg=56.03`** (Round 1 Winner)
   - Crossover (A1 × A2): `53.78` composite, `19/96` LAMBADA, `177/268` BLiMP (`reg=53.50`)
3. **Round 2 Evolutionary Coordinate Hillclimb (Regularized Dev Objective):**
   - Starting from Agent 2 (`52.88`, `reg=56.03`), coordinate search selected **only** the clean, non-interfering modules from Agent 1 (`rare_on=1`, `self_rep_pen=2.5`, `copy_kappa=0.15`) and tuned Agent 2's gains (`dom_gain=0.0`, `blimp_gain=0.6`, `subj_num_gain=0.8`), monotonically lifting dev composite to **`56.53`** (`reg=58.59`, `WT=2.5118`, `TS=2.0649`, `BLiMP=181/268`, `LAMBADA=14/96`).
4. **Round 3 Blind Held-Out Eval:** **`54.86` (+10.36 over Opus 5.5)**.

## Reproduction

```bash
python3 evals/weightbench/multi_agent_v4.py \
  --inputs /path/to/weightbench/inputs \
  --hp-json evals/weightbench/results/2026-12-22-multi-agent-v4/best_hp.json \
  --out winner_model.safetensors
```
