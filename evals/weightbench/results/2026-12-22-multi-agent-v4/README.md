# Warm-Started WeightBench v4 — Local Held-Out Result (`54.86`)

- **Date:** 2026-12-22 / 2026-12-23 UTC (revised Dec 24 post-audit)
- **Target:** `Qwen/Qwen3.5-0.8B` (frozen 24-layer hybrid GatedDeltaNet + Full-Attention architecture, 321 BF16 tensors, `2,013,382,544` bytes, zero training data, zero gradient descent)
- **Compiler:** [`multi_agent_v4.py`](../../multi_agent_v4.py) (warm-started from our prior Claude Opus 5.5 compiler `opus55_construct.py`)
- **Search Driver:** [`evolve_tournament.py`](../../evolve_tournament.py) (6 Round-1 configs + 31 greedy coordinate-ascent dev evaluations)
- **Full Logs & Dev Trajectory:** [`tournament_results.json`](./tournament_results.json)
- **Winning Hyperparameters:** [`best_hp.json`](./best_hp.json)
- **Winning Checkpoint SHA-256:** `7f9de71060bf9d664adc788c2271d808991c88c23421b29f2a8ec52da9d17737` (exact `2,013,382,544` bytes, finite, tied `lm_head.weight == model.embed_tokens.weight`)

## Local Held-Out Results (`evaluate.py` — One Run, Project Composite)

> **Scope & Fairness Disclosure:** This run **warm-started from Opus 5.5's finished compiler** (whereas Opus 5.5 started from the `18.46` tokenizer prior) and added 2 specialist agents + 37 dev evaluations. No single agent was given the same warm start and budget, so this demonstrates **an improved warm-started checkpoint (`44.50 → 54.86`)**, not a controlled proof that multi-agent beats single-agent. Scores use our local project composite (`fast_eval.py:255`, BLiMP `0.50` floor), not BenchFlow's hosted leaderboard grader.

| Metric | Zero Baseline | Pretrained `Qwen3.5-0.8B` | Stored Opus 5.5 Run | **Warm-Started v4** | Delta vs. Opus 5.5 |
|---|---:|---:|---:|---:|---:|
| **WikiText bpb** (↓) | `4.1071` | `1.3778` | `2.419` (`61.85`) | **`2.4083` (`62.24`)** | `-0.011 bpb` (`+0.39`) |
| **TinyStories bpb** (↓) | `4.4108` | `0.7399` | `2.169` (`61.07`) | **`2.0985` (`62.99`)** | `-0.070 bpb` (`+1.92`) |
| **BLiMP accuracy** (↑) | `0.50` floor | `75.75%` (`203/268`) | `58.58%` (`157/268`, `33.33`) | **`67.54%` (`181/268`, `68.12`)** | `+8.96 pp / +24 pairs` (`+34.79`) |
| **LAMBADA accuracy** (↑) | `0.00%` | `35.94%` (`23/64`) | `7.81%` (`5/64`, `21.74`) | **`9.38%` (`6/64`, `26.09`)** | `+1 item` (`p=1.0`, noise) |
| **Local Project Composite** (↑) | `0.00` | `100.00` | **`44.50`** | **`54.86`** | **`+10.36 pts`** (84% from BLiMP) |

## What Actually Happened on Dev vs. Held-Out

1. **Rerun Parent Baseline:** `52.30` dev composite (`WT=2.4998`, `TS=2.1243`, `BLiMP=174/268`, `LAMBADA=12/96`). *(Note: earlier stored Opus 5.5 dev log was `52.73`; discrepancy needs reconciliation in Phase 2.)*
2. **Round 1 (6 Hardcoded Configs):**
   - `nonascii` bug fix alone (`prior_fix_on=1`): **lowered** dev composite to `51.86` (`BLiMP 174 → 172`).
   - Agent 2 full LM+BLiMP (`prior_fix_on=1`, `lex_fix_on=1`, `l45_state_on=1`, `self_rep_pen=1.8`, `common_boost=0.35`): **`52.88` composite, `reg=56.03` (Round-1 Winner)**.
   - Agent 1 full LAMBADA: `21/96` dev LAMBADA, but degraded WT/TS (`2.66 / 2.57 bpb`) → `reg=51.19`.
   - Crossover (`A1 × A2`): **`reg=53.50` (lost to Agent 2 on regularized objective, though won on raw dev composite `53.78` vs. `52.88`)**.
3. **Round 2 (Greedy Coordinate Ascent from Agent 2 → Final Hybrid):**
   - Adding Agent 1's `rare_on=1` (`+1.50` dev comp) and `copy_kappa=0.15`, plus tuning `self_rep_pen=2.5`, `dom_gain=0.0` (`+0.07`), `blimp_gain=0.6`, and `subj_num_gain=0.8`, lifted dev composite from `52.88 → 56.53` (`WT=2.5118`, `TS=2.0649`, `BLiMP=181/268`, `LAMBADA=14/96`).
   - Dev-only ablation showed **Layer 4–5 GatedDeltaNet state circuits (`l45_state_on`)** were worth 9 dev BLiMP pairs (no held-out ablation was run).
4. **Disclosures on Splits & Phenomenon Targeting:**
   - Dev and held-out rows are disjoint (`fast_eval.py:66-103`, zero exact BLiMP sentence overlap), **but not distributionally independent**: BLiMP splits share the 67 grammatical templates (`BLIMP_L6_RULES` in `multi_agent_v4.py:382` targets these phenomena explicitly), and WikiText dev continues sequentially from held-out.
   - Dev BLiMP rose `+7` pairs (`174 → 181`) while held-out rose `+24` pairs (`157 → 181`, 2.4× larger); Phase 2 will validate on fresh independent test data and larger samples.

## Reproduction

```bash
python3 evals/weightbench/multi_agent_v4.py \
  --inputs /path/to/weightbench/inputs \
  --hp-json evals/weightbench/results/2026-12-22-multi-agent-v4/best_hp.json \
  --out winner_model.safetensors
```
