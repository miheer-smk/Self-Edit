# Proposed Architecture: Multi-Agent Evolutionary Weight Engineering (SEWE)

*Status: Proposal + Phase-1 Intermediate Results (Dec 23, 2026) · Target repo: `miheer-smk/Self-Edit`*

This document proposes a unified **Specialist-Decomposed Evolutionary Weight Engineering (SEWE)** architecture that bridges our two core tracks:
- **Track A (`evals/weightbench/` — From-Zero `WRITE`):** Compiling full model weights from scratch with zero training data and zero gradients.
- **Track B (`weight_lab/` & `self-edit/` — Surgical `FIX` & Clean-Model Improvement):** Diagnosing, repairing, and improving pretrained 4B–27B+ models without gradient descent and without hidden regressions.

---

## 1. Motivation from Intermediate Results (Why Single-Shot Agents Fail)

Our overnight experiments ([`results/overnight-2026-12-22/SUMMARY.md`](../results/overnight-2026-12-22/SUMMARY.md)) exposed two concrete failure modes of single-agent, one-shot weight editing:

1. **Multi-Objective Interference in From-Zero Weight Construction:**
   - Single-agent frontier runs on `Qwen3.5-0.8B` hit orthogonal ceilings: Claude Opus 5.5 (`44.50`) led language modeling and grammar (`58.6%` BLiMP) but stalled on copying (`5/64` LAMBADA), while Gemini 4 Neon (`42.11`) doubled LAMBADA (`10/64`) at the cost of fluency.
   - Even a **1-generation prototype** of specialist decomposition + regularized dev tournament ([`multi_agent_v4.py`](../evals/weightbench/multi_agent_v4.py), [`evolve_tournament.py`](../evals/weightbench/evolve_tournament.py)) jumped blind held-out composite from **`44.50` → `54.86` (`+10.36`)**, beating Opus 5.5 on all four sub-benchmarks simultaneously (`BLiMP 157 → 181/268`, closing 52% of the remaining gap to pretrained `Qwen3.5-0.8B`).
2. **Unverified One-Shot Edits Break Clean Pretrained Models:**
   - On `Qwen3-4B` and `Qwen3-8B`, both models achieved **100% (`4/4`) blind layer localization** without clean reference weights, and `Qwen3-8B` achieved **full blind end-to-end recovery** on a hidden `10×` Layer 18 fault (`8.995 → 0.00152` L2 error).
   - However, without an iterative verify-and-rollback loop: (a) `Qwen3-8B` false-positived on healthy Layer 35 in the NULL control, (b) both 4B and 8B failed to compute the inverse scale (`0.05`) for sparse column spikes, (c) `Qwen3-4B` recklessly SVD-compressed 8 layers at once (`-2` GPQA, `-1` GSM8K), and (d) norm-matched random noise produced flat `7/20 → 7/20` GPQA accuracy while hiding `+1 gain / −1 regression` (`10%` churn) on both models.

**Core Architectural Thesis:** Reliable gradient-free weight engineering requires replacing *one-shot prompting* with a **closed-loop evolutionary multi-agent system** combining (1) disjoint subspace/primitive ownership across specialist agents, (2) reversible transactional sandboxing with null-space preservation, (3) quality-diversity archive search (`AlphaEvolve`/`ShinkaEvolve`-style), and (4) strict Paper 1 paired `+gain / −regression` verification gates.

---

## 2. System Architecture

```text
                       ┌───────────────────────────────────────────────┐
                       │   Coordinator & Subspace / Budget Allocator   │
                       │  • Disjoint layer/dim slots (Track A: WRITE)  │
                       │  • Norm caps & NULL-control gate (Track B)    │
                       └───────────────────────┬───────────────────────┘
                                               │ Failure traces + Elite parents
              ┌────────────────────────────────┼────────────────────────────────┐
              ▼                                ▼                                ▼
┌───────────────────────────┐    ┌───────────────────────────┐    ┌───────────────────────────┐
│   Specialist Proposer A   │    │   Specialist Proposer B   │    │ Critic / Ablation Agent   │
│ • Track A: Copying/LAMB   │    │ • Track A: LM & BLiMP     │    │ • Prunes non-paying dims  │
│ • Track B: AlphaEdit Null │    │ • Track B: LASER / Sparse │    │ • Checks NULL abstention  │
└─────────────┬─────────────┘    └─────────────┬─────────────┘    └─────────────┬─────────────┘
              └────────────────────────────────┼────────────────────────────────┘
                                               ▼
                       ┌───────────────────────────────────────────────┐
                       │   Crossover Synthesizer & Novelty Filter      │
                       │  • Merges non-colliding diffs/circuits        │
                       │  • Rejects duplicate or out-of-budget edits   │
                       └───────────────────────┬───────────────────────┘
                                               ▼
                       ┌───────────────────────────────────────────────┐
                       │   Atomic WeightTransaction Sandbox (GPU)      │
                       │  • Exact SHA-256 snapshot & instant rollback  │
                       │  • AlphaEdit null-space projection P=I-K0K0+  │
                       │  • Fast dev scoring + Paired-Flip Diff Audit  │
                       └───────────────────────┬───────────────────────┘
                                               │ Accept only if:
                                               │ (1) Dev objective ↑
                                               │ (2) Beats norm-matched random
                                               │ (3) Zero / bounded regressions
                                               ▼
                       ┌───────────────────────────────────────────────┐
                       │    Quality-Diversity Archive (MAP-Elites)     │
                       │  • Stores Pareto elites across capability     │
                       │    niches & edit-norm buckets                 │
                       │  • Feeds next generation's parent sampling    │
                       └───────────────────────┬───────────────────────┘
                                               │ End of sprint (ONCE ONLY)
                                               ▼
                       ┌───────────────────────────────────────────────┐
                       │     Blind Held-Out Verification Gate          │
                       │  • Track A: evaluate.py (unseen WT/TS/BL/LM)  │
                       │  • Track B: held-out evals/ + locality suite  │
                       └───────────────────────────────────────────────┘
```

### Component Breakdown

#### 1. Coordinator & Subspace / Budget Allocator
Prevents the #1 failure mode of naive multi-agent code generation: agents overwriting each other's weights or residual-stream channels.
- **Track A (`WRITE`):** Maintains an explicit registry of free residual-stream dimensions, layer slots, and attention/DeltaNet heads. Each specialist receives a contract specifying *which layers/channels it may write* and *which shared read-only features it may consume*.
- **Track B (`FIX` / Clean Edit):** Enforces hard Frobenius-norm budgets ($\|\Delta W\|_F / \|W\|_F \le \epsilon$), layer allow-lists, and a mandatory **NULL-control calibration check** (any repair policy that triggers on uncorrupted checkpoints is automatically penalized/rejected).

#### 2. Specialist Proposer Pool (Heterogeneous Roles)
Rather than one monolithic prompt, agents operate with narrow, high-signal context (the exact dev errors + exact layer diagnostics relevant to their specialty):
- **Diagnostic & Calibration Agent (Track B):** Computes per-layer statistics (`rms`, `max_abs`, `col_max_ratio`, singular spectrum), compares against layer-normalized empirical priors (solving the clean-Layer-35 false alarm on `Qwen3-8B`), and calculates exact analytical inverse factors via Python tool execution rather than mental arithmetic.
- **Track A Circuit Specialists:**
  - *LM & Tokenizer Prior Specialist* (token priors, bigrams/trigrams, repetition suppression).
  - *Syntax & State Specialist* (GatedDeltaNet / attention state tracking for agreement, polarity, argument structure).
  - *Long-Context Copying & Entity Specialist* (induction heads, rare-word caches, entity slots).
- **Track B Editing Specialists:**
  - *Spectral Denoising Specialist* (`LASER` layer-selective SVD rank reduction).
  - *Null-Space Contrastive Steering Specialist* (`AlphaEdit` rank-$k$ updates projected onto $P = I - K_0 K_0^+$).
  - *Surgical Column / Neuron Specialist* (sparse neuron scaling/pruning with activation attribution).
- **Critic / Ablation Agent:** Takes every newly proposed elite and systematically tests ablating each module/layer or shrinking gain magnitudes. In our v4 WeightBench sprint, this step was decisive—stripping interfering modules (`dom_gain`, `ind2_on`, `ent_on`) turned noisy dev gains into `+10.36` blind held-out generalization.

#### 3. Crossover Synthesizer & Novelty Filter (ShinkaEvolve-Inspired)
- **Diff-Level Crossover:** Combines independent circuit patches from two Pareto-frontier parents (e.g., highest-BLiMP parent × highest-LAMBADA parent) when their allocated layer/channel contracts are disjoint, then runs fast coordinate gain tuning.
- **Novelty Rejection:** Before spending GPU seconds evaluating a candidate, hashes the structural edit signature (layers touched, primitive type, parameter bucket) and rejects redundant duplicates.

#### 4. Atomic `WeightTransaction` Sandbox + Preservation Null-Space
Built directly on [`weight_lab/transactions.py`](../weight_lab/transactions.py) and [`weight_lab/edits.py`](../weight_lab/edits.py):
- Every candidate mutation runs inside a `WeightTransaction` with SHA-256 verification and instant in-RAM rollback (no 2 GB disk writes per candidate, enabling `~11–15s/eval` on RTX 3090 for WeightBench and fast in-memory sweeps for 4B/8B).
- For clean pretrained models, contrastive/surgical updates pass through an **AlphaEdit preservation projector** built from frozen preservation prompts (`GSM8K` + general fluency/knowledge prompts), keeping `preservation_output_leakage_rel ≈ 0`.

#### 5. Quality-Diversity Archive (MAP-Elites) & Two-Stage Verification Gate
- **Archive:** Retains diverse elites rather than a single greedy hill-climb point (preventing premature collapse into local optima where one benchmark dominates).
  - Track A niches: `(WT/TS fluency bucket, BLiMP bucket, LAMBADA bucket)`.
  - Track B niches: `(edit primitive, relative L2 norm bucket, zero-regression status)`.
- **Gate 1 — Dev Verification (Every Candidate):**
  1. Regularized multi-objective dev score improves over parent.
  2. **Paper 1 Paired-Flip Audit:** Reports exact `+gains / −regressions` and `churn_rate` per benchmark; rejects edits failing the regression budget.
  3. **Norm-Matched Random Control:** At milestone checkpoints, compares the candidate against random Gaussian noise of identical $\|\Delta W\|_F$ at the same layer to prove signal over noise.
- **Gate 2 — Blind Held-Out Eval (Once Per Sprint):** Frozen, unseen test sets (`evaluate.py` for WeightBench; held-out `evals/` + locality benchmarks for Track B) are never shown to any agent during search.

---

## 3. Concrete Implementation Roadmap

| Phase | Scope | Key Modules | Success Criterion |
| --- | --- | --- | --- |
| **Phase 1 (Done — This PR)** | Shared lit review, reusable `weight_lab/` harness (`--stream-shards`, `WeightTransaction`, LASER, AlphaEdit, random control), 1-round multi-agent WeightBench v4, 4B vs. 8B open self-edit & blind repair baselines. | `docs/LITERATURE_REVIEW.md`, `weight_lab/`, `evals/weightbench/multi_agent_v4.py`, `evals/weightbench/evolve_tournament.py` | Beat Opus 5.5 (`44.50` → **`54.86`** blind held-out); complete reproducible 4B & 8B paired-flip baselines. |
| **Phase 2 (Next Sprint)** | Multi-generation archive driver (`evolve_archive.py`), automated failure-trace prompting (showing agents *exact* dev misses), Python-backed inverse-scale + NULL-calibrated blind repair (`3/3` on 4B & 8B), and dev-gated iterative self-editing loop on `weight_lab`. | `evals/weightbench/evolve_archive.py`, `weight_lab/evolve.py` | **Track A:** `>60` blind held-out on WeightBench. **Track B:** `3/3` zero-hint blind repair (incl. NULL abstention) on 4B & 8B, and first net-positive zero-regression held-out gain on clean 8B. |
| **Phase 3 (Paper Milestone)** | Controlled scaling & ablation study (`4B → 8B → 27B`) comparing Single-Shot vs. SEWE Multi-Agent vs. LASER vs. AlphaEdit vs. Random Control vs. Inference-Time Compute (`Loop4-HC`) under matched compute budgets. | `results/paper-2027/` + full reproducibility scripts | Statistically verified held-out gains with zero/bounded collateral regressions and full iso-compute accounting. |

---

## 4. Scientific Safeguards & Open Risks

- **Preventing Dev Overfitting:** All evolutionary loops optimize a **regularized dev objective** (down-weighting small-sample metrics like 96-item LAMBADA or 8-item dev GPQA) and never expose held-out scores to agents.
- **Honest Iso-Compute Comparison:** Any claim that direct weight editing beats inference-time compute must report total wall-clock search time, inference latency, and peak VRAM alongside accuracy.
- **Avoiding Over-Claiming:** If iterative SEWE still cannot beat locked baselines on clean 4B/8B models without regressions, that exact negative result—paired with the `4B → 8B → 27B` emergence threshold—is itself a publishable scientific finding.
