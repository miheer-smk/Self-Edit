# Proposed Architecture: Specialist-Decomposed Evolutionary Weight Engineering (SEWE)

*Status: Architecture Proposal + Phase-1 Prototype & Intermediate Results (Dec 24, 2026) · Target repo: `miheer-smk/Self-Edit`*

This document proposes a unified **Specialist-Decomposed Evolutionary Weight Engineering (SEWE)** architecture spanning our two research tracks:
- **Track A (`evals/weightbench/` — From-Zero `WRITE`):** Compiling full model weights from scratch with zero training data and zero gradients.
- **Track B (`weight_lab/` & `self-edit/` — Surgical `FIX` & Clean-Model Improvement):** Diagnosing, repairing, and improving pretrained 4B–27B+ models without gradient descent and without hidden regressions.

> **Important Status Distinction (Built vs. Proposed):** Phase 1 in this PR implements the **foundational building blocks** (modular compiler `multi_agent_v4.py`, 6-config + greedy coordinate-ascent driver `evolve_tournament.py`, atomic `WeightTransaction` sandbox, editing primitives, and paired-flip auditing). The full multi-generation evolutionary system below (Quality-Diversity archive, novelty filter, automated coordinator/proposer/critic agents, and dev-gated iterative Track B loop) is **proposed for Phase 2** and has **not yet been built or benchmarked at equal compute budget**.

---

## 1. Motivation & Honest Phase-1 Intermediate Results

Our Phase-1 experiments ([`results/overnight-2026-12-22/SUMMARY.md`](../results/overnight-2026-12-22/SUMMARY.md)) established both a promising signal and clear methodological boundaries:

1. **Track A (`Qwen3.5-0.8B` Local WeightBench):**
   - Starting from our prior Claude Opus 5.5 compiler (`44.50` local held-out composite), two specialist agents plus 6 fixed configs and 31 greedy dev-split evaluations raised our **local project composite** from **`44.50` → `54.86` (`+10.36`)** in one held-out run—driven overwhelmingly by **BLiMP** (`157/268 → 181/268`, `+8.70` of the `+10.36` points; dev-only ablation showed Layer 4–5 GatedDeltaNet state circuits were worth 9 dev BLiMP pairs, though no held-out ablation was run).
   - **What is NOT yet proven:** Round-1 crossover lost to Agent 2 alone on the regularized dev objective (`reg=53.50` vs. `56.03`), though it won on raw dev composite (`53.78` vs. `52.88`) and greedy tuning later incorporated Agent 1's `rare_on` and `copy_kappa=0.15` into the final hybrid. Because no single agent was given the same warm start and eval budget, **whether multi-agent decomposition itself caused the gain remains untested** until Phase 2's equal-budget ablation.
2. **Track B (`Qwen3-4B` & `Qwen3-8B` Pretrained Editing):**
   - **Clean-model editing showed no net benefit (`n=20`/benchmark):** Across 4 edit arms on `n=20` GPQA-Lite + `n=20` GSM8K-Lite, net item changes were `−1, −1, 0, −3` on 4B and `0, 0, 0, −1` on 8B (`4B` self-edit proposed 8 layers, truncated to 4 by harness). All 14 weight transactions across clean and fault suites completed with exact-rollback enforcement (`WeightTransaction`).
   - **Blind self-repair is not yet established:** Our Phase-1 repair run had two confounds caught in review: (a) the prompt leaked `"0.1"` and `"1.0"` as example factors, and (b) 3 of 4 localizations (including 8B's Layer 18 recovery) used `clean_self_copy_fallback` (a restored clean copy of the model), not the corrupted model itself. Both bugs are now fixed in `weight_lab/open_self_edit.py` (protocol `V2`) for Phase 2 reruns.
   - **Prior art alignment:** *Language Models Can Rewrite Their Own Weights* (`arXiv:2611.21885`) already tests closed-loop practice-problem verification and multi-session self-rewriting (succeeding at 27B, failing at 2B/4B/9B). Our proposed contribution builds *on top* of `2611.21885` by adding **disjoint specialist decomposition**, **preservation-subspace constraints**, and **strict Paper 1 paired-flip + equal-norm random controls** to test whether structured multi-agent scaffolding lowers the emergence threshold below 27B.

---

## 2. Proposed System Architecture (Built vs. Proposed Status)

```text
                       ┌───────────────────────────────────────────────────────┐
                       │  [PROPOSED] Coordinator & Subspace/Budget Allocator   │
                       │  • Disjoint layer/dim contracts (Track A: WRITE)      │
                       │  • Norm caps & NULL-control policy (Track B)          │
                       └───────────────────────────┬───────────────────────────┘
                                                   │ Failure traces + Elite parents
                  ┌────────────────────────────────┼────────────────────────────────┐
                  ▼                                ▼                                ▼
┌─────────────────────────────────┐  ┌─────────────────────────────────┐  ┌─────────────────────────────────┐
│ [PROPOSED] Specialist A         │  │ [PROPOSED] Specialist B         │  │ [PROPOSED] Critic / Ablator     │
│ • Track A: Copying / LAMBADA    │  │ • Track A: LM & BLiMP State     │  │ • Ablates non-paying circuits   │
│ • Track B: Null-Space Steering  │  │ • Track B: Tuned LASER / Sparse │  │ • Enforces NULL clean abstention│
└─────────────────┬───────────────┘  └─────────────────┬───────────────┘  └─────────────────┬───────────────┘
                  └────────────────────────────────────┼────────────────────────────────────┘
                                                       ▼
                       ┌───────────────────────────────────────────────────────┐
                       │  [PROPOSED] Diff Crossover & Novelty Rejection Filter │
                       │  • Merges non-colliding diffs; skips duplicate edits  │
                       │  • (Phase 1 built: 6 hardcoded configs + greedy scan) │
                       └───────────────────────────┬───────────────────────────┘
                                                   ▼
                       ┌───────────────────────────────────────────────────────┐
                       │  [BUILT] Atomic WeightTransaction Sandbox             │
                       │  • Exact SHA-256 snapshot & instant rollback          │
                       │  • Null-space projection + post-BF16 leakage check    │
                       │  • [PROPOSED] Dev-gate + multi-seed random controls   │
                       └───────────────────────────┬───────────────────────────┘
                                                   │ Accept only if:
                                                   │ (1) Dev objective ↑
                                                   │ (2) Zero / bounded paired regressions
                                                   │ (3) Beats equal-norm random control
                                                   ▼
                       ┌───────────────────────────────────────────────────────┐
                       │  [PROPOSED] Quality-Diversity Archive (MAP-Elites)    │
                       │  • Retains Pareto elites across capability/norm       │
                       │    niches (adopted only if it beats greedy search!)   │
                       └───────────────────────────┬───────────────────────────┘
                                                   │ End of sprint (ONCE ONLY)
                                                   ▼
                       ┌───────────────────────────────────────────────────────┐
                       │  [BUILT - EXPANDING] Fresh Held-Out Verification Gate │
                       │  • Track A: fresh independent articles & larger splits│
                       │  • Track B: n>=200 evals/ + unseen locality suite     │
                       └───────────────────────────────────────────────────────┘
```

### Component Breakdown & Honest Phase-1 → Phase-2 Delta

1. **Coordinator & Subspace / Budget Allocator (`[PROPOSED]`):**
   - *Phase 1:* Subspace slots in `multi_agent_v4.py` were allocated manually by hand between two ad-hoc research subagents.
   - *Phase 2:* Formalize an explicit JSON schema of owned layer/channel slots (Track A) or layer/norm budgets (Track B) validated automatically before execution.
2. **Specialist Proposer Pool + Critic (`[PROPOSED]`):**
   - *Phase 1:* Two one-off specialist agents + greedy hyperparameter sweep (note: greedy coordinate ascent tested `dom_gain=0` for `+0.07` dev composite; `ind2_on` and `ent_on` were never in the winning elite).
   - *Phase 2:* Automated multi-generation proposers that read per-item dev error traces, plus a Critic agent that tests ablating modules and verifies NULL-control abstention.
3. **Reversible `WeightTransaction` Sandbox & Null-Space Primitives (`[BUILT]`):**
   - Implemented in [`weight_lab/transactions.py`](../weight_lab/transactions.py) and [`weight_lab/edits.py`](../weight_lab/edits.py) with exact SHA-256 rollback (verified by unit tests).
   - *Phase 2 upgrades:* Expand preservation key set from 2 dev prompts to hundreds of multi-token prompts across domains, verify leakage on *unseen* prompts *after* BF16 quantization, and match multi-seed random controls to **every** edit arm's exact $\|\Delta W\|_F$.
4. **Quality-Diversity Archive (`[PROPOSED]` — contingent on ablation):**
   - Inspired by Mouret & Clune (2015, MAP-Elites) and `ShinkaEvolve` (2025). **Rule:** We will only adopt archive/novelty machinery if it empirically outperforms greedy coordinate ascent at identical GPU/token budgets.
5. **Two-Stage Dev → Fresh Held-Out Gate (`[BUILT - EXPANDING]`):**
   - *Phase 1:* Track A used a disjoint dev split (`fast_eval.py`) and one held-out run (`evaluate.py`), though BLiMP dev/held-out share the 67 phenomenon templates and WikiText splits are sequential. Track B did **not** yet dev-gate clean edits before held-out scoring and used `n=20`.
   - *Phase 2:* Enforce dev-gating for all Track B edits, scale eval slices to `n >= 200` with higher token caps (eliminating 384-token truncation confounds), and add truly independent fresh held-out articles/items with paired, group-clustered confidence intervals.

---

## 3. Concrete Roadmap & Falsifiable Milestones

| Phase | Scope | Success / Falsification Criterion |
| --- | --- | --- |
| **Phase 1 (Done — This PR)** | Shared lit review, `weight_lab/` harness (`WeightTransaction`, `--stream-shards`, LASER, null-space steering, random control), warm-started `multi_agent_v4.py` (`44.50 → 54.86` local composite), initial `n=20` 4B & 8B baselines. | Reproducible codebase + unit tests + honest baseline audit establishing where one-shot editing fails. |
| **Phase 2 (Next — Rigor & Controlled Ablations)** | 1) Equal-budget single-agent vs. multi-agent WeightBench ablation (same warm start, ≥3 seeds, fresh held-out set). 2) Clean `V2` blind-repair rerun (unleaked prompt, no oracle gating, corrupted-self vs. clean-copy separated, median/MAD outlier baseline). 3) Dev-gated Track B loop with `n >= 200`, matched random controls per arm, and multi-hundred-prompt post-BF16 null-space preservation. | Prove or falsify: (a) does multi-agent beat single-agent at equal budget? (b) can 4B/8B beat a median/MAD baseline on subtle blind faults? (c) can dev-gated editing beat locked baselines + random controls on clean 8B? |
| **Phase 3 (Paper Milestone)** | Scaling study across `4B → 8B → 27B` comparing Single-Shot, `2611.21885`-style single-agent loop, SEWE multi-agent, tuned LASER, ROME/MEMIT, AlphaEdit, Random Controls, and Inference-Time Compute (`Loop4-HC`) under matched compute. | Statistically significant paired held-out gains (or a rigorous negative/emergence-threshold characterization) with full iso-compute accounting and public transcripts/artifacts. |
