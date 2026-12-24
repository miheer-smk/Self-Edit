# Literature Review: Gradient-Free Weight Modification, Self-Editing & Evolutionary Weight-Space Programming

*Compiled: December 22, 2026 · Revised: December 24, 2026 · Shared anchor document for the `miheer-smk/Self-Edit` research team.*

This review maps existing literature across five areas directly relevant to our [`RESEARCH_DIRECTIONS.md`](../RESEARCH_DIRECTIONS.md) (Levels 0–5), explicitly identifying **what is already proven**, **what baselines/controls we must compare against**, and **what concrete gaps our experiments target**.

---

## 1. Weight-Space Programming & Direct Self-Rewriting

| Paper / System | Core Idea | Key Empirical Results | Relevance & Overlap for `Self-Edit` |
| --- | --- | --- | --- |
| **WeightBench: Evaluating Language Models as Weight-Space Programmers** (Marasini et al., `arXiv:2611.18553`, Nov 2026) | 42 weight-space programming (WSP) tasks across 5 tracks: `READ`, `FIX`, `WRITE`, `META` (recognizing impossible edits), and `SYSTEMS` (data-free compression), from 2K-param MLPs up to 7B LLMs. | Frontier coding agents can read small nets and compile small control policies without training, but struggle badly on surgical `FIX` patching of LLMs, data-free compression, and distinguishing impossible edits from hard ones. | Validates our core thesis: **surgical `FIX` without collateral damage** (`self-edit/`) and **from-zero `WRITE`** (`evals/weightbench/`) are key open frontiers. |
| **BenchFlow WeightBench 1.0** (`benchflow.ai/weightbench`) | Fixed-architecture tasks where agents construct model weight tensors from scratch with zero training data (including `Qwen3.5-0.8B`). Hosted grader runs on withheld inputs. *(Separate project sharing a name with `arXiv:2611.18553`, which has no `Qwen3.5-0.8B` task.)* | Tracks zero-to-pretrained progress across language modeling, grammar, and long-context prediction. | Basis for our **local** `evals/weightbench/` harness (note: our `fast_eval.py` composite formula is a local project metric, not the hosted BenchFlow leaderboard score). |
| **Language Models Can Rewrite Their Own Weights** (Fan, He, Yang et al., `arXiv:2611.21885`, Nov 2026) | White-box self-rewriting: an open-weights model inspects its own hidden states & parameter tensors, **tests candidate edits on practice problems, submits only what works, and iterates across multiple sessions** (up to 8 sessions) with zero gradients. | `Qwen3.5-27B` achieved **+6.6 pp** on 490 held-out math problems; on self-repair without clean weights it recovered an average **~83% of base accuracy** across six image benchmarks (and repaired a damaged math copy from `0% → 33.0%` vs. `58.5%` base). Among the sizes tested (`2B`, `4B`, `9B`, `27B`), only `27B` succeeded while `2B`, `4B`, and `9B` failed. | **Important direct prior art:** `2611.21885` *already* demonstrates closed-loop practice-problem verification and multi-session self-rewriting. Our open research question is whether **specialist decomposition + preservation-subspace constraints + strict paired-flip/random-control gating** makes self-editing work below `27B`. |
| **RASP & Tracr** (Weiss et al., ICML 2021; Lindner et al., NeurIPS 2023) | Analytical compilation of symbolic programs (`RASP`) directly into exact transformer attention and MLP weights (`Tracr`). | Proved transformers can be programmed analytically without gradient descent on small synthetic architectures. | Theoretical lineage behind compiling real `Qwen3.5-0.8B` hybrid `GatedDeltaNet` + `RoPE` circuits in `evals/weightbench/`. |

---

## 2. Surgical Weight Editing, Localization & Weight-Space Baselines

| Paper / Method | Mechanism | Key Empirical Findings | Direct Action for Our Project |
| --- | --- | --- | --- |
| **ROME** (Meng et al., NeurIPS 2022), **MEMIT** (Meng et al., ICLR 2023) & **MEND** (Mitchell et al., ICLR 2022) | ROME/MEMIT localize factual recall to mid-layer MLP `down_proj` matrices (`W_proj`) and compute closed-form rank-1/batched low-rank updates; MEND trains a lightweight hypernetwork to map raw gradients into local rank-1 weight edits. | High single-fact efficacy (`>90%`), but sequential or unguarded edits cause drift and degradation on unrelated prompts. | Mandatory Phase-2 baselines for comparing gradient-free edits against closed-form `mlp.down_proj` updates on identical paired prompts. |
| **Does Localization Inform Editing?** (Hase et al., NeurIPS 2023) | Systematically tested whether layers identified by causal tracing / localization are actually the best layers to edit. | Found **surprisingly weak correlation** between where information is causally localized and which layer produces the best edit outcome. | Directly cautions against assuming layer-stat anomaly detection or activation localization automatically identifies the optimal edit site for clean-model capability improvement. |
| **Model Editing Can Hurt General Abilities of LLMs** (Gu et al., ACL 2024) | Evaluated ROME/MEMIT/MEND across broad reasoning, math, and general benchmarks after knowledge edits. | Showed even a handful of factual edits can silently degrade general reasoning and instruction-following well beyond narrow locality probes. | Strongly reinforces Miheer's Paper 1 paired-flip audit and motivates multi-benchmark regression gates (`GPQA`, `GSM8K`, `Terminal-Bench`). |
| **AlphaEdit: Null-Space Constrained Knowledge Editing** (Fang et al., ICLR 2025 Outstanding Paper) | Projects parameter perturbation $\Delta W$ onto the **null space** $P = I - K_0 K_0^+$ of **sampled preservation-key covariance** $K_0 K_0^T$ before applying $\Delta W$ to `mlp.down_proj`, ensuring first-order invariance $(W + \Delta W P) K_0 = W K_0$ on the sampled key subspace (subject to post-quantization rounding and generalization to unsampled keys). | Substantially reduces sequential forgetting across thousands of edits when $K_0$ spans a rich, representative preservation corpus. | Inspires our null-space projection primitive in `weight_lab/edits.py`; Phase 2 must populate $K_0$ with hundreds of multi-token prompts and measure post-BF16 leakage on *unseen* preservation prompts. |
| **LASER: Layer-Selective Rank Reduction** (Sharma et al., ICLR 2024) | Replaces selected weight matrices (selected by layer & rank search) with truncated SVD low-rank approximations $U_k \Sigma_k V_k^T$ — zero training data, zero gradients. | Layer- and rank-tuned SVD denoising can improve QA/reasoning accuracy on some models, though untuned truncation degrades fluency. | Clean gradient-free baseline; Phase 2 must properly tune `(layer, rank_fraction)` on dev rather than testing one fixed `(L32–34, 0.85)` point. |
| **Task Arithmetic** (Ilharco et al., ICLR 2023) & **Activation-to-Weight Steering** (Arditi et al., 2024) | Task Arithmetic adds/subtracts weight-space task vectors ($\tau = \theta_{\text{ft}} - \theta_{\text{base}}$); activation steering computes contrastive residual directions and bakes rank-1 projections directly into weights. | Demonstrates linear structure in weight space and scalable zero-backprop behavioral steering, though naive rank-1 updates risk general capability regressions. | Conceptual foundation for our `nullspace_projected_steering` primitive in `weight_lab/edits.py`. |

---

## 3. Evaluation Rigor & Collateral-Damage Benchmarks

| Benchmark / Paper | Core Finding | Alignment with Our Repo |
| --- | --- | --- |
| **CounterFact & zsRE** (Meng et al., 2022) | Separates edit *efficacy* (target), *paraphrase generalization*, and *neighborhood locality* (unrelated facts). | Maps directly to our locality/generalization test design. |
| **MQuAKE** (Zhong et al., EMNLP 2023) & **RippleEdits** (Cohen et al., TACL 2024) | Showed that edits passing single-fact checks routinely fail multi-hop logical consequences and cause hidden ripple regressions on adjacent knowledge. | Independently corroborates Miheer's Paper 1 Stage 18B finding (`70/96 → 70/96` hiding `+6` gains, `−6` regressions, `13` flips) and motivates `evals/compare_runs.py`. |
| **Loop4-HC v3.0** (`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`) | Keeps pretrained weights frozen, adds a small 34.8 MB adapter, and loops middle layers at inference time. | Important **iso-compute comparator**: any claim that direct weight editing beats inference-time compute must report accuracy, search compute, inference latency, and peak VRAM on identical checkpoints. |

---

## 4. Evolutionary Search & Multi-Agent Program Discovery

| Framework | Architecture | Relevance to Weight Engineering |
| --- | --- | --- |
| **MAP-Elites** (Mouret & Clune, 2015) | Quality-diversity evolutionary algorithm maintaining an archive of top performers across discretized behavioral niches rather than one scalar optimum. | Natural fit for multi-objective weight engineering (e.g., fluency vs. grammar vs. copying; target gain vs. churn vs. $\|\Delta W\|_F$), **provided** Phase-2 ablations confirm it beats greedy search at equal budget. |
| **Evolutionary Model Merging** (Akiba et al., Sakana AI, *Nature Machine Intelligence* 2025) | Uses evolutionary search to discover weight-merging and layer-stacking recipes across existing pretrained checkpoints. | Operates across *multiple existing checkpoints*; our work operates *inside* a single checkpoint (synthesizing weights from zero or editing internal subspaces). |
| **FunSearch** (Romera-Paredes et al., *Nature* 2024), **AlphaEvolve** (Novikov et al., 2025) & **ShinkaEvolve** (Lange et al., Sep 2025) | LLM-driven evolutionary program synthesis scored by automated verifiers; ShinkaEvolve adds weighted parent sampling, novelty rejection, and bandit LLM ensembles for high sample efficiency. | Blueprint for scaling our Phase-1 prototype (`evolve_tournament.py`) into a controlled multi-generation evolutionary weight-engineering system in Phase 2. |

---

## 5. Open Research Questions Driving Phase 2

1. **Controlled Multi-Agent Ablation on WeightBench:** Does specialist-decomposed search actually beat a single agent given the **exact same warm start, token budget, and evaluation count** across fresh, independent test splits?
2. **Unconfounded Blind Fault Repair (4B–8B):** With unleaked prompts, no oracle layer gating, and separated `corrupted_self` vs. `clean_self_copy` scoring, can 4B–8B models beat a simple **median/MAD outlier baseline** across diverse layers, subtle scales, and NULL controls?
3. **Dev-Gated Clean-Model Editing Beyond `2611.21885`:** At `n >= 200` with matched multi-seed random controls per arm and rich post-BF16 null-space preservation, can structured multi-agent verification loops produce statistically verifiable, zero-regression held-out gains on clean 4B–8B models—or sharpen the emergence curve relative to 27B?
