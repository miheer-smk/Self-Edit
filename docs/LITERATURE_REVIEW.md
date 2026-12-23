# Literature Review: Gradient-Free Weight Modification, Self-Editing & Evolutionary Weight-Space Programming

*Compiled: December 22, 2026 · Shared anchor document for the `miheer-smk/Self-Edit` research team.*

This review maps the existing literature across five areas directly relevant to our `RESEARCH_DIRECTIONS.md` (Levels 0–5), explicitly identifying **what is already proven**, **what baselines/controls we must compare against**, and **what concrete gaps our experiments target**.

---

## 1. Weight-Space Programming & Direct Self-Rewriting

| Paper / System | Core Idea | Key Empirical Results | Relevance & Gaps for `Self-Edit` |
| --- | --- | --- | --- |
| **WeightBench: Evaluating Language Models as Weight-Space Programmers** (Marasini et al., `arXiv:2611.18553`, Nov 2026) | 42 weight-space programming (WSP) tasks across 5 tracks: `READ`, `FIX`, `WRITE`, `META` (recognizing impossible edits), and `SYSTEMS` (data-free compression), from 2K-param MLPs up to 7B LLMs. | Frontier coding agents can read small nets and compile small control policies without training, but struggle badly on surgical `FIX` patching of LLMs, data-free compression, and distinguishing impossible edits from hard ones. | Validates our core thesis: **surgical `FIX` without collateral damage** (Miheer’s `self-edit/`) and **from-zero `WRITE`** (Tom’s `evals/weightbench/`) are the hardest unsolved frontiers. |
| **BenchFlow WeightBench 1.0** (`benchflow.ai/weightbench`) | 21 fixed-architecture tasks where agents write every weight tensor from scratch with zero training data (largest target: `Qwen3.5-0.8B`; others: BERT-Tiny, LeNet-5, char MLPs). Official grader runs on withheld inputs via Modal. | Public leaderboard tracks zero-to-pretrained normalized composite across language modeling, syntax, and long-context prediction. | Direct basis for our independent local `evals/weightbench/` harness (Opus 5.5 `44.50`, Gemini 4 Neon `42.11`). |
| **Language Models Can Rewrite Their Own Weights** (Fan, He, Yang et al., `arXiv:2611.21885`, Nov 2026) | White-box self-rewriting: an open-weights model inspects its own hidden states & parameter tensors, runs diagnostic Python in a sandbox, and directly modifies its weights with zero gradients. | `Qwen3.5-27B` achieved **+6.6 pp** on 490 held-out math problems and **~83% recovery** on self-repair without seeing clean weights. **Sharp scale emergence:** `2B`, `4B`, and `9B` models failed open-ended self-rewriting or broke themselves. | Directly frames our scale curve: `Qwen3.5-0.8B` (`0/9`) and `Qwen3.5-4B` (passed Level-2 guided repair, failed Level-3 clean edit). Open question: can **structured white-box primitives + external/multi-agent scaffolding** unlock reliable Level-3 self-edits at **4B–8B** scale? |
| **RASP & Tracr** (Weiss et al., ICML 2021; Lindner et al., NeurIPS 2023) | Analytical compilation of symbolic programs (`RASP`) directly into exact transformer attention and MLP weights (`Tracr`). | Proved transformers can be programmed analytically without gradient descent on small synthetic architectures. | Theoretical lineage behind compiling real `Qwen3.5-0.8B` hybrid `GatedDeltaNet` + `RoPE` circuits in WeightBench. |

---

## 2. Surgical Weight Editing & Null-Space Preservation (Baselines for `self-edit/`)

| Paper / Method | Mechanism | Key Empirical Findings | Direct Action for Our Project |
| --- | --- | --- | --- |
| **ROME** (Meng et al., NeurIPS 2022) & **MEMIT** (Meng et al., ICLR 2023) | Causal tracing localizes factual recall to mid-layer MLP `down_proj` matrices (`W_proj`), then computes a closed-form rank-1 (`ROME`) or batched low-rank (`MEMIT`) update treating the MLP as an associative key-value memory. | Single-fact efficacy is high (`>90%`), but sequential or unguarded edits cause progressive drift and degradation on unrelated prompts. | **Mandatory baseline/control** (Var’s workstream): compare our gradient-free edits against closed-form rank-1 `mlp.down_proj` updates on identical paired prompts. |
| **AlphaEdit: Null-Space Constrained Knowledge Editing** (Fang et al., ICLR 2025 Outstanding Paper) | Projects the parameter perturbation $\Delta W$ onto the **null space** $P = I - K_0 K_0^+$ of preservation-key covariance $K_0 K_0^T$ before applying $\Delta W$ to `mlp.down_proj`, mathematically guaranteeing zero first-order disruption on preserved knowledge keys: $(W + \Delta W P) K_0 = W K_0$. | Dramatically eliminates sequential forgetting and collateral regressions across thousands of edits with minimal overhead. | **Top mathematical candidate to fix Miheer’s `65/168 → 62/168` 7-domain transfer regression** and enforce locality in 4B/8B self-editing! |
| **LASER: Layer-Selective Rank Reduction** (Sharma et al., ICLR 2024) | Replaces selected weight matrices (typically late-layer `mlp.down_proj` or `mlp.up_proj`) with their truncated SVD low-rank approximation $U_k \Sigma_k V_k^T$ — **zero training data, zero gradients**. | Removing small/noisy singular values in specific MLP layers often *improves* reasoning & QA accuracy by denoising overfitted high-rank noise, though overly aggressive truncation degrades fluency. | **Cleanest Level-3 algorithmic baseline** for our 4B & 8B open self-edit lab: every model-authored clean edit must be compared against layer-selective SVD denoising + norm-matched random controls. |
| **Activation-to-Weight Steering & Abliteration** (Arditi et al., 2024; `gpt-oss-120b-abliterated`) | Computes a contrastive residual-stream direction $r = \mu_{\text{good}} - \mu_{\text{bad}}$ from a tiny dev set, then bakes it directly into weights either by orthogonalizing output projections ($W' = W - \hat{r}\hat{r}^T W$) or adding a low-rank bias/projection update. | Scales cleanly to 70B–120B models with zero backpropagation; effective for behavioral steering (e.g., refusal/formatting), though naive orthogonalization can harm general reasoning. | **Direct primitive for 4B/8B self-editing**: combine contrastive activation directions from dev failures with **AlphaEdit null-space projection** onto preservation activations! |

---

## 3. Evaluation Rigor & Collateral-Damage Benchmarks (Validation of Paper 1)

| Benchmark / Paper | Core Finding | Alignment with Our Repo |
| --- | --- | --- |
| **CounterFact & zsRE** (Meng et al., 2022) | Separates edit *efficacy* (target), *paraphrase generalization*, and *neighborhood locality* (unrelated facts). | Maps directly to fatuma’s locality/generalization test design. |
| **MQuAKE** (Zhong et al., EMNLP 2023) & **RippleEdits** (Cohen et al., TACL 2024) | Showed that models passing single-fact edit checks routinely fail multi-hop logical consequences and suffer hidden ripple regressions on adjacent knowledge. | Independently corroborates Miheer’s Paper 1 Stage 18B finding (`70/96 → 70/96` hiding `+6` gains, `−6` regressions, `13` flips) and motivates our mandatory `evals/compare_runs.py` paired-flip gate. |
| **Loop4-HC v3.0** (`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`) | Keeps pretrained weights frozen, adds a small 34.8 MB adapter, and loops middle layers at inference time (`+0.73 pp` 8-suite FP8 avg, `−26.2%` AIME tokens, `+7.1 pp` BF16 GPQA). | Important **iso-compute comparator**: any claim that direct weight editing beats inference-time compute must measure accuracy, elapsed wall-clock latency, and peak VRAM on identical checkpoints. |

---

## 4. Multi-Agent & Evolutionary Systems for Weight-Space Hillclimbing

| Framework | Architecture | Why It Fits WeightBench & Open Self-Editing |
| --- | --- | --- |
| **FunSearch** (Romera-Paredes et al., Nature 2024) & **AlphaEvolve** (Google DeepMind, 2025) | Island-based evolutionary program search where LLMs mutate candidate Python programs scored by a fast deterministic verifier, retaining diverse high-scoring elites (MAP-Elites). | WeightBench (`construct.py`) is *literally* a deterministic Python program synthesizing 321 BF16 weight tensors! Our fast GPU proxy (`fast_eval.py`, ~3.5s/eval) enables rapid evolutionary multi-agent search over disjoint dev splits. |
| **OpenEvolve** (`algorithmicsuperintelligence/openevolve`) & **ShinkaEvolve** (`SakanaAI/ShinkaEvolve`) | Open-source quality-diversity evolutionary orchestrators combining multiple specialist LLMs/prompts (exploration vs. exploitation, diff-based mutations, novelty rejection) against automated evaluation harnesses. | Directly motivates our **multi-agent WeightBench hillclimbing design**: specialist agents own orthogonal subspaces (e.g., *Prior/Syntax Architect*, *LAMBADA Induction & Copying Architect*, *Gain/Sparsity Optimizer*) merged via crossover & strict dev→held-out gating. |

---

## 5. High-Leverage Research Gaps & Proposed Overnight Experiments

Synthesizing the literature against our `RESEARCH_DIRECTIONS.md` exposes **three concrete, high-signal experiments** we can run immediately:

1. **Multi-Agent Evolutionary Crossover on WeightBench (`evals/weightbench/`):**
   - Previous single-agent runs proved orthogonal strengths: Claude Opus 5.5 (`44.50` held-out) dominated language modeling (`2.419` WT bpb, `2.169` TS bpb, `58.6%` BLiMP) using a compact 4-layer core, while Gemini 4 Neon (`42.11` held-out) achieved **2× higher LAMBADA (`10/64` vs. `5/64`)** via stronger multi-context copying & 2-gram induction.
   - **Hypothesis:** A multi-agent evolutionary workflow (specialist circuit proposers + crossover synthesizer + automated dev-split tournament) can combine these complementary circuits and surpass **`44.50`** on the untouched held-out split without leakage.
2. **Modular Weight-Editing Lab for 4B & 8B Models (`weight_lab/` + `evals/`):**
   - Literature (`arXiv:2611.21885`) reports 4B and 9B models failed unstructured self-rewriting, while `LASER` and `AlphaEdit` show structured spectral/null-space edits work without gradients.
   - **Hypothesis:** Giving **4B (`Qwen3-4B`)** and **8B (`Qwen3-8B`)** models a standardized reversible weight-edit lab—evaluating (a) **baseline `evals/` scores**, (b) **zero-hint blind multi-fault self-repair**, (c) **algorithmic baselines** (LASER SVD rank reduction, AlphaEdit null-space contrastive steering baked into `mlp.down_proj`, random norm-matched control), and (d) **open model-authored self-edits**—will map the exact capability boundary between 4B and 8B under strict paired `+gain / −regression` auditing.
3. **Null-Space Constrained Self-Editing (Closing Miheer’s Transfer Gap):**
   - Projecting any sparse or rank-1 weight update onto the null space of preservation-prompt MLP inputs ($P = I - K_0 K_0^+$) directly tests whether AlphaEdit’s mathematical guarantee eliminates collateral damage on `GPQA-Diamond-Lite` and `GSM8K-Lite`.
