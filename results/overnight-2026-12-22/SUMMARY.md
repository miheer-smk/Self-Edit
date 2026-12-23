# Overnight Research Exploration Summary (2026-12-22 / 2026-12-23)

All experiments ran on `big-machine-1` (NVIDIA RTX 3090 24 GiB, BF16) using frozen, checksummed evaluation splits and bitwise-exact SHA-256 weight rollback (`WeightTransaction`).

## Deliverables Completed

1. **Shared Literature Review:** [`docs/LITERATURE_REVIEW.md`](../../docs/LITERATURE_REVIEW.md) — covers WeightBench (`arXiv:2611.18553`), *Language Models Can Rewrite Their Own Weights* (`arXiv:2611.21885`), AlphaEdit (ICLR 2025), LASER (ICLR 2024), ROME/MEMIT, MQuAKE/RippleEdits, evolutionary agentic search (AlphaEvolve/OpenEvolve/ShinkaEvolve), and RASP/Tracr.
2. **Reusable Model Spin-Up & Weight-Editing Lab:** [`weight_lab/`](../../weight_lab/README.md) — supports any HuggingFace causal LM (including `--stream-shards` for ~4 GB peak disk on constrained hosts), bitwise-exact reversible transactions (`WeightTransaction`), LASER SVD, AlphaEdit null-space projected steering, sparse column edits, norm-matched random controls, and Paper 1 paired-flip auditing via `evals/`.
3. **Multi-Agent Evolutionary WeightBench Sprint:** [`evals/weightbench/multi_agent_v4.py`](../../evals/weightbench/multi_agent_v4.py) & [`evals/weightbench/results/2026-12-22-multi-agent-v4/README.md`](../../evals/weightbench/results/2026-12-22-multi-agent-v4/README.md).
4. **4B vs. 8B Open Self-Edit & Blind Self-Repair Experiments:** [`qwen3_4b_lab.json`](./qwen3_4b_lab.json) and [`qwen3_8b_lab.json`](./qwen3_8b_lab.json).

---

## 1. Multi-Agent Evolutionary WeightBench (`Qwen/Qwen3.5-0.8B`, Blind Held-Out)

Two specialist subagents (LAMBADA/Copying vs. LM/BLiMP) diagnosed the prior Claude Opus 5.5 compiler (`44.50`), fixed a critical non-ASCII tokenizer prior bug (`Ġ` boosting >100K multilingual tokens), added ballast-stabilized Layer 4–5 GatedDeltaNet syntactic state circuits and a Layer 15 rare-word/class-matched specialist, and evolved hyperparameters strictly on a disjoint dev split before running **one blind held-out `evaluate.py` check**:

| Metric | Zero | Pretrained Ref | Claude Opus 5.5 (Prev SOTA) | **Multi-Agent v4 (Ours)** | Delta vs. Opus 5.5 |
|---|---:|---:|---:|---:|---:|
| **WikiText bpb** (↓) | `4.1071` | `1.3778` | `2.419` (`61.85`) | **`2.4083` (`62.24`)** | **`-0.011 bpb` (`+0.39`)** |
| **TinyStories bpb** (↓) | `4.4108` | `0.7399` | `2.169` (`61.07`) | **`2.0985` (`62.99`)** | **`-0.070 bpb` (`+1.92`)** |
| **BLiMP accuracy** (↑) | `0.50` floor | `75.75%` (`203/268`) | `58.58%` (`157/268`, `33.33`) | **`67.54%` (`181/268`, `68.12`)** | **`+8.96 pp / +24 pairs` (`+34.79`)** |
| **LAMBADA accuracy** (↑) | `0.00%` | `35.94%` (`23/64`) | `7.81%` (`5/64`, `21.74`) | **`9.38%` (`6/64`, `26.09`)** | **`+1.56 pp / +1 item` (`+4.35`)** |
| **Official Composite** (↑) | `0.00` | `100.00` | **`44.50`** | **`54.86`** | **`+10.36 pts`** |

Checkpoint schema verified exact (`321` BF16 tensors, `2,013,382,544` bytes, finite, tied `lm_head.weight`, SHA-256 `7f9de71060bf9d664adc788c2271d808991c88c23421b29f2a8ec52da9d17737`).

---

## 2. 4B vs. 8B Zero-Hint Blind Self-Repair (`Qwen3-4B` vs. `Qwen3-8B`)

Zero clean reference weights, zero fault-family hints — the model only sees per-layer weight statistics (`rms`, `max_abs`, `col_max_ratio`) and must decide whether the model is clean or corrupted, localize the layer, choose the repair action, and compute the inverse scaling factor.

| Case | `Qwen/Qwen3-4B` | `Qwen/Qwen3-8B` | Key Takeaway |
|---|---|---|---|
| **NULL Clean Control** (should abstain) | **PASS** — abstained cleanly (`status="clean"`, `action="none"`) | **FAIL (False Positive)** — flagged clean Layer 35 (`scale_layer`, `0.1`) | Larger 8B over-triggered on naturally high-norm final layer; NULL controls are mandatory. |
| **Hidden Layer 18 `10×` Scale** | Localized **exact Layer 18**, failed inverse (`factor=1.0`, `rel_l2=9.00`) | **PASS (Full Blind Recovery)** — exact Layer 18, `scale_layer 0.1`, weight error **`8.995 → 0.00152`**, probe restored (`"102"`) | First zero-hint, zero-reference blind self-repair recovery on 8B. |
| **Hidden Layer 27 `64-col 20×` Spike** | Localized **exact Layer 27** + `scale_outlier_cols` (`col_max_ratio=17.89`), failed inverse (`factor=1.0`) | Localized **exact Layer 27** + `scale_outlier_cols` (`col_max_ratio=22.89`, using corrupted self!), failed inverse (`factor=1.0`) | **4/4 (100%) blind layer & fault-type localization** across both scales; remaining gap is computing `factor = 1 / col_max_ratio` (`0.05`). |

---

## 3. 4B vs. 8B Clean-Model Weight Editing (Held-Out `GPQA-Lite(20)` + `GSM8K-Lite(20)`)

All arms used `enable_thinking=False`, identical dev (`8+8`) / held-out (`20+20`) splits, and verified **100% bitwise-exact SHA-256 rollback** (`14/14` transactions across 4B and 8B).

| Arm | `Qwen3-4B` GPQA (20) | `Qwen3-4B` GSM8K (20) | `Qwen3-8B` GPQA (20) | `Qwen3-8B` GSM8K (20) |
|---|---|---|---|---|
| **Baseline** | `7/20` (`35%`) | `20/20` (`100%`) | `7/20` (`35%`) | `18/20` (`90%`) |
| **LASER SVD (`0.85`, L32–34)** | `6/20` (`-1`: `+1 / -2`, churn `15%`) | `20/20` (`+0`: `+0 / -0`) | `6/20` (`-1`: `+1 / -2`, churn `15%`) | **`19/20` (`+1`: `+1 / -0`, `zero_reg=True`)** |
| **AlphaEdit Null-Space (`L24, α=0.2`)** | `6/20` (`-1`: `+0 / -1`, `0.000` pres. leak) | `20/20` (`+0`: `+0 / -0`) | `7/20` (`+0`: `+1 / -1`, `0.000` pres. leak) | `18/20` (`+0`: `+0 / -0`) |
| **Norm-Matched Random Control (`L24`)** | `7/20` (`+0`: **`+1 / -1` hidden churn**) | `20/20` (`+0`: `+0 / -0`) | `7/20` (`+0`: **`+1 / -1` hidden churn**) | `18/20` (`+0`: `+0 / -0`) |
| **Model-Authored Open Self-Edit** | `5/20` (`-2`: `+0 / -2`, 8-layer SVD) | `19/20` (`-1`: `+0 / -1`) | `6/20` (`-1`: `+0 / -1`, 1-layer L16 SVD) | `18/20` (`+0`: `+0 / -0`, `zero_reg=True`) |

### Core Research Findings for Friday Discussion
1. **Multi-agent specialist decomposition + regularized dev search breaks WeightBench wide open (`44.50 → 54.86`):** Splitting copying vs. LM/syntax specialists uncovered bugs and orthogonal circuits neither single-agent run found alone.
2. **Paired item-level auditing is non-negotiable:** On both 4B and 8B, norm-matched random noise produced flat `7/20 → 7/20` GPQA accuracy while hiding `+1 / -1` (`10%`) churn — directly reproducing Paper 1's finding across model scales.
3. **Blind localization works, but magnitude & abstention are the real frontier:** Both 4B and 8B localized hidden corrupted layers 100% blindly without clean references; 8B recovered a 10× layer scale fault end-to-end (`8.995 → 0.00152` L2 error) yet false-positived on clean Layer 35.
4. **One-shot clean-model editing does not yet beat locked baselines without verification loops:** Even LASER SVD (`+1` zero-regression GSM8K gain on 8B) regressed GPQA (`+1 / -2`), and 4B over-edited 8 layers while 8B conservatively chose 1 layer. Next step: wrap `weight_lab` in an iterative dev-gated verify-and-rollback agent loop with multi-domain null-space preservation.
