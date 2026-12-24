# Phase-1 Overnight Exploration Summary (2026-12-22 / 2026-12-23, Revised Post-Audit)

All GPU experiments ran on `big-machine-1` (NVIDIA RTX 3090 24 GiB, BF16) using bitwise-exact SHA-256 weight rollback (`WeightTransaction`). Following an independent skeptical code & methodology audit by Claude Opus 5.6, this summary reports only claims strictly supported by the saved logs and flags all known confounds for Phase 2.

## Defensible Bottom Line Today

> Starting from our prior Claude Opus 5.5 compiler (`44.50`), two specialist agents plus 6 fixed configs and 31 greedy dev evaluations raised our **local WeightBench composite** from **`44.50` to `54.86`** in one held-out run, driven mostly by **BLiMP** (`157 → 181/268`). Whether multi-agent decomposition itself caused the gain is untested (no equal-budget single-agent control). On pretrained `Qwen3-4B` and `Qwen3-8B`, one-shot clean-model edits showed **no net benefit** (`n=20`/benchmark), and blind self-repair is **not yet established** due to prompt/fallback confounds fixed in `open_self_edit.py` (`V2`) for Phase 2 reruns.

---

## 1. Track A — Warm-Started WeightBench v4 (`Qwen/Qwen3.5-0.8B`, Local Held-Out)

- **Setup:** Warm-started from our stored Claude Opus 5.5 compiler (`44.50` local held-out; rerun parent scored `52.30` dev vs. `52.73` in the earlier log—slight baseline discrepancy to resolve in Phase 2). Two specialist agents wrote modular extensions into [`multi_agent_v4.py`](../../evals/weightbench/multi_agent_v4.py), followed by 6 hardcoded Round-1 configs and 31 greedy coordinate-ascent evaluations in [`evolve_tournament.py`](../../evals/weightbench/evolve_tournament.py) on a disjoint dev split (`fast_eval.py`).
- **What actually happened during dev search:** Round-1 crossover **lost on the regularized objective** (`reg=53.50` vs. `56.03` for Agent 2 alone) while winning on raw dev composite (`53.78` vs. `52.88`). Greedy coordinate ascent from Agent 2 then added Agent 1's `rare_on=1` and `copy_kappa=0.15`, making the final winner a **hybrid** (`52.30 → 56.53` dev composite). On dev ablation, the `nonascii` tokenizer bug fix alone *lowered* dev composite (`52.30 → 51.86`), whereas disabling Layer 4–5 GatedDeltaNet state circuits (`l45_state_on`) dropped 9 dev BLiMP pairs (no held-out ablation was run).
- **One held-out run (`evaluate.py`, local project composite — NOT hosted BenchFlow leaderboard):**

| Metric | Zero | Pretrained Ref | Stored Opus 5.5 Run | **Warm-Started v4** | Delta vs. Opus 5.5 |
|---|---:|---:|---:|---:|---:|
| **WikiText bpb** (↓) | `4.1071` | `1.3778` | `2.419` (`61.85`) | **`2.4083` (`62.24`)** | `-0.011 bpb` (`+0.39`) |
| **TinyStories bpb** (↓) | `4.4108` | `0.7399` | `2.169` (`61.07`) | **`2.0985` (`62.99`)** | `-0.070 bpb` (`+1.92`) |
| **BLiMP accuracy** (↑) | `0.50` floor | `75.75%` (`203/268`) | `58.58%` (`157/268`, `33.33`) | **`67.54%` (`181/268`, `68.12`)** | `+8.96 pp / +24 pairs` (`+34.79`) |
| **LAMBADA accuracy** (↑) | `0.00%` | `35.94%` (`23/64`) | `7.81%` (`5/64`, `21.74`) | **`9.38%` (`6/64`, `26.09`)** | `+1 item` (`p=1.0`, noise) |
| **Local Project Composite** (↑) | `0.00` | `100.00` | **`44.50`** | **`54.86`** | **`+10.36 pts`** (84% from BLiMP) |

- **Caveats & Disclosures:** (1) Unequal start vs. Opus 5.5 (which started from the `18.46` tokenizer prior). (2) Disjoint dev/held-out rows share the 67 BLiMP phenomenon templates (`BLIMP_L6_RULES` targets these phenomena explicitly) and sequential WikiText rows. (3) Dev BLiMP rose `174 → 181` (`+7`) while held-out rose `157 → 181` (`+24`, 2.4× larger); Phase 2 will test on fresh, larger splits.
- Checkpoint verified exact (`321` BF16 tensors, `2,013,382,544` bytes, finite, tied `lm_head.weight`, SHA-256 `7f9de71060bf9d664adc788c2271d808991c88c23421b29f2a8ec52da9d17737`).

---

## 2. Track B — Pretrained `Qwen3-4B` vs. `Qwen3-8B` Clean-Model Editing (`n=20` Exploratory)

Evaluated on `n=20` GPQA-Lite + `n=20` GSM8K-Lite (`enable_thinking=False`, `max_new_tokens=384`). All 14 weight transactions across both suites completed with exact-rollback enforcement (8 clean arms logged `tx.restored_exact=True`; 6 V1 fault cases enforced rollback inside `WeightTransaction.__exit__` while hardcoding `rollback_exact=True` in V1 JSON, now fixed in V2). **No arm produced a net multi-benchmark improvement:**

| Arm | `Qwen3-4B` GPQA (20) | `Qwen3-4B` GSM8K (20) | `Qwen3-8B` GPQA (20) | `Qwen3-8B` GSM8K (20) |
|---|---|---|---|---|
| **Baseline** | `7/20` (`35%`) | `20/20` (`100%`) | `7/20` (`35%`) | `18/20` (`90%`) |
| **Untuned LASER SVD (`0.85`, L32–34)** | `6/20` (`-1`: `+1 / -2`) | `20/20` (`0 / 0`) | `6/20` (`-1`: `+1 / -2`) | `19/20` (`+1`: `+1 / 0`) |
| **Null-Space Projected Steering (`L24, α=0.2`)** *(labeled `alphaedit_nullspace` in v1 JSON)* | `6/20` (`-1`: `0 / -1`) | `20/20` (`0 / 0`) | `7/20` (`0`: `+1 / -1`) | `18/20` (`0 / 0`) |
| **Norm-Matched Random Control (`L24`, ~0.2% L2)** | `7/20` (`0`: `+1 / -1`) | `20/20` (`0 / 0`) | `7/20` (`0`: `+1 / -1`) | `18/20` (`0 / 0`) |
| **Model-Authored Self-Edit** *(4B proposed 8L, harness truncated to 4L `[4,8,12,16]`; 8B chose 1L `[16]`)* | `5/20` (`-2`: `0 / -2`) | `19/20` (`-1`: `0 / -1`) | `6/20` (`-1`: `0 / -1`) | `18/20` (`0 / 0`) |

**Disclosed Methodological Confounds in These Exploratory Runs (To Fix in Phase 2):**
1. **Low power & truncation:** `n=20` GPQA (`7/20` has 95% CI `18–57%`, overlapping chance), `4B` GSM8K starts at `20/20` ceiling, and every unparsed GPQA answer coincided with the 384-token cap (capped count rose `1 → 5` under 8B LASER).
2. **Null-space steering arm (`edits.py`):** This is rank-1 contrastive steering with a null-space projector, not full AlphaEdit. Only **2** correct dev GPQA last-token vectors were protected, `0.000` leakage in the v1 JSON was measured pre-BF16 write, and on 4B (8/8 dev GSM8K) `neg_prompts` silently fell back to fabricated `#### 0` strings.
3. **Unmatched controls & untuned LASER:** The random control matched only the `~0.2%` L2 delta of the steering arm (not LASER/self-edit's `17–21%` per-layer delta). LASER used one fixed `(L32–34, 0.85)` configuration with no dev tuning.
4. **Silent layer truncation:** `4B` proposed 8 layers `[4,8,12,16,20,24,28,32]`, which `open_self_edit.py` capped to 4 layers `[4,8,12,16]` (now explicitly logged as `proposed_layers` vs. `applied_layers`).

---

## 3. Track B — Fault-Diagnosis Pilot (`qwen3_4b_lab.json` & `qwen3_8b_lab.json`)

**Not yet valid evidence of blind self-repair** — kept in the repo as an honest negative/pilot record while we fix the harness (`BLIND_FAULT_DIAGNOSIS_V2` in [`weight_lab/open_self_edit.py`](../../weight_lab/open_self_edit.py)):
- **Prompt leak in V1:** The V1 system prompt included `"factor": <float, e.g. 0.1 to divide by 10, or 1.0>`. `Qwen3-8B` echoed `0.1` on *both* the `10×` fault and the clean NULL control, while all 3 failed cases echoed `1.0`.
- **Clean-copy fallback:** 3 of 4 fault localizations (both 4B cases + 8B's Layer 18 recovery) used `clean_self_copy_fallback` (a restored healthy copy of the model), not the corrupted model itself. Only 1 of 4 (`8B` Layer 27) was diagnosed by the corrupted self.
- **Oracle layer gating:** V1 only applied edits when `pred_layer == true_layer`, so 8B's clean-Layer-35 false positive was never applied or measured.
- **V2 fixes already committed in `open_self_edit.py`:** Removed numeric factor examples, removed oracle gating (wrong edits are now applied inside a `WeightTransaction` and measured), logged full layer stats tables + actual `tx.restored_exact`, and separated `n_corrupted_self_passed` from clean-copy fallback. Phase 2 will rerun V2 against a simple median/MAD outlier baseline across many layers, subtle scales, and NULL controls.
