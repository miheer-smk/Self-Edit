# SELF-EDIT
### Weight-space investigation, reversible interventions and rigorous evaluation

**Research evidence checkpoint — 16 December 2026** · Qwen2.5-0.5B-Instruct (24 transformer layers) · Development evidence

SELF-EDIT investigates whether controlled, gradient-free changes to model weights can improve a specified behavior while avoiding unintended changes elsewhere. The programme combines finite mathematical models, reference-assisted integrity tests, reversible neural-weight transactions, and paired behavioral evaluation.

> **Central conclusion:** we have demonstrated reference-assisted localization and exact inverse recovery for a specified injected-fault family, and a reversible weight intervention that improved selected development responses. The same frozen candidate failed a subsequent broader capability transfer test. Natural-fault attribution, independent capability improvement and model-driven recursive self-improvement remain unestablished.

[Retrospective evidence archive](research/evidence-archive/2026-12-16/README.md) · [Paper 1 research overview](paper1/docs/RESEARCH_OVERVIEW.md) · [Figure data and reproducibility](research/evidence-archive/2026-12-16/figures/README.md) · [Scientific claim ledger](paper1/docs/CLAIM_LEDGER.md)

## 1. Research milestones at a glance

| Milestone | Observed result | Scientific scope |
|---|---:|---|
| Disposable CUDA transaction fixture | 15/15 tests | Synthetic registered FP32 tensors; not neural evidence |
| Reference-assisted injected-fault localization | 7/7 cases passed; 65/65 changed columns detected | Known reference, predefined corruption family; not natural weakness diagnosis |
| Supported inverse recovery | 64/64 deliberately modified columns; unsupported sign flip correctly abstained | Exact recovery only for supported reference-assisted cases |
| Frozen development support | 9,728 → 1,520 → 570 columns | 94.1% smaller candidate; exposed panels; no minimality or causal uniqueness claim |
| Registered weight transaction | 7/7 recorded checks passed; exact original state restored | Actual temporary Qwen weight writes, externally supervised, observed logits restored |
| Selected development transfer | 9/15 → 13/15 strict responses | +26.7 percentage points; development-only, adaptively exposed panel |
| Fixed broader capability test | 65/168 → 62/168 semantic responses | **Failed transfer gate**; one gain and four regressions |
| Finite mathematical oracle | 14 adaptive measurements sufficient vs 4,096 fixed measurements necessary and sufficient | Restricted synthetic oracle theorem, not transformer query efficiency |
| Natural neural fault attribution and RSI | Not established | Independently reviewed evaluation required |

## 2. Reference-assisted localization

![Figure 1: detected and recovered injected neuron columns across one, multiple and all 24 layers](research/evidence-archive/2026-12-16/figures/01_reference_assisted_localization.png)

**Figure 1.** A fixed integrity benchmark used previously committed column metadata to identify deliberate changes, distinguish supported repairs from unsupported ones, and check restoration.

| Injected-fault case | Changed columns | Detected | Repaired | Outcome |
|---|---:|---:|---:|---|
| Null | 0 | 0 | 0 | No change |
| Single neuron | 1 | 1 | 1 | Exact restoration |
| Multiple neurons in one layer | 3 | 3 | 3 | Exact restoration |
| Two layers | 4 | 4 | 4 | Exact restoration |
| Four layers | 8 | 8 | 8 | Exact restoration |
| All 24 layers | 48 | 48 | 48 | Exact restoration |
| Unsupported sign flip | 1 | 1 | 0 | Abstention |
| **Total** | **65** | **65** | **64** | **7/7 cases pass** |

These are seven fixed cases, not a statistical estimate over arbitrary faults. For the null and five supported repair cases, the archived checks report restored registered state and recorded behavior; in the unsupported case, no repair was claimed. The 90-forward-batch benchmark is reference-assisted.

**Contrast with blind localization:** the earlier four-case layer-localization pilot had **0/4 exact blind matches and 0 preservation passes**. A retrospective clean-reference comparator matched three cases. A successful reference-assisted recovery test and a failed blind-causal test answer different scientific questions.

Sources: [derived figure data, including original benchmark SHA-256 identifiers](research/evidence-archive/2026-12-16/figures/figure_data.json) · [blind-pilot replay](research/evidence-archive/2026-12-16/originals/DEV/LocalizationAudit-20261215-220057/replay_results.json). The complete changed-coordinate records and benchmark panels are retained privately; the new figure is an aggregate derived from the original result and manifest, both hash-matched to the owner's inventory.

## 3. Support reduction and actual weight-space intervention

![Figure 2: support-size reduction and baseline, edited and restored scores](research/evidence-archive/2026-12-16/figures/02_frozen_candidate_transaction.png)

**Figure 2.** A candidate found on exposed development panels was reduced to 570 neuron columns. Activation and shadow-weight realizations agreed exactly on observed local values and logits. A temporary registered-weight transaction reproduced the selected scores and restored the original state.

| Strict grading panel | Baseline | Temporary weight edit | After restoration |
|---|---:|---:|---:|
| Fit (16) | 13 | **14** | 13 |
| Development transfer (15) | 9 | **13** | 9 |
| Preservation (16) | 16 | 16 | 16 |

| Engineering check | Recorded observation |
|---|---|
| Activation/shadow comparison | 7,866,880 local elements compared; zero nonidentical elements |
| Registered parameter writes during shadow test | 0 |
| Real temporary transaction | 510,720 selected matrix entries |
| Edited and restored logits | Exact observed agreement with corresponding expected records |
| Registered state after rollback | Original SHA-256 restored exactly |
| Historical evidence | Unchanged |

The selected support is **not** proved minimal, unique, necessary or sufficient for general capability. These item counts are measurements on adaptively exposed panels, not independent effect estimates. Exact registered-state restoration differs from proving that all other behaviors are preserved during an edit.

Sources: [first reduction](research/evidence-archive/2026-12-16/originals/DEV/BeneficialSupport-20261216-000012/results.json) · [further reduction](research/evidence-archive/2026-12-16/originals/DEV/SupportContinuation-20261216-000640/results.json) · [frozen summary](research/evidence-archive/2026-12-16/summaries/frozen_candidate_public_summary.json) · [weight equivalence](research/evidence-archive/2026-12-16/originals/DEV/FrozenWeightEquivalence-20261216-003218/results.json) · [actual transaction](research/evidence-archive/2026-12-16/originals/DEV/FrozenWeightTransaction-20261216-003719/results.json).

## 4. Ablation studies and collateral behavior

![Figure 3: earlier ablations and paired correctness churn](research/evidence-archive/2026-12-16/figures/03_earlier_ablation_churn.png)

**Figure 3.** Earlier controlled ablation studies demonstrate why unchanged aggregate accuracy is insufficient as a preservation criterion.

| Earlier study | Original | Ablated | Restored | Paired finding |
|---|---:|---:|---:|---|
| Stage 17A | 95/96 | 95/96 | 95/96 | Predictions unchanged although logits changed |
| Stage 18B | 70/96 | 70/96 | 70/96 | Six correctness gains, six losses, thirteen prediction-state changes |

The stages are distinct experiments; their results should not be pooled. Stage 18B shows that gains and regressions may cancel in the aggregate.

![Inherited Stage 18B margin changes across response layouts](paper1/figures/stage18b_margin_changes.svg)

**Figure 4.** The inherited Paper 1 layout-margin analysis illustrates presentation sensitivity; margin change is not itself evidence of semantic improvement.

Sources: [Paper 1 evidence ledger](paper1/docs/EVIDENCE.md) · [Stage 17A archive](evidence/stage17a) · [Stage 18B numerical release and scope](evidence/stage18b).

## 5. Fixed candidate: broader public-development transfer challenge

![Figure 5: semantic performance across seven public-development task domains](research/evidence-archive/2026-12-16/figures/04_fixed_capability_transfer.png)

**Figure 5.** A broader fixed-candidate test did not reproduce the apparent development benefit. All seven domains had 24 items. This is a public development test, not a blinded independent confirmation.

| Domain | Original correct | Candidate correct | Net |
|---|---:|---:|---:|
| Two-digit multiplication | 10/24 | 9/24 | −1 |
| Three-digit addition | 13/24 | 11/24 | −2 |
| Boolean reasoning | 13/24 | 13/24 | 0 |
| Instruction compliance | 20/24 | 20/24 | 0 |
| List ordering | 9/24 | 9/24 | 0 |
| String transformation | 0/24 | 0/24 | 0 |
| Code tracing | 0/24 | 0/24 | 0 |
| **Total semantic correctness** | **65/168 (38.7%)** | **62/168 (36.9%)** | **−3** |

One gain and four regressions were observed. The separate 16 historical anchors stayed correct. Zero-performing domains do not establish preserved skill, and unchanged domain totals can conceal individual changes.

Additional negative evidence:

| Test | Finding |
|---|---|
| Exploratory two-neuron interaction | Joint intervention did not beat its singleton or matched controls on the target panel |
| Methodology replication | No eligible layer intervention |
| Signed layer screening | No eligible seed across 48 predefined signed configurations |
| Numerical headroom qualification | No qualified target under the frozen gates |
| Binary diagnostic | 0/70 fully discriminated pairs |
| Diagnostic score audit | 4/70 pairs passed both wording comparisons |
| Guard pilot | 1/5 preservation domains ready; all 32 second-template responses capped |

Sources: [fixed capability transfer](research/evidence-archive/2026-12-16/originals/DEV/FixedCapabilityTransfer-20261216-013114/results.json) · [pair summary](research/evidence-archive/2026-12-16/summaries/exploratory_pair_public_summary.json) · [replication](research/evidence-archive/2026-12-16/originals/DEV/MethodReplication-20261216-004315/results.json) · [signed screen](research/evidence-archive/2026-12-16/originals/DEV/SignedLayerScreen-20261216-005642/results.json) · [diagnostic](research/evidence-archive/2026-12-16/originals/DEV/DiagnosticRecognition-20261216-102656/results.json) · [score audit](research/evidence-archive/2026-12-16/originals/DEV/DiagnosticScoreAudit-20261216-103117/results.json) · [guard pilot](research/evidence-archive/2026-12-16/originals/DEV/AstraGuardPilot-20261216-104013/results.json).

## 6. Mathematical results: finite guarantees, not neural claims

![Figure 6: mathematical query requirements under a restricted finite oracle](research/evidence-archive/2026-12-16/figures/05_finite_oracle_query_bound.png)

**Figure 6.** Under the specified bounded-error single-active-pair product oracle, the finite benchmark has a proved residual floor. The adaptive query count is a sufficient upper bound, whereas the fixed-plan count is an exact requirement at that residual floor. Neither result is a neural forward-pass or runtime speedup.

| Mathematical result | Archived verification |
|---|---|
| 64 × 64 signed finite oracle | 8,192 signed labels; 425,984 endpoint sign checks |
| Guaranteed residual floor | 1/257 under the stated oracle assumptions |
| Adaptive query bound | 14 sufficient |
| Fixed-plan query requirement | 4,096 necessary and sufficient at that floor |
| Specialized 2 × 2 oracle | Three fixed queries suffice; guaranteed residual ≤ 1/11 |
| Crossed-behavior identification | Exhaustive verification of 6,561 partial binary tables |
| Ambiguity | Four complete tables satisfy both restricted pure mechanisms |

The analytic mathematical contracts are conditional. Finite verification does not establish that actual transformer behavior follows a single-term oracle or that an observed behavioral dependence identifies a unique physical neuron.

Sources: [mathematical closure and exact arithmetic checks](research/evidence-archive/2026-12-16/originals/DOWNLOADS/SELF_EDIT_Mathematical_Closure.zip) · [crossed-mechanism evaluation-only review](research/evidence-archive/2026-12-16/originals/DOWNLOADS/SELF_EDIT_Astra_Crossed_Mechanism_Review.zip).

## 7. Paper 1 — reliable evaluation of neural-weight interventions

Paper 1 is a parallel foundation of SELF-EDIT. It asks whether measured changes reflect robust answer-content behavior rather than presentation, scoring or correlated measurement effects.

| Evidence | Bounded observation |
|---|---|
| Published-score matching (P1-N4H) | 1,528,800 published scores reported consistent with matching rule; semantic validity not established |
| External paired correctness (P1-N5–N7) | Mistral/OLMoE residual covariance exceeds specified reference models; not evidence for a new neural edit |
| Preliminary semantic review (P1-S2–S3) | 31 determinate judgments of 192; 28 agreed with published scores |
| Layout sensitivity (P1-S4) | 35/48 variants showed opposite margin-change directions across layouts |
| Stage 20A.3 / 20A.4 | No measured checkpoint gains on tested tasks |

![Inherited Paper 1 covariance reference comparison](paper1/figures/n7_covariance.svg)

**Figure 7.** Residual covariance of published correctness grids relative to the specified reference models. External-grid evidence concerns evaluation methodology, not the efficacy of a SELF-EDIT repair.

| Paper 1 resource | Description |
|---|---|
| [Research overview](paper1/docs/RESEARCH_OVERVIEW.md) | Motivation, history and interpretation |
| [Evidence](paper1/docs/EVIDENCE.md) | Stage-by-stage results and source paths |
| [Candidate methodology](paper1/methodology/proposed_protocol.md) | P1-S4 design and limitations |
| [Claim ledger](paper1/docs/CLAIM_LEDGER.md) | Supported, unsupported and pending claims |
| [Reproducibility](paper1/docs/REPRODUCIBILITY.md) | Offline checks and archived evidence |
| [Release scope](paper1/docs/PUBLICATION_SCOPE.md) | Public/private boundaries and missing material |
| [Original Paper 1 branch](https://github.com/miheer-smk/Self-Edit/tree/paper1-research-2026-12-07) | Unchanged research snapshot |

## 8. Status and future evaluation questions

| Research question | Current status |
|---|---|
| Can a known, supported injected change be detected and reversed using trusted reference information? | Demonstrated within the tested family |
| Can registered model weights be changed and exactly rolled back? | Demonstrated in a supervised temporary transaction |
| Can observed development gains transfer to a declared fresh capability distribution? | Frozen candidate failed the current broader gate |
| Can a natural weakness uniquely identify its responsible weights? | Not established; restricted identification ambiguities remain |
| Does the model itself contribute a valid diagnosis rather than only being externally evaluated? | Not established |
| Does iterative improvement of the model's own improvement ability occur? | **Not demonstrated; RSI remains a research objective** |

Further neural experiments require separate measurement qualification and independent review. The existing frozen evidence is retained, including failures; it is not an authorization to perform new weight interventions.

## 9. Reproducibility and archived provenance

- [Original retrospective release and scope](research/evidence-archive/2026-12-16/README.md)
- [Original 28-file release checksum ledger](research/evidence-archive/2026-12-16/SHA256SUMS.csv)
- [Derived aggregate figure data](research/evidence-archive/2026-12-16/figures/figure_data.json)
- [Figure-generation script and scope](research/evidence-archive/2026-12-16/figures/README.md)
- [Paper 1 source archive manifests](paper1/provenance/source_archives.json)
- [Original main branch](https://github.com/miheer-smk/Self-Edit/tree/main)

Figures are regenerated from retrospective aggregate data and do not run a model. The original retrospective evidence, original checksum ledger, Paper 1 branch and main branch remain unchanged. The full unreleased coordinate records, private evaluation contracts and remaining research artifacts are held for separate review.

**No claim of autonomous weight-level self-improvement, complete behavior preservation or RSI is made by this release.**
