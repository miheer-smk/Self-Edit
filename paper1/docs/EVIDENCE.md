# Evidence and numerical results

Original source bytes are preserved for files marked original in the member manifest. Derived records are marked. No new model inference was run.

## Existing Stage 17A/18B evidence

- [Stage 17A archive](../../evidence/stage17a/SELF-EDIT_Stage17A_Evidence.zip); exact local Git blob SHA matched existing remote blob.
- [Stage 18B numerical release](../../evidence/stage18b); the original plan and full archive remain local.
- [Stage 18B release scope](../../evidence/stage18b/PUBLICATION_SCOPE.md).

## Stage 20 checkpoints

- [20A.3](../experiments/stage20a3): 0/12 correct per checkpoint; 12/12 budget exhaustion per checkpoint.
- [20A.4](../experiments/stage20a4): 11/24 correct per checkpoint; no gains/regressions.

## DOVE matched counts

| Domain | Pairs | A correct | B correct | Discordant | A accuracy | B accuracy |
|---|---:|---:|---:|---:|---:|---:|
| abstract_algebra | 382,200 | 98,716 | 107,248 | 98,864 | 25.8284% | 28.0607% |
| formal_logic | 382,200 | 109,609 | 110,524 | 89,283 | 28.6784% | 28.9178% |
| professional_law | 382,200 | 149,774 | 137,792 | 129,100 | 39.1873% | 36.0523% |
| high_school_chemistry | 382,200 | 140,441 | 128,553 | 142,064 | 36.7454% | 33.6350% |

A/B are Llama 1B/3B for the first two rows and Mistral/OLMoE for the latter two.

## N5–N7 reference models

| Domain | Observed residual covariance | Analytic additive expectation | Excess | Profile Holm p |
|---|---:|---:|---:|---:|
| professional_law | 0.0074738111 | 0.0001361083 | 0.0073377028 | 0.002 |
| high_school_chemistry | 0.0074968304 | 0.0000645900 | 0.0074322404 | 0.002 |

- N6: 5,994 reference replicates, 18 tests; 12 H1/H2 upper-tail comparisons supported (Holm p=0.018). All six H3 comparisons unsupported.
- N7: 66/66 eligible leave-level-out excesses positive, 65/66 within-level excesses positive. Positive direction survives each question removal and top-ten removal; magnitude is concentrated. Profile permutations use approximate exchangeability within data-dependent strata.

## Semantic review (preliminary, AI-assisted)

| Judgment | Published 0 | Published 1 |
|---|---:|---:|
| C | 0 | 12 |
| I | 16 | 3 |
| U | 80 | 81 |

C=clearly correct, I=clearly incorrect relative to reference, U=unresolved. 28/31 determinate judgments agree with score; two strong candidate disagreements and one reference-confounded case. No estimate of population-wide extraction error.

## P1-S4 archival replay

- 24 source groups, 48 variants, 96 views.
- Opposite signed margin effects: 35/48.
- RMS layout average: 0.703472137; RMS half-contrast: 1.629625828.
- Layout-averaged decision rule: 37/48 to 34/48; not semantic truth.
- Layout-index counts from replay: [[39, 38], [31, 32]]. These are not label-specific counts; do not use earlier informal layout counts as source evidence.
- Synthetic additive recovery max error: 8.88e-16; nonzero-mean interaction aliasing verified.

## Missing / not repeated

N4I original archive unavailable; from N4H counts the worst-case adverse correction thresholds to tie are 8,532 and 915, not estimated error rates. Original DOVE Parquet inputs are not included. No reruns performed.
