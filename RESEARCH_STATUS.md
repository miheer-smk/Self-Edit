# Research status: Stage 19B consolidation

The original SELF-EDIT development record has been consolidated.

See [later-stage research results](docs/Stage7A-19B_Publication.md).

Independent self-repair and recursive self-improvement remain
unproven. All negative results are retained.

## Earlier Stage 6C research checkpoint

# Research status: Stage 6C checkpoint

## Completed technical work

- Synthetic measurement and evidence verification.
- Read-only model inspection.
- CUDA BF16 native weight transactions.
- Controlled interventions and exact restoration.
- Development-only numerical diagnostic experiments.

## Stage 5: Weight intervention calibration

24 development cases. All produced changes in prediction
logits, but none changed the preferred next token on the
selected probes.

Truthful numerical localization: 7/24.
Shuffled information: 5/24.
Deterministic multiplicative-distance baseline: 24/24.

These observations do not demonstrate independent self-repair.

## Stages 6A and 6B: Matched numerical diagnostics

48 matched panels per checkpoint.

| Condition | 0.5B | 1.5B |
|---|---:|---:|
| Basic comparison | 15/48 | 20/48 |
| Unaided reasoning | 13/48 | 12/48 |
| Alternate format | 10/48 | 15/48 |
| Mathematical assistance | 16/48 | 22/48 |
| Masked information | 15/48 | 8/48 |
| Relabelling | 8/48 | 14/48 |

Increasing checkpoint capacity did not improve unaided
performance under this protocol.

This comparison does not isolate parameter count as the
cause of differences between checkpoints.

## Stage 6C: Reasoning interface

24 fresh development panels, including 12 harder
additive-conflict cases.

| Method | Correct | Invalid |
|---|---:|---:|
| Direct | 6/24 | 0 |
| Step-by-step | 0/24 | 24 |
| Pairwise | 2/24 | 10 |
| Permutation aggregation | 6/24 | 1 |
| Mathematical assistance | 10/24 | 0 |

The deterministic multiplicative baseline achieved 24/24.
No model-based method met the predefined screening criteria.

All step-by-step responses reached the 96-token limit.
The result measures completion under that budget, not
general reasoning incapacity.

## Scientific limitations

- Development-only experiments.
- Small sample sizes.
- Synthetic numerical tasks are not functional diagnosis.
- Statistical abnormalities need not imply harmful weights.
- Deterministic assistance is not unaided model intelligence.
- Original GPU observations are distinct from offline replay.
- Some earlier replay calculations have cross-platform
  floating-point portability limitations.

## Future research direction

Assess functional and causal relationships between neural
parameters and behaviour using externally controlled
measurement, independent evaluation and appropriate baselines.

No recursive self-improvement claim is currently supported.
