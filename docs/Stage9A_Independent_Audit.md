# Stage 9A independent evidence audit

## Decision

PASS: fixed exploratory computation-dependence
experiment completed and independently reconstructed.

No failure-specific localization, repair or recursive
self-improvement claim is established.

## Independent verification

- Python 3.13.5
- NumPy 2.3.5
- Original Stage 9A verifier passed
- Separate NumPy scoring implementation passed
- 135 archive files
- 78,086,202 uncompressed bytes
- 128 complete prediction vectors
- 32 baseline predictions exactly match Stage 8B
- 32 sham predictions exactly match Stage 8B
- 339 registered parameters and one buffer
- Before and after state records byte-identical
- Checkpoint hashes match Stages 7A through 9A
- No additional model inference during audit

## Experimental results

Condition | Correct | Both-correct pairs | Mean premise effect
Baseline  | 21/32   | 5/16               | 4.6640625
Sham      | 21/32   | 5/16               | 4.6640625
Bypass10  | 22/32   | 6/16               | 4.25
Bypass21  | 11/32   | 1/16               | 1.296875

## Correctness transitions

Bypass10:
- Correct to correct: 20
- Correct to incorrect: 1
- Incorrect to correct: 2
- Incorrect to incorrect: 9

Bypass21:
- Correct to correct: 8
- Correct to incorrect: 13
- Incorrect to correct: 3
- Incorrect to incorrect: 8

## Scientific interpretation

The results support computation dependence under
the tested conditions.

Block 21 output replacement substantially degrades
previously successful behaviour.

The small net improvement under block 10 output
replacement is not evidence of reliable repair.

Neither result establishes a defective neural
parameter or a failure-specific internal mechanism.

## Operational provenance

An initial attempt stopped at the RAM admission gate
before approval or inference.

The successful recovery preserved the original
runner and mandatory admission requirements.

All 128 planned forward calls completed.

## Limitations

- Four retrospectively selected development families.
- One question formulation per family.
- Repeated presentations are not independent samples.
- Only two fixed intervention locations.
- Sham instrumentation was applied at block 21.
- Whole-block output replacement induces artificial
  computational distribution shift.
- The original block computation still executes;
  its output is replaced by its input.
- Offline evidence replay is not independent GPU
  reproduction of the interventions.
- No generalization, autonomous repair or recursive
  improvement has been demonstrated.

## Research decision

End broad exploratory bypass screening.

Require focused mechanistic hypotheses, independent
evaluation and externally defined acceptance criteria
before further causal claims.
