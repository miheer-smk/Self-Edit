# Stage 8B independent evidence audit

## Decision

PASS: completed exploratory matched-premise experiment.

No internal causal localization, effective repair,
above-original improvement or RSI claim is established.

## Independent verification

- Python 3.13.5
- NumPy 2.3.5
- Original Stage 8B verifier passed
- Independent semantic scoring passed
- 119 archive files
- 68,478,312 uncompressed bytes
- 112 full prediction vectors
- 56 matched premise comparisons
- 339 registered parameters and one buffer
- Before and after state records byte-identical
- Checkpoint hashes match Stages 6C, 7A, 7B and 8A
- No additional model inference during audit

## Main results

- Correct presentations: 73/112
- Both premises correct: 17/56 pairs
- Only first premise correct: 14/56 pairs
- Only second premise correct: 25/56 pairs
- Neither premise correct: 0/56 pairs
- Positive premise effects: 50/56
- Negative premise effects: 6/56
- Zero premise effects: 0/56
- Same semantic answer: 35/56 pairs
- Tied predictions: 1/112

## Correctness by premise

Family | First | Second
1      | 8/8   | 0/8
8      | 3/8   | 8/8
11     | 0/8   | 8/8
12     | 1/8   | 8/8
16     | 3/8   | 8/8
7      | 8/8   | 3/8
9      | 8/8   | 7/8

Family 7 is a mixed-performance comparison family,
not an invariably successful control.

Family 9 remains the strongest successful comparison.

## Scientific interpretation

Positive premise sensitivity does not imply correct
decision-making or internal semantic understanding.

Families 1 and 11 demonstrate strong directional
behavioural asymmetries under matched option layouts.

Family 12 demonstrates a positive premise effect
without consistently correct paired decisions.

## Limitations

- Seven retrospectively selected development families.
- Repeated presentations are not independent samples.
- Four cyclic layouts, not all 24 permutations.
- Only eight pairs have identical token-sequence lengths.
- Zero exact input overlaps with Stage 7B.
- Token encodings were not independently regenerated.
- No fresh GPU reproduction by the coordinator.
- No internal causal intervention was performed.

## Research decision

Conclude broad behavioural screening.

Further investigation requires specific hypotheses,
externally controlled evaluation and appropriate controls.

No autonomous parameter modification or recursive
improvement is authorized by this audit.
