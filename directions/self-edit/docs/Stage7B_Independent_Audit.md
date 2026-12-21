# Stage 7B independent evidence audit

## Decision

PASS: development experiment completed and recorded
evidence independently reconstructed.

This decision does not authorize causal or repair claims.

## Independent audit environment

- Python 3.13.5
- NumPy 2.3.5
- Original Stage 7B verifier
- No new model inference

## Evidence verification

- 295 evidence files
- 144 full prediction vectors
- 339 registered parameters
- One registered buffer
- Before and after state records identical
- Checkpoint anchors match Stages 6C and 7A

## Results

- Correct presentations: 84/144
- Correct reference presentations: 21/36
- Consistently correct tasks: 15/36
- Mixed-correctness tasks: 11/36
- All-incorrect tasks: 10/36
- All-incorrect tasks with one consistent wrong answer: 6
- All-incorrect tasks with varying wrong answers: 4
- Both variants fully correct: 3/18 contrast families

The 144 presentations are repeated observations
of 36 tasks belonging to 18 related scenario families.

## Scientific limitations

The development tasks are newly authored examples.
They are not an independent standardized benchmark.

Some rule examples use necessary-condition language
that leaves sufficient conditions implicit.
Preserve original evidence and avoid selecting
ambiguous cases for the primary mechanistic assessment.

Observed errors are not evidence of localized weight
defects. No causal localization, repair, above-original
improvement or recursive improvement is established.

## Next phase

Stage 8A: focused, read-only mechanistic measurement.

Primary contrast families: 1, 8, 11, 12, 16.
Successful control families: 7, 9.

Candidate selection is retrospective and exploratory.
