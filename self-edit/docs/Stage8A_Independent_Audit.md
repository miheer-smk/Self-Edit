# Stage 8A independent evidence audit

## Decision

PASS: observational development experiment completed
and independently reconstructed.

No causal localization or repair claim is established.

## Verification environment

- Python 3.13.5
- NumPy 2.3.5
- Original Stage 8A verifier
- Original Stage 7B parent evidence
- No additional inference

## Evidence

- 119 archive files
- 44,323,651 uncompressed bytes
- 56 complete prediction vectors
- 1,624 hidden-state vectors
- 29 states per presentation
- 1,536 dimensions per hidden state
- All 56 prediction vectors match Stage 7B exactly
- Registered model state records identical
- Original evidence verifier passed

## Scientific results

All seven scenario families reach their maximum
premise-contrast cosine distance at state index 22 or 23.

At state index 22:

- Primary premise contrast: 0.0830911
- Successful control premise contrast: 0.0937848
- Primary option arrangement: 0.0674666
- Control option arrangement: 0.0712439

Large hidden-state distance does not distinguish
functional failure from successful reasoning.

## Additional methodological finding

None of the seven selected contrast families shares
an identical semantic answer-option arrangement
between its two scenario variants.

Premise changes and option arrangements are confounded.

The evidence is preserved unchanged. These observational
distances must not be used alone to infer a defective
layer, neural parameter, or effective repair.

## Limitations

- Retrospective exploratory candidate selection.
- Five primary families and two successful controls.
- Final-token hidden states only.
- No independent GPU reproduction by the coordinator.
- No causal intervention performed.
- No independent repair or improvement demonstrated.

## Next research direction

Controlled causal assessment with matched inputs,
negative controls and externally defined evaluation.

No further broad observational screening is required
unless a specific methodological prerequisite emerges.
