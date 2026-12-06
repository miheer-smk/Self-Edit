# Stage 10A independent evidence and dataset audit

## Decision

PASS: technical execution, evidence reconstruction,
dataset integrity and deterministic selection provenance.

Operational robustness target NOT MET.

No failure-specific causal mechanism, autonomous repair,
above-original improvement or RSI is established.

## Independent verification

- Python 3.13.5
- NumPy 2.3.5
- Original Stage 10A verifier passed
- 103 archive files
- 96 full prediction vectors
- Before and after registered state records identical
- No additional model inference during audit

## External dataset provenance

Benchmark: BoolQ Contrast Sets

Repository:
https://github.com/allenai/contrast-sets

Revision:
e2b87316ba7b30093bc9ffbc340e6550cab79f67

Path:
BoolQ/boolq_perturbed.json

SHA-256:
0b4505e885d99fba40ff3d5a1f70d26839eb444cfe21d07cbf571c52f967c536

Dataset size: 81690 bytes
Source records including header: 70
Eligible distinct contrast groups: 64
Selected groups: 24
Selected groups reproduced exactly: 24/24
Questions and published labels matched: 48/48
Rendered prompt strings matched: 96/96
Maximum recorded prompt length: 373 tokens

The original dataset remains preserved in the
local Stage10A-20261205-131023 run directory.

## Primary results

- Correct presentations: 70/96
- Original questions correct: 41/48
- Perturbed questions correct: 29/48
- Both questions correct: 23/48 matched pairs
- Same semantic answer: 23/48 matched pairs
- Fully correct groups: 6/24
- Tied predictions: 1
- Prespecified operational target: 22/24 groups
- Target not met

## Correctness by semantic answer

Category           | Correct | Total
Original Yes       | 34      | 36
Original No        | 7       | 12
Perturbed Yes      | 10      | 12
Perturbed No       | 19      | 36

Overall Yes accuracy: 44/48
Overall No accuracy: 26/48

Original accuracy: 85.4167 percent
Perturbed accuracy: 60.4167 percent
Unadjusted gap: 25 percentage points

Original label-balanced accuracy: 76.3889 percent
Perturbed label-balanced accuracy: 68.0556 percent
Label-balanced gap: 8.3333 percentage points

Label balancing is a retrospective descriptive analysis.
It is not a replacement for the prespecified primary
endpoint or proof of a causal explanation.

## Answer arrangement sensitivity

A=Yes, B=No: 39/48 correct.
A=No, B=Yes: 31/48 correct.

The prediction distribution depends on answer arrangement.

## Scientific interpretation

The external sample exhibits limited contrast robustness.

Different semantic answer distributions partly confound
the original-versus-perturbed accuracy comparison.

Some benchmark labels are not unequivocally established
by their accompanying passages.

Original published labels and all experimental outcomes
are preserved unchanged.

## Limitations

- Small sample of 24 external contrast groups.
- Repeated presentations are not independent samples.
- Public benchmark training contamination cannot be excluded.
- Benchmark-label agreement is not necessarily factual correctness.
- Tokenizer encodings were not independently regenerated.
- No independent GPU reproduction by the coordinator.
- Dataset checksum and selection verified against supplied file.
- Upstream dataset bytes not independently retrieved in final audit.
- External question perturbations differ from earlier premise changes.
- No internal intervention or mechanistic validation in Stage 10A.

## Research decision

Conclude broad behavioural screening.

Preserve negative results and all original acceptance criteria.

Future research must distinguish reasoning, semantic-answer
bias and presentation sensitivity through independently
evaluated, externally specified scientific hypotheses.
