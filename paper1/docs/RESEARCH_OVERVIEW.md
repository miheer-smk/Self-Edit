# Research overview

## Central question
A model modification may change output distributions, chosen answers, correctness, or extraction behavior. A single aggregate metric cannot distinguish these. Our research asks whether a controlled intervention produces robust measurable improvement across answer presentations, rather than merely changing selection behavior.

The long-term SELF-EDIT vision requires two prerequisites: Paper 1 addresses reliable intervention evaluation; Paper 2 addresses understanding unfamiliar computations from weight-space information. Neither establishes a closed-loop improvement system.

## Original intervention experiments
Stages 17A and 18B temporarily zeroed `model.layers.21.mlp.down_proj.weight` (1,536 × 8,960 parameter positions), with original/ablated/restored states. Restoration matches the archived original states and logits. Stage 17A shows logits can change while predictions do not. Stage 18B shows identical aggregate accuracy despite opposite correctness transitions. The intervention is an artificial lesion, not a natural fault or self-directed edit. Tied legal-label logits are unresolved and not counted as correct.

Stage 20A.3 and 20A.4 are fixed-checkpoint tests with an external edit. Thinking-mode budget exhaustion confounds reasoning measurement. Non-thinking mode produces identical sequences in the 24 tested pairs. Both negative findings are retained.

## External validation
The external DOVE Lite experiments compare existing models, not controlled weight interventions. The dataset revision recorded in the source is `bc1129e223f3f48f0e4180694cde261e02da685e`. Llama 3.2 1B/3B were compared on abstract algebra and formal logic; Mistral 7B and OLMoE 1B–7B on professional law and high-school chemistry. Each domain comprises 100 questions × 3,822 presentations. Across the four domains: 400 question units, 1,528,800 matched comparisons and 3,057,600 published score records. Repeated presentations are dependent; this is not three million newly generated answers.

In N6, 12 H1/H2 upper-tail comparisons survive Holm adjustment, while all six H3 comparisons fail. N7 strengthens the positive association result with analytic reference covariance, question and factor-level sensitivity and stratified permutation diagnostics. Neither result identifies a neural mechanism or semantic ability.

## Measurement validity
```mermaid
flowchart LR
  W[Weight change] --> L[Logits]
  P[Presentation] --> L
  L --> A[Selected or generated answer]
  P --> A
  A --> X[Answer extraction]
  R[Benchmark reference] --> S[Published correctness]
  X --> S
  P --> X
```
The N4H audit reports scoring-rule consistency, not extraction validity. S2/S3 were a preliminary AI-assisted blinded review, not independent expert assessment. U means unresolved. The sample is balanced across joint-score strata; its raw proportions are not population error rates. Question-level reference concerns and individual judgments are kept private to preserve future blinding.

## Candidate methodological contribution
P1-S4 pairs layouts within each variant, not across semantically different variants. A balanced four-option crossed design can remove additive label/position effects under assumptions; nonzero-mean interactions are not identified. The prospective objective is a decision method that reduces false approvals at matched evaluation budget and decision coverage. All-abstain is not success. Prior work already establishes predictive churn, label bias, prompt sensitivity, correlated errors, and evaluation artifacts; no priority claim is made.
