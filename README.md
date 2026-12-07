# SELF-EDIT | Paper 1

**Research checkpoint — 7 December 2026** · Development evidence · Independent review pending

> When neural weights change, does measured improvement reflect robust answer-content behavior, or a change in selection and scoring?

Paper 1 investigates reliable evaluation of model-weight interventions. The larger SELF-EDIT project studies weight-space understanding and eventual self-improvement. **Autonomous self-repair, semantic capability improvement, and recursive self-improvement have not been established.**

## Start here

| Document | Contents |
|---|---|
| [Research overview](paper1/docs/RESEARCH_OVERVIEW.md) | Motivation, history and interpretation |
| [Experimental evidence](paper1/docs/EVIDENCE.md) | Stage-by-stage results and exact source paths |
| [Candidate methodology](paper1/methodology/proposed_protocol.md) | P1-S4 design, assumptions, falsification and literature gaps |
| [Scientific claim ledger](paper1/docs/CLAIM_LEDGER.md) | Supported, unsupported and pending claims |
| [Roadmap](paper1/docs/ROADMAP.md) | Next experiments and venue strategy |
| [Reproducibility](paper1/docs/REPRODUCIBILITY.md) | How to replay and verify files |
| [Release scope](paper1/docs/PUBLICATION_SCOPE.md) | Public/private boundaries and missing files |
| [Source manifest](paper1/provenance/source_archives.json) | Exact original archive hashes |
| [Per-member release manifest](paper1/provenance/member_release_manifest.json) | Included, inherited, derived and withheld files |

## Scientific workflow

```mermaid
flowchart TD
  A[Original model] --> B[Controlled weight intervention]
  B --> C[Paired logits and predictions]
  C --> D[Presentation-dependent margin effects]
  E[External published correctness grids] --> F[Statistical references and robustness]
  G[Scoring-rule audit] --> H[Preliminary semantic review]
  D --> I[Candidate intervention-aware verification]
  F --> I
  H --> I
  I --> J{Prospective held-out validation}
  J --> K[Accept]
  J --> L[Reject]
  J --> M[Abstain]
```

## Main findings

| Evidence | Bounded observation |
|---|---|
| Stage 17A | 95/96 correct in each of original, ablated, restored states; logits changed, predictions unchanged |
| Stage 18B | 70/96 in each state; six correctness gains, six losses, 13 prediction-state changes |
| Stage 20A.3 | 0/12 in each checkpoint; all generations hit budget |
| Stage 20A.4 | 11/24 in each checkpoint; generated token sequences identical for all 24 |
| P1-N4H | 1,528,800 published scores reported consistent with matching rule; semantic validity not established |
| P1-N5–N7 | Mistral/OLMoE published-score residual covariance exceeds specified reference models; large residual variance alone not exceptional |
| P1-S2–S3 | Single AI reviewer: 12 C, 19 I, 161 U across 192 responses; 3 determinate disagreements, one reference-confounded |
| P1-S4 | 35/48 variants reverse margin-change direction across layouts; mathematical synthetic checks pass, unrestricted interactions remain nonidentifiable |

![Stage 18B accuracy](paper1/figures/stage18b_accuracy.svg)

![Stage 18B layout margin changes](paper1/figures/stage18b_margin_changes.svg)

![N7 covariance](paper1/figures/n7_covariance.svg)

## Repository layout

The parent history through Stage 19B is preserved. New Paper 1 material lives in `paper1/`:

```text
paper1/
  docs/                 research narrative, limitations, roadmap
  experiments/          Stage 20A.3 and 20A.4 original records and code
  external_validation/  P1-N5–N7 reports, analysis code, numerical results
  scoring/              P1-N4H and public S2/S3 evidence
  methodology/          P1-S4 protocol, replay code, saved results
  figures/              figures generated from archived numeric results
  provenance/           archive and member-level integrity records
  scripts/              independent CPU verification
```

Inherited evidence: [Stage 17A](evidence/stage17a), [Stage 18B](evidence/stage18b), [earlier research status](RESEARCH_STATUS.md), [earlier documentation](docs), [historical results](results.md). The existing public release boundary is retained; see [scope](paper1/docs/PUBLICATION_SCOPE.md).

## Status

Current work is a development snapshot, not a preregistration or publication clearance. The proposed verification method has not been validated against baselines on unseen interventions. Human review, cross-model validation, final novelty review and prospective confirmation remain outstanding. The current Astra review has not been incorporated. No new inference or training was executed to assemble this branch.

Public context: [original main branch](https://github.com/miheer-smk/Self-Edit/tree/main), [weight-space programming inspiration](https://rikiyat.github.io/blog/weight-space-programming/).
