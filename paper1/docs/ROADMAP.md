# Research roadmap

P1-S4 candidate methodology is provisional. P1-S5 independent scientific review is pending at the snapshot date. Do not treat Astra's in-progress work as a final rating. No new GPU experiments authorized by this snapshot.

| Gate | Objective | Acceptance criteria |
|---|---|---|
| S5 | Independent novelty review | Closest competing methods mapped, clear primary hypothesis, identify failure modes |
| E1 | Development pilot | Crossed label/position design, solver-verifiable questions, no-op/restoration controls |
| E2 | Intervention ablations | Layer/component/magnitude comparisons, norm-matched controls, cluster-aware uncertainty |
| E3 | Targeted and held-out edits | Prospectively held-out intervention families and tasks; no confirmation tuning |
| E4 | Baseline comparisons | Compare at matched evaluation budgets and decision coverage; lower false approvals without all-abstain |
| E5 | Generalization | Independent model families, report failures and heterogeneity |
| E6 | Final confirmation | Frozen protocol, human review where required, independent numerical audit |

Proposed pilot: 32 fresh solver-verifiable questions × 16 balanced presentation conditions × 8 model states = 4,096 forward views. No training or persistent weight modification. Exact design subject to independent review; final sample size should be justified using development variability and a predeclared practical effect size.

Current coordinator estimate 6–6.5/10 demonstrated novelty, 8+ an aspirational quality target. Independent assessment not available. Prior art includes predictive churn, PriDe, ABCD, DOVE, model editing evaluations and scoring artifacts. See the candidate protocol for references. Do not claim novelty before full comparison.

Venue strategy (provisional): NeurIPS if a generalizable evaluation contribution; ICLR if mechanistic result; ICML if methodological/statistical result; ACL/EMNLP/COLM if LLM evaluation result; TMLR/TACL as journal alternatives. Verify current tracks and deadlines before submission. Avoid simultaneous submissions contrary to venue policy. No acceptance guarantee or deadline commitment.
