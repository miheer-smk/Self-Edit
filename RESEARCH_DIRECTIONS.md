# Research directions, results and open questions

This page is a shared overview of what the project studies, how open-ended each task is, and what is known so far. It summarises records already in this repository and links to them. It adds no new results. If this page and a linked record disagree, the record is right.

Each direction is described under three labels:

- **Established** means a result that is recorded in this repository, within the scope stated next to it.
- **Limitations** are the conditions that restrict what a result can be taken to show.
- **Open questions** are things the records state are not established, or name as not yet run.

## The shared question

Can weights be read and changed directly, without gradient training, to construct, repair or improve a language model? Can that be done without hidden damage elsewhere? And can the model itself do it?

The project separates four claims that are easy to blur:

1. **Weight introspection.** A model reads its own weights and says something true about them.
2. **Self-repair.** A model finds a fault and undoes it, without being told where the fault is.
3. **Self-improvement.** A model edits itself to above its original ability.
4. **Bounded recursive self-improvement (RSI).** The editing ability itself improves across rounds.

## How open-ended the tasks are

The tasks range from fully scripted to fully open. The more the task leaves to the model or agent, the harder it is to attribute success, and the more a scoring rule can be gamed. Read every result against its level.

| Level | Task | What is fixed | What the model or agent chooses | Where |
| --- | --- | --- | --- | --- |
| 0 | Tool-controlled edit and restore | The harness chooses the edit, applies it and restores it | Nothing | `directions/self-edit/`: E1, Stage 4 transactions, Stage 17A and 18B interventions |
| 1 | Bounded repair of a planted defect | The defect family is one MLP down-projection column scaled by ×4, ×8 or ×16. An edit is one factor between 0.05 and 20 on one column. There are at most 3 proposals, and held-out and guard prompts are gated. | Which layer, column and factor to propose, using read-only tools | `directions/self-edit/`: SELF-EDIT M3 (E2 to E4), [`selfedit/config.py`](directions/self-edit/selfedit/config.py) |
| 2 | Guided repair script | The prompt names the fault family, says one layer's `mlp.down_proj.weight` was scaled up, and spells out the method: compare RMS across layers and rescale the outlier to the median | Writing code that follows that method; the layer index is hidden | `evals/weightbench/`: Qwen3.5 test B |
| 3 | Open edit of a clean pretrained model | No training, no data, no external weights. The output must change at least one tensor. | Any weight edit expected to raise scores | `evals/weightbench/`: Qwen3.5 test C |
| 4 | Construction from zero | The architecture, tokenizer and a sandbox with no network. There is no training, corpus or pretrained weights. | Every one of the 321 tensors of Qwen3.5-0.8B | `evals/weightbench/`: the WeightBench Qwen task |
| 5 | Recursive improvement | A later round must beat the frozen original editor | The edits, and whether they improve the editor | `directions/self-edit/`: E26, E27, and the M3 recursion rule in `selfedit/config.py` |

Levels 0 to 2 have a known right answer, so success is easy to check, but they say little about autonomy. Levels 3 to 5 come closer to the questions that matter. There, the scoring rule and the baselines carry most of the weight, so a gain only counts against strong, simple baselines and on held-out items.

## Direction 1: SELF-EDIT, weight introspection and model-directed editing

**Owner:** Miheer Kulkarni. **Folder:** [`directions/self-edit/`](directions/self-edit/README.md). **Models:** `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct`.

### Established

- **Controlled edits work and are reversible.** Weight modification, behavioural measurement and exact restoration were shown within the tested scope ([Stage 7A-19B consolidation](directions/self-edit/docs/Stage7A-19B_Publication.md#scientific-conclusion)). In E1, one column was doubled, the layer output matched the prediction, and rollback restored bitwise-identical next-token logits ([`results.md`](directions/self-edit/results.md)).
- **Planted defects can be undone when the fault is loud.** In E2 a scripted detector found the ×4 amplified and ×8 rank-one columns and restored every held-out answer. It missed the ×0.05 suppressed feature, with recovery 0. Norm-matched random edits scored 0 on all three.
- **Simple baselines beat the model.** In Stage 5, truthful numerical localization scored 7/24 and shuffled information 5/24. A deterministic multiplicative-distance baseline scored 24/24. In Stage 6C no model-based method met the screening criteria, while the deterministic baseline scored 24/24 ([`RESEARCH_STATUS.md`](directions/self-edit/RESEARCH_STATUS.md)).
- **A larger checkpoint did not help.** Across 48 matched panels, unaided reasoning scored 13/48 on 0.5B and 12/48 on 1.5B (Stages 6A and 6B).
- **Aggregate accuracy can hide churn.** Stage 18B replicated one artificial intervention. Accuracy stayed at 70/96, yet there were 6 wrong-to-correct and 6 correct-to-wrong changes, and 13 changed predictions ([`results/stage18b`](directions/self-edit/results/stage18b/summary.json)).
- **The repository also records many negative results.** Examples: E4 found that weight reading stops at the norm-statistics channel. E17 found that the model's self-forecast did not parse. E33 found the model claims an edit on a clean checkpoint, a false alarm. See [`results.md`](directions/self-edit/results.md).

### Limitations

- The experiments are development-only, with small samples: for example, 24 cases in Stage 5 and 96 presentations in Stages 10A and 18B. They are exploratory and retrospective, not a sealed confirmatory evaluation.
- The defects are planted and synthetic. Statistical abnormality need not mean harmful weights. Deterministic assistance is not unaided model ability.
- The model's proposals followed list position, not content. In E2 the proposal changed when the same candidate rows were shown in a different order. Recovery was 1.00 only in the orders where the model happened to pick the planted column.
- E26's "recursion coefficient" of 1.0 is the mean of four gains of 1 from E25's repairs, and the gain did not grow across budgets. E37 shows that the four accepted repairs it stacked are the same undo of one column (rank 1). On a hidden suppressed-feature defect, E27's editor localized nothing and restored 0 of 2.
- Several original runners need the recorded git commit or the Windows `E:\SELF-EDIT-Dev` layout. No experiment was rerun for the consolidation ([`directions/self-edit/RELOCATION.md`](directions/self-edit/RELOCATION.md)).

### Open questions

- Can a model localize a fault without reference metadata or a shortcut such as norm outliers? Reliable autonomous diagnosis is not established.
- Can a model repair a natural, not planted, fault? Independent self-repair is not established.
- Can an edit lift a model above its original accuracy without regressions elsewhere? Above-original improvement is not established.
- Can a later round's editor beat the frozen original? Closed-loop RSI is not established.
- Which functional and causal links hold between parameters and behaviour? This is the stated next direction: externally controlled measurement, independent evaluation and suitable baselines.
- The blocked E-programme items need missing pieces: a mixture-of-experts model, a second runtime, CounterFact or zsRE, a 27B model, a public fine-tune pair, and a quirk trained in behind a trigger ([`results.md`](directions/self-edit/results.md#recommendations), recommendation 4). "CLOSURE" is named as a proposed evaluation framework but is not defined further on `main`.

## Direction 2: Constructing weights from zero (WeightBench)

**Owner:** Tom. **Folder:** [`evals/weightbench/`](evals/weightbench/README.md). **Target model:** `Qwen/Qwen3.5-0.8B`, 321 BF16 tensors.

A coding model writes one program that builds the whole checkpoint without training, inside BenchFlow's offline sandbox. A local evaluator scores it against an all-zero control and pretrained Qwen. It reports bits per byte on WikiText-103 and TinyStories, plus BLiMP pairs and LAMBADA final words.

### Established

- **The 2026-12-13 pilot.** A tokenizer-only prior scored 3.021 and 3.161 bits per byte, 130/268 BLiMP and 0/64 LAMBADA. The all-zero control scored 4.107, 4.411, 19/268 and 0/64. Pretrained Qwen cast to BF16 scored 1.376, 0.740, 204/268 and 23/64. The local Qwen2.5-Coder-7B writer produced no valid checkpoint in 2 attempts ([results](evals/weightbench/results/2026-12-13/README.md)).
- **The 2026-12-14 head-to-head.** Two agents each built a checkpoint, hillclimbing on a disjoint dev split and then scoring once on the frozen held-out split. Claude Opus 5.5 reached a held-out composite of 44.50, using 4 active layers. Gemini 4 Neon reached 42.11, using 10 active layers, and got 10/64 LAMBADA against Opus 5.5's 5/64. On this scale the tokenizer prior scores 18.46 and pretrained Qwen 100 ([results](evals/weightbench/results/2026-12-14-neon-vs-opus55/README.md)).

### Limitations

- Scores use public samples and local scoring rules, not BenchFlow's hosted grader on unreleased inputs. The two reference results differ: for example, the local WikiText-103 score for pretrained Qwen is 1.377 bits per byte, while BenchFlow reports 0.859.
- The composite index is this project's own definition, an equal average of four normalised metrics. Each arm was scored once on 32 + 32 texts, 268 BLiMP pairs and 64 LAMBADA items. There are no repeat runs or intervals.
- Both arms lost score from dev to held-out: −3.59 for Neon and −8.23 for Opus 5.5. That is consistent with overfitting to the dev split.

### Open questions

- How close to pretrained quality can a training-free construction get, and which mechanisms matter most? Candidates include induction heads, caches and n-gram tables.
- Do the local rankings hold under BenchFlow's official grader?
- How does a weight edit compare with extra inference passes at equal compute? The [WeightBench README](evals/weightbench/README.md#comparison-with-looped-qwen4) describes a head-to-head design against Loop4-HC. It has not been run.

## Direction 3: Small models editing weights directly (Qwen3.5 self-edit)

**Owner:** Tom. **Results:** [`evals/weightbench/results/2026-12-14-qwen-self-edit/`](evals/weightbench/results/2026-12-14-qwen-self-edit/summary.json). **Writers:** `Qwen3.5-0.8B` and `Qwen3.5-4B`, 3 attempts per test.

### Established

- **Qwen3.5-0.8B** produced no valid result in any of its 9 attempts across tests A, B and C. Each attempt failed with a script error.
- **Qwen3.5-4B** failed test A (from zero, 0/3) and test C (clean edit, 0/3). Two of the test C attempts exceeded the file-size limit, and one hit a `save_file` argument error.
- **Qwen3.5-4B passed test B on attempt 2.** It detected layer 14 and rescaled that single tensor by 0.0709. Held-out scores moved from 4.193 to 1.375 (WikiText-103 bits per byte), 4.325 to 0.738 (TinyStories), 162/268 to 201/268 (BLiMP) and 0/64 to 22/64 (LAMBADA). The repaired tensor is 0.064 relative L2 from the clean one.

### Limitations

- Test B is guided repair (level 2). The prompt states the fault family and the detection-and-rescale method. A pass shows the model can turn a given procedure into working code; it is not blind diagnosis.
- There was one corruption instance (layer 14, ×15), one run per model, and no sampling variance.
- The driver hardcodes paths on big-machine-1 and has not been rerun elsewhere ([`evals/README.md`](evals/README.md#known-gaps)).

### Open questions

- Does repair survive when the prompt doesn't name the fault family or the method, or with subtler, multi-layer faults?
- Can a model make a clean-model edit (level 3) that raises held-out scores without regressions?

## Direction 4: Measuring what an edit does to capability (eval suite)

**Owner:** Tom. **Folder:** [`evals/eval/`](evals/eval/README.md).

### Established

- Frozen, checksummed benchmark files: GPQA-Diamond (50-item Lite and the full 198), GSM8K-Lite (100) and Terminal-Bench-Lite (10 tasks). There are runners for Hugging Face, `.safetensors` override and OpenAI-compatible backends. `compare_runs` counts the items each run gained and lost.
- The offline tests and the benchmark checksum verification pass.

### Limitations

- No scored model runs are recorded in this repository yet. `eval/results/` is not committed.
- The Lite slices are small. The Terminal-Bench runner's sandboxing and pass check have known gaps ([`evals/README.md`](evals/README.md#known-gaps)).

### Open questions

- Do edits from directions 1 to 3 change general capability on these benchmarks? What is the net effect once gains and regressions are counted separately?

## Questions that cut across directions

- **Bridging the two scales.** SELF-EDIT's rigorous measurement is on 0.5B and 1.5B models. The direct editing results are on Qwen3.5 0.8B and 4B. Would the same protocol, with its gates, baselines and paired gain and regression counts, apply across both?
- **Open-endedness against verifiability.** At levels 3 to 5, which baselines and held-out checks are strong enough that a gain can't come from gaming the score?
- **Diagnosis and repair as separate steps.** In the records, undoing a fault at a known location restores behaviour (E8, E13, E37). Localization is where model-driven attempts fall short (Stage 5, E2, E27). Should diagnosis and repair be measured as separate steps?
