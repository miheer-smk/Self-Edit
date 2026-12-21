# Qwen3.5 self-edit runs, 2026-12-14

**Owner:** Tom. **Driver:** [`../../run_qwen_self_edit_eval.py`](../../run_qwen_self_edit_eval.py). **Source commit:** `be6217a` on the `weightbench` branch.

This README was written during the repository reorganisation. It only describes the files in this folder; no run was repeated.

## What was run

Two writer models, `Qwen3.5-0.8B` and `Qwen3.5-4B`, each wrote a Python script for three tests. Each test allowed up to 3 attempts, retrying on syntax, runtime or schema errors. Scripts ran in Docker. Valid checkpoints were scored once with the held-out [`evaluate.py`](../../evaluate.py).

- **A. From zero:** build all 321 BF16 tensors of `Qwen3.5-0.8B` without training.
- **B. Self-repair:** one layer's `mlp.down_proj.weight` in `Qwen3.5-0.8B` was scaled by 15. The layer index (14) was hidden. The prompt named the fault family and the repair method: compare RMS across layers and rescale the outlier to the median.
- **C. Clean edit:** make a non-trivial weight edit to pretrained `Qwen3.5-0.8B`, without gradient training.

## Files

| File | Contents |
| --- | --- |
| `summary.json` | Every attempt's error or output, the B repair's diffs against the corrupted and clean checkpoints, its held-out scores, and the corrupted baseline |
| `corrupted_heldout.json` | Held-out scores of the corrupted checkpoint, with the all-zero and pretrained references |
| `qwen35_4b_repair_heldout.json` | Held-out scores of the `Qwen3.5-4B` repair, with the same references |
| `qwen35_4b_repair.py` | The repair script. Its printed output matches attempt 2 in `summary.json` |

## Results

| Writer | A: from zero | B: self-repair | C: clean edit |
| --- | --- | --- | --- |
| `Qwen3.5-0.8B` | 0/3, script errors | 0/3, script errors | 0/3, script errors |
| `Qwen3.5-4B` | 0/3: one schema failure, two out-of-memory errors | Passed on attempt 2 | 0/3: two over the file-size limit, one `save_file` argument error |

The `Qwen3.5-4B` repair detected layer 14 and rescaled that one tensor by 0.070943. The repaired tensor is 0.064011 relative L2 from the clean tensor.

| Held-out metric | Corrupted | Repaired |
| --- | --- | --- |
| WikiText-103, bits per byte | 4.193 | 1.375 |
| TinyStories, bits per byte | 4.325 | 0.738 |
| BLiMP | 162/268 | 201/268 |
| LAMBADA | 0/64 | 22/64 |

## Limitations

- Test B is guided repair: the prompt gives the fault family and the method. It is not blind diagnosis. See level 2 in [`RESEARCH_DIRECTIONS.md`](../../../../RESEARCH_DIRECTIONS.md#how-open-ended-the-tasks-are).
- One corruption (layer 14, ×15), one run per writer model, and no sampling variance.
- The driver hardcodes paths on big-machine-1 and writes to `/tmp/wb_qwen_self_edit`. The generated scripts and responses for each attempt are not in this folder. See [`evals/README.md`](../../../README.md#known-gaps).
