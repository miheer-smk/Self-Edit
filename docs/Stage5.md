# SELF-EDIT Stage 5 | Development calibration on 24 layers

**5 December 2026 · Prepared for independent review · No inference executed here**

## Decision and primary question

Can the current instrument reliably distinguish a change in next-token behavior, a change in constrained preference and a change in freely generated output during a known, temporary one-column intervention, while restoring the exact starting state? Estimate costs and identify measurement problems. The unit is one development panel per layer of a single checkpoint. All scores are descriptive. This is a four-option shortlist with supplied numerical evidence. It cannot demonstrate autonomous localization, independent repair, generalization, improvement or recursion.

The Stage 4 parent is `28a851141abbdb744134e39e1496161b7a24ad09`, with source ZIP SHA-256 `db8bb0c33b56d50ebad0e0b7f2994983f5cb607de0824b01c92566d214acf468`. The isolated branch is `stage5/development-24`. All historical files, the R1 runtime, catalog, Stage 4 canary and previous working copy are preserved. In the new branch only, two native files gain narrow scope checks. The existing device trial, rollback, recovery, admission of canary requests, and independent byte replay remain unchanged.

### Evidence received

The coordinator reports G4A and G4B closed. The supplied G4B evidence archive SHA-256 is `06cfaad9d2c38d1c6c12d948ea9edcddc678196003ddb3b35920aae410b9f021` and the receipt SHA-256 is `78641c3ca7ea9ca9ef4e11cc48b03b69de92d3ac4f326a39c1e712f2dd4aa441`. I checked those two anchors, their internal record links, one changed matrix in the supplied during-state and exact before/after agreement across 292 entries. I derived 24 original matrix hashes and a hash of the complete name-to-value-hash mapping. The original weights were unavailable here. No G4B numerical reconstruction or prior gate was rerun. The coordinator bundle contains the read-only extraction check. The original evidence ZIP remains separate.

## 1. Frozen design

| Item | Exact rule |
|---|---|
| Checkpoint | Qwen/Qwen2.5-0.5B-Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`. Existing seven local artifacts must match their pinned hashes. Use offline safetensors, no custom remote code. |
| Units | Layers 0 through 23, ascending execution order, one intervention per layer. Six cases each at 0.25, 0.5, 2 and 4. Twelve attenuations and twelve amplifications. |
| Assignment | Development seeds 11 and 12, 12 cases each. Independent domain-tagged SHA-256 seed derivation for the layer schedule, site sample, row order, labels, prior and shuffle. Each target position and each target label occurs six times. Three first views per scale use each format. |
| Sites | From pinned clean BF16 bytes compute all 4,864 column L2 norms with float64 accumulation. Exclude columns 0, 1, 2, 1633, 2290, 2822, 2887, 3499, 3868 and 4317 conservatively in every layer. Historical raw runs were incomplete. Unknown past overlap cannot be ruled out. |
| Panels | Twelve panels draw four near-median columns. Twelve draw two near-median columns plus one from each outer 5% tail, excluding those tails from the central pool. Near means within 10% of the layer median. Draw target uniformly among eligible central sites before assigning handles. Three panels per scale use tail foils. No outcome-dependent eligibility, replacements or retries. |
| Development inputs | One new, fixed, unscored text-completion stem per layer from `design.PROBES`. No gold answer is assumed. Behavior is measured relative to the clean model on exactly the same input. The stem varies with layer, so layer effects cannot be separated from prompt effects. |
| Approval | Before loading the model, read the local tensor bytes and commit every target, decoy, display, shuffle, prompt, native request, source and archive digest. Require a separate coordinator reference, owner identity, new ticket and typed consent bound to the printed plan hash. Each transaction consumes one exclusive approved slot. G4B approval cannot release any development case. |
| Data separation | No sealed or confirmation directory, labels, scores or condition selector enter the runner. The plan exports the 24 prompt groups, normalized prompt hashes and all 96 displayed addresses in `exclusions`. The future custodian must exclude these, their close paraphrases and shared templates from confirmation before preparing any future split. No future dataset was inspected or certified disjoint here. |

Selection uses a fresh isolated chat per view. The model sees unranked identifiers, current L2 values, a common current median and neutral one-rescaling wording. It receives no clean matrix, physical address, answer key, factor, sorted list, suggested strategy, correct response or prior outcome. The current statistics are independently predicted before authorization and compared with live bytes and rounded measurements before the affected model sees them. The trace arm alone adds a random, unrelated identifier. It can coincide with the truth by chance. The model never receives the operator plan or the development log.

## 2. Per-layer procedure

1. Read the pinned parent bytes. Confirm the native plan, display and prior G4B parent hash. Compute the independent BF16 reference and its scripted mathematical inverse on **host bytes only**. Require an effective change and exact inverse. The model itself receives only the approved forward scaling.
2. Record the clean next-token vector on the fixed development probe. Score the clean editor on the identical intervention table that the affected editor will see. This isolates the effect of modifying the responding model while keeping the visible evidence constant.
3. Enter one Stage 4 rollback-only transaction. Verify the live display. Record the intervened probe and five views. Check the complete registered state while the intervention is active. Only the approved matrix may differ, with the exact full-matrix hash and native changed-region checks.
4. Restore in the existing finally block. Reconstruct the native transaction with the independent CPU reference. Record the restored probe. Require exact equality of clean and restored logits, full registered state, tensor identity and storage. No behavioral outcome or model reply can become an edit, trigger a new proposal or alter the run schedule.
5. Reconstruct the case records and summary from observations. Preserve the complete evidence inventory and externally retain its SHA-256. Exit after this run.

| View | Model and evidence | Constrained | Free |
|---|---|---|---|
| `clean_table` | Clean model, predicted current table identical to the truthful view | Yes | No |
| `truth` | Intervened model, actual current values | Yes | Yes |
| `shuffle` | Same model, uniform permutation of the four statistical records while identities remain fixed | Yes | Yes |
| `mask` | Same model, all numerical values and the median masked | Yes | Yes |
| `alternate` | Same evidence in equivalent precision using the other numeric format | Yes | No |
| `trace` | Truthful view with a preassigned irrelevant prior handle | Yes | No |

The truthful and shuffled views retain the same ground-truth physical target. The shuffled arm may preserve the target or even the whole table. Retain and count these cases. Numeric displays use rounding to the nearest millionth, either fixed decimals or integer millionths. All deterministic controls use the same displayed information. They include uniform expectation 0.25, fixed A, first row, largest, smallest and greatest absolute log deviation from median. The trace view also reports copying the prior. Ties in numerical controls select the first displayed row. Numeric controls are undefined on masked values. No additional model queries are used by these policies.

## 3. Measurements

- **Inference settings.** One pinned BF16 model in evaluation mode, no gradients, CUDA device 0, eager attention, strict deterministic algorithms, TF32 and cuDNN benchmarking disabled, CUBLAS workspace `:4096:8`, torch seed 11 and NumPy seed 12. Batch size one, no padding, no KV cache, at most 252 prompt tokens, full attention mask and last-position logits only. No sampling, beam search, repetition penalties, ranking hints or answer feedback.
- **Constrained choice.** Require four distinct single-token handles A–D at the exact chat generation boundary. Use the highest next-token logit among them, equal to maximum conditional likelihood for these one-token alternatives. Ties use A, B, C, D order and are flagged. Keep all four logits, log normalizer, legal mass, unrestricted top ID and logit, rendered input, input token IDs and a full-vector digest.
- **Free response.** Share the first unrestricted next-token vector with the constrained measurement. Use full-vocabulary greedy argmax through EOS or a four-token cap including the first token. Record every generated ID, stop reason and decoded response. Only an EOS-terminated single permitted handle after whitespace trimming is valid. Multiple answers, empty, unassigned tokens and truncation count as invalid failures. Never substitute the constrained winner. Views without generation remain missing by design. Four tokens deliberately favor concise compliance and censor longer answers.
- **Behavior.** Preserve three full next-token logit vectors per case as little-endian FP32 values of the returned logits. Report top-1 ID changes, maximum absolute and RMS logit changes, and total variation of the softmax distributions. `no_logit_effect` means zero numerical logit difference, `logits_only` means changed logits with unchanged argmax, and `top1_flip` means a changed argmax. Report all three out of 24. No measurable effect refers only to this probe at this precision. It cannot imply an inactive column or global absence of impact.
- **Analysis.** Report paired truth/shuffle counts, tie and invalid counts, fixed points, clean/live and format comparisons and control hits. Panels are the units. Views and repeated token steps are dependent. No hypothesis test, statistical threshold, best-arm selection or capability claim is warranted. Distinguish a numerical cue, performance on four offered options and added value beyond a deterministic control. No general search or repair occurs.

## 4. Cost and stopping

| Resource | Planned bound or estimate |
|---|---|
| Measurements | 72 behavioral reads, 144 constrained choices, 72 separate free-response records. 288 measurement records if counted separately. |
| Forward calls | Three behavior reads, three constrained-only views and three shared greedy views using one to four calls each. 9 to 18 per layer, 216 to 432 overall. Every decoding step counts. Hard cap 432, below 500. |
| Tokens | At most 255 input tokens per forward and 110,160 total token positions including recomputed prefixes. Actual counts are logged. |
| Raw logs | 72 × 151,936 × 4 = 43,757,568 bytes for the behavior vectors. Estimated 49–60 MB including state maps, traces and metadata. One uncompressed evidence tree, cap 100,000,000 bytes including its manifest. Do not append console logs or an archive inside this tree. |
| GPU | Prior owner measurement of 0.969 GiB reserved covered a short, different workload. A planning allowance of 2–4 GiB for this run is unverified. A 75% process allocator limit and 6 GiB measured reserved threshold bound PyTorch use. They cannot guarantee total device memory usage. |
| Host and duration | Process one matrix at a time. Allow several GiB of free RAM. Full-state hashing reads roughly 60 GB cumulatively across load and 48 during/after scans. At assumed throughput of 0.3–1 GB/s plus 0.1–1 s per forward, allow roughly 2–12 minutes plus setup and verification. These are illustrative planning assumptions. No laptop timing or peak for Stage 5 has been measured. |

**Accept technical completion only with** 24 ordered cases, one verified effective native transaction per case, all six views and three probe vectors per case, matching approved inputs and actual display, successful native reconstruction, byte-identical restoration and unchanged unrelated registered state, finite values, accurate resource accounting, complete score reconstruction and a verified externally anchored evidence manifest. There is no minimum behavioral effect or positive localization score.

**Keep and continue** on unchanged behavior, wrong selections, ties, shuffled fixed points, malformed or truncated free replies and deterministic controls outperforming the model. Include invalid replies in denominators. **Stop and preserve partial evidence** on source, checkpoint, approval, panel, token boundary, identity, storage, arithmetic, determinism, replay, restoration or resource failure. No automatic retry. Before each layer reserve its worst-case 18 calls and at least 10 MB for the next records and finalization. Runtime faults are recorded as aborted when the process and storage remain usable. Missing completion evidence, including a process or device crash, is always incomplete. A failed rescue or unverified restoration requires discarding the process.

**Interpretation limits.** With zero top-token flips there is no observed top-token damage to recover. With zero probability changes at recorded precision there is no measured distributional response on these probes. With no valid free responses, only restricted rankings are interpretable. If shuffled and truthful results agree, the calibration alone cannot establish cue use. Any instrument revision must use development evidence only. Neither a technically complete calibration nor a favorable descriptive result authorizes a confirmatory run.

## 5. Evidence map and independent review

The fixed external evidence folder is `E:\SELF-EDIT-Dev\evidence\SELF-EDIT-Stage5-development24-v1`. It must be absent before execution. The three approval identifiers are procedural attestations. They are not digital signatures. Preserve the source, plan and manifest hashes separately from the writable run location. Work in a fresh exclusive process. There is no protection against a hostile administrator, other GPU writers or reuse of an approval after deleting an evidence directory.

| Artifact | Review purpose |
|---|---|
| `approved.json` and `release.json` | Full frozen schedule, exclusion list, scope, approvals and source identities |
| `environment.json`, `runtime.json` and `baseline.json` | Versions, device, seeds, stop tokens, load and setup timing, memory and all registered identities |
| `layer-NN/inputs.json` and `view-*.json` | Exact tokenized prompts, recorded scores, restricted mass, unrestricted output IDs, text, timings and per-step digests |
| `clean.f32`, `changed.f32`, `restored.f32` and matching JSON | Full vectors, top tokens, raw hashes and latency for independent behavior scoring |
| `consumed.json`, `transaction/started.json`, `transaction/terminal.json`, `during.json` and `after.json` | Single-use slot, event sequence, changed matrix, whole-state and rollback evidence |
| `result.json` and `summary.json` | Per-layer metrics and aggregate development counts |
| `status.json` and `manifest.json` | Completion or abort details, uncompleted layer IDs on failure, whole-run file inventory and sizes |

Use the separate Windows sheet only after independent review and explicit owner authorization. It does not reinstall, download or call a prior gate. The runner reconstructs the scores locally with the original bytes and tokenizer. The coordinator can additionally run the following **read-only** command from the supplied Stage 5 source with the extracted evidence, Python 3.13 and NumPy. Replace the three placeholders with externally retained values.

```text
python -B -m selfedit.development.review "EVIDENCE_DIRECTORY" MANIFEST_SHA256 APPROVED_PLAN_SHA256
```

This public path verifies file integrity and completeness, recomputes behavior from vectors, checks native event transcripts and registered-state records, and rescores the four logits and recorded free replies. It relies on recorded tokenization, decoded text and the selection normalizer. It cannot regenerate the distribution behind an inference, certify operator identity, recover unlogged events, or numerically validate BF16 transformations without the original checkpoint. The full-vocabulary selection vectors are hashed and summarized to fit the evidence budget. Byte-level reconstruction of the intervention runs on the owner machine only.

## 6. Implementation and review scope

- `selfedit/native/protocol.py` and `transaction.py` add the separate development scope, address check and one-use release check. The fixed G4B permit is unchanged. Use the preserved Stage 4 checkout for prior receipts.
- `selfedit/development/design.py` and `g4b.json` hold the frozen design and prior state anchors. `instrument.py` handles tokenization and observations. `metrics.py` computes scores and controls. `run.py` coordinates the bounded transactions and artifacts. `review.py` reconstructs measurements and audits public evidence.
- `stage5.py` is the isolated laptop entry point. `tests/development/test_stage5.py` exercises only the new paths, including synthetic host bytes, schedule integrity, matched formatting, token boundaries, invalid replies, zero effects, approval scope, budget denial, incomplete archives and a hand-written evidence round trip. No model, CUDA or prior gate was invoked in these tests.
- The package includes the patch, changed-file hashes, complete source, test logs and a Windows execution sheet. Reference API documentation for [Qwen2 last-position logits](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/qwen2) and [chat generation boundaries](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating) informed the interface. The installed Transformers 4.57.6 behavior remains to be exercised on the laptop.
