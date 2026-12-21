# SELF-EDIT Stage 4 | Native CUDA BF16 transaction review

**4 December 2026 · Engineering implementation for independent review**

**Current gate is HOLD for GPU verification.** The Stage 4 branch is `stage4/cuda-bf16`. The exact Stage 3 parent is `b6afbb96fcd94ec6f855fbc5b78355f66261e524` and the source ZIP SHA-256 is `da4829cf1a5285359f1ed8d95e3fee4081ad11fe0703d13679e664f91c9d4544`. The patch applies to that parent only. Use the separately supplied Windows acceptance sheet with the complete source ZIP. Never unpack it over Stage 3.

## 1. Evidence and scope

The owner's `runtime_report.json` has SHA-256 `31edd8b56f8887ddce75c960382377992a7844fbc635f870bdc0ecc8e89f8af5`. I checked the internal consistency of all 291 live names with the existing catalog, the ordered 24 layer observations, 72 MLP projection records, equal baseline/instrumented logit hashes, equal before/after parameter and buffer maps and the seven pinned artifact hashes used by the canary. G3.1 reports Qwen/Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775` on the RTX 4060 Laptop GPU. It records 0.9584 GiB peak allocated and 0.96875 GiB peak reserved. These are owner-supplied measurements. The file alone cannot verify the physical checkpoint, actual shared storage of tied names or a fresh GPU run. The owner also reports 290 stored tensors.

No checkpoint was opened or downloaded here. This workspace had no PyTorch installation, CUDA device or Windows host. No GPU or model operation was executed, including the real canary. No historical run, calibration, localization, repair, generation, training or persistent editing is part of this change.

## 2. Minimal integration

| Files | Responsibility |
|---|---|
| `selfedit/native/__init__.py`, `protocol.py` | Versioned native engineering evidence, narrow plan, typed R1 approval, independent BF16 reconstruction and replay |
| `selfedit/native/transaction.py` | Operator-only device transaction, validated binding, exclusive execution, write, emergency recovery and quarantine |
| `selfedit/native/canary.py` | Separately gated offline, zero-forward Qwen canary and public receipt verifier |
| `tests/native/test_cuda.py` | Twelve disposable GPU cases |
| `tests/native/test_protocol.py` | Ten CPU protocol, reference-vector, failure-path and approval checks |
| `tests/r1/test_boundaries.py` | Split the former combined link and unstable-source test and add a Windows link fallback |
| `stage4_accept.py` | Targeted Windows runner, archive validation, environment checks, evidence and strict skip policy |
| `docs/Stage4.md` | This review and gate specification |

The R1 runtime and inspection package are byte-identical to Stage 3. In particular, its environment hashes and sealed-data flow do not change. The native adapter reuses `Permit.resolve`, `Approval`, canonical JSON, exclusive publication, external hash verification and `describe`. R1 CPU NumPy images and frozen public ledgers remain in their own format. A native transaction receipt cannot enter R1 final evaluation. The native adapter never opens a private split. No historical dispatcher or proposal language receives a mutation function.

## 3. Transaction contract

1. **Bind an exact target.** Require one registered `torch.nn.Parameter` by name and object identity. Re-enumerate parameters and buffers with duplicate removal disabled. Check CUDA device 0, native BF16 support, strided contiguous layout, exact two-dimensional row-major stride, zero storage offset, no inference tensor, gradient, gradient requirement, conjugation or negative view. Require full storage ownership by size and reject overlapping registered storage intervals. Retain the storage handle and original address. Check again around the operation. A tied embedding/head pair unrelated to the target is allowed.
2. **Narrow the operator permit.** Require a single specific column and one request, retaining the R1 exact dense down-projection address rule and finite factor bounds. Disposable parameters are capped at 32 × 64 inside a plain module. The real path must match the one pinned Qwen target below. The canonical plan binds original matrix bytes, shape, stride, device, request, permit, arithmetic, source hashes and scope. A typed approval must match its SHA-256 and include an operator and ticket. Invalid input at binding or approval fails before any trial. The trusted caller retains denials outside the issued transaction log.
3. **Snapshot and independently predict.** Take a full native device clone and an immutable host byte copy through a uint8 view. Preserve BF16 sign bits and payload bytes. Reject a nonfinite parent. Compute only the selected column in FP32 and convert once to BF16. A separate NumPy reference widens raw 16-bit words, performs a binary32 multiply and rounds to nearest even using integer bits. Compare candidate bytes before writing. Refuse overflow before or after rounding, ineffective changes or disagreement. No weight snapshot is restored from a numerical FP32 conversion.
4. **Write once and observe.** Reserve new evidence paths and publish the approved start record first. Under an exclusive process lock and no-grad context, copy only the selected column. Synchronize, recheck identity and compare the entire matrix, including untouched columns. The trusted callback is passed no tensor. Check the full matrix again after observation. Every run records requested, attempted, written when applicable, observed when applicable, restored and terminal status, or an aborted path. Accepted means the temporary engineering observation passed. Every successful terminal event retains zero edits.
5. **Restore even after failure.** A `finally` block drains outstanding work, restores the complete target matrix from its native backup and checks raw bytes and the original binding after synchronization. A failed or partially completed restore triggers one separate rescue from immutable CPU bytes. A successful rescue still aborts the trial. If exact recovery cannot be proved, raise `RollbackError`, quarantine the process and issue no success receipt. The approved real process must terminate after one attempt regardless of outcome. An incomplete start marker also means HOLD.
6. **Verify independently.** `protocol.replay` requires the externally retained terminal digest, independent approval and original bytes. It verifies the start anchor, rebuilds the plan, reconstructs the rounded whole-matrix candidate, event order, decision, rollback and no-retention fields without CUDA or worker dispatch. A disposable observer's Boolean is an external input. The real canary additionally requires full before/during/after inventories and separate receipt reconstruction. Neither hash chains nor operator strings authenticate a human by themselves. Store the approved plan, operator ticket and receipts separately under owner control.

The implementation uses [device synchronization](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.synchronize.html) and checks [native BF16 support](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.is_bf16_supported.html) with emulation excluded. The support flag alone is insufficient. The twelve native cases must execute on the specified hardware.

## 4. Targeted evidence and traceability

The coordinator archive includes `checks/targeted.txt`, a packaged rerun, an input-report consistency check, a source and patch comparison, the changed-file SHA-256 inventory and the Windows procedure. The local run used Linux CPython 3.13.5 and NumPy 2.2.4. Only tests selected for this integration and its regression boundaries were run.

| Requirement | Test evidence | Local result |
|---|---|---|
| BF16 midpoint ties, both signs, subnormals, signed zero, overflow before and after rounding | `test_bf16_ties_both_directions_and_signed_zero`, `test_finite_fp32_rounding_to_infinite_bf16_rejected` | 2 passed on CPU |
| Exact permit, shape, source, plan and typed approval | `test_canonical_plan_and_typed_approval`, `test_exact_column_budget_and_scope` | 2 passed |
| Independent replay, altered events, old anchors, missing start, rejected observation | `test_independent_replay_and_rehashed_inconsistencies`, `test_rejected_trial_and_missing_start` | 2 passed |
| Canary approval, stale evidence, low-level release guard, emergency branch | `test_canary_denied_before_checkpoint_or_loader`, `test_unverified_or_stale_g4a_denied`, `test_real_scope_cannot_bypass_release_at_low_level`, `test_host_rollback_rescue_and_quarantine_branch` | 4 passed, host mocks for recovery |
| R1 independent replay before private access and external ledger anchors | `tests/r1/test_plan_parity.py` | 8 passed |
| Source inventory and unstable-source rejection | `InventoryTests` in `tests/r1/test_boundaries.py` | 5 passed on Linux. Windows fallback awaits execution |
| Exact native bytes, synchronization, rejection, single-use and approval | `test_exact_rounding_signed_zero_and_public_replay`, `test_rejection_and_one_shot`, `test_denial_before_write` | 3 CUDA cases unexecuted |
| Aliases, registered buffers, replacement, storage rebinding, device, dtype, gradient, stride, nonfinite products | `test_no_aliases_parameters_or_buffers`, `test_replacement_and_storage_rebinding`, `test_device_dtype_grad_stride_storage_and_shape_guards`, `test_nonfinite_candidate_never_written` | 4 CUDA cases unexecuted |
| Interrupted write, observer failure, unexpected column change, sync fault, restore retry, unverified rollback | `test_partial_write_exception`, `test_callback_exception_and_cross_column_change`, `test_sync_failure_after_write`, `test_partial_restore_retried_and_aborted`, `test_unverified_rollback_quarantines_process` | 5 CUDA cases unexecuted |

**Observed total** — 35 selected, 23 passed, 12 CUDA skips, zero failures and zero errors. This does not pass G4A. A skipped CUDA test is never counted as GPU verification.

### Windows source verification

Previously an inability to create a symlink skipped both link rejection and the following unstable-source assertion. The latter now runs in a separate test. The link control first attempts a real file symlink. Only Windows denial errors 5 and 1314 allow the fallback, which creates a temporary [directory junction](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/mklink), verifies [its type](https://docs.python.org/3.13/library/pathlib.html#pathlib.Path.is_junction) and requires the actual preservation path to reject it. A separate mocked flag test always exercises the symlink branch. A junction is distinct from a file symlink. The log identifies fallback use. Failure to create or reject the junction fails the gate. No elevation, machine policy change or integrity bypass is needed. Source extraction is checked against the externally anchored ZIP before and after the tests, including unknown files, links, junctions and Windows reparse points.

## 5. Decision gates and limits

**G4A — pending.** After independent review, run the included Windows acceptance block once in the existing environment. Require the reviewed ZIP digest, exact file bytes, confirmed RTX 4060 Laptop GPU and native BF16, all 35 targeted tests passed, 12 CUDA cases executed, zero skips, failures and errors, and an independently retained `G4A.json` digest with its matching log. Hold on any mismatch. Do not reinstall or download a replacement. Report the first failed check.

**G4B — prepared, not authorized.** A later owner action must designate an exclusive, quiescent process, a single canonical evidence root, an accepted G4A receipt and a coordinator review ticket. The offline `proposal` function would first verify all seven artifacts in the existing exact revision directory and recover original BF16 bytes from the pinned safetensors header. The owner must explicitly approve that canonical plan hash with a new ticket. `run_once` requires a distinct typed release and an affirmative owner action before entering the real path. No automatic approval, executable canary command or startup hook is supplied.

The proposed conservative choice is `model.layers.0.mlp.down_proj.weight`, shape 896 × 4864, column 0, multiplier 0.5, one attempt, zero forward calls. The layer, column and factor are engineering choices subject to approval. No behavioral evidence informed the choice. G4B would only load the verified local safetensors with remote code and online access disabled, require the exact catalog, tied head and clean loading diagnostics, hash all 291 parameter names and the registered buffer, compare the target to original checkpoint bytes, observe a nonempty bounded change and verify exact whole-model restoration. Require unchanged unrelated hashes and identities throughout, no retries after an aborted trial, an external receipt and independent `verify_receipt` replay. A verified rescue still fails this gate. A transaction-level success alone is insufficient.

**Residual risks.** The lock covers this operator in one process. The registry scan cannot discover arbitrary unregistered external tensor references, foreign CUDA pointers, competing processes or malicious Python code. Use a newly loaded, isolated model with no optimizers, concurrent streams owned by others, hooks, graph captures or external references. A lost GPU context, process termination or hardware fault can prevent rollback. Treat any uncertain state as invalid, discard that process and do not reuse its model. Restoring bytes does not reset PyTorch version counters. No full model is saved. The one-shot marker is scoped to the designated evidence directory. Custody must prevent changing roots or replaying approvals elsewhere. No mechanism here proves scientific capability, autonomous editing or recursive self-improvement.

**Stop after review.** G4A cannot grant G4B permission. Neither gate authorizes calibration, a localization panel, repair experiments or persistent model changes.
