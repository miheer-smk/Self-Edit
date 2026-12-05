# SELF-EDIT Stage 3 | Validation parity and read-only architecture inspection

**4 December 2026 · Review candidate · Synthetic CPU checks only**

**Decision requested** — Have the coordinator reproduce the correction and review the read-only interface. Hold every real checkpoint, DGX action and scientific run. The earlier 30/30 CPU result belongs to R1. This revision has 21 new tests and needs its own independent run with PyTorch installed.

## 1. What changed and why

The supplied coordinator ZIP `SELF-EDIT_R1_Source(1).zip` has SHA-256 `c4ce8d492742658e4c1689bbb55c1327a9f9b4872296a60b475779e64f339a16`. It matches the preserved R1 archive. The isolated local branch `stage3/r1-parity-inspection` starts at `cc3395944487fc6c96e9a3b6c498df1584cc6f4b`. That commit and its original-source parent remain available. Both identifiers refer to the local review history.

**Finding reproduced.** Starting with the normal frozen synthetic ledger, change clean cell `[0,2]` from negative zero to `0.3`, rebuild that image, recompute the internal plan approval digest and keep the recorded events and decision intact. Allowed columns are 0 and 1. No diagnostic or development item queries column 2. The plant images are unchanged. R1 reconstructed decisions from the plants without repeating every clean-versus-plant constraint. The internally consistent hash could therefore accompany an invalid plan. This exercise changes no externally held receipt and demonstrates no defeat of the ledger digest.

| Public-only check | Preserved R1 | Stage 3 |
|---|---|---|
| Unchanged ledger | PASS | PASS |
| Worker on changed plan | Rejected, synthetic defect outside allowlist | Same rejection |
| Replay on changed ledger | Accepted inconsistent plan | Rejected, synthetic defect outside allowlist |

The coordinator bundle contains `checks/reproduce.py` and both captured outputs. Run this script from either source root. It creates no private data.

### One contract, two independent decision paths

`contract.plan` now constructs a canonical public plan. It also checks clean diagnostic labels, previously checked only at the start of worker decisions. `contract.validate_plan` rebuilds that plan from decoded public inputs and canonical tensor images and checks its full digest against the approval. `decide.plan` and `decide.environment` remain importable. The worker still requires a typed approval, detaches caller data, checks the exact plan digest, validates, then performs the CPU fixture trials. A clean-label mismatch now fails at plan validation, before any trial or abort ledger. A valid plan with no eligible defect still generates an aborted worker ledger.

| Invariant reviewed | Resolution |
|---|---|
| Every plant, including unselected plants | Same finite canonical images, dtype, shape and byte equality with clean on every disallowed column, including signed zero |
| Public data | Both roles required, grouping and unique predicates checked, every address inside the matrix, consistent clean diagnostic labels and rebuilt public digest |
| Permit and script | Exact address, permit columns within width, budget, nonempty ordered request list, legal backend, nonnegative integer seed and nonblank run ID. Invalid individual requests remain auditable rejection events. |
| Identity and configuration | Canonical schema, target, fixture flag, policy, public hash, complete environment and R1 source hashes. Missing and extra plan fields fail. |
| Ledger vs operator | Worker requires explicit `Approval`. Replay requires exact frozen envelope, event list and approval fields with nonblank operator and ticket. External custody authenticates the approved bytes. A free-form name alone proves no identity. |
| Independent computation | Worker executes bounded, rollback-only trials. Evaluator reconstructs ranking, stable ties, initial scores, request validity, arithmetic, every transition, stop reason and retained image. It never calls `_decisions` or `_trial`. The two paths share the public contract, permit, scalar scoring and image primitives. |

**Order of access** — `release` first verifies the externally anchored canonical ledger bytes. It completes the public plan and event checks before reading the private commitment. Only after checking the split receipt and public digest does it create the exclusive opening marker, read the sealed items and publish a report. No return path supplies private scores to the worker. The negative tests supply a fresh synthetic ledger anchor to exercise semantic rejection and count exactly one bound read, with no publication. A separate valid-but-altered ledger fails against the original anchor before replay is called.

**Compatibility trade-off** — The original worker rebuilt the complete environment. The evaluator now does the same. For this synthetic revision, run both in matching Python, OS/kernel, architecture, package and source environments, with separate data access. A changed environment or a pre-fix source digest fails. Preserve R1 ledgers with the original pinned code and review them under that history. Do not rehash or rewrite them for Stage 3. The fixture schema stays at `selfedit.r1.synthetic.v1` and the source digest distinguishes implementations. Separate access controls and externally stored receipts are still necessary. Python module separation and file modes do not provide hostile-process isolation.

## 2. Code surface

| Change relative to R1 | Responsibility |
|---|---|
| Modified `selfedit/r1/decide.py`, `selfedit/r1/final.py` | Share the plan contract and retain separate execution and public reconstruction |
| Added `selfedit/r1/contract.py` | Canonical construction, environment and replay validation |
| Added `tests/r1/test_plan_parity.py` | Eight parity, custody and event regression tests |
| Added `selfedit/inspection/__init__.py`, `catalog.py` and `routing.py` in that package | Immutable physical and logical descriptors, config adapters, logical memory accounting and supplied router observations |
| Added `tests/inspection/metadata_fixtures.py`, `test_catalog.py` and `test_routing.py` | Thirteen metadata and router tests |
| Added `docs/Stage3.md` | This report and review protocol |

No historical experiment, result, dependency declaration, R1 test, historical inventory, R1 operator, scoring implementation or prior R1 report was edited. The inventory covers the 20 supplied historical files. Historical raw run directories were absent from the original source archive. Their scientific results remain outside this verification.

## 3. Read-only interface

`selfedit.inspection` has no model loader, forward call, hooks, CUDA operation, optimizer, proposal dispatcher or transaction dependency. Inputs are trusted config mappings, an iterable of named objects exposing only shape and dtype, and optionally detached CPU routing arrays captured elsewhere. Test stubs refuse tensor indexing and writes. Normal Python property getters and iterators are trusted code. This API does not sandbox arbitrary supplied objects.

| Operation | Output and limits |
|---|---|
| `identify(config)` | Frozen family, dimensions, attention grouping, experts, top-k and normalization. Checks model type and architecture class when supplied. A structural match does not establish checkpoint identity. |
| `describe(config, named_parameters, fused_order=...)` | Sorted immutable name, shape, dtype, layer, component and physical expert ID records. Requires complete recognized MLP and router coverage. Other parameters are listed as restricted. No tensor object is retained. |
| `catalog.projection(layer, part, expert)` | Returns only a physical descriptor and half-open axis ranges. Part is gate, up or down. Dense takes no expert. A router, attention, embedding, norm or output head cannot be requested through this method. Even a recognized projection has no write capability. |
| `catalog.memory(batch=..., tokens=...)` | Logical bytes for supplied parameters, MLP plus routers, full-history KV and optional FP32 routing logits. No allocation or peak prediction. |
| `inspect_router(catalog, layer, logits, mask=..., ids=..., weights=...)` | Immutable per-token observations. Only existing finite CPU NumPy arrays, shape `[T,E]` or `[B,S,E]`. Boolean masks preserve original coordinates. Optional IDs and weights must arrive as a pair with matching top-k shape. |

The adapters support the following structural subsets, transcribed from public configurations for synthetic testing. The profiles omit unrelated fields. No real model instance or parameter was accessed.

| Provisional use | Family | Layers | Hidden / MLP width | Q / KV / head width | Experts / selected | Top-k renormalization |
|---|---|---:|---:|---:|---:|---|
| [Qwen2.5 0.5B control](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/main/config.json) | qwen2 | 24 | 896 / 4864 | 14 / 2 / 64 | dense | n/a |
| [Qwen2.5 1.5B capacity comparison](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json) | qwen2 | 28 | 1536 / 8960 | 12 / 2 / 128 | dense | n/a |
| [OLMoE 1B-7B 0125 Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/blob/main/config.json) | olmoe | 16 | 2048 / 1024 | 16 / 16 / 128 | 64 / 8 | off |
| [Qwen3 30B-A3B Instruct 2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/raw/main/config.json) | qwen3_moe | 48 | 2048 / 768 | 32 / 4 / 128 | 128 / 8 | on |

OLMoE takes `intermediate_size` for its expert width. Qwen3 takes `moe_intermediate_size` and the explicit `head_dim`. Using its dense width 6144 or inferring 2048/32 would give wrong shapes or cache estimates. Qwen3 support here requires all layers sparse, `decoder_sparse_step=1` and an empty `mlp_only_layers` list.

### Physical layouts and router evidence

All recognized names below follow `model.layers.L.mlp.`. Let H be hidden size, I projection width and E expert count.

| Layout | Suffix and expected shape |
|---|---|
| Dense | `gate_proj.weight` and `up_proj.weight` are [I,H]. `down_proj.weight` is [H,I]. |
| Separate experts | Same three suffixes prefixed by `experts.N.` for each N from 0 through E−1 |
| Fused experts | `experts.gate_up_proj` is [E,2I,H]. `experts.down_proj` is [E,H,I]. Axis 0 identifies the expert. Require an explicit `fused_order=("gate","up")` attestation before interpreting axis 1 halves. |
| Router | `gate.weight` is [E,H]. It is distinct from the MLP gate projection and always read-only. |

Fused shapes alone cannot prove projection order. Verify the pinned implementation or conversion map before providing the attestation. Unsupported transpositions, duplicate names, missing experts, unexpected MLP names, mixed layouts, invalid dimensions and unsupported dtypes fail closed. The interface expects complete unsharded logical MLPs. It does not certify non-MLP coverage, aliases, storage strides, quantization, wrapper prefixes, distributed ownership or a match between disk shards and runtime packing.

The routing reference computes FP32 softmax and top-k, applies the selected family’s normalization rule and marks cutoff ties. Derived routes use stable expert-index order on ties. A different valid observed tied set is allowed. IDs must be unique in range and select top-k probabilities. Observed weights are compared in ID order (`rtol=1e-5`, `atol=1e-7`) on unmasked tokens. Only caller-supplied pairs are labeled observed. Logits alone support a derived reference, never evidence of actual dispatch. Masked positions are omitted from comparison, with global structural, finiteness and range checks still enforced. No expert output, causality or localization is inferred.

The public [Qwen2](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py), [OLMoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/olmoe/modeling_olmoe.py) and [Qwen3 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py) implementations informed these candidate patterns. Current MoE code can cast selected weights back to the logits dtype. The strict synthetic FP32 tolerances may reject rounded BF16 outputs. A future gate must verify the cast point and rounding against a separately specified dtype-aware reference before interpreting a mismatch. The linked main branches can change and are not dependency pins.

## 4. Memory and DGX Spark compatibility plan

**Estimates only.** The second column uses rounded public file listings in decimal units converted to GiB. Qwen3 uses the repository total as an approximate proxy. The last three columns come from `checks/memory.py` using synthetic shapes, batch 1, 2,048 cached positions, BF16 weight and cache elements, and optionally retaining FP32 logits for every router. No memory was allocated for any checkpoint.

| Candidate and public file listing | Approx. stored GiB | MLP + routers GiB | KV MiB | Router logits MiB |
|---|---:|---:|---:|---:|
| [Qwen2.5 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main) | 0.92 | 0.5845 | 24 | 0 |
| [Qwen2.5 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/main) | 2.88 | 2.1533 | 56 | 0 |
| [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/tree/main) | 12.89 | 12.0039 | 256 | 8 |
| [Qwen3 MoE](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/main) | 56.9 | 54.0234 | 192 | 48 |

The MLP column is a subset of the full weight budget and must not be added to the stored total. Logical parameter bytes sum the product of the dimensions times the dtype width for each name supplied. Tied weights can be counted twice if both aliases are supplied. The fixtures supply only MLP and router metadata. All experts are included, regardless of top-k. KV bytes equal `2 × layers × batch × positions × KV heads × head width × element bytes`. Full routing logits use `4 × layers × batch × positions × experts` bytes. Disabling KV caching or streaming only a subset changes those components. Loading copies, dtype conversion, runtime packing, attention/activation buffers, output logits, host records, Python objects, allocator reserves and other services can dominate peak usage. Use measured peaks to refine these estimates.

### Non-disruptive setup proposal only

The owner reports a GB10 with about 121 GiB recognized by Linux and an existing NIM service. No live machine, service, driver or free-memory state was checked here. NVIDIA describes [shared DRAM and the limitations of nvidia-smi memory reporting](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html). Count CPU and GPU use against one pool. Never treat a nominal machine capacity or an old `MemAvailable` reading as a reservation.

1. **Observe only after approval.** Record OS, kernel, ARM64 architecture, driver, Docker and NVIDIA container runtime versions, existing container IDs and health, disk, NIM resource use, free swap and a representative time series of `MemAvailable`. Use existing NIM monitoring for latency and health. Do not send test traffic to the service. The following proposed commands only read status and do not pull or launch anything.

```bash
uname -m
uname -r
cat /etc/os-release
nvidia-smi
docker version
docker info --format '{{json .Runtimes}}'
docker ps --format '{{.ID}} {{.Names}} {{.Image}} {{.Status}}'
docker stats --no-stream --format '{{.Name}} {{.MemUsage}} {{.CPUPerc}}'
grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
df -h "$HOME"
```

2. **Resolve an image before building.** NVIDIA uses `nvcr.io/nvidia/pytorch:25.11-py3` in a [Spark example](https://build.nvidia.com/spark/unsloth/instructions). This is a candidate reference only. The [release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-11.html) and [container matrix](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-01.html) list CUDA 13.0.2 and a PyTorch 2.10 development build for 25.11. The coordinator ran a distinct CPU distribution. Verify the exact Linux ARM64 manifest, image digest, host driver support, GB10 kernel support, available disk, Python ABI and native BF16 capability. The repository requires Python ≥3.13. If the candidate image falls short, hold and select a compatible supported image or submit a separate compatibility proposal. Do not change the project requirement or overwrite the image’s optimized torch package to force compatibility.
3. **Isolate dependencies and data.** After permission, use a separate immutable derived image with exact compatible Transformers, NumPy, tokenizers, safetensors and transitive versions locked for ARM64. Check package consistency, record image and environment digests, and verify all three architecture classes resolve locally without remote code. Keep weights, caches and logs in dedicated project paths. Mount reviewed source and approved model snapshots read-only. Keep directories for historical evidence and sealed data unmounted. Disable network for verification, use a non-root user, private IPC, bounded shared memory, no ports and no Docker socket. Never modify NIM containers, caches, mounts, networks, driver or daemon configuration. No pruning, restarts, cache dropping or service shutdown.
4. **Admission and stop rule.** Before any GPU activity require a service-owner-approved idle window, health and latency limits, and a conservative upper bound for the full project peak. Require minimum observed available memory above that bound **plus** an agreed reserve for OS, NIM growth and uncertainty. Account for load-time duplication. If the bound, baseline or reserve is missing, hold. Shared GPU scheduling can still affect NIM even when memory fits. If uninterrupted performance must be guaranteed, use a separate machine. Never assume Docker memory controls guarantee GPU isolation. Stop only the research workload on health deterioration, sustained new swapping, reserve breach or exceeded service limits. Record the before/after service identity and status. Qwen3 remains deferred until independently budgeted.

### R1 transaction limits

`selfedit/r1/operator.py` accepts writable contiguous finite CPU matrices of at most 32 × 64, with little-endian FP16, FP32 or FP64 elements. The optional torch path requires detached, contiguous, strided CPU tensors without gradients. It uses `detach().numpy()`, CPU copies, a full image and byte checks. Its existing permit addresses only a Qwen2.5 0.5B-style dense down projection in layers 0–23. The inspection catalog neither expands the permit nor passes real parameters into that code.

The CPU path does not support BF16, CUDA storage, multi-device aliases, noncontiguous views, fused rank-three experts, asynchronous kernels, concurrent readers, mixed precision, quantization or restoration following a device fault. Casting to FP32 to compare values cannot establish restoration of original storage bytes. A separately authorized future transaction design would need exclusive ownership, exact storage identity and alias checks, device-native same-dtype snapshots, guarded synchronization before observations and post-rollback comparisons, independent changed-region verification, native byte checks including signed zero, and failure-injection tests. Invalidate the whole trial and discard the process if restoration cannot be proved. No such backend is implemented. Routers remain outside any edit scope.

## 5. Proposed engineering gates for later review

**None of these real-environment or checkpoint steps ran.** Each gate requires its stated evidence. A failure stops that track. Passing an engineering check authorizes no scientific study.

| Gate | Minimum evidence to pass | Hold if |
|---|---|---|
| G0 — coordinator replication | Recompute the bundle hashes against a separately conveyed digest, compare all 20 historical files, apply the patch to clean R1, reproduce the before/after case, run all 51 tests with CPU PyTorch available, zero failures, errors or skips. Review the denial of private access. | Any discrepancy, or an unresolved portability issue |
| G1 — environment only | Explicit owner approval, NIM resource plan above, pinned image and package manifest, supported GB10 and BF16 confirmed with separately approved tiny device-only checks. Rerun the synthetic suite. | Unknown ABI, unsupported kernels, missing reserve or service risk |
| G2 — metadata only per checkpoint | Separately approved immutable revision, license, config, tokenizer, shard index and hashes. Reconcile 100% of expected MLP paths, shapes, dtypes, layers, router count, expert count and packing map against config and pinned implementation. Document ties, unmapped keys and all storage aliases. | Any missing or unexplained descriptor, ambiguous ordering or unbudgeted load |
| G3 — read-only runtime check | After specific inference permission, one model at a time. Use a fixed tiny public synthetic token sequence, one batch, evaluation mode, no sampling, no edits, cache disabled, no private records. Compare a baseline and an instrumented pass with the same deterministic settings. Require finite outputs, matching token shapes and unchanged parameter bytes. Require equal output bytes under the chosen deterministic mode or stop for a reviewed numerical policy. Record actual memory peaks and NIM health. | Any altered parameter, instrumentation effect, nondeterminism, capacity breach or service impact |
| G4 — MoE observation only | On the same approved input capture one-to-one layer and token alignment, expert dimension E, unique valid top-k IDs and normalized or unnormalized weights as specified. Compare every unmasked row against an independent dtype-aware reference, flag boundary ties, verify the actual dispatch IDs if available and remove all instrumentation. Dense control must expose zero routers. | Derived logits alone cannot certify dispatch. Hold if the path is unavailable, reference rounding is unresolved, or any unexplained disagreement remains. |

Run the smallest dense control first. OLMoE can then test expert-specific inspection with a smaller resident-weight burden than Qwen3. The 1.5B dense comparison is useful if a later question concerns capacity. The larger MoE is a replication candidate only after verifying the first MoE path and memory envelope. Different training histories, tokenizers and architectures prevent a direct dense-versus-MoE difference from identifying a causal effect of sparsity. None of these checks tests cue interpretation, autonomous localization, editing efficacy or recursive improvement. The 24-case calibration and 192-panel study stay on hold.

## 6. Executed results and requirement-to-test matrix

Local Linux CPython 3.13.5, NumPy 2.2.4. The supplied CPU PyTorch package was unavailable locally. CUDA devices were hidden and offline flags set. No checkpoints, dependencies or containers were downloaded. No real inference, DGX access or GPU work occurred.

```text
PASS 20 original files vs R1 historical inventory
PASS parse, compile and static import checks on 17 Python files
Ran 51 tests in 0.687s

OK (skipped=1)
Ran 51 passed 50 skipped 1 failures 0 errors 0
```

This is the initial combined run recorded in `checks/unittest.txt`. The exact packaged-source rerun is logged separately in `checks/packaged-source-tests.txt`. The 21 additions all passed. The 30 original tests produced 29 local passes plus the existing `test_optional_real_cpu_torch_parameter` skip. The coordinator reported all 30 original tests passing with Python 3.13.5, NumPy 2.3.5 and PyTorch 2.10.0+cpu in 5.378 seconds. That unmodified R1 result cannot fill this revision’s skip.

Test names omit the `test_` prefix. The unchanged [R1 matrix](R1.md) in the source maps all 30 inherited cases individually. The rows below cover the added cases and the main retained controls. The standalone copy of this report is identical to `docs/Stage3.md`. Open the sibling `docs/R1.md` from the source ZIP for the historical matrix.

| Requirement | Check or evidence | Local result |
|---|---|---|
| Rehashed wrong-column clean cell, guard against unselected-plant and signed-zero changes | `coordinator_rehashed_clean_outside_columns`, `signed_zero_in_unselected_plant` | Pass |
| Diagnostic truth, public bounds and canonical plan parity | `clean_diagnostic_labels`, `out_of_bounds_public_item_with_new_public_digest`, `rehashed_contract_variants` | Pass |
| External anchor order and rejection before private commitment, marker or items | `external_anchor_precedes_semantics`, `envelope_events_and_approval` and the common `blocked` assertion in parity tests | Pass |
| Independent public replay including failed requests and tampered events | `independent_replay_including_rejected_requests`, `public_replay_rejects_rewritten_event_before_opening` | Pass |
| Four family/size profiles, dimensions, layer and expert coverage, unknown configurations | `four_synthetic_profiles`, `unsupported_configs` | Pass |
| Separate/fused layout ranges, gate versus router, missing or malformed metadata | `fused_ranges_and_router_boundary`, `fusion_requires_declared_order`, `partial_duplicate_mixed_and_malformed_layouts` | Pass |
| Read-only descriptors and restricted components | `dense_boundary_and_restricted_inventory`, `no_tensor_references_or_mutable_output` and static import review | Pass |
| Full expert memory, dtype bytes and KV/logit scenarios | `memory_components_and_no_active_expert_discount`, `four_synthetic_profiles`, `checks/memory.txt` | Pass, logical estimates only |
| Distinct observed and derived routing, normalization and masked cutoff ties | `derived_and_observed_are_distinct`, `qwen3_normalization`, `mask_and_cutoff_ties` | Pass |
| Invalid router data, layers, IDs, weights and dense misuse | `invalid_observed_pairs`, `invalid_logits_mask_layer_and_dense` | Pass |
| Historical evidence, split and leakage controls | `new_copy_and_external_anchor`, `group_template_text_predicate_and_id_leakage`, `private_substitution_in_fresh_processes`, `decision_can_finish_with_private_files_offline` | Pass |
| Operator approval, event accounting, rollback and finite arithmetic | `explicit_approval_binds_all_inputs`, `budget_counts_invalid_requests_and_preserves_actual_attempts`, `exact_column_and_bitwise_restore_even_signed_zero`, `nonfinite_product_never_reaches_observer` | Pass |
| Real detached CPU PyTorch parameter | `optional_real_cpu_torch_parameter` | Skipped locally |
| Byte preservation, patch application and packaging | `checks/packaging.txt`, `checks/packaged-source-tests.txt` | See bundle receipts |
| Real hardware, native CUDA/BF16 transactions, checkpoint loading and live routing | Proposed G1–G4 and separate future transaction design | Unverified and outside authorization |

### Reproduction and immediate action

Give `SELF-EDIT_Stage3_Coordinator.zip` and the separately reported bundle digest to the independent coordinator. Keep the original R1 ZIP. Extract the coordinator bundle into an empty directory. On Linux with the coordinator’s existing CPU Python environment, run the block below from the extracted directory containing `SHA256SUMS`. It verifies the included files, refuses an existing extraction destination, and runs only the synthetic suite, public reproducer and metadata arithmetic. No package installation is necessary in the reported coordinator environment.

```bash
set -eu
sha256sum -c SHA256SUMS
test ! -e SELF-EDIT_Stage3
python -B -m zipfile -e SELF-EDIT_Stage3_Source.zip .
cd SELF-EDIT_Stage3
export CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B ../checks/verify.py
python -B ../checks/reproduce.py
python -B ../checks/memory.py
```

Confirm the summary says 51 passed and zero skipped as well as zero errors and failures. The verifier allows the known optional skip so that NumPy-only hosts can collect evidence. That skip does not pass G0. Both altered-plan calls must print `REJECTED (synthetic defect outside allowlist)`, while unchanged replay must pass. For a source-only checkout, use `python -B -m unittest discover -s tests/r1 -v` and `python -B -m unittest discover -s tests/inspection -v` separately.

To inspect the patch, extract a **separate clean R1 copy** and run `git apply --check /absolute/path/to/SELF-EDIT_Stage3_vs_R1.patch` from its source root. The packaged Stage 3 tree already contains the changes. The included `checks/packaging.txt` records the applied tree equality check. Never apply a patch to historical results or use old ledgers as new evidence.

**Stop here.** Return the independent verification log and review findings to the owner. Resolve any discrepancy before seeking separate written approval for the first environment-only gate. No real-model, service or experimental action is implied by receipt of the package.
