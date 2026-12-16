# SELF-EDIT 11B.3B — Disposable FP32 transaction test

Scope: only synthetic registered FP32 tensors, not Qwen. Does not load model files or execute model forwards. No installation, download, training, or historical source edits. CUDA mode must be explicitly selected; no CPU fallback. The test fixture has two small matrices and one realistic 896 x 4864 pair, and tests center, axes, corners, four-column updates, independent CPU reference arithmetic, synchronization, rollback, rejection and quarantine. The center case has no candidate edit but the fixture restores snapshots in its finally block. The last test deliberately corrupts a disposable buffer and confirms quarantine; it must be last, in a fresh process. No security boundary against arbitrary code or external threads is claimed. The lock guards only this API. The fixture is not a production runner, has no real-model binding or signed permit/evidence replay, and has not measured model numerical uncertainty. CPU test log is included; CUDA execution must be done on the owner's device.

Run with the previously validated Python interpreter:

`E:\SELF-EDIT-Dev\.venv\Scripts\python.exe -B verify_cuda_fixture.py --device cuda:0 --disposable-only`

Expected: 15 tests, OK, DISPOSABLE FIXTURE PASS, Expected final quarantine: True, exit 0. Any failure blocks neural execution. Do not import or reuse the intentionally quarantined fixture process.
