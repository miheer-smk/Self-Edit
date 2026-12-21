# SELF-EDIT Stage 3 independent review

Start with **SELF-EDIT_Stage3_Review.md**. Section 6 contains the reproduction commands. Extract the entire coordinator ZIP before running them. The adjacent source ZIP is the complete updated tree. The patch is only for a separate clean R1 copy. The optional Git bundle contains all three local commits from the supplied baseline through the review candidate, including the R1 parent. It is unnecessary for running the tests.

The review evidence in **checks/** includes the public-only reproducer, before and after outputs, verification script, initial and packaged test logs, synthetic memory arithmetic, and patch and history checks. SHA256SUMS covers all files in this directory tree except itself. Check the separately conveyed coordinator ZIP digest before relying on these internal checksums.

Review only. No model operation, GPU task, NIM service change, calibration or scientific experiment is authorized. The existing CPU PyTorch test must be independently rerun with PyTorch available.
