# Location of this folder

This folder holds Miheer Kulkarni's SELF-EDIT research. Until December 2026 it was the whole of `main`. At commit `345011aad1e84c73dad27b5898f370975369bc38` every tracked file was moved into `miheer/` with `git mv`. In the same pull request the folder was renamed to `directions/self-edit/`, so that each research direction has its own folder. Every file kept its bytes and its path relative to this folder. No finding, result, limitation or evidence file was edited. `git log --follow directions/self-edit/<path>` shows each file's earlier history.

[README.md](README.md) and [RESEARCH_STATUS.md](RESEARCH_STATUS.md) are the original project documents. In them, "the repository" and repository-relative paths mean this folder.

## Repository-level files

`.gitattributes` and `.gitignore` were copied here unchanged and also kept at the repository root. The root `.gitignore` adds rules for `evals/`. `pyproject.toml` and `uv.lock` moved here because they describe the `selfedit` package in this folder.

## Verify the published checksums

Run this from `directions/self-edit/`:

```sh
shasum -a 256 -c reproducibility/PUBLICATION_SHA256SUMS.txt   # or: sha256sum -c
```

All 620 entries passed after the move. `audits/stage3/SHA256SUMS` is relative to `audits/stage3/`. Three of its entries name a bundle, a zip and a patch file that are not in this repository, so `shasum` reports them as missing. All other entries pass.

## Work from this folder

Python code finds files relative to its own location, so run everything with `directions/self-edit/` as the working directory. `audits/stage3/checks/*.py` uses the current directory as the source root.

The stage runners (`stage*.py` here and `scripts/stage*/`) were written for the original Windows research machine, so moving them does not change whether they can run:

- `stage7a.py`, `stage8a.py`, `stage8b.py`, `stage9a.py` and the runners in `scripts/stage10a`, `stage13a`, `stage13b`, `stage14b`, `stage15b`, `stage17a` and `stage18b` refuse to run unless `git rev-parse HEAD` equals their recorded `BASE` commit. That was already true on `main` before the move. To rerun one, check out its `BASE` commit, where the old root layout applies. Commit `7fb38a2f`, used by five of these runners, is not in this repository.
- `stage5.py`, `stage6a.py`, `stage6b.py`, `stage6c.py`, `stage7a.py`, `stage7b.py`, `scripts/stage12d` and `scripts/windows/` read and write under `E:\SELF-EDIT-Dev`.
- `scripts/stage14a`, `stage15a`, `stage18a` and `stage19b` take evidence archive paths as command-line arguments.

The test suites under `tests/` have no such dependencies. They pass from this folder; see the root README.
