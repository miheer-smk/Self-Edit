# Reproducibility

Base main commit: `345011aad1e84c73dad27b5898f370975369bc38`. This overlay retains the existing historical files and introduces Paper 1 documentation and eligible evidence. It does not rerun GPU inference.

## CPU checks
From a checkout of the branch, use Python 3 with NumPy installed:

```bash
python paper1/scripts/verify_snapshot.py
```
This verifies file bytes against the package manifest and recalculates the saved S4 margin summaries, N4H counts and S3 aggregate counts. It does not prove source dataset extraction or semantic validity.

For full archival Stage 18B replay, use the privately retained original ZIP (SHA-256 in source archive inventory), not the reduced public directory:

```bash
python paper1/methodology/replay_and_checks.py /path/to/SELF-EDIT_Stage18B_Evidence.zip /path/to/new_replay.json
```
Original runners can require specific Windows E: paths, pinned checkpoints, authorization artifacts and dependency versions. Do not execute them blindly. P1-N5/N7 require original gated DOVE Parquet records and N5 grids; P1-S3 requires private judgments and keys. N7 copies with anonymized level names are not byte-identical originals. No claims of portable end-to-end reproduction or fresh inference are made.

See `provenance/source_archives.json`, `provenance/member_release_manifest.json`, and `provenance/public_files.json`. The public file manifest excludes itself; ZIP SHA-256 is supplied outside the ZIP. All existing inherited files remain outside the overlay manifest.
