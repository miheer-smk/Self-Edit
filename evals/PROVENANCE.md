# Provenance of `evals/`

Everything in this folder was copied from two existing branches of this repository. No results were regenerated, rerun or edited during the import. The only later changes are listed under "Edits after import".

## Sources

| Folder | Source | Commit |
| --- | --- | --- |
| `evals/` itself (the suite, except `weightbench/`) | `origin/eval-suite`, folder `eval/` | `e1ae1d726428d2af2c4bf2c5fb16b07786bd0066` (2026-12-16) |
| `weightbench/` | local `weightbench` branch, repository root | `5472e1403dffbd109cd7289dbbbd2907bfb218dd` (2026-12-16) |

The `eval/` folder on `origin/eval-suite` is identical, file for file, to `eval/` on `weightbench` at `5472e14`. Both include the Terminal-Bench Docker image change.

The `weightbench` branch has its own history: it shares no commit with `main`. Its first three commits (`8a20206`, `49a957e`, `137acab`) are also on `origin/weightbench`. The later commits `8325cc8`, `be6217a`, `83e72f1`, `14af29d`, `45f13c0` and `5472e14` existed only on the local branch at import time. Run `git log weightbench` to see the full history. That branch was left unchanged.

## What was imported into `weightbench/`

- The evaluator and tests: `evaluate.py`, `metrics.py`, `test_metrics.py` and `requirements.txt`.
- The candidate writer: `write_candidate.sh`.
- The dev-split harness and weight compiler: `fast_eval.py`, `hillclimb.py`, `export_construct.py` and `weight_compiler.py`.
- The Qwen3.5 self-edit benchmark driver: `run_qwen_self_edit_eval.py`.
- All of `results/`: the 2026-12-13 pilot, the 2026-12-14 Neon vs Opus 5.5 comparison and the 2026-12-14 Qwen3.5 self-edit runs.
- `README.md`: the original harness README.

## What was not imported

These files stay on the `weightbench` branch. They are presentation material, not evaluation code or results:

- `friday-dashboard/`. This holds a presentation page, its Playwright test and duplicate copies of the result files listed above.
- `docs/friday-presentation-brief.md`. This is a meeting brief. It quotes numbers from Miheer's branches that are not on `main` (`research/evidence-archive-2026-12-16`, `paper1-research-2026-12-07`).
- The branch-root `.gitignore`. Its patterns are merged into the repository-root `.gitignore`.

## Verify the copy

From the repository root, with both source branches available locally:

```sh
for f in $(cd evals/weightbench && git ls-files); do
  [ "$(git rev-parse weightbench:$f)" = "$(git hash-object evals/weightbench/$f)" ] || echo "differs: $f"
done
for f in $(git ls-tree -r --name-only origin/eval-suite eval/ | sed 's#^eval/##'); do
  [ -f "evals/$f" ] && [ "$(git rev-parse origin/eval-suite:eval/$f)" = "$(git hash-object evals/$f)" ] || echo "differs: $f"
done
```

Only the files listed under "Edits after import" should be listed.

## Edits after import

- The suite moved up from `evals/eval/` into `evals/`, so its Python package is now `evals` and its commands run from the repository root. `from eval.` imports and `eval/...` paths were renamed to `evals` in `backends.py`, `compare_runs.py`, `prepare_benchmarks.py`, `run_eval.py`, `runners/gpqa.py`, `runners/gsm8k.py`, `runners/terminal_bench.py` and `tests/test_eval_suite.py`. Nothing else in them changed.
- `README.md`: the suite's README was merged into `evals/README.md`, which lists every benchmark and how to run it.
- `weightbench/results/2026-12-13/README.md`: changed "From the repository root" to name `evals/weightbench/`, because the harness root moved.
- `weightbench/results/2026-12-14-qwen-self-edit/README.md`: new. It describes the files in that folder, which had no README; the result files are unchanged.
