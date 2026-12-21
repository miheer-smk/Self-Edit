"""Paper 1 paired-flip comparator for baseline vs. edited evaluation runs.

Usage:
  python3 -m evals.compare_runs evals/results/base.json evals/results/edited.json
  python3 -m evals.compare_runs evals/results/base.json evals/results/edited.json --latex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.scoring import compare_eval_runs


def format_icml_latex_rows(diff: dict) -> str:
    lines = [
        r"% ICML booktabs paired-flip summary",
        r"\begin{tabular}{lrrrrrl}",
        r"\toprule",
        r"Benchmark & $N$ & Base & Edited & $\Delta$ & $+ / -$ Flips & Gate \\",
        r"\midrule",
    ]
    for name, b in diff["benchmarks"].items():
        gate = "PASS" if b["zero_regression_gate"] else "FAIL"
        lines.append(
            f"{name} & {b['n_paired']} & {b['before_correct']} ({b['before_accuracy']*100:.1f}\\%) & "
            f"{b['after_correct']} ({b['after_accuracy']*100:.1f}\\%) & {b['net_delta']:+d} & "
            f"+{b['n_gains']} / -{b['n_regressions']} & {gate} \\\\"
        )
    ov = diff["overall"]
    ov_gate = "PASS" if ov["zero_regression_gate"] else "FAIL"
    lines.extend(
        [
            r"\midrule",
            f"\\textbf{{Total}} & {ov['n_paired']} & {ov['before_correct']} & {ov['after_correct']} & "
            f"{ov['net_delta']:+d} & +{ov['n_gains']} / -{ov['n_regressions']} & {ov_gate} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--latex", action="store_true", help="Print ICML booktabs LaTeX table.")
    args = parser.parse_args()

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    diff = compare_eval_runs(base, cand)

    if args.latex:
        print(format_icml_latex_rows(diff))
    else:
        print(json.dumps(diff, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
