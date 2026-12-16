# Retrospective quantitative figures

These five figures are original visualizations of existing results. No new model execution, training, parameter loading or editing was used.

Run from this directory in an environment with Python, NumPy and Matplotlib:

```sh
python generate_figures.py
```

The script reads only the bundled `figure_data.json` and writes PNG figures. Plot styling may differ across Matplotlib versions; the numeric aggregate data are fixed.

## Source mapping and limitations

| Figure | Data source |
|---|---|
| 01: Reference-assisted localization | Original private benchmark `LocalizationResults-20261215-220057/results.json` and its manifest, exact SHA-256 matched to the owner's inventory and recorded in the aggregate data. No selected-coordinate lists or complete prompts are published. |
| 02: Frozen candidate and transaction | Public original support reduction, exact weight-equivalence and transaction result JSONs in the parent archive. |
| 03: Earlier ablation churn | Inherited Paper 1 README, Stage 17A and Stage 18B evidence. |
| 04: Fixed public-development capability transfer | Public fixed-candidate capability transfer result JSON, semantic grading per domain. |
| 05: Mathematical oracle query requirements | Published mathematical-closure ZIP, exact arithmetic results and associated conditional analytic proof. |

The figures use descriptive, finite counts rather than claiming confidence intervals or a population-wide preservation guarantee. The adaptive oracle query count is a sufficient upper bound, not a proved optimum. The injected-fault benchmark is reference-assisted and not a demonstration of natural fault diagnosis.

The parent archive's original SHA-256 ledger is untouched. This directory is a subsequent visualization-only addition.
