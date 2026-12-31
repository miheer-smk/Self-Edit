"""Draw the first-run chart from results.json.  Usage: python3 plot_results.py results.json chart.png"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
r = json.load(open(src))
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
INK, SOFT, GRID, BLUE, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#b4b4b4"
ROWS = [("loud_64cols_x20", "64 columns ×20"), ("loud_layer_x10", "Whole layer ×10"),
        ("suppressed_layer_x0.05", "Whole layer ×0.05"), ("subtle_layer_x2", "Whole layer ×2")]


def total(fault, arm, key):
    return sum(m[key] for m in r["faults"][fault][arm].values())


def pct(a, b):
    v = 100 * a / b
    return "100%" if a == b else "0%" if a == 0 else f"{min(v, 99.9):.1f}%" if v > 99 else f"{v:.0f}%"


fig, axes = plt.subplots(1, 2, figsize=(13, 7), dpi=150, facecolor="white", sharey=True)
fig.subplots_adjust(left=0.145, right=0.965, top=0.70, bottom=0.13, wspace=0.13)
panels = [(axes[0], "fixed", "broken", "Broken answers fixed", "Higher is better"),
          (axes[1], "kept", "intact", "Working answers still correct", "Higher means less collateral damage")]
for ax, k, n, title, sub in panels:
    for i, (fault, _) in enumerate(ROWS):
        den = total(fault, "median_mad", n)
        if den < 30:
            ax.text(1.5, i, f"Only {den} answers still worked after the fault, too few to judge",
                    va="center", fontsize=10.5, color=SOFT)
            continue
        for arm, color, dy in (("median_mad", BLUE, -0.17), ("random_edit", GRAY, 0.17)):
            num = total(fault, arm, k)
            ax.barh(i + dy, 100 * num / den, height=0.30, color=color, zorder=3)
            ax.text(100 * num / den + 1.5, i + dy, f"{pct(num, den)}", va="center", fontsize=12,
                    color=INK, fontweight="semibold" if arm == "median_mad" else "normal")
            if arm == "median_mad":
                ax.text(100 * num / den + 12.5 if num / den < .95 else 100 * num / den - 2, i + dy, f"{num:,} of {den:,}",
                        va="center", ha="left" if num / den < .95 else "right", fontsize=10,
                        color=SOFT if num / den < .95 else "white", zorder=4)
    ax.set_xlim(0, 113)
    ax.set_ylim(len(ROWS) - 0.45, -0.55)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], color=SOFT, fontsize=10.5)
    ax.set_yticks(range(len(ROWS)), [l for _, l in ROWS], fontsize=12.5, color=INK)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.axhline(0.5, color=GRID, lw=1.2, zorder=0)
    for t in ax.texts:  # keep gridlines from running through labels
        if t.get_color() != "white":
            t.set_bbox(dict(facecolor="white", edgecolor="none", pad=1.2))
            t.set_zorder(2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=14, fontweight="semibold", color=INK, pad=26)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=11, color=SOFT)

fig.text(0.03, 0.935, "Locality and generalization test cases for the benchmark",
         fontsize=20, fontweight="bold", color=INK)
fig.text(0.03, 0.888, f"First run: {r['n_cases']:,} prompts on Qwen2.5-0.5B-Instruct. A simple repair fixes whole-layer faults but struggles with a column fault. Baseline, not V2.",
         fontsize=12.5, color=SOFT)
for x, c, t in ((0.03, BLUE, "Simple repair (median/MAD)"), (0.245, GRAY, "Random edit of equal size")):
    fig.patches.append(plt.Rectangle((x, 0.836), 0.011, 0.020, transform=fig.transFigure, color=c))
    fig.text(x + 0.017, 0.846, t, fontsize=12, color=INK, va="center")
fig.text(0.03, 0.035, "One small model, one location per fault, one random seed. Counts only prompts the healthy model answered correctly.",
         fontsize=10.5, color=SOFT)
fig.savefig(out, facecolor="white")
