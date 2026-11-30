# -------------------------
# Create poster and report figures from final evaluation results
#
# For the test subjects:
#   step1: load the summary results for all conditions
#   step2: compare HR errors across methods
#   step3: compare background changes
#   step4: plot pulse visibility against clipping
#
# Outputs:
#   hr_mae.png       HR error for each condition
#   background.png   change outside the face
#   tradeoff.png     pulse visibility versus clipping
# -------------------------

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Paths and settings
root = Path(__file__).resolve().parents[2]
in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results_final" / "summary" / "summary_long.csv"
out_dir = in_path.parent.parent / "figures"
out_dir.mkdir(parents=True, exist_ok=True)

SET = "test"
CONDS = ["clean", "motion", "illum", "motion_illum"]
COND_TITLE = {
    "clean": "Clean",
    "motion": "Motion",
    "illum": "Illumination",
    "motion_illum": "Motion + illumination",
}

GREY = "#8a8a85"
BLUE, BLUE_DARK = "#2a78d6", "#1c5cab"
ORANGE, YELLOW = "#eb6834", "#eda100"
INK, INK_MUTED, GRID, SURFACE = "#2b2b29", "#6b6b66", "#e4e3df", "#ffffff"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_MUTED,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
})


# Load test results
# d[(condition, method)] contains the metrics needed for plotting
d = {}
n_subj = 0
with open(in_path, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["set"] != SET:
            continue
        d[(r["condition"], r["method"])] = {
            k: float(r[k]) for k in ("win_MAE", "clip", "pulse", "bg", "alpha")
        }
        if r["method"] == "adp_full":
            n_subj = int(r["n_subjects"])

missing = [c for c in CONDS if (c, "adp_full") not in d]
if missing:
    raise ValueError(f"Missing {SET} results for adp_full: {', '.join(missing)}")

tag = f"{n_subj} test subjects"


def v(c, m, k):
    return d.get((c, m), {}).get(k, np.nan)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def grouped_bars(metric, bars, ylabel, title, fname, fmt, label_all=False):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    n = len(bars)
    width = 0.8 / n

    for k, (m, label, col) in enumerate(bars):
        xs = [i + (k - (n - 1) / 2) * width for i in range(len(CONDS))]
        ys = [v(c, m, metric) for c in CONDS]
        ax.bar(xs, ys, width=width * 0.9, color=col, label=label,
               zorder=2, edgecolor=SURFACE, linewidth=2)

        if label_all or m == "adp_full":
            for x, y in zip(xs, ys):
                if np.isfinite(y):
                    ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                                xytext=(0, 3), ha="center", fontsize=9, color=INK,
                                fontweight="bold" if m == "adp_full" else "normal")

    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([COND_TITLE[c] for c in CONDS], color=INK)
    ax.set_ylabel(ylabel)
    style(ax)
    ax.legend(frameon=False, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    ax.set_title(f"{title} ({tag})", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out_dir / fname, dpi=200)
    plt.close(fig)


# HR error for the main baselines and our method
grouped_bars(
    "win_MAE",
    [
        ("nomag", "No magnification", GREY),
        ("evm_a10", "Fixed EVM, alpha=10", BLUE),
        ("evm_a50", "Fixed EVM, alpha=50", BLUE_DARK),
        ("adp_fixed_match", "Fixed, alpha=35", YELLOW),
        ("adp_full", "Adaptive (ours)", ORANGE),
    ],
    "Window HR error, MAE (BPM) - lower is better",
    "Heart-rate error", "hr_mae.png", "{:.1f}",
)


# Background change (fixed_match changes only the face, so it is omitted)
grouped_bars(
    "bg",
    [
        ("evm_a10", "Fixed EVM, alpha=10", BLUE),
        ("evm_a50", "Fixed EVM, alpha=50", BLUE_DARK),
        ("adp_full", "Adaptive (ours)", ORANGE),
    ],
    "Change outside the face (%) - lower is better",
    "Unintended amplification outside the face", "background.png", "{:.2f}",
    label_all=True,
)


# Pulse visibility and clipping trade-off for each condition
fig, axes = plt.subplots(2, 2, figsize=(11, 8.6))
for ax, c in zip(axes.ravel(), CONDS):
    fx = [v(c, f"evm_a{a}", "clip") for a in (10, 50, 100)]
    fy = [v(c, f"evm_a{a}", "pulse") for a in (10, 50, 100)]

    ax.plot(fx, fy, "-", color=BLUE, lw=2, zorder=1,
            label="Fixed EVM (alpha = 10, 50, 100)")
    ax.scatter(fx, fy, s=64, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=2)
    for x, y, a in zip(fx, fy, (10, 50, 100)):
        ax.annotate(f"alpha={a}", (x, y), textcoords="offset points",
                    xytext=(8, -12) if a != 100 else (-8, 8),
                    fontsize=8, color=INK_MUTED,
                    ha="left" if a != 100 else "right")

    ax.scatter(v(c, "nomag", "clip"), v(c, "nomag", "pulse"),
               s=190, facecolor="none", edgecolor=GREY, linewidth=2,
               zorder=3, label="No magnification")
    ax.scatter(v(c, "adp_fixed_match", "clip"), v(c, "adp_fixed_match", "pulse"),
               s=72, marker="s", color=YELLOW, edgecolor=SURFACE,
               linewidth=2, zorder=3, label="Fixed, alpha=35")
    ax.scatter(v(c, "adp_full", "clip"), v(c, "adp_full", "pulse"),
               s=90, marker="D", color=ORANGE, edgecolor=SURFACE,
               linewidth=2, zorder=4, label="Adaptive (ours)")

    # keep the axes usable even when clipping values are all near zero
    xmax = max(fx + [v(c, "adp_fixed_match", "clip"), v(c, "adp_full", "clip"), 0.001])
    ymax = max(fy + [v(c, "adp_fixed_match", "pulse"), v(c, "adp_full", "pulse"), 0.001])
    ax.set_xlim(-0.08 * xmax, 1.12 * xmax)
    ax.set_ylim(-0.1 * ymax, 1.15 * ymax)

    box = ("HR error (BPM)\n"
           f"Ours            {v(c, 'adp_full', 'win_MAE'):5.1f}\n"
           f"No mag.         {v(c, 'nomag', 'win_MAE'):5.1f}\n"
           f"alpha=10        {v(c, 'evm_a10', 'win_MAE'):5.1f}\n"
           f"alpha=35        {v(c, 'adp_fixed_match', 'win_MAE'):5.1f}\n"
           f"alpha=50        {v(c, 'evm_a50', 'win_MAE'):5.1f}\n"
           f"alpha=100       {v(c, 'evm_a100', 'win_MAE'):5.1f}")
    ax.text(0.97, 0.04, box, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, family="monospace", color=INK,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=SURFACE, edgecolor=GRID))

    ax.set_title(COND_TITLE[c], color=INK, fontsize=11, loc="left")
    ax.set_xlabel("Clipped ROI values (%) - lower is better")
    ax.set_ylabel("Pulse-band visibility (%)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle(f"Pulse-band visibility vs. clipping artifacts ({tag})",
             color=INK, fontsize=12, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
fig.savefig(out_dir / "tradeoff.png", dpi=200)
plt.close(fig)

print(f"Saved to {out_dir}: hr_mae.png, tradeoff.png, background.png")
