# -------------------------
# Draw a wider, shorter HR MAE figure for the poster
#
# Steps:
#   step1: load the final summary for test subjects
#   step2: compare fixed EVM and adaptive methods
#   step3: save a wide PNG and vector SVG
#
# Outputs:
#   hr_mae_wide.png
#   hr_mae_wide.svg
# -------------------------

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Adjust these two numbers to change the aspect ratio
FIG_W = 14.0
FIG_H = 3.5
DPI = 240

root = Path(__file__).resolve().parents[2]
in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results_final" / "summary" / "summary_long.csv"
out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else in_path.parent.parent / "figures"
out_dir.mkdir(parents=True, exist_ok=True)

CONDS = ["clean", "motion", "illum", "motion_illum"]
COND_TITLE = ["Clean", "Motion", "Illumination", "Motion + illumination"]
METHODS = [
    ("nomag", "No magnification", "#8a8a85"),
    ("evm_a10", "Fixed EVM, alpha=10", "#2a78d6"),
    ("evm_a50", "Fixed EVM, alpha=50", "#1c5cab"),
    ("adp_fixed_match", "Fixed, alpha=35 (face-only)", "#eda100"),
    ("adp_full", "Adaptive (ours)", "#eb6834"),
]

# Read the same final-test MAE values as final_figures.py
d = {}
n_subj = None
with open(in_path, encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        if r["set"] != "test":
            continue
        d[(r["condition"], r["method"])] = float(r["win_MAE"])
        if r["method"] == "adp_full":
            n_subj = int(r["n_subjects"])

missing = [(c, m) for c in CONDS for m, _, _ in METHODS if (c, m) not in d]
if missing:
    raise ValueError(f"Missing test results: {missing}")

# Keep the original colours and comparison methods, but use a flatter canvas
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
width = 0.8 / len(METHODS)

for k, (m, label, col) in enumerate(METHODS):
    xs = np.arange(len(CONDS)) + (k - (len(METHODS) - 1) / 2) * width
    ys = [d[(c, m)] for c in CONDS]
    ax.bar(xs, ys, width=width * 0.9, color=col, edgecolor="white", linewidth=1.2,
           label=label, zorder=2)

    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color="#2b2b29")

ax.set_xticks(range(len(CONDS)))
ax.set_xticklabels(COND_TITLE, fontsize=12)
ax.set_ylabel("HR MAE (BPM) - lower is better", fontsize=12)
ax.set_title(f"Heart-rate error by condition ({n_subj} test subjects)",
             loc="left", fontsize=15, pad=7)
ax.tick_params(axis="y", labelsize=11)
ax.grid(axis="y", color="#e4e3df", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("bottom", "left"):
    ax.spines[side].set_color("#e4e3df")
ax.set_ylim(0, max(d.values()) * 1.1)

# Put the legend under the chart so it does not consume vertical plotting space
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5,
          frameon=False, fontsize=11, columnspacing=1.4, handlelength=1.5)
fig.subplots_adjust(left=0.075, right=0.99, top=0.86, bottom=0.30)

for suffix in ("png", "svg"):
    path = out_dir / f"hr_mae_wide.{suffix}"
    fig.savefig(path, dpi=DPI, facecolor="white")
    print(f"Saved: {path}")
plt.close(fig)