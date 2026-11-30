# -------------------------
# Create a compact ROI clipping and headroom ablation figure 
#
# For the held-out test subjects:
#   step1: load the final summary for each condition
#   step2: compare fixed EVM and adaptive EVM clipping
#   step3: show the headroom ablation under illumination
#   step4: save a PNG and an SVG for PowerPoint
#
# Outputs:
#   clipping_compact.png   ROI clipping + headroom ablation
#   clipping_compact.svg   vector version
# -------------------------

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results_final" / "summary" / "summary_long.csv"
OUT_DIR = ROOT / "results_final" / "figures"

BLUE = "#1c5cab"
ORANGE = "#eb6834"
INK = "#222222"
MUTED = "#626262"
GRID = "#e3e5e8"
COND = ["motion", "illum", "motion_illum"]
TITLES = ["Motion", "Illumination", "Motion +\nillumination"]


def load_results(path):
    """Read only the held-out test results, not the development subjects."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    d = {(r["condition"], r["method"]): r for r in rows if r["set"] == "test"}
    if not d:
        raise ValueError("No held-out test results in summary_long.csv. Use the final-run CSV.")
    return d


def metric(d, c, method, key):
    try:
        return float(d[c, method][key])
    except KeyError as e:
        raise ValueError(f"Missing test result: {c}, {method}, {key}") from e


def pct(v):
    # small nonzero values must not be labelled as exactly 0%
    return "<0.01%" if 0 < v < 0.01 else f"{v:.2f}%"


def draw(d, out_dir):
    methods = ["evm_a50", "adp_full", "adp_full_nohead"]
    for c in COND:
        for m in methods[:2]:
            if (c, m) not in d:
                raise ValueError(f"Missing {c} / {m} in test results")
    if ("illum", "adp_full_nohead") not in d:
        raise ValueError("Missing illumination / adp_full_nohead ablation")

    n = int(d["motion", "adp_full"]["n_subjects"])
    fixed = [metric(d, c, "evm_a50", "clip") for c in COND]
    ours = [metric(d, c, "adp_full", "clip") for c in COND]

    fig = plt.figure(figsize=(12.4, 4.6), facecolor="white")
    fig.text(0.055, 0.96, "ROI Clipping & Headroom Ablation", color=INK,
             fontsize=18, weight="bold", va="top")
    fig.text(0.055, 0.875, f"{n} held-out test subjects   |   lower is better",
             color=MUTED, fontsize=11, va="top")

    # ROI clipping across three disturbed conditions 
    ax = fig.add_axes([0.13, 0.19, 0.48, 0.52])
    y = np.arange(len(COND))[::-1]
    h = 0.28

    ax.barh(y + h / 2, fixed, height=h, color=BLUE,
            label="Fixed EVM (α = 50)", zorder=2)
    ax.barh(y - h / 2, ours, height=h, color=ORANGE,
            label="Adaptive (ours)", zorder=3)

    for k, (a, b) in enumerate(zip(fixed, ours)):
        yy = y[k]
        ax.text(a + 0.8, yy + h / 2, pct(a), fontsize=10.5,
                color=BLUE, weight="bold", va="center")
        # very small nonzero bars are shown with an orange dot
        if b < 0.2:
            ax.plot([max(b, 0.03)], [yy - h / 2], marker="o", color=ORANGE, ms=5, zorder=4)
            x_text = 1.0
        else:
            x_text = b + 0.9
        ax.text(x_text, yy - h / 2, pct(b), fontsize=10.5,
                color=ORANGE, weight="bold", va="center")

    ax.set_yticks(y, TITLES)
    ax.tick_params(axis="y", labelsize=11.5, colors=INK, length=0, pad=8)
    ax.tick_params(axis="x", labelsize=10.5, colors=MUTED)
    ax.set_xlim(0, max(fixed) + 8)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Clipped ROI values (%)", fontsize=11, color=INK, labelpad=6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.10), frameon=False,
              ncol=2, fontsize=10.6, handlelength=1.3, columnspacing=1.4)

    # Headroom ablation: compare the same adaptive method with / without H 
    no_clip = metric(d, "illum", "adp_full_nohead", "clip")
    yes_clip = metric(d, "illum", "adp_full", "clip")
    no_mae = metric(d, "illum", "adp_full_nohead", "win_MAE")
    yes_mae = metric(d, "illum", "adp_full", "win_MAE")

    fig.text(0.68, 0.77, "Headroom ablation", fontsize=15.5,
             color=INK, weight="bold", va="top")
    fig.text(0.68, 0.705, "Illumination only", fontsize=11,
             color=MUTED, va="top")
    tb = fig.add_axes([0.68, 0.22, 0.30, 0.42])
    tb.set_axis_off()
    tb.set_xlim(0, 1)
    tb.set_ylim(0, 1)

    tb.text(0.02, 0.81, "Metric", fontsize=10.5, color=MUTED, weight="bold")
    tb.text(0.64, 0.81, "Without H", fontsize=10.5, color=MUTED,
            weight="bold", ha="center")
    tb.text(0.91, 0.81, "With H", fontsize=10.5, color=ORANGE,
            weight="bold", ha="center")
    tb.plot([0, 1], [0.70, 0.70], color=GRID, lw=1.0)
    tb.plot([0, 1], [0.34, 0.34], color=GRID, lw=0.8)

    tb.text(0.02, 0.50, "ROI clipping", fontsize=11.2, color=INK, va="center")
    tb.text(0.64, 0.50, pct(no_clip), fontsize=12.2, color=INK,
            va="center", ha="center", weight="bold")
    tb.text(0.91, 0.50, pct(yes_clip), fontsize=12.2, color=ORANGE,
            va="center", ha="center", weight="bold")

    tb.text(0.02, 0.14, "Window HR MAE", fontsize=11.2, color=INK, va="center")
    tb.text(0.64, 0.14, f"{no_mae:.2f} BPM", fontsize=12.2, color=INK,
            va="center", ha="center", weight="bold")
    tb.text(0.91, 0.14, f"{yes_mae:.2f} BPM", fontsize=12.2, color=ORANGE,
            va="center", ha="center", weight="bold")

    fig.text(0.68, 0.11, "Aggregate test-set results.",
             fontsize=9.5, color=MUTED, va="center")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        path = out_dir / f"clipping_compact.{ext}"
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        print("Saved:", path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=SUMMARY)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args()
    draw(load_results(args.input), args.out)


if __name__ == "__main__":
    main()
