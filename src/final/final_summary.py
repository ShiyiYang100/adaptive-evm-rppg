# -------------------------
# Summarize final evaluation results for the poster and report
#
# For each condition:
#   step1: load per-subject and window-level results
#   step2: summarize results for test, dev, and all subjects
#   step3: compare methods using paired statistical tests
#   step4: check consistency with the development run
#   step5: save tables, statistics, and figures
#
# Outputs (results_final*/summary/):
#   tables.txt, summary_long.csv, stats.txt
#   hr_mae.png, background.png, tradeoff.png
# -------------------------

import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, pearsonr

from final_config import RUN, root, final_root, CONDITIONS, METHODS, DEV_SUBJECTS

OUT = final_root / "summary"

COND_TITLE = {
    "clean": "Clean", "motion": "Motion", "illum": "Illumination",
    "motion_illum": "Motion + illumination",
}
METHOD_NAME = {
    "nomag": "No magnification",
    "evm_a10": "Fixed EVM, alpha=10",
    "evm_a50": "Fixed EVM, alpha=50",
    "evm_a100": "Fixed EVM, alpha=100",
    "adp_fixed_match": "Fixed, alpha=35 (matched)",
    "adp_head_only": "Ablation: headroom only",
    "adp_full_nohead": "Ablation: no headroom",
    "adp_full": "Adaptive (ours)",
}

ORDER = [m for m in METHOD_NAME if m in {lab for lab, *_ in METHODS}]
OURS = "adp_full"
# Paired tests compare our final method against every baseline and ablation
COMPARE_TO = [m for m in ORDER if m != OURS]

GREY = "#8a8a85"
BLUE, BLUE_DARK = "#2a78d6", "#1c5cab"
ORANGE, YELLOW = "#eb6834", "#eda100"
INK, INK_MUTED, GRID = "#2b2b29", "#6b6b66", "#e4e3df"

TABLES = [
    ("win_MAE", "Window HR error, MAE (BPM) - lower is better", "{:.2f}"),
    ("video_MAE", "Video HR error, MAE (BPM) - lower is better", "{:.2f}"),
    ("clip", "Clipped ROI values (%) - lower is better", "{:.2f}"),
    ("pulse", "Pulse-band visibility (%)", "{:.2f}"),
    ("noise", "Remaining in-band variation (%)", "{:.2f}"),
    ("bg", "Background change (%) - lower is better", "{:.3f}"),
    ("alpha", "Mean amplification factor alpha", "{:.1f}"),
]
SET_TITLE = {
    "test": "TEST subjects (not used for tuning)",
    "dev": "DEVELOPMENT subjects (used for tuning)",
    "all": "ALL subjects",
}
KEYS = [
    "n_subjects", "n_windows", "win_MAE", "win_RMSE", "video_MAE", "video_r",
    "clip", "pulse", "noise", "bg", "roi_change", "alpha",
]


# Convert blank or invalid CSV values to NaN so they are not treated as zero
def fnum(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return np.nan


# Load window and subject results 
def load_results():
    subj, wins = {}, {}
    for c in CONDITIONS:
        p = final_root / c / "per_subject.csv"
        q = final_root / c / "windows.csv"
        if not p.is_file() or not q.is_file():
            print(f"Skipping {c}: per_subject.csv or windows.csv missing")
            continue

        with open(p, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                subj.setdefault((c, r["method"]), []).append(r)
        with open(q, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                wins.setdefault((c, r["method"]), []).append(
                    (r["subject"], fnum(r["pred_bpm"]), fnum(r["true_bpm"])))

    conds = [c for c in CONDITIONS if any(k[0] == c for k in subj)]
    if not conds:
        raise SystemExit(f"No results found in {final_root}. Run final_evaluate.py first.")

    # subjects used for tuning are kept separate from independent test subjects
    subjects = sorted(
        {r["subject"] for rows in subj.values() for r in rows},
        key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0),
    )
    dev = set(DEV_SUBJECTS)
    sets = {
        "test": [s for s in subjects if s not in dev],
        "dev": [s for s in subjects if s in dev],
        "all": subjects,
    }
    sets = {k: v for k, v in sets.items() if v}
    # show independent test results when available; dev is only a fallback
    main = "test" if "test" in sets else "dev"
    return subj, wins, conds, sets, main


# Aggregate results for one method and condition
def aggregate(c, m, subjects, subj, wins):
    rows = [r for r in subj.get((c, m), []) if r["subject"] in subjects]
    if not rows:
        return None

    # keep only windows with both predicted and GT HR
    # window MAE pools all valid windows, so longer videos carry more weight
    w = [(p, t) for s, p, t in wins.get((c, m), [])
         if s in subjects and np.isfinite(p) and np.isfinite(t)]
    w = np.asarray(w, dtype=float).reshape(-1, 2)
    err = w[:, 0] - w[:, 1] if len(w) else np.array([np.nan])

    # video-level metrics compare one median HR prediction per subject
    vp = np.array([fnum(r["video_pred"]) for r in rows])
    vt = np.array([fnum(r["video_true"]) for r in rows])
    ok = np.isfinite(vp) & np.isfinite(vt)
    vr = (pearsonr(vp[ok], vt[ok])[0]
          if ok.sum() > 2 and np.std(vp[ok]) > 0 and np.std(vt[ok]) > 0
          else np.nan)

    # other metrics are first summarized per subject by final_evaluate.py
    # here each available subject has equal weight
    def col(key, fn=np.nanmean):
        a = np.array([fnum(r[key]) for r in rows])
        return float(fn(a)) if np.any(np.isfinite(a)) else np.nan

    return {
        "n_subjects": len(rows), "n_windows": len(w),
        "win_MAE": float(np.mean(np.abs(err))),
        "win_RMSE": float(np.sqrt(np.mean(err ** 2))),
        "video_MAE": float(np.mean(np.abs(vp[ok] - vt[ok]))) if ok.any() else np.nan,
        "video_r": vr,
        "clip": col("roi_clip_percent"),
        "pulse": col("pulse_vis_percent", np.nanmedian),
        "noise": col("noise_vis_percent", np.nanmedian),
        "bg": col("bg_change_percent"),
        "roi_change": col("roi_change_percent"),
        "alpha": col("mean_alpha"),
    }


# Save readable tables and a machine-readable summary 
def save_tables(agg, conds, sets):
    def table(group, metric, title, fmt):
        lines = [title, "-" * len(title),
                 f"{'method':<28}" + "".join(f"{c:>14}" for c in conds)]
        for m in ORDER:
            cells = []
            for c in conds:
                v = agg.get((group, c, m), {}).get(metric, np.nan)
                cells.append(f"{fmt.format(v):>14}" if np.isfinite(v) else f"{'-':>14}")
            lines.append(f"{METHOD_NAME[m]:<28}" + "".join(cells))
        return "\n".join(lines)

    parts = [f"Final results ({RUN} run)"]
    for group, subjects in sets.items():
        title = f"{SET_TITLE[group]}: {len(subjects)} subjects"
        parts.append("=" * len(title) + "\n" + title + "\n" + "=" * len(title))
        parts.extend(table(group, *t) for t in TABLES)
    txt = "\n\n".join(parts)
    (OUT / "tables.txt").write_text(txt + "\n", encoding="utf-8")

    # long format is also used by final_figures.py for poster/report plots
    with open(OUT / "summary_long.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "condition", "method"] + KEYS)
        for (s, c, m), a in agg.items():
            w.writerow([s, c, m] + [f"{a[k]:.5f}" if isinstance(a[k], float) else a[k]
                                     for k in KEYS])
    return txt


# Paired significance tests 
def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    # test the smallest p-value first, adjusting for multiple comparisons
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * p[i]))
        out[i] = running
    return out


def save_stats(subj, conds, sets, main):
    # use per-subject scores, NOT overlapping windows, as paired observations
    def per_subject(c, m, key):
        return {r["subject"]: fnum(r[key]) for r in subj.get((c, m), [])
                if r["subject"] in sets[main]}

    lines = [
        f"Paired comparison on the {main.upper()} subjects ({len(sets[main])} subjects): "
        f"{METHOD_NAME[OURS]} vs each method",
        "  diff   = median over subjects of (ours - other); negative = ours lower (better)",
        "  better = subjects where ours is lower; worse = subjects where ours is higher",
        "  p      = Wilcoxon signed-rank (two-sided); p_holm = Holm-corrected within the condition",
    ]
    for key, title in [("win_MAE", "Per-subject window HR error (BPM)"),
                       ("roi_clip_percent", "Per-subject clipped ROI values (%)")]:
        lines += ["", title, "-" * len(title)]
        for c in conds:
            ours = per_subject(c, OURS, key)
            results = []
            for m in COMPARE_TO:
                other = per_subject(c, m, key)
                # compare methods on exactly the same subjects
                common = [s for s in ours if s in other
                          and np.isfinite(ours[s]) and np.isfinite(other[s])]
                if len(common) < 5:
                    continue
                # negative MAE/clipping difference means our method is better
                d = np.array([ours[s] - other[s] for s in common])
                try:
                    p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
                except ValueError:
                    p = np.nan
                results.append((m, len(common), np.median(d),
                                int(np.sum(d < 0)), int(np.sum(d > 0)), p))
            if not results:
                continue
            # correct the p-values across method comparisons in this condition
            ph = holm([r[5] for r in results])
            lines.append(f"[{c}]")
            lines.append(f"  {'vs':<28}{'n':>4}{'diff':>9}{'better':>9}{'worse':>7}{'p':>10}{'p_holm':>10}")
            for (m, n, md, better, worse, p), q in zip(results, ph):
                star = " *" if q < 0.05 else ""
                lines.append(f"  {METHOD_NAME[m]:<28}{n:>4}{md:9.2f}{better:>9}{worse:>7}"
                             f"{p:10.4f}{q:10.4f}{star}")
    lines.append("\n* = significant at 0.05 after Holm correction")
    return "\n".join(lines)


# Verify that frozen parameters reproduce dev results 
def check_dev(subj, conds):
    dev_root = root / "results_final_dev"
    if RUN != "final" or not dev_root.is_dir():
        return ""
    # a shared dev subject should have nearly identical MAE in both runs
    diffs = []
    for c in conds:
        p = dev_root / c / "per_subject.csv"
        if not p.is_file():
            continue
        with open(p, encoding="utf-8", newline="") as f:
            old = {(r["subject"], r["method"]): fnum(r["win_MAE"])
                   for r in csv.DictReader(f)}
        for (cc, m), rows in subj.items():
            if cc != c:
                continue
            for r in rows:
                if r["subject"] in DEV_SUBJECTS and (r["subject"], m) in old:
                    a = abs(fnum(r["win_MAE"]) - old[(r["subject"], m)])
                    if np.isfinite(a):
                        diffs.append(a)
    if not diffs:
        return ""
    diff = max(diffs)
    return (f"Consistency check: dev subjects in final vs dev run, "
            f"largest per-subject window-MAE difference = {diff:.4f} BPM "
            f"({'OK, identical' if diff < 0.01 else 'DIFFERENT - check!'})")


# summary plots 
def save_figures(agg, conds, sets, main):
    """Save the original summary plots; final_figures.py can also replot them."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK_MUTED, "xtick.color": INK_MUTED,
                         "ytick.color": INK_MUTED})
    tag = f"{len(sets[main])} {'test' if main == 'test' else 'development'} subjects"

    def get(c, m, key):
        return agg.get((main, c, m), {}).get(key, np.nan)

    def bars(metric, ylabel, title, fname, methods, fmt):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        n = len(methods)
        width = 0.8 / n
        for k, (m, label, col) in enumerate(methods):
            xs = [i + (k - (n - 1) / 2) * width for i in range(len(conds))]
            ys = [get(c, m, metric) for c in conds]
            ax.bar(xs, ys, width=width * 0.9, color=col, label=label,
                   edgecolor="white", linewidth=2, zorder=2)
            if m == OURS:
                for x, y in zip(xs, ys):
                    if np.isfinite(y):
                        ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                                    xytext=(0, 3), ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([COND_TITLE[c] for c in conds])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, ncol=n, loc="upper center",
                  bbox_to_anchor=(0.5, -0.1), fontsize=9)
        ax.set_title(f"{title} ({tag})", color=INK, loc="left")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=160)
        plt.close(fig)

    # compare HR accuracy under all four perturbation conditions
    bars("win_MAE", "Window HR error, MAE (BPM) - lower is better",
         "Heart-rate error by condition", "hr_mae.png",
         [("nomag", "No magnification", GREY),
          ("evm_a10", "Fixed EVM, alpha=10", BLUE),
          ("evm_a50", "Fixed EVM, alpha=50", BLUE_DARK),
          ("adp_fixed_match", "Fixed, alpha=35", YELLOW),
          (OURS, "Adaptive (ours)", ORANGE)], "{:.1f}")

    # check how much each method changes pixels outside the face
    bars("bg", "Change outside the face (%) - lower is better",
         "Unintended background amplification", "background.png",
         [("evm_a10", "Fixed EVM, alpha=10", BLUE),
          ("evm_a50", "Fixed EVM, alpha=50", BLUE_DARK),
          ("adp_fixed_match", "Fixed, alpha=35 (face only)", YELLOW),
          (OURS, "Adaptive (ours)", ORANGE)], "{:.2f}")

  
    points = [("nomag", "No magnification", GREY, "o", 60, (-8, 10)),
              ("adp_fixed_match", "Fixed, alpha=35", YELLOW, "s", 70, (8, -16)),
              (OURS, "Adaptive (ours)", ORANGE, "D", 95, (10, 10))]
    ncol = 2 if len(conds) > 1 else 1
    nrow = int(np.ceil(len(conds) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 4.25 * nrow), squeeze=False)
    for ax in axes.ravel()[len(conds):]:
        ax.set_visible(False)
    for ax, c in zip(axes.ravel(), conds):
        fx = [get(c, f"evm_a{a}", "clip") for a in (10, 50, 100)]
        fy = [get(c, f"evm_a{a}", "pulse") for a in (10, 50, 100)]
        ax.plot(fx, fy, "-", color=BLUE, lw=2, zorder=1,
                label="Fixed EVM (alpha = 10, 50, 100)")
        ax.scatter(fx, fy, s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=2)
        for x, y, a in zip(fx, fy, (10, 50, 100)):
            if np.isfinite(x) and np.isfinite(y):
                ax.annotate(f"alpha={a}, HR err {get(c, f'evm_a{a}', 'win_MAE'):.1f}", (x, y),
                            textcoords="offset points", xytext=(8, -4) if a != 100 else (-8, 8),
                            fontsize=8, color=INK_MUTED,
                            ha="left" if a != 100 else "right",
                            va="top" if a != 100 else "bottom")
        for m, label, col, mk, size, offset in points:
            x, y = get(c, m, "clip"), get(c, m, "pulse")
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            ax.scatter(x, y, s=size, color=col, marker=mk,
                       edgecolor="white", linewidth=2, zorder=3, label=label)
            ax.annotate(f"HR err {get(c, m, 'win_MAE'):.1f}", (x, y),
                        textcoords="offset points", xytext=offset, fontsize=8,
                        color=ORANGE if m == OURS else INK,
                        fontweight="bold" if m == OURS else "normal",
                        ha="right" if offset[0] < 0 else "left")
        xs = [x for x in fx + [get(c, m, "clip") for m, *_ in points] if np.isfinite(x)]
        ys = [y for y in fy + [get(c, m, "pulse") for m, *_ in points] if np.isfinite(y)]
        if xs and ys:
            ax.set_xlim(-0.12 * max(xs + [1e-3]), 1.18 * max(xs + [1e-3]))
            ax.set_ylim(-0.08 * max(ys + [1e-3]), 1.12 * max(ys + [1e-3]))
        ax.set_title(COND_TITLE[c], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Clipped ROI values (%) - more artifacts")
        ax.set_ylabel("Pulse-band visibility (%)")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Pulse-band visibility vs. clipping, {tag}; HR err = window MAE in BPM",
                 color=INK, fontsize=12, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(OUT / "tradeoff.png", dpi=160)
    plt.close(fig)


# Run summary 
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subj, wins, conds, sets, main_set = load_results()
    if OURS not in ORDER:
        raise SystemExit("adp_full is missing from final_config.METHODS")
    if RUN == "final" and "test" not in sets:
        print("Warning: final run has no test subjects; summaries use dev subjects.")

    # calculate independent test, tuning/dev, and descriptive all-subject summaries
    agg = {}
    for group, subjects in sets.items():
        for c in conds:
            for m in ORDER:
                a = aggregate(c, m, set(subjects), subj, wins)
                if a is not None:
                    agg[(group, c, m)] = a

    tables = save_tables(agg, conds, sets)
    stats = save_stats(subj, conds, sets, main_set)
    check = check_dev(subj, conds)
    (OUT / "stats.txt").write_text(stats + ("\n\n" + check if check else "") + "\n",
                                   encoding="utf-8")
    save_figures(agg, conds, sets, main_set)
    print(tables)
    print("\n" + stats)
    if check:
        print("\n" + check)
    print(f"\nSaved to {OUT}: tables.txt, summary_long.csv, stats.txt, "
          "hr_mae.png, tradeoff.png, background.png")


if __name__ == "__main__":
    main()
