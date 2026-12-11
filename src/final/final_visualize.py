# -------------------------
# Create qualitative figures and demo videos for the poster and report
#
# For each condition:
#   step1: load face boxes, adaptive alpha, and motion scores
#   step2: reconstruct fixed and adaptive EVM from the original video
#   step3: save side-by-side demo videos and comparison frames
#   step4: plot regional alpha, headroom, and motion over time
#
# Outputs (results_final/figures/):
#   comparison_frames.png    original, fixed, adaptive, and pixel changes
#   alpha_timeline.png       regional alpha, headroom, and motion
#   demo_<condition>.mp4     side-by-side video preview
# -------------------------

import os
import sys
from pathlib import Path

os.environ.setdefault("RPPG_RUN", "final")  # use final results by default
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adaptive"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))

import cv2                                           
import numpy as np                                  
import matplotlib                                   
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  
from scipy.signal import butter, sosfiltfilt         

import exp_config                                    
from adp_evm import region_boxes, pyr_down, alpha_map, shift_box, PYR_LEVEL, LOW_HZ, HIGH_HZ 
from adp_config import SPATIAL_BLUR_SIGMA, ALPHA_MATCH, M0, REGION_NAMES, VARIANTS  

# Settings
SUBJECT = "subject5"                 # test subject used for the visual examples
CONDITIONS = ["clean", "motion", "illum"]
FIXED_ALPHA = 50                     # fixed EVM shown next to ours
FRAME_SEC = {"clean": 10.0, "illum": 10.0}   # time of the still frame; motion: frame with the largest M
VIDEO_SEC = (5.0, 15.0)              # demo clip (seconds)
VIDEO_CONDITIONS = ["clean", "motion", "illum"]
RESULTS_SUFFIX = "_final" if exp_config.RUN == "final" else ""

root = exp_config.root
dataset_root = exp_config.dataset_root
out_dir = root / ("results_final" if RESULTS_SUFFIX else "results_final_dev") / "figures"
out_dir.mkdir(parents=True, exist_ok=True)

GREY = "#8a8a85"
BLUE, AQUA, YELLOW, ORANGE = "#2a78d6", "#1baf7a", "#eda100", "#eb6834"
INK, INK_MUTED, GRID = "#2b2b29", "#6b6b66", "#e4e3df"
REGION_COLOR = {"forehead": BLUE, "left_cheek": AQUA, "right_cheek": YELLOW}
COND_TITLE = {"clean": "Clean", "motion": "Motion", "illum": "Illumination",
              "motion_illum": "Motion + illumination"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_MUTED,
                     "xtick.color": INK_MUTED, "ytick.color": INK_MUTED})


# Load results
def read_csv(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    return header, np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))


def load_condition(cond):
    exp_config.CONDITION = cond  # perturb_frame() uses this condition
    exp_dir = root / f"results_exp{RESULTS_SUFFIX}" / cond / SUBJECT
    adp_dir = root / f"results_adaptive{RESULTS_SUFFIX}" / cond / SUBJECT

    _, fb = read_csv(exp_dir / "face_boxes.csv")
    box_of = {int(r[0]): r[1:5] for r in fb}

    h, a = read_csv(adp_dir / "adp_alpha.csv")
    cols = {v: [h.index(f"{v}_{r}") for r in REGION_NAMES] for v in VARIANTS}
    alpha = {"frame": a[:, 0].astype(int), "time": a[:, 1]}
    for v in VARIANTS:
        alpha[v] = a[:, cols[v]]

    h, s = read_csv(exp_dir / "scores.csv")
    scores = {"frame": s[:, h.index("frame")].astype(int), "time": s[:, h.index("time_s")],
              "M_face": s[:, h.index("M_face")]}
    return box_of, alpha, scores


def band_passed_low(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    low = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = exp_config.perturb_frame(frame, len(low), fps)
        low.append(pyr_down(frame.astype(np.float32), PYR_LEVEL))
    cap.release()
    sos = butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fps, output="sos")
    if not low:
        raise RuntimeError(f"No frames found in {video}")
    return sosfiltfilt(sos, np.stack(low), axis=0).astype(np.float32), fps


def magnify(frame, B_low_i, box, a_reg):
    """Returns (fixed EVM, ours) as float images, same formulas as the method scripts."""
    H, W = frame.shape[:2]
    I = frame.astype(np.float32)
    B = cv2.resize(B_low_i, (W, H), interpolation=cv2.INTER_LINEAR)
    fixed = np.clip(I + FIXED_ALPHA * B, 0, 255)

    boxes = region_boxes(box, frame.shape)
    fx, fy, fw, fh = [int(round(v)) for v in box]
    margin = 3 * SPATIAL_BLUR_SIGMA + 2
    cx0, cy0 = max(fx - margin, 0), max(fy - margin, 0)
    cx1, cy1 = min(fx + fw + margin, W), min(fy + fh + margin, H)
    face_c = shift_box((max(fx, 0), max(fy, 0), min(fx + fw, W), min(fy + fh, H)), cx0, cy0)
    boxes_c = {r: shift_box(b, cx0, cy0) for r, b in boxes.items()}
    amap = np.zeros((H, W), dtype=np.float32)
    amap[cy0:cy1, cx0:cx1] = alpha_map((cy1 - cy0, cx1 - cx0), face_c, boxes_c, a_reg, blur=True)
    ours = np.clip(I + amap[:, :, None] * B, 0, 255)
    return fixed, ours


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (255, 255, 255), -1)
    cv2.putText(out, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    return out


# Process each condition
stills = {}
timelines = {}
video = dataset_root / SUBJECT / "vid.avi"

for cond in CONDITIONS:
    print(f"[{cond}] loading ...", flush=True)
    box_of, alpha, scores = load_condition(cond)
    B_low, fps = band_passed_low(video)
    row_of = {f: k for k, f in enumerate(alpha["frame"])}
    timelines[cond] = (alpha, scores)

    if cond in FRAME_SEC:
        target = int(round(FRAME_SEC[cond] * fps))
    else:   # strongest motion
        target = int(scores["frame"][np.argmax(scores["M_face"])])
    valid = [f for f in row_of if f in box_of]
    if not valid:
        raise RuntimeError(f"No matching face boxes and alpha frames for {SUBJECT}, {cond}")
    target = min(valid, key=lambda f: abs(f - target))

    v0, v1 = int(VIDEO_SEC[0] * fps), int(VIDEO_SEC[1] * fps)
    writer = None
    if cond in VIDEO_CONDITIONS:
        cap0 = cv2.VideoCapture(str(video))
        W0, H0 = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap0.release()
        writer = cv2.VideoWriter(str(out_dir / f"demo_{cond}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (3 * W0, H0))

    cap = cv2.VideoCapture(str(video))
    last = max(target, v1 if writer else 0)
    for i in range(last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        need_still = i == target
        need_video = writer is not None and v0 <= i < v1
        if not (need_still or need_video) or i not in box_of or i not in row_of:
            continue
        frame = exp_config.perturb_frame(frame, i, fps)
        fixed, ours = magnify(frame, B_low[i], box_of[i], alpha["full"][row_of[i]])
        if need_still:
            stills[cond] = (frame.astype(np.float32), fixed, ours, i / fps)
        if need_video:
            a_mean = float(np.mean(alpha["full"][row_of[i]]))
            writer.write(np.hstack([
                label(frame, f"Original ({COND_TITLE[cond]})"),
                label(fixed.astype(np.uint8), f"Fixed EVM, alpha={FIXED_ALPHA}"),
                label(ours.astype(np.uint8), f"Adaptive (ours), mean alpha={a_mean:.0f}"),
            ]))
    cap.release()
    if writer is not None:
        writer.release()
        print(f"[{cond}] saved demo_{cond}.mp4", flush=True)


# Figure 1: still frames
conds = [c for c in CONDITIONS if c in stills]
vmax = max(np.percentile(np.abs(stills[c][1] - stills[c][0]).mean(axis=2), 99) for c in conds)
fig, axes = plt.subplots(len(conds), 5, figsize=(17, 2.9 * len(conds) + 0.6), squeeze=False)
titles = ["Original", f"Fixed EVM, alpha={FIXED_ALPHA}", "Adaptive (ours)",
          f"|change|, fixed alpha={FIXED_ALPHA}", "|change|, adaptive (ours)"]
for r, c in enumerate(conds):
    I, fixed, ours, t = stills[c]
    imgs = [I, fixed, ours]
    for k in range(3):
        axes[r, k].imshow(cv2.cvtColor(imgs[k].astype(np.uint8), cv2.COLOR_BGR2RGB))
    for k, img in ((3, fixed), (4, ours)):
        im = axes[r, k].imshow(np.abs(img - I).mean(axis=2), cmap="Blues", vmin=0, vmax=vmax)
    axes[r, 0].set_ylabel(f"{COND_TITLE[c]}\n(t = {t:.1f} s)", color=INK, fontsize=11)
    for k in range(5):
        axes[r, k].set_xticks([])
        axes[r, k].set_yticks([])
        for side in axes[r, k].spines.values():
            side.set_visible(False)
        if r == 0:
            axes[r, k].set_title(titles[k], color=INK, fontsize=11)
fig.subplots_adjust(left=0.04, right=0.93, top=0.92, bottom=0.03, wspace=0.03, hspace=0.06)
cax = fig.add_axes([0.94, 0.15, 0.01, 0.7])
cb = fig.colorbar(im, cax=cax)
cb.set_label("added change (grey levels)", color=INK_MUTED)
cb.outline.set_visible(False)
fig.suptitle(f"Magnified frames, {SUBJECT}", color=INK, fontsize=12, x=0.04, ha="left")
fig.savefig(out_dir / "comparison_frames.png", dpi=150)
plt.close(fig)


# Figure 2: alpha over time
conds = list(timelines)
fig = plt.figure(figsize=(11, 3.1 * len(conds)))
gs = fig.add_gridspec(3 * len(conds), 1, height_ratios=[3, 1, 0.7] * len(conds), hspace=0.12)
for r, c in enumerate(conds):
    alpha, scores = timelines[c]
    ax = fig.add_subplot(gs[3 * r])
    axm = fig.add_subplot(gs[3 * r + 1], sharex=ax)
    t = alpha["time"]
    ax.plot(t, np.minimum(alpha["head_only"].mean(axis=1), 50), ":", color=INK_MUTED, lw=1.5,
            label="brightness-headroom limit")
    ax.axhline(ALPHA_MATCH, color=GREY, lw=1.5, ls="--", label=f"fixed alpha={ALPHA_MATCH}")
    for k, reg in enumerate(REGION_NAMES):
        ax.plot(t, alpha["full"][:, k], color=REGION_COLOR[reg], lw=2, label=f"ours: {reg.replace('_', ' ')}")
    ax.set_ylim(-2, 55)
    ax.set_ylabel("alpha")
    ax.set_title(COND_TITLE[c], color=INK, loc="left", fontsize=11)
    ax.grid(color=GRID, lw=0.8)
    plt.setp(ax.get_xticklabels(), visible=False)

    axm.plot(scores["time"], scores["M_face"], color=INK_MUTED, lw=1.2)
    axm.axhline(M0, color=ORANGE, lw=1, ls="--")
    axm.text(scores["time"][-1], M0, f" M0={M0}", color=ORANGE, fontsize=8, va="bottom", ha="right")
    axm.set_ylabel("motion M")
    axm.grid(color=GRID, lw=0.8)
    for a_ in (ax, axm):
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
    if r == len(conds) - 1:
        axm.set_xlabel("time (s)")
    else:
        plt.setp(axm.get_xticklabels(), visible=False)
    if r == 0:
        ax.legend(frameon=False, ncol=5, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.12))
fig.suptitle(f"Adaptive alpha over time, {SUBJECT}", color=INK, fontsize=12, x=0.02, ha="left", y=0.995)
fig.savefig(out_dir / "alpha_timeline.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved to {out_dir}: comparison_frames.png, alpha_timeline.png, "
      + ", ".join(f"demo_{c}.mp4" for c in VIDEO_CONDITIONS if c in CONDITIONS))