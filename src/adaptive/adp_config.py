# -------------------------
# Adaptive EVM settings and alpha calculation
#
# For each frame and facial region:
#   step1: load quality (Q) and motion (M) scores
#   step2: smooth motion scores and retain nearby motion peaks
#   step3: calculate alpha using Q and M
#   step4: apply temporal and spatial smoothing
#   step5: limit alpha using brightness headroom
#
# Outputs:
#   alpha values for four variants:
#   full, full_nohead, head_only, fixed_match
# -------------------------


import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d, minimum_filter1d

# Paths
EXP_DIR = Path(__file__).resolve().parents[1] / "experiment"
sys.path.insert(0, str(EXP_DIR))

from exp_config import (
    CONDITION, SUBJECTS, RUN, root, dataset_root,
    list_subjects, n_workers, perturb_frame,
)
from exp_config import results_dir as exp_results_dir

_SUFFIX = "_final" if RUN == "final" else ""

adp_results_dir = root / f"results_adaptive{_SUFFIX}" / CONDITION
adp_results_dir.mkdir(parents=True, exist_ok=True)


# Parameters 
ALPHA_MAX = 50

Q_LOW, Q_HIGH = 0.3, 0.7
F_MIN = 0.5

M0 = 1.2
M_POWER = 12
M_WIN_SEC = 0.5
M_HOLD_SEC = 1.0

ALPHA_SMOOTH_SEC = 1.0
ALPHA_RISE_SEC = 2.0

SPATIAL_MIX = 0.3
SPATIAL_BLUR_SIGMA = 8

HEAD_CLIP_PERCENT = 1.0
HEAD_WIN_SEC = 1.0

ALPHA_MATCH = 35
VARIANTS = ["full", "full_nohead", "head_only", "fixed_match"]
REGION_NAMES = ["forehead", "left_cheek", "right_cheek"]


# Alpha mappings 
# Higher quality allows more amplification (factor between 0.5 and 1)
def f_quality(q):
    return F_MIN + (1 - F_MIN) * np.clip((q - Q_LOW) / (Q_HIGH - Q_LOW), 0, 1)

# Reduce amplification as motion increases
def g_motion(m):
    return 1 / (1 + (np.maximum(m, 0) / M0) ** M_POWER)


def moving_average(x, n_samples):
    n = max(1, int(round(n_samples)))
    return uniform_filter1d(np.asarray(x, dtype=np.float64), size=n, axis=0, mode="nearest")

# Smooth motion, then retain nearby motion peaks for 1 second
def motion_hold(m, fs):
    m = moving_average(m, M_WIN_SEC * fs)
    n = max(1, int(round(M_HOLD_SEC * fs)))
    return maximum_filter1d(m, size=n, axis=0, mode="nearest")

# Allow alpha to fall freely, but limit how fast it can rise
def rise_limit(alpha, fs):
    alpha = np.asarray(alpha, dtype=np.float64)
    out = alpha.copy()
    step = ALPHA_MAX / max(ALPHA_RISE_SEC * fs, 1.0)
    for t in range(1, len(out)):
        out[t] = np.minimum(alpha[t], out[t - 1] + step)
    return out

# Conservative headroom: local minimum followed by temporal smoothing
def smooth_headroom(head, fs):
    n = max(1, int(round(HEAD_WIN_SEC * fs)))
    head = minimum_filter1d(np.asarray(head, dtype=np.float64), size=n, axis=0, mode="nearest")
    return moving_average(head, HEAD_WIN_SEC * fs)

# Load frame/time, regional and face motion M, and quality Q from scores.csv
def load_scores(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))
    col = {name: i for i, name in enumerate(header)}

    frames = data[:, col["frame"]].astype(int)
    time = data[:, col["time_s"]]
    M = np.column_stack([data[:, col[f"M_{r}"]] for r in REGION_NAMES])
    M_face = data[:, col["M_face"]]
    Q = np.column_stack([data[:, col[f"Q_{r}"]] for r in REGION_NAMES])
    Q_comb = data[:, col["Q_combined"]]
    return frames, time, M, M_face, Q, Q_comb

# Calculate alpha for each variant, with shape (N frames, 3 ROIs)
def compute_alphas(time, M, Q, head_raw):
    fs = 1 / np.median(np.diff(time))
    n = len(time)
    head = smooth_headroom(head_raw, fs)

    a = ALPHA_MAX * f_quality(Q) * g_motion(motion_hold(M, fs))
    a = moving_average(a, ALPHA_SMOOTH_SEC * fs)
    a = rise_limit(a, fs)
    a = (1 - SPATIAL_MIX) * a + SPATIAL_MIX * a.mean(axis=1, keepdims=True)

    alphas = {
        "full_nohead": a,
        "full": np.minimum(a, head),
        "head_only": np.minimum(ALPHA_MAX, head),
        "fixed_match": np.full((n, 3), float(ALPHA_MATCH)),
    }
    for v in alphas:
        assert alphas[v].shape == (n, 3)
    return alphas
