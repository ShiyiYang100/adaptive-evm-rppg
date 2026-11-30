# -------------------------
# Shared settings for synthetic perturbation experiments
#
# For each experiment:
#   step1: select the condition and subjects
#   step2: set the perturbation parameters
#   step3: calculate motion and illumination changes
#   step4: apply perturbations to video frames
#
# Conditions:
#   clean         original video
#   motion        synthetic translation and jitter
#   illum         synthetic illumination changes
#   motion_illum  combined motion and illumination
#
# Output:
#   This file provides settings and perturbed frames to exp_*.py
# -------------------------


import os
from pathlib import Path
import cv2
import numpy as np


# Experiment settings

CONDITION = "clean"
CONDITION = os.environ.get("RPPG_CONDITION", CONDITION)

# Verify condition 
VALID_CONDITIONS = ["clean", "motion", "illum", "motion_illum"]
if CONDITION not in VALID_CONDITIONS:
    raise ValueError(f"Invalid condition: {CONDITION}")


SUBJECTS = [
    "subject3", "subject10", "subject20",
    "subject30", "subject45", "subject48"
]

N_WORKERS = None

RUN = os.environ.get("RPPG_RUN", "dev")
if RUN not in ["dev", "final"]:
    raise ValueError(f"Invalid run mode: {RUN}")

if RUN == "final":
    SUBJECTS = None

if os.environ.get("RPPG_WORKERS"):
    N_WORKERS = int(os.environ["RPPG_WORKERS"])


# Paths

root = Path(__file__).resolve().parents[2]
dataset_root = Path(os.environ.get("RPPG_DATA", r"C:\UT\2026Fall\CSC2529\Data\DATASET_2"))

if RUN == "final":
    results_dir = root / "results_exp_final" / CONDITION
else:
    results_dir = root / "results_exp" / CONDITION

results_dir.mkdir(parents=True, exist_ok=True)


# Perturbation settings

SWAY_X = 12.0
SWAY_Y = 6.0

NOD_X = 3.0
NOD_Y = 2.0

JITTER_STD = 1.0

ILLUM_SLOW = 0.10
ILLUM_FLICKER = 0.01
ILLUM_GRADIENT = 0.10


def n_workers(n_subjects):

    if N_WORKERS is not None:
        return max(1, min(N_WORKERS, n_subjects))

    cpu_count = os.cpu_count() or 2
    workers = cpu_count // 2

    return max(1, min(n_subjects, workers))


def get_subject_number(path):

    number = ""

    for c in path.name:
        if c.isdigit():
            number += c

    if number == "":
        return 0

    return int(number)


def list_subjects():

    subject_dirs = []

    if SUBJECTS is None:

        for path in dataset_root.iterdir():
            if (path / "vid.avi").is_file():
                subject_dirs.append(path)

        subject_dirs.sort(key=get_subject_number)

    else:

        for subject in SUBJECTS:
            subject_dirs.append(dataset_root / subject)

    return subject_dirs


def perturb_params(frame_idx, fps):

    t = frame_idx / fps

    dx = 0.0
    dy = 0.0
    gain = 1.0

    # motion perturbation

    if CONDITION in ("motion", "motion_illum"):

        rng = np.random.default_rng(10000 + frame_idx)
        jx, jy = rng.normal(0.0, JITTER_STD, size=2)

        sway_x = SWAY_X * np.sin(2 * np.pi * 0.25 * t)
        sway_y = SWAY_Y * np.sin(2 * np.pi * 0.40 * t + 1.0)

        nod_x = NOD_X * np.sin(2 * np.pi * 1.1 * t)
        nod_y = NOD_Y * np.sin(2 * np.pi * 1.7 * t)

        dx = sway_x + nod_x + jx
        dy = sway_y + nod_y + jy

    # illumination perturbation

    if CONDITION in ("illum", "motion_illum"):

        slow = ILLUM_SLOW * np.sin(2 * np.pi * 0.2 * t)
        flicker = ILLUM_FLICKER * np.sin(2 * np.pi * 1.3 * t)

        gain = 1.0 + slow + flicker

    return dx, dy, gain


def perturb_frame(frame, frame_idx, fps):

    if CONDITION == "clean":
        return frame

    H, W = frame.shape[:2]

    dx, dy, gain = perturb_params(frame_idx, fps)
    out = frame

    # apply motion

    if CONDITION in ("motion", "motion_illum"):

        M = np.float32([
            [1, 0, dx],
            [0, 1, dy]
        ])

        out = cv2.warpAffine(
            out,
            M,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )

    # apply illumination

    if CONDITION in ("illum", "motion_illum"):

        t = frame_idx / fps

        x = np.linspace(-1.0, 1.0, W, dtype=np.float32)

        gradient = ILLUM_GRADIENT * np.sin(
            2 * np.pi * 0.1 * t
        ) * x

        gain_map = (gain + gradient)[None, :, None]

        out = out.astype(np.float32)
        out = out * gain_map
        out = np.clip(out, 0, 255)
        out = out.astype(np.uint8)

    return out
