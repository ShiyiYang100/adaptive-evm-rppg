# -------------------------
# Evaluate background amplification for fixed and adaptive EVM
#
# For each subject:
#   step1: load face boxes and saved adaptive alpha values
#   step2: calculate band-pass colour changes (B)
#   step3: separate background pixels and facial ROIs
#   step4: measure changes caused by each magnification method
#   step5: save background/ROI changes and their ratio
#
# Outputs:
#   background.csv    background change, ROI change, and their ratio
# -------------------------

import sys
from pathlib import Path
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt

from final_config import (
    CONDITION, RUN, exp_results_dir, adp_results_dir, final_results_dir,
    list_subjects, n_workers, perturb_frame, VARIANTS, REGION_NAMES, FIXED_ALPHAS,
)

# Reuse the exact ROI and alpha-map implementation from Adaptive EVM
ADP_DIR = Path(__file__).resolve().parents[1] / "adaptive"
sys.path.insert(0, str(ADP_DIR))
from adp_evm import region_boxes, pyr_down, alpha_map, shift_box, PYR_LEVEL, LOW_HZ, HIGH_HZ
from adp_config import SPATIAL_BLUR_SIGMA

FRAME_STEP = 3  # sample every third frame; the temporal filter still uses all frames


def load_alpha_csv(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))
    cols = {v: [header.index(f"{v}_{r}") for r in REGION_NAMES] for v in VARIANTS}
    return {int(row[0]): {v: row[cols[v]] for v in VARIANTS} for row in data}


def process_subject(subject_dir):
    cv2.setNumThreads(1)
    name = subject_dir.name
    out_dir = final_results_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    fb = np.atleast_2d(np.loadtxt(
        exp_results_dir / name / "face_boxes.csv", delimiter=",", skiprows=1
    ))
    box_of = {int(row[0]): row[1:5] for row in fb}

    alpha_path = adp_results_dir / name / "adp_alpha.csv"
    alpha_of = load_alpha_csv(alpha_path) if alpha_path.is_file() else {}
    variants = VARIANTS if alpha_of else []

    labels = [f"evm_a{a}" for a in FIXED_ALPHAS] + [f"adp_{v}" for v in variants]
    acc = {lab: {"bg_ss": 0.0, "bg_n": 0, "roi_ss": 0.0, "roi_n": 0} for lab in labels}
    bg_level, roi_level = [], []

    # Pass 1: downsample and band-pass filter all frames to obtain B
    cap = cv2.VideoCapture(str(subject_dir / "vid.avi"))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {name}")
    fps = cap.get(cv2.CAP_PROP_FPS)

    low = []
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = perturb_frame(frame, len(low), fps)
        low.append(pyr_down(frame.astype(np.float32), PYR_LEVEL))
    cap.release()

    low = np.stack(low)
    n_frames = len(low)
    sos = butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fps, output="sos")
    B_low = sosfiltfilt(sos, low, axis=0).astype(np.float32)
    del low

    # Pass 2: measure the added changes inside and outside the face
    cap = cv2.VideoCapture(str(subject_dir / "vid.avi"))
    for i in range(n_frames):
        success, frame = cap.read()
        if not success:
            break
        if i % FRAME_STEP or i not in box_of or (variants and i not in alpha_of):
            continue

        frame = perturb_frame(frame, i, fps)
        H, W = frame.shape[:2]
        I = frame.astype(np.float32)
        B = cv2.resize(B_low[i], (W, H), interpolation=cv2.INTER_LINEAR)

        box = box_of[i]
        boxes = region_boxes(box, frame.shape)
        fx, fy, fw, fh = [int(round(v)) for v in box]
        fx0, fy0 = max(fx, 0), max(fy, 0)
        fx1, fy1 = min(fx + fw, W), min(fy + fh, H)

        bg_mask = np.ones((H, W), dtype=bool)
        bg_mask[fy0:fy1, fx0:fx1] = False
        roi_mask = np.zeros((H, W), dtype=bool)
        for x0, y0, x1, y1 in boxes.values():
            roi_mask[y0:y1, x0:x1] = True

        I_bg, B_bg = I[bg_mask], B[bg_mask]
        I_roi, B_roi = I[roi_mask], B[roi_mask]
        bg_level.append(I_bg.mean())
        roi_level.append(I_roi.mean())

        def add(label, a_bg, a_roi):
            d_bg = np.clip(I_bg + a_bg * B_bg, 0, 255) - I_bg
            d_roi = np.clip(I_roi + a_roi * B_roi, 0, 255) - I_roi
            acc[label]["bg_ss"] += float(np.sum(d_bg ** 2))
            acc[label]["bg_n"] += d_bg.size
            acc[label]["roi_ss"] += float(np.sum(d_roi ** 2))
            acc[label]["roi_n"] += d_roi.size

        for a in FIXED_ALPHAS:
            add(f"evm_a{a}", float(a), float(a))

        if variants:
            # rebuild the same cropped alpha map used in adp_evm.py
            margin = 3 * SPATIAL_BLUR_SIGMA + 2
            cx0, cy0 = max(fx - margin, 0), max(fy - margin, 0)
            cx1, cy1 = min(fx + fw + margin, W), min(fy + fh + margin, H)
            face_c = shift_box((fx0, fy0, fx1, fy1), cx0, cy0)
            boxes_c = {r: shift_box(b, cx0, cy0) for r, b in boxes.items()}
            crop_shape = (cy1 - cy0, cx1 - cx0)

            for v in variants:
                amap = np.zeros((H, W), dtype=np.float32)
                amap[cy0:cy1, cx0:cx1] = alpha_map(
                    crop_shape, face_c, boxes_c, alpha_of[i][v],
                    blur=(v in ("full", "full_nohead")),
                )
                add(f"adp_{v}", amap[bg_mask][:, None], amap[roi_mask][:, None])
    cap.release()

    # save per-method background and ROI change statistics
    lvl_bg = float(np.mean(bg_level))
    lvl_roi = float(np.mean(roi_level))
    rows = [("nomag", 0.0, 0.0, 0.0)]
    for lab in labels:
        a = acc[lab]
        bg = 100 * np.sqrt(a["bg_ss"] / max(a["bg_n"], 1)) / lvl_bg
        roi = 100 * np.sqrt(a["roi_ss"] / max(a["roi_n"], 1)) / lvl_roi
        rows.append((lab, bg, roi, bg / roi if roi > 0 else np.nan))

    with open(out_dir / "background.csv", "w", encoding="utf-8") as f:
        f.write("method,bg_change_percent,roi_change_percent,bg_to_roi_ratio\n")
        for lab, bg, roi, ratio in rows:
            f.write(f"{lab},{bg:.5f},{roi:.5f},{ratio:.5f}\n")

    text = ", ".join(f"{lab} {bg:.2f}%" for lab, bg, _, _ in rows[1:])
    return f"{name}: background change -> {text}"


if __name__ == "__main__":
    subject_dirs = list_subjects()
    workers = n_workers(len(subject_dirs))
    print(f"{len(subject_dirs)} subjects, {workers} parallel workers ({CONDITION}, {RUN})")

    if workers == 1:
        lines = [process_subject(s) for s in subject_dirs]
    else:
        with Pool(workers) as pool:
            lines = pool.map(process_subject, subject_dirs, chunksize=1)

    for line in lines:
        print(line)
    print(f"\nBackground metric done! ({CONDITION}) -> {final_results_dir}")
