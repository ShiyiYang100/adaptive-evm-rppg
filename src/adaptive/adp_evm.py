# -------------------------
# Adaptive Eulerian Video Magnification (EVM)
#
# For each subject:
#   step1: load face boxes and quality/motion scores
#   step2: build a Gaussian pyramid and extract band-pass changes (B)
#   step3: calculate brightness headroom for each facial region
#   step4: calculate adaptive alpha for each variant
#   step5: magnify the face regions and extract RGB signals
#   step6: calculate clipping and save results
#
# Outputs:
#   adp_<variant>_signal.csv    combined RGB signals
#   adp_<variant>_regions.csv   RGB signals for each region
#   adp_alpha.csv               amplification factors
#   adp_clip.csv                clipping fractions
#   adp3_full_preview_*.avi     magnified video preview
# -------------------------

import cv2
import numpy as np
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt

from adp_config import (
    CONDITION, exp_results_dir, adp_results_dir, list_subjects, n_workers,
    perturb_frame, VARIANTS, REGION_NAMES, SPATIAL_BLUR_SIGMA,
    HEAD_CLIP_PERCENT, load_scores, compute_alphas,
)

# Same EVM settings as exp_evm_fixed.py
PYR_LEVEL = 4
LOW_HZ = 0.7
HIGH_HZ = 4.0
SAVE_VIDEO_SUBJECTS = ["subject3"]

# Same ROIs as exp_extract_rgb.py
REGIONS = {
    "forehead": (0.30, 0.08, 0.70, 0.22),
    "left_cheek": (0.18, 0.48, 0.38, 0.68),
    "right_cheek": (0.62, 0.48, 0.82, 0.68),
}
assert list(REGIONS) == REGION_NAMES

# Convert relative face ROIs into image coordinates
def region_boxes(box, shape):
    x, y, w, h = box
    H, W = shape[:2]
    boxes = {}
    for r, (fx0, fy0, fx1, fy1) in REGIONS.items():
        x0 = int(np.clip(round(x + fx0 * w), 0, W - 1))
        y0 = int(np.clip(round(y + fy0 * h), 0, H - 1))
        x1 = int(np.clip(round(x + fx1 * w), x0 + 1, W))
        y1 = int(np.clip(round(y + fy1 * h), y0 + 1, H))
        boxes[r] = (x0, y0, x1, y1)
    return boxes


def pyr_down(frame, levels):
    for _ in range(levels):
        frame = cv2.pyrDown(frame)
    return frame


def alpha_map(shape, face_box, boxes, a_reg, blur):
    # build an alpha map for the cropped frame
    H, W = shape[:2]
    amap = np.zeros((H, W), dtype=np.float32)

    x0, y0, x1, y1 = face_box
    amap[y0:y1, x0:x1] = float(np.mean(a_reg))
    for k, (x0, y0, x1, y1) in enumerate(boxes.values()):
        amap[y0:y1, x0:x1] = a_reg[k]

    if blur:
        amap = cv2.GaussianBlur(amap, (0, 0), SPATIAL_BLUR_SIGMA)
        # keep each ROI at its assigned alpha after blurring the borders
        for k, (x0, y0, x1, y1) in enumerate(boxes.values()):
            amap[y0:y1, x0:x1] = a_reg[k]
    return amap


def shift_box(box, dx, dy):
    x0, y0, x1, y1 = box
    return (max(x0 - dx, 0), max(y0 - dy, 0),
            max(x1 - dx, 0), max(y1 - dy, 0))


def process_subject(subject_dir):
    cv2.setNumThreads(1)
    name = subject_dir.name
    in_dir = exp_results_dir / name
    out_dir = adp_results_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    fb = np.atleast_2d(np.loadtxt(in_dir / "face_boxes.csv", delimiter=",", skiprows=1))
    box_of = {int(row[0]): row[1:5] for row in fb}

    s_frames, s_time, M, _, Q, _ = load_scores(in_dir / "scores.csv")
    row_of = {int(f): k for k, f in enumerate(s_frames)}

    # Pass 1: downsample the frames and filter across time to obtain B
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

    # Pass 2: find the safe alpha for each frame and ROI
    head_raw = np.full((len(s_frames), 3), np.inf)
    cap = cv2.VideoCapture(str(subject_dir / "vid.avi"))
    for i in range(n_frames):
        success, frame = cap.read()
        if not success:
            break
        if i not in box_of or i not in row_of:
            continue

        frame = perturb_frame(frame, i, fps)
        H, W = frame.shape[:2]
        B = cv2.resize(B_low[i], (W, H), interpolation=cv2.INTER_LINEAR)

        for k, (x0, y0, x1, y1) in enumerate(region_boxes(box_of[i], frame.shape).values()):
            I_roi = frame[y0:y1, x0:x1].astype(np.float32).ravel()
            B_roi = B[y0:y1, x0:x1].ravel()

            limit = np.full(I_roi.shape, np.inf, dtype=np.float32)
            pos, neg = B_roi > 1e-6, B_roi < -1e-6
            limit[pos] = (255 - I_roi[pos]) / B_roi[pos]
            limit[neg] = I_roi[neg] / (-B_roi[neg])
            head_raw[row_of[i], k] = np.percentile(limit, HEAD_CLIP_PERCENT)
    cap.release()
    head_raw = np.where(np.isfinite(head_raw), head_raw, 1e6)

    alphas = compute_alphas(s_time, M, Q, head_raw)

    # Pass 3: magnify the face and collect RGB / clipping statistics
    cap = cv2.VideoCapture(str(subject_dir / "vid.avi"))
    writer = None
    if name in SAVE_VIDEO_SUBJECTS:
        W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(out_dir / f"adp3_full_preview_{CONDITION}.avi"),
            cv2.VideoWriter_fourcc(*"MJPG"), fps, (W0, H0),
        )

    frame_ids = []
    mag_reg = {v: {r: [] for r in REGIONS} for v in VARIANTS}
    mag_comb = {v: [] for v in VARIANTS}
    clip_face = {v: [] for v in VARIANTS}
    clip_roi = {v: [] for v in VARIANTS}

    for i in range(n_frames):
        success, frame = cap.read()
        if not success:
            break
        frame = perturb_frame(frame, i, fps)
        if i not in box_of or i not in row_of:
            continue

        H, W = frame.shape[:2]
        box = box_of[i]
        boxes = region_boxes(box, frame.shape)
        fx, fy, fw, fh = [int(round(v)) for v in box]

        # work only around the face; the extra margin allows border blur
        margin = 3 * SPATIAL_BLUR_SIGMA + 2
        cx0, cy0 = max(fx - margin, 0), max(fy - margin, 0)
        cx1, cy1 = min(fx + fw + margin, W), min(fy + fh + margin, H)

        I = frame[cy0:cy1, cx0:cx1].astype(np.float32)
        B = cv2.resize(B_low[i], (W, H), interpolation=cv2.INTER_LINEAR)[cy0:cy1, cx0:cx1]

        face_c = shift_box((max(fx, 0), max(fy, 0), min(fx + fw, W), min(fy + fh, H)), cx0, cy0)
        boxes_c = {r: shift_box(b, cx0, cy0) for r, b in boxes.items()}
        frame_ids.append(i)

        for v in VARIANTS:
            a_reg = alphas[v][row_of[i]]
            amap = alpha_map(I.shape, face_c, boxes_c, a_reg, blur=(v in ("full", "full_nohead")))
            raw = I + amap[:, :, None] * B

            x0f, y0f, x1f, y1f = face_c
            face_raw = raw[y0f:y1f, x0f:x1f]
            clip_face[v].append(np.mean((face_raw < 0) | (face_raw > 255)))

            mag = np.clip(raw, 0, 255)
            total_sum = np.zeros(3)
            total_count = 0
            roi_clipped = 0
            for r, (x0, y0, x1, y1) in boxes_c.items():
                roi = mag[y0:y1, x0:x1].reshape(-1, 3)
                roi_raw = raw[y0:y1, x0:x1].reshape(-1, 3)
                mag_reg[v][r].append(roi.mean(axis=0)[::-1])  # BGR -> RGB
                total_sum += roi[:, ::-1].sum(axis=0)
                total_count += len(roi)
                roi_clipped += np.sum((roi_raw < 0) | (roi_raw > 255))

            mag_comb[v].append(total_sum / total_count)
            clip_roi[v].append(roi_clipped / (3 * total_count))

            if writer is not None and v == "full":
                out = frame.copy()
                out[cy0:cy1, cx0:cx1] = mag.astype(np.uint8)
                writer.write(out)

    cap.release()
    if writer is not None:
        writer.release()

    # save all variants, alpha values, and clipping rates
    frame_ids = np.asarray(frame_ids, dtype=int)
    time = frame_ids / fps
    region_header = []
    for r in REGIONS:
        region_header += [f"{r}_R", f"{r}_G", f"{r}_B"]

    for v in VARIANTS:
        np.savetxt(
            out_dir / f"adp_{v}_signal.csv",
            np.column_stack((frame_ids, time, np.asarray(mag_comb[v]))),
            delimiter=",", header="frame,time_s,R,G,B", comments="", fmt="%.6f",
        )
        np.savetxt(
            out_dir / f"adp_{v}_regions.csv",
            np.column_stack([frame_ids, time] + [np.asarray(mag_reg[v][r]) for r in REGIONS]),
            delimiter=",", header=",".join(["frame", "time_s"] + region_header),
            comments="", fmt="%.6f",
        )

    rows = [row_of[f] for f in frame_ids]
    alpha_cols = [frame_ids, time]
    alpha_header = ["frame", "time_s"]
    for v in VARIANTS:
        alpha_cols.append(alphas[v][rows])
        alpha_header += [f"{v}_{r}" for r in REGIONS]
    np.savetxt(
        out_dir / "adp_alpha.csv", np.column_stack(alpha_cols), delimiter=",",
        header=",".join(alpha_header), comments="", fmt="%.4f",
    )

    clip_cols = [frame_ids]
    clip_header = ["frame"]
    for v in VARIANTS:
        clip_cols += [np.asarray(clip_face[v]), np.asarray(clip_roi[v])]
        clip_header += [f"face_clip_{v}", f"roi_clip_{v}"]
    np.savetxt(
        out_dir / "adp_clip.csv", np.column_stack(clip_cols), delimiter=",",
        header=",".join(clip_header), comments="", fmt="%.6f",
    )

    text = ", ".join(
        f"{v}: alpha {np.mean(alphas[v][rows]):5.1f} / ROI clip {100 * np.mean(clip_roi[v]):5.2f}%"
        for v in VARIANTS
    )
    return f"{name}: {len(frame_ids)} frames | {text}"


if __name__ == "__main__":
    subject_dirs = list_subjects()
    workers = n_workers(len(subject_dirs))
    print(f"{len(subject_dirs)} subjects, {workers} parallel workers ({CONDITION})")

    if workers == 1:
        lines = [process_subject(s) for s in subject_dirs]
    else:
        with Pool(workers) as pool:
            lines = pool.map(process_subject, subject_dirs, chunksize=1)

    for line in lines:
        print(line)
    print(f"\nAdaptive EVM done! ({CONDITION}) -> {adp_results_dir}")
