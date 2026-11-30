# -------------------------
# Fixed-alpha EVM experiment
#
# Steps for each subject:
#   step1: read face boxes saved by exp_extract_rgb.py
#   step2: read and perturb video frames, then downsample them
#   step3: band-pass filter the low-resolution video over time
#   step4: magnify each frame with fixed alpha values
#   step5: extract RGB signals from the same face regions
#   step6: save RGB signals and clipping statistics
#
# Run exp_extract_rgb.py first
# -------------------------


import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt
from multiprocessing import Pool

from exp_config import CONDITION, results_dir, list_subjects, n_workers, perturb_frame

# Settings

ALPHAS = [10, 50, 100]
PYR_LEVEL = 4
LOW_HZ = 0.7
HIGH_HZ = 4.0

SAVE_VIDEO_SUBJECTS = ["subject3"]
VIDEO_ALPHA = 50

# Keep the same coordinates as exp_extract_rgb.py
REGIONS = {
    "forehead": (0.30, 0.08, 0.70, 0.22),
    "left_cheek": (0.18, 0.48, 0.38, 0.68),
    "right_cheek": (0.62, 0.48, 0.82, 0.68),
}


def region_boxes(face_box, frame_shape):

    x, y, w, h = face_box
    H, W = frame_shape[:2]
    boxes = {}

    for r, (fx0, fy0, fx1, fy1) in REGIONS.items():
        x0 = int(np.clip(round(x + fx0 * w), 0, W - 1))
        y0 = int(np.clip(round(y + fy0 * h), 0, H - 1))
        x1 = int(np.clip(round(x + fx1 * w), x0 + 1, W))
        y1 = int(np.clip(round(y + fy1 * h), y0 + 1, H))
        boxes[r] = (x0, y0, x1, y1)

    return boxes


def pyr_down(frame, levels):

    small = frame

    for _ in range(levels):
        small = cv2.pyrDown(small)

    return small


def process_subject(subject_dir):

    cv2.setNumThreads(1)

    name = subject_dir.name
    out_dir = results_dir / name

    # Step 1: load face boxes from RGB extraction

    fb = np.loadtxt(out_dir / "face_boxes.csv", delimiter=",", skiprows=1)
    fb = np.atleast_2d(fb)

    box_of = {}
    for row in fb:
        box_of[int(row[0])] = row[1:5]

    # Step 2: read perturbed frames and downsample

    video_path = subject_dir / "vid.avi"
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {name}")

    low = []

    while True:
        success, frame = cap.read()
        if not success:
            break

        i = len(low)
        frame = perturb_frame(frame, i, fps)
        small = pyr_down(frame.astype(np.float32), PYR_LEVEL)
        low.append(small)

    cap.release()

    if not low:
        raise RuntimeError(f"No frames read: {name}")

    low = np.stack(low)  # (frames, height, width, BGR channels)
    n_frames = len(low)

    # Step 3: temporal band-pass filter -> B

    sos = butter(
        3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fps, output="sos"
    )

    B_low = sosfiltfilt(sos, low, axis=0).astype(np.float32)
    del low

    # Step 4: read video again, magnify, and extract ROI signals

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video: {name}")

    writer = None
    if name in SAVE_VIDEO_SUBJECTS:
        if VIDEO_ALPHA not in ALPHAS:
            cap.release()
            raise ValueError("VIDEO_ALPHA must be included in ALPHAS")

        W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = cv2.VideoWriter(
            str(out_dir / f"evm_a{VIDEO_ALPHA}_preview_{CONDITION}.avi"),
            cv2.VideoWriter_fourcc(*"MJPG"),
            fps,
            (W0, H0),
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot create preview video: {name}")

    frame_ids = []
    I_check = {r: [] for r in REGIONS}
    B_reg = {r: [] for r in REGIONS}

    mag_reg = {a: {r: [] for r in REGIONS} for a in ALPHAS}
    mag_comb = {a: [] for a in ALPHAS}
    clip_face = {a: [] for a in ALPHAS}
    clip_roi = {a: [] for a in ALPHAS}

    for i in range(n_frames):
        success, frame = cap.read()
        if not success:
            break

        frame = perturb_frame(frame, i, fps)

        # face boxes are unavailable before the first successful detection.
        if i not in box_of:
            continue

        H, W = frame.shape[:2]
        I = frame.astype(np.float32)
        B = cv2.resize(B_low[i], (W, H), interpolation=cv2.INTER_LINEAR)

        box = box_of[i]
        boxes = region_boxes(box, frame.shape)

        fx, fy, fw, fh = [int(round(v)) for v in box]
        fx0 = max(fx, 0)
        fy0 = max(fy, 0)
        fx1 = min(fx + fw, W)
        fy1 = min(fy + fh, H)

        if fx0 >= fx1 or fy0 >= fy1:
            raise ValueError(f"Invalid face box in {name}, frame {i}")

        frame_ids.append(i)

        # save the original and filtered RGB region means.
        for r, (x0, y0, x1, y1) in boxes.items():
            roi_I = I[y0:y1, x0:x1].reshape(-1, 3)
            roi_B = B[y0:y1, x0:x1].reshape(-1, 3)

            I_check[r].append(roi_I.mean(axis=0)[::-1])
            B_reg[r].append(roi_B.mean(axis=0)[::-1])

        # apply each fixed alpha to the same frame.
        for a in ALPHAS:
            raw = I + a * B

            face_raw = raw[fy0:fy1, fx0:fx1]
            clip_face[a].append(np.mean((face_raw < 0) | (face_raw > 255)))

            mag = np.clip(raw, 0, 255)
            total_sum = np.zeros(3)
            total_count = 0
            roi_clipped = 0

            for r, (x0, y0, x1, y1) in boxes.items():
                roi = mag[y0:y1, x0:x1].reshape(-1, 3)
                roi_raw = raw[y0:y1, x0:x1].reshape(-1, 3)

                mag_reg[a][r].append(roi.mean(axis=0)[::-1])
                total_sum += roi[:, ::-1].sum(axis=0)
                total_count += len(roi)
                roi_clipped += np.sum((roi_raw < 0) | (roi_raw > 255))

            mag_comb[a].append(total_sum / total_count)
            clip_roi[a].append(roi_clipped / (3 * total_count))

            if writer is not None and a == VIDEO_ALPHA:
                writer.write(mag.astype(np.uint8))

    cap.release()
    if writer is not None:
        writer.release()

    if not frame_ids:
        raise RuntimeError(f"No frames with face boxes: {name}")

    frame_ids = np.asarray(frame_ids, dtype=int)
    time = frame_ids / fps

    # Step 5: check that unmodified ROI means match exp_extract_rgb.py

    ref = np.loadtxt(out_dir / "rgb_regions.csv", delimiter=",", skiprows=1)
    ref = np.atleast_2d(ref)

    mine = np.column_stack([np.asarray(I_check[r]) for r in REGIONS])
    n = min(len(ref), len(mine))

    if len(ref) != len(mine) or not np.array_equal(ref[:n, 0].astype(int), frame_ids[:n]):
        print(f"  WARNING {name}: RGB reference frames do not match EVM frames")

    mean_diff = np.mean(np.abs(ref[:n, 2:] - mine[:n]))
    if mean_diff > 0.05:
        print(
            f"  WARNING {name}: ROI means differ by {mean_diff:.4f} on average. "
            "Check REGIONS and perturbation settings."
        )

    # Step 6: save output CSV files

    region_header = []
    for r in REGIONS:
        region_header += [f"{r}_R", f"{r}_G", f"{r}_B"]

    np.savetxt(
        out_dir / "evm_B_regions.csv",
        np.column_stack([frame_ids, time] + [np.asarray(B_reg[r]) for r in REGIONS]),
        delimiter=",",
        header=",".join(["frame", "time_s"] + region_header),
        comments="",
        fmt="%.6f",
    )

    for a in ALPHAS:
        np.savetxt(
            out_dir / f"evm_a{a}_signal.csv",
            np.column_stack((frame_ids, time, np.asarray(mag_comb[a]))),
            delimiter=",",
            header="frame,time_s,R,G,B",
            comments="",
            fmt="%.6f",
        )

        np.savetxt(
            out_dir / f"evm_a{a}_regions.csv",
            np.column_stack([frame_ids, time] + [np.asarray(mag_reg[a][r]) for r in REGIONS]),
            delimiter=",",
            header=",".join(["frame", "time_s"] + region_header),
            comments="",
            fmt="%.6f",
        )

    clip_cols = [frame_ids]
    clip_header = ["frame"]

    for a in ALPHAS:
        clip_cols += [np.asarray(clip_face[a]), np.asarray(clip_roi[a])]
        clip_header += [f"face_clip_a{a}", f"roi_clip_a{a}"]

    np.savetxt(
        out_dir / "evm_clip.csv",
        np.column_stack(clip_cols),
        delimiter=",",
        header=",".join(clip_header),
        comments="",
        fmt="%.6f",
    )

    clip_text = ", ".join(
        f"a={a}: face {100 * np.mean(clip_face[a]):.2f}% / ROI {100 * np.mean(clip_roi[a]):.2f}%"
        for a in ALPHAS
    )
    print(f"{name}: {len(frame_ids)} frames | clipped values -> {clip_text}")


# Run all subjects, optionally in parallel.
if __name__ == "__main__":
    subject_dirs = list_subjects()

    if not subject_dirs:
        raise RuntimeError("No subjects found")

    workers = n_workers(len(subject_dirs))
    print(f"{len(subject_dirs)} subjects, {workers} parallel workers ({CONDITION})")

    if workers == 1:
        for subject_dir in subject_dirs:
            process_subject(subject_dir)
    else:
        with Pool(workers) as pool:
            pool.map(process_subject, subject_dirs, chunksize=1)

    print(f"\nEVM done! ({CONDITION}) -> {results_dir}")
