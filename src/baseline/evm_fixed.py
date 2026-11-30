# -------------------------
# Fixed alpha Eulerian Video Magification (color) baseline 
# For each subject:
#   step1: gaussian pyramid downsample every frame 
#   step2: apply temporal band-pass on low resolution videos (0.7 - 4 Hz)
#   step3: magnify: I' = clip(I + alpha * upsample(B), 0, 255)
#   step4: Average I' inside the SAME ROIs as extract_rgb.py (reusing face_boxes.csv)
# 
#  Outputs: 
#   evm_a{alpha}_signal.csv   frame,time_s,R,G,B      
#   evm_a{alpha}_regions.csv  per-region RGB          
#   evm_B_regions.csv         per-region mean of B   
#   evm_clip.csv              fraction of clipped values per frame, per alpha
# -------------------------


from pathlib import Path
import cv2
import numpy as np
import os
from scipy.signal import butter, sosfiltfilt


# load files 
root = Path(__file__).resolve().parent.parent.parent
results_dir = root / "results"
dataset_root = Path(os.environ.get("RPPG_DATA", r"C:\UT\2026Fall\CSC2529\Data\DATASET_2"))

# set SUBJECTS = None to process all subjects (videos)
SUBJECTS = None

ALPHAS = [10, 50, 100] # fixed magnification factors 
PYR_LEVEL = 4 #  640x480 -> 40x30 (EVM paper uses a coarse level for color)
LOW_HZ = 0.7
HIGH_HZ = 4.0

SAVE_VIDEO_SUBJECTS = ["subject3"]
VIDEO_ALPHA = 50

# define facial regions (x_start, y_start, x_end, y_end)
# must be the identical to REGIONS in extract_rgb.py
REGIONS = {
    "forehead": (0.30, 0.08, 0.70, 0.22),
    "left_cheek": (0.18, 0.48, 0.38, 0.68),
    "right_cheek": (0.62, 0.48, 0.82, 0.68),
}


def region_boxes(face_box, frame_shape):
    x, y, w, h = face_box
    height, width = frame_shape[:2]

    boxes = {}

    for name in REGIONS:
        fx0, fy0, fx1, fy1 = REGIONS[name]

        x0 = round(x + fx0 * w)
        y0 = round(y + fy0 * h)
        x1 = round(x + fx1 * w)
        y1 = round(y + fy1 * h)

        x0 = int(np.clip(x0, 0, width - 1))
        y0 = int(np.clip(y0, 0, height - 1))
        x1 = int(np.clip(x1, x0 + 1, width))
        y1 = int(np.clip(y1, y0 + 1, height))

        boxes[name] = (x0, y0, x1, y1)

    return boxes

# gaussian pyramid downsampling 
def pyr_down(frame, levels):
    small = frame

    for i in range(levels):
        small = cv2.pyrDown(small)

    return small


def get_subject_number(path):
    number = ""

    for c in path.name:
        if c.isdigit():
            number += c

    if number == "":
        return 0

    return int(number)


# Get subjects

subject_dirs = []

if SUBJECTS is None:
    for path in dataset_root.iterdir():
        if (path / "vid.avi").is_file():
            subject_dirs.append(path)

    subject_dirs.sort(key=get_subject_number)

else:
    for subject in SUBJECTS:
        subject_dirs.append(dataset_root / subject)


# Process each subject

for subject_dir in subject_dirs:

    name = subject_dir.name
    out_dir = results_dir / name
    video_path = subject_dir / "vid.avi"

    # use face boxes from extract_rgb.py 
    fb = np.loadtxt(
        out_dir / "face_boxes.csv",
        delimiter=",",
        skiprows=1
    )

    fb = np.atleast_2d(fb)

    box_of = {}

    for row in fb:
        frame_id = int(row[0])
        box_of[frame_id] = row[1:5]

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {name}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    # Pass 1: extract the part that need magnification (low resolution stack)

    low = []

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame = frame.astype(np.float32)
        small_frame = pyr_down(frame, PYR_LEVEL)

        low.append(small_frame)

    cap.release()

    low = np.stack(low)   # (N, h, w, 3), BGR
    n_frames = len(low)

    # temporal bandpass filtering 

    sos = butter(
        3,
        [LOW_HZ, HIGH_HZ],
        btype="bandpass",
        fs=fps,
        output="sos"
    )

    B_low = sosfiltfilt(sos, low, axis=0)
    B_low = B_low.astype(np.float32)

    del low

    # Pass 2: magnify color changes

    cap = cv2.VideoCapture(str(video_path))

    writer = None

    if name in SAVE_VIDEO_SUBJECTS:
        W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        preview_path = out_dir / f"evm_a{VIDEO_ALPHA}_preview.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")

        writer = cv2.VideoWriter(
            str(preview_path),
            fourcc,
            fps,
            (W0, H0)
        )

    frame_ids = []

    # store experiment results 
    I_check = {}  # original ROI means (sanity check)
    B_reg = {}  # ROI means of B
    mag_reg = {} 
    mag_comb = {}
    clip_face = {}
    clip_roi = {}

    for r in REGIONS:
        I_check[r] = []
        B_reg[r] = []

    for a in ALPHAS:
        mag_reg[a] = {}
        mag_comb[a] = []
        clip_face[a] = []
        clip_roi[a] = []

        for r in REGIONS:
            mag_reg[a][r] = []

    for i in range(n_frames):

        success, frame = cap.read()

        if not success:
            break

        if i not in box_of:
            continue

        H, W = frame.shape[:2]

        I = frame.astype(np.float32)

        # upsample B to the original frame size
        B = cv2.resize(
            B_low[i],
            (W, H),
            interpolation=cv2.INTER_LINEAR
        )

        box = box_of[i]
        boxes = region_boxes(box, frame.shape)

        fx, fy, fw, fh = box

        fx = int(round(fx))
        fy = int(round(fy))
        fw = int(round(fw))
        fh = int(round(fh))

        fx0 = max(fx, 0)
        fy0 = max(fy, 0)
        fx1 = min(fx + fw, W)
        fy1 = min(fy + fh, H)

        frame_ids.append(i)

        for r in boxes:
            x0, y0, x1, y1 = boxes[r]

            original_roi = I[y0:y1, x0:x1]
            filtered_roi = B[y0:y1, x0:x1]

            original_roi = original_roi.reshape(-1, 3)
            filtered_roi = filtered_roi.reshape(-1, 3)

            I_mean = original_roi.mean(axis=0)[::-1]
            B_mean = filtered_roi.mean(axis=0)[::-1]

            I_check[r].append(I_mean)
            B_reg[r].append(B_mean)

        # fixed alpha magnification

        for a in ALPHAS:

            raw = I + a * B

            face_raw = raw[fy0:fy1, fx0:fx1]

            # calculate the fraction of out-of-range color values
            face_clipped = (face_raw < 0) | (face_raw > 255)
            face_clip_ratio = np.mean(face_clipped)

            clip_face[a].append(face_clip_ratio)

            mag = np.clip(raw, 0, 255)

            total_sum = np.zeros(3)
            total_count = 0
            roi_clipped = 0

            for r in boxes:
                x0, y0, x1, y1 = boxes[r]

                roi = mag[y0:y1, x0:x1]
                roi_raw = raw[y0:y1, x0:x1]

                roi = roi.reshape(-1, 3)
                roi_raw = roi_raw.reshape(-1, 3)

                roi_rgb = roi[:, ::-1]

                mean_rgb = roi.mean(axis=0)[::-1]
                mag_reg[a][r].append(mean_rgb)

                total_sum += roi_rgb.sum(axis=0)
                total_count += len(roi_rgb)

                clipped = (roi_raw < 0) | (roi_raw > 255)
                roi_clipped += np.sum(clipped)

            # calculate the average RGB weighted by the number of pixels
            combined_rgb = total_sum / total_count
            mag_comb[a].append(combined_rgb)

            roi_clip_ratio = roi_clipped / (3 * total_count)
            clip_roi[a].append(roi_clip_ratio)

            if writer is not None and a == VIDEO_ALPHA:
                writer.write(mag.astype(np.uint8))

    cap.release()

    if writer is not None:
        writer.release()

    frame_ids = np.asarray(frame_ids, dtype=int)
    time = frame_ids / fps

    # sanity check

    ref = np.loadtxt(
        out_dir / "rgb_regions.csv",
        delimiter=",",
        skiprows=1
    )

    ref = np.atleast_2d(ref)

    original_data = []

    for r in REGIONS:
        original_data.append(np.asarray(I_check[r]))

    mine = np.column_stack(original_data)

    n = min(len(ref), len(mine))

    mean_diff = np.mean(
        np.abs(ref[:n, 2:] - mine[:n])
    )

    if mean_diff > 0.05:
        print(f"WARNING {name}: ROI mean difference = {mean_diff:.4f}")

    # save results

    region_header = ["frame", "time_s"]

    for r in REGIONS:
        region_header.append(f"{r}_R")
        region_header.append(f"{r}_G")
        region_header.append(f"{r}_B")

    B_data = [frame_ids, time]

    for r in REGIONS:
        B_data.append(np.asarray(B_reg[r]))

    np.savetxt(
        out_dir / "evm_B_regions.csv",
        np.column_stack(B_data),
        delimiter=",",
        header=",".join(region_header),
        comments="",
        fmt="%.6f"
    )

    for a in ALPHAS:

        signal_data = np.column_stack(
            (frame_ids, time, np.asarray(mag_comb[a]))
        )

        np.savetxt(
            out_dir / f"evm_a{a}_signal.csv",
            signal_data,
            delimiter=",",
            header="frame,time_s,R,G,B",
            comments="",
            fmt="%.6f"
        )

        region_data = [frame_ids, time]

        for r in REGIONS:
            region_data.append(np.asarray(mag_reg[a][r]))

        np.savetxt(
            out_dir / f"evm_a{a}_regions.csv",
            np.column_stack(region_data),
            delimiter=",",
            header=",".join(region_header),
            comments="",
            fmt="%.6f"
        )

    clip_cols = [frame_ids]
    clip_header = ["frame"]

    for a in ALPHAS:
        clip_cols.append(np.asarray(clip_face[a]))
        clip_cols.append(np.asarray(clip_roi[a]))

        clip_header.append(f"face_clip_a{a}")
        clip_header.append(f"roi_clip_a{a}")

    np.savetxt(
        out_dir / "evm_clip.csv",
        np.column_stack(clip_cols),
        delimiter=",",
        header=",".join(clip_header),
        comments="",
        fmt="%.6f"
    )

    print(f"{name}: {len(frame_ids)} frames")

    for a in ALPHAS:
        face_percent = 100 * np.mean(clip_face[a])
        roi_percent = 100 * np.mean(clip_roi[a])

        print(
            f"alpha = {a}: "
            f"face {face_percent:.2f}% / "
            f"ROI {roi_percent:.2f}%"
        )

print("\nEVM done!")