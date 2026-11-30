# -------------------------
# RGB extraction for synthetic perturbation experiments
#
# Steps:
#   1. Read each video and apply the selected perturbation
#   2. Detect and track the face
#   3. Extract average RGB values from the forehead and cheeks
#   4. Save RGB signals, face boxes, and detection status
#   5. Save preview images and plots
#
# Run this before exp_evm_fixed.py.
# -------------------------


import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save plots without opening a window
import matplotlib.pyplot as plt

from multiprocessing import Pool
from exp_config import (
    CONDITION,
    results_dir,
    list_subjects,
    n_workers,
    perturb_frame,
    perturb_params,
)

# Settings
BOX_SMOOTHING = 0.3
MIN_FACE_FRAC = 0.2

# ROI coordinates relative to the face box
# Keep these identical to exp_evm_fixed.py and the baseline.
REGIONS = {
    "forehead": (0.30, 0.08, 0.70, 0.22),
    "left_cheek": (0.18, 0.48, 0.38, 0.68),
    "right_cheek": (0.62, 0.48, 0.82, 0.68),
}


# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Cannot load face detector")


def detect_face(gray, prev_box):
    # find faces and choose one to track
    min_size = max(1, int(MIN_FACE_FRAC * gray.shape[0]))

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_size, min_size),
    )

    if len(faces) == 0:
        return None

    faces = np.asarray(faces, dtype=np.float64)

    # first detection: choose the largest face
    if prev_box is None:
        areas = faces[:, 2] * faces[:, 3]
        return faces[np.argmax(areas)]

    # later detections: choose the face closest to the previous box
    prev_center = prev_box[:2] + prev_box[2:] / 2
    centers = faces[:, :2] + faces[:, 2:] / 2
    distances = np.linalg.norm(centers - prev_center, axis=1)

    return faces[np.argmin(distances)]


def region_boxes(face_box, frame_shape):
    # convert relative ROI coordinates to pixel coordinates.
    x, y, w, h = face_box
    height, width = frame_shape[:2]
    boxes = {}

    for name, (fx0, fy0, fx1, fy1) in REGIONS.items():
        x0 = int(np.clip(round(x + fx0 * w), 0, width - 1))
        y0 = int(np.clip(round(y + fy0 * h), 0, height - 1))
        x1 = int(np.clip(round(x + fx1 * w), x0 + 1, width))
        y1 = int(np.clip(round(y + fy1 * h), y0 + 1, height))
        boxes[name] = (x0, y0, x1, y1)

    return boxes


def process_subject(subject_dir):
    cv2.setNumThreads(1)

    name = subject_dir.name
    out_dir = results_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # open video
    cap = cv2.VideoCapture(str(subject_dir / "vid.avi"))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {name}")

    # save the first 10 seconds of perturbed video for inspection
    pert_writer = None
    if CONDITION != "clean":
        h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        pert_writer = cv2.VideoWriter(
            str(out_dir / f"perturbed_preview_{CONDITION}.avi"),
            cv2.VideoWriter_fourcc(*"MJPG"),
            fps,
            (w0, h0),
        )
        if not pert_writer.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot create perturbed video preview: {name}")

    box = None
    missed = 0
    frame_idx = 0

    frame_ids = []
    combined_rgb = []
    region_rgb = {region: [] for region in REGIONS}
    face_boxes = []
    detection_status = []  # 1 = detected; 0 = reused previous box

    # read each frame, apply the perturbation, and extract RGB
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = perturb_frame(frame, frame_idx, fps)

        if pert_writer is not None and frame_idx < int(10 * fps):
            pert_writer.write(frame)

        # detect face
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        det = detect_face(gray, box)
        detected = det is not None

        if detected:
            if box is None:
                box = det
            else:
                box = (1 - BOX_SMOOTHING) * box + BOX_SMOOTHING * det
        else:
            missed += 1

            # before the first face detection, there is no box to reuse
            if box is None:
                frame_idx += 1
                continue

        # extract RGB from the three facial regions
        boxes = region_boxes(box, frame.shape)
        total_sum = np.zeros(3, dtype=np.float64)
        total_count = 0

        for region, (x0, y0, x1, y1) in boxes.items():
            roi = frame[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)

            if len(roi) == 0:
                cap.release()
                if pert_writer is not None:
                    pert_writer.release()
                raise RuntimeError(f"Empty ROI in {name}, frame {frame_idx}")

            # OpenCV uses BGR, but the CSV stores RGB
            b, g, red = roi.mean(axis=0)
            region_rgb[region].append([red, g, b])

            total_sum += roi[:, ::-1].sum(axis=0)
            total_count += len(roi)

        combined_rgb.append(total_sum / total_count)
        frame_ids.append(frame_idx)
        face_boxes.append([frame_idx, *box])
        detection_status.append(int(detected))

        # save one preview showing the face box and ROIs
        if len(frame_ids) == 1:
            preview = frame.copy()
            fx, fy, fw, fh = box.astype(int)

            cv2.rectangle(preview, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 1)

            for x0, y0, x1, y1 in boxes.values():
                cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 255, 0), 2)

            cv2.imwrite(str(out_dir / "face_roi.jpg"), preview)

        frame_idx += 1

    cap.release()
    if pert_writer is not None:
        pert_writer.release()

    if not combined_rgb:
        raise RuntimeError(f"No face detected: {name}")

    frame_ids = np.asarray(frame_ids, dtype=int)
    time = frame_ids / fps
    combined_rgb = np.asarray(combined_rgb, dtype=np.float64)

    # save combined RGB (pixel-count-weighted across the three ROIs)
    np.savetxt(
        out_dir / "rgb_signal.csv",
        np.column_stack((frame_ids, time, combined_rgb)),
        delimiter=",",
        header="frame,time_s,R,G,B",
        comments="",
        fmt="%.6f",
    )

    # save each region's RGB
    columns = [frame_ids, time]
    header = ["frame", "time_s"]

    for region in REGIONS:
        columns.append(np.asarray(region_rgb[region]))
        header.extend([f"{region}_R", f"{region}_G", f"{region}_B"])

    np.savetxt(
        out_dir / "rgb_regions.csv",
        np.column_stack(columns),
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.6f",
    )

    # save face boxes and face detection status
    np.savetxt(
        out_dir / "face_boxes.csv",
        np.asarray(face_boxes),
        delimiter=",",
        header="frame,x,y,w,h",
        comments="",
        fmt="%.3f",
    )

    np.savetxt(
        out_dir / "detection_status.csv",
        np.column_stack((frame_ids, detection_status)),
        delimiter=",",
        header="frame,detected",
        comments="",
        fmt="%d",
    )

    # save known perturbation values for checking the motion score later
    if CONDITION != "clean":
        params = []

        for i in frame_ids:
            dx, dy, gain = perturb_params(i, fps)
            params.append([i, dx, dy, gain])

        np.savetxt(
            out_dir / "perturb_params.csv",
            np.asarray(params),
            delimiter=",",
            header="frame,dx,dy,gain",
            comments="",
            fmt="%.4f",
        )

    # plot RGB changes after subtracting each channel's mean
    rgb_centered = combined_rgb - combined_rgb.mean(axis=0)
    plt.figure(figsize=(11, 4))

    for channel, color in enumerate(["red", "green", "blue"]):
        plt.plot(time, rgb_centered[:, channel], color=color, label=color.upper())

    plt.xlabel("Time (seconds)")
    plt.ylabel("RGB Variation")
    plt.title(f"Facial RGB Signal - {name} [{CONDITION}]")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "rgb_signal.png")
    plt.close()

    print(
        f"{name}: {frame_idx} frames, "
        f"{len(combined_rgb)} with ROI, "
        f"FPS={fps:.2f}, missed detections={missed}"
    )

    if missed:
        print("  Note: missed detections reuse the previous face box; inspect detection_status.csv")


# Run subjects in parallel (the main guard is needed on Windows).
if __name__ == "__main__":
    subject_dirs = list_subjects()
    workers = n_workers(len(subject_dirs))
    print(f"{len(subject_dirs)} subjects, {workers} parallel workers ({CONDITION})")

    if workers == 1:
        for subject_dir in subject_dirs:
            process_subject(subject_dir)
    else:
        with Pool(workers) as pool:
            pool.map(process_subject, subject_dirs, chunksize=1)

    print(f"\nRGB extraction done! ({CONDITION}) -> {results_dir}")
