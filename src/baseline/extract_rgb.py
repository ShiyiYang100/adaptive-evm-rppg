# -------------------------
# RGB signal extraction from facial videos
#
# For each subject:
#   step1: read the video and detect the face in each frame
#   step2: smooth the face box to reduce detection jitter
#   step3: extract three facial regions (forehead and cheeks)
#   step4: calculate the average RGB of each region
#   step5: calculate the combined RGB based on pixel count
#
# Outputs:
#   rgb_signal.csv        frame, time_s, R, G, B
#   rgb_regions.csv       per-region RGB signals
#   face_boxes.csv        frame, x, y, w, h
#   detection_status.csv  face detection status (1 or 0)
#   face_roi.jpg          visualization of facial regions
#   rgb_signal.png        RGB variations over time
# -------------------------


from pathlib import Path
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent.parent
results_dir = root / "results"
results_dir.mkdir(exist_ok=True)

dataset_root = Path(os.environ.get("RPPG_DATA", r"C:\UT\2026Fall\CSC2529\Data\DATASET_2"))

# Set SUBJECTS = None to process all subjects (videos)
SUBJECTS = None
BOX_SMOOTHING = 0.3   # weight of new face detection 
MIN_FACE_FRAC = 0.2   # min face size relative to frame height 

# ROI locations relative to the detected face: (x0, y0, x1, y1)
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

# Select the largest face or the face closest to the previous detection
def detect_face(gray, prev_box):

    min_size = int(MIN_FACE_FRAC * gray.shape[0])
    min_size = max(1, min_size)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_size, min_size)
    )

    if len(faces) == 0:
        return None

    faces = np.asarray(faces, dtype=np.float64)

    if prev_box is None:
        areas = faces[:, 2] * faces[:, 3]
        index = np.argmax(areas)
        return faces[index]

    prev_center = prev_box[:2] + prev_box[2:] / 2

    centers = faces[:, :2] + faces[:, 2:] / 2
    distances = np.linalg.norm(centers - prev_center, axis=1)

    index = np.argmin(distances)

    return faces[index]

# Convert relative ROI coordinates to pixel coordinates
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
    out_dir.mkdir(exist_ok=True)

    video_path = subject_dir / "vid.avi"

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {name}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {name}")

    box = None
    missed = 0
    frame_idx = 0

    frame_ids = []
    combined_rgb = []
    region_rgb = {}
    face_boxes = []
    detection_status = []

    for region in REGIONS:
        region_rgb[region] = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        # face detection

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

            if box is None:
                frame_idx += 1
                continue

        # extract RGB signals

        boxes = region_boxes(box, frame.shape)

        total_sum = np.zeros(3, dtype=np.float64)
        total_count = 0

        for region in boxes:

            x0, y0, x1, y1 = boxes[region]

            roi = frame[y0:y1, x0:x1]
            roi = roi.reshape(-1, 3)
            roi = roi.astype(np.float64)

            if len(roi) == 0:
                cap.release()
                raise RuntimeError(
                    f"Empty ROI in {name}, frame {frame_idx}"
                )

            mean_rgb = roi.mean(axis=0)[::-1]
            region_rgb[region].append(mean_rgb)

            roi_rgb = roi[:, ::-1]

            total_sum += roi_rgb.sum(axis=0)
            total_count += len(roi)

        mean_combined_rgb = total_sum / total_count

        combined_rgb.append(mean_combined_rgb)
        frame_ids.append(frame_idx)

        x, y, w, h = box
        face_boxes.append([frame_idx, x, y, w, h])

        detection_status.append(int(detected))

        # save preview

        if len(frame_ids) == 1:

            preview = frame.copy()

            fx, fy, fw, fh = box.astype(int)

            cv2.rectangle(
                preview,
                (fx, fy),
                (fx + fw, fy + fh),
                (255, 0, 0),
                1
            )

            for region in boxes:

                x0, y0, x1, y1 = boxes[region]

                cv2.rectangle(
                    preview,
                    (x0, y0),
                    (x1, y1),
                    (0, 255, 0),
                    2
                )

            preview_path = out_dir / "face_roi.jpg"
            cv2.imwrite(str(preview_path), preview)

        frame_idx += 1

    cap.release()

    if len(combined_rgb) == 0:
        raise RuntimeError(f"No face detected: {name}")

    frame_ids = np.asarray(frame_ids, dtype=int)
    time = frame_ids / fps
    combined_rgb = np.asarray(combined_rgb, dtype=np.float64)

    # save combined RGB

    signal_data = np.column_stack(
        (frame_ids, time, combined_rgb)
    )

    np.savetxt(
        out_dir / "rgb_signal.csv",
        signal_data,
        delimiter=",",
        header="frame,time_s,R,G,B",
        comments="",
        fmt="%.6f"
    )

    # save per-region RGB

    columns = [frame_ids, time]
    header = ["frame", "time_s"]

    for region in REGIONS:

        columns.append(np.asarray(region_rgb[region]))

        header.append(f"{region}_R")
        header.append(f"{region}_G")
        header.append(f"{region}_B")

    region_data = np.column_stack(columns)

    np.savetxt(
        out_dir / "rgb_regions.csv",
        region_data,
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.6f"
    )

    # save face boxes

    face_box_data = np.asarray(face_boxes)

    np.savetxt(
        out_dir / "face_boxes.csv",
        face_box_data,
        delimiter=",",
        header="frame,x,y,w,h",
        comments="",
        fmt="%.3f"
    )

    # save detection status

    detection_data = np.column_stack(
        (frame_ids, detection_status)
    )

    np.savetxt(
        out_dir / "detection_status.csv",
        detection_data,
        delimiter=",",
        header="frame,detected",
        comments="",
        fmt="%d"
    )

    # plot RGB variations

    rgb_mean = combined_rgb.mean(axis=0)
    rgb_centered = combined_rgb - rgb_mean

    plt.figure(figsize=(11, 4))

    colors = ["red", "green", "blue"]

    for channel in range(3):

        color = colors[channel]

        plt.plot(
            time,
            rgb_centered[:, channel],
            color=color,
            label=color.upper()
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("RGB Variation")
    plt.title(f"Facial RGB Signal - {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "rgb_signal.png")
    plt.close()

    print(f"{name}: {frame_idx} frames")
    print(f"Frames with ROI: {len(combined_rgb)}")
    print(f"FPS: {fps:.2f}")
    print(f"Missed detections: {missed}")

    if missed > 0:
        print("Note: missed detections reuse the previous face box")

print("\nRGB extraction done!")