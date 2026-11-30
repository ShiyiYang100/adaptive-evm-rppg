# -------------------------
# Dataset inspection for DATASET_1
#
# Steps:
#   step1: find video and TXT files in the dataset
#   step2: print the number and names of files
#   step3: open the first video and check its information
#   step4: extract and save the first frame for inspection
#
# Output:
#   Terminal: file counts, FPS, frame count, video duration
#   first_frame.jpg: first frame of the inspected video
# -------------------------



from pathlib import Path
import cv2
import os

dataset_root = Path(r"C:\UT\2026Fall\CSC2529\Data\DATASET_1")

if not dataset_root.is_dir():
    raise FileNotFoundError(dataset_root)

video_exts = {".avi", ".mp4", ".mov", ".mkv"}
videos = sorted(
    p for p in dataset_root.rglob("*")
    if p.is_file() and p.suffix.lower() in video_exts
)

txt_files = sorted(dataset_root.rglob("*.txt"))

print("Videos found:", len(videos))
print("TXT files found:", len(txt_files))

for p in videos[:10]:
    print("VIDEO:", p.relative_to(dataset_root))

for p in txt_files[:10]:
    print("TXT:", p.relative_to(dataset_root))

if videos:
    cap = cv2.VideoCapture(str(videos[0]))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    print("FPS:", fps)
    print("Total frames:", count)

    if fps > 0:
        print("Duration:", count / fps, "seconds")

    success, frame = cap.read()

    if success:
        output = Path(__file__).resolve().parent.parent.parent / "results"
        output.mkdir(exist_ok=True)

        cv2.imwrite(str(output / "first_frame.jpg"), frame)
        print("First frame saved!")

    cap.release()
else:
    print("No supported video files found.")
