# -------------------------
# Ground Truth inspection for DATASET_2
#
# Steps:
#   step1: load the ground truth PPG, heart rate, and timestamps
#   step2: plot the ground truth PPG signal
#   step3: read the video FPS and total frame count
#   step4: compare the video and ground truth durations
#
# Outputs:
#   ground_truth_ppg.png    ground truth PPG signal plot
#   Terminal: PPG samples, mean HR, video and GT durations
# -------------------------

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

# ---------- Paths ----------
root = Path(__file__).resolve().parent.parent.parent

dataset_root = Path(
    os.environ.get("RPPG_DATA", r"C:\UT\2026Fall\CSC2529\Data\DATASET_2")
)

subject = "subject3"
gt_path = dataset_root / subject / "ground_truth.txt"

output = root / "results" / subject
output.mkdir(parents=True, exist_ok=True)

# ---------- Load Dataset 2 Ground Truth ----------
# Row 1: PPG/BVP waveform
# Row 2: pulse-oximeter heart rate (BPM)
# Row 3: timestamps
data = np.loadtxt(gt_path)
if data.ndim != 2 or data.shape[0] != 3:
    raise ValueError(f"Unexpected Ground Truth format: {gt_path}")

print("Data shape:", data.shape)
ppg = data[0]
heart_rate = data[1]
timestamps = data[2]
time = timestamps - timestamps[0]

print("Number of samples:", len(ppg))
print("Ground Truth duration:", time[-1])
print("Mean Heart Rate (oximeter):", np.mean(heart_rate))

# ---------- Plot Ground Truth PPG ----------
plt.figure(figsize=(12, 4))
plt.plot(time, ppg)
plt.xlabel("Time (seconds)")
plt.ylabel("PPG Signal")
plt.title(f"Ground Truth PPG - {subject}")
plt.tight_layout()
plt.savefig(output / "ground_truth_ppg.png")
plt.close()
print("Ground Truth plot saved!")

# Check video / GT durations 
video_path = dataset_root / subject / "vid.avi"
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError(f"Failed to open {subject} video")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
cap.release()

if fps <= 0:
    raise RuntimeError(f"Invalid FPS for {subject}")

video_duration = frame_count / fps
print("Video FPS:", fps)
print("Video frames:", int(frame_count))
print("GT samples:", len(ppg))
print("Video duration:", video_duration)
print("Ground Truth duration:", time[-1])
print("Duration difference:", abs(video_duration - time[-1]))
print("Note: Similar durations do not by themselves prove absolute synchronization.")
