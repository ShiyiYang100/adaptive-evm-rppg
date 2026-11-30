# -------------------------
# Pulse visibility evaluation for different magnification methods
#
# For each method and subject:
#   step1: load the extracted RGB signals
#   step2: extract the green channel
#   step3: apply temporal band-pass filtering (0.7 - 4 Hz)
#   step4: calculate the relative green channel variation
#   step5: compare visibility across different methods
#
# Outputs:
#   visibility_per_subject.csv       visibility for each subject
#   baseline_comparison_full.csv    HR accuracy, clipping and visibility
# -------------------------

from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
import os

# Pulse visibility metric for each method.
#
# Visibility = how strong the pulse colour change is in the (magnified) skin ROI,
#              relative to the skin brightness:
#
#     visibility (%) = 100 * std( bandpass(G_roi(t)) ) / mean( G_roi(t) )
#
#   - G_roi(t): ROI-averaged green channel (green carries the strongest pulse)
#   - bandpass: same 0.7-4 Hz filter as the rest of the pipeline
#   - computed on the ACTUAL output signal, so clipping effects are included
#
# Reads results/baseline_comparison.csv (from estimate_hr_pos.py) and adds the
# visibility column -> results/baseline_comparison_full.csv

# Paths 
root = Path(__file__).resolve().parent.parent.parent
results_dir = root / "results"

dataset_root = Path(os.environ.get("RPPG_DATA", r"C:\UT\2026Fall\CSC2529\Data\DATASET_2"))

# Settings 
# Keep consistent with estimate_hr_pos.py
SUBJECTS = None

RUNS = [
    ("rgb_signal.csv", "nomag"),
    ("evm_a10_signal.csv", "evm_a10"),
    ("evm_a50_signal.csv", "evm_a50"),
    ("evm_a100_signal.csv", "evm_a100"),
]

LOW_HZ = 0.7
HIGH_HZ = 4.0
EDGE_TRIM_SEC = 2.0   # ignore filter edge effects


def bandpass(signal, fs):
    sos = butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


# Subjects
if SUBJECTS is None:
    subject_dirs = sorted(
        (p for p in dataset_root.iterdir() if (p / "vid.avi").is_file()),
        key=lambda p: int("".join(c for c in p.name if c.isdigit()) or 0),
    )
else:
    subject_dirs = [dataset_root / subject for subject in SUBJECTS]

# Compute visibility 
visibility = {}          # tag -> list of per-subject values
per_subject_lines = []

for signal_file, tag in RUNS:
    values = []

    for subject_dir in subject_dirs:
        name = subject_dir.name
        data = np.loadtxt(results_dir / name / signal_file, delimiter=",", skiprows=1)
        data = np.atleast_2d(data)

        time = data[:, 1]
        green = data[:, 3]          # columns: frame, time_s, R, G, B
        fs = 1.0 / np.median(np.diff(time))

        pulse = bandpass(green, fs)
        keep = (time >= time[0] + EDGE_TRIM_SEC) & (time <= time[-1] - EDGE_TRIM_SEC)

        v = 100.0 * np.std(pulse[keep]) / np.mean(green[keep])
        values.append(v)
        per_subject_lines.append(f"{tag},{name},{v:.4f}")

    visibility[tag] = np.asarray(values)

# Save per-subject values 
with open(results_dir / "visibility_per_subject.csv", "w", encoding="utf-8") as f:
    f.write("method,subject,visibility_percent\n")
    f.write("\n".join(per_subject_lines) + "\n")

# Merge with HR / clipping comparison 
comp_path = results_dir / "baseline_comparison.csv"
lines = open(comp_path, encoding="utf-8").read().strip().split("\n")
header = lines[0].split(",")
rows = [line.split(",") for line in lines[1:]]

with open(results_dir / "baseline_comparison_full.csv", "w", encoding="utf-8") as f:
    f.write(",".join(header + ["visibility_median_percent", "visibility_mean_percent"]) + "\n")
    for row in rows:
        tag = row[0]
        if tag in visibility:
            v = visibility[tag]
            f.write(",".join(row + [f"{np.median(v):.4f}", f"{np.mean(v):.4f}"]) + "\n")
        else:
            f.write(",".join(row + ["", ""]) + "\n")

# Print results
col = {name: i for i, name in enumerate(header)}
print(f"{'method':<10} {'winMAE':>7} {'vidMAE':>7} {'clip%':>6} {'visib% (median)':>16} {'visib% (min-max)':>18}")
for row in rows:
    tag = row[0]
    v = visibility.get(tag)
    if v is None:
        continue
    print(
        f"{tag:<10} {float(row[col['win_MAE']]):7.2f} {float(row[col['video_MAE']]):7.2f} "
        f"{float(row[col['roi_clip_percent']]):6.2f} {np.median(v):16.3f} "
        f"{np.min(v):8.3f} - {np.max(v):.3f}"
    )

print("\nSaved: baseline_comparison_full.csv, visibility_per_subject.csv")