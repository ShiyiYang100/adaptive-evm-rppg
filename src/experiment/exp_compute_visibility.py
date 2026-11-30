# -------------------------
# Pulse visibility evaluation for synthetic perturbation experiments
#
# Steps:
#   step1: load RGB signals for each method and subject
#   step2: band-pass filter the green channel (0.7-4 Hz)
#   step3: calculate relative green-channel variation
#   step4: save per-subject visibility results
#   step5: add visibility to the HR comparison table
#
# Outputs:
#   visibility_per_subject.csv
#   baseline_comparison_full.csv
# -------------------------

import numpy as np
from scipy.signal import butter, sosfiltfilt

from exp_config import results_dir, list_subjects


# Settings
RUNS = [
    ("rgb_signal.csv", "nomag"),
    ("evm_a10_signal.csv", "evm_a10"),
    ("evm_a50_signal.csv", "evm_a50"),
    ("evm_a100_signal.csv", "evm_a100"),
]

LOW_HZ = 0.7
HIGH_HZ = 4.0
EDGE_TRIM_SEC = 2.0


def bandpass(signal, fs):
    sos = butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


# Compute visibility
subject_dirs = list_subjects()
if not subject_dirs:
    raise RuntimeError("No subjects found")

visibility = {}
per_subject_lines = []

for signal_file, tag in RUNS:
    values = []

    for subject_dir in subject_dirs:
        name = subject_dir.name
        path = results_dir / name / signal_file

        data = np.loadtxt(path, delimiter=",", skiprows=1)
        data = np.atleast_2d(data)

        time = data[:, 1]
        green = data[:, 3]       # frame, time_s, R, G, B

        # the temporal filter needs a uniformly sampled signal
        if len(time) < 3:
            raise ValueError(f"{name} ({tag}): not enough samples")

        dt = np.diff(time)
        if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
            raise ValueError(f"{name} ({tag}): invalid timestamps")

        fs = 1.0 / np.median(dt)
        pulse = bandpass(green, fs)

        # exclude the first and last 2 seconds for filter edge effects
        keep = (time >= time[0] + EDGE_TRIM_SEC) & (time <= time[-1] - EDGE_TRIM_SEC)
        if not np.any(keep):
            raise ValueError(f"{name} ({tag}): no samples left after edge trimming")

        mean_green = np.mean(green[keep])
        if not np.isfinite(mean_green) or mean_green <= 0:
            raise ValueError(f"{name} ({tag}): invalid mean green value")

        v = 100.0 * np.std(pulse[keep]) / mean_green
        values.append(v)
        per_subject_lines.append(f"{tag},{name},{v:.4f}")

    visibility[tag] = np.asarray(values)


# Save visibility for each subject
with open(results_dir / "visibility_per_subject.csv", "w", encoding="utf-8") as f:
    f.write("method,subject,visibility_percent\n")
    f.write("\n".join(per_subject_lines) + "\n")


# Add visibility to the HR comparison table
comp_path = results_dir / "baseline_comparison.csv"
with open(comp_path, "r", encoding="utf-8") as f:
    lines = f.read().strip().splitlines()

if not lines:
    raise ValueError("baseline_comparison.csv is empty")

header = lines[0].split(",")
rows = [line.split(",") for line in lines[1:]]

with open(results_dir / "baseline_comparison_full.csv", "w", encoding="utf-8") as f:
    f.write(",".join(header + ["visibility_median_percent", "visibility_mean_percent"]) + "\n")

    for row in rows:
        tag = row[0]
        if tag in visibility:
            v = visibility[tag]
            row += [f"{np.median(v):.4f}", f"{np.mean(v):.4f}"]
        else:
            row += ["", ""]

        f.write(",".join(row) + "\n")


# Print comparison
col = {name: i for i, name in enumerate(header)}
print(f"{'method':<10} {'winMAE':>7} {'vidMAE':>7} {'clip%':>6} {'visib% (median)':>16} {'visib% (min-max)':>18}")

for row in rows:
    tag = row[0]
    if tag not in visibility:
        continue

    v = visibility[tag]
    win_mae = float(row[col["win_MAE"]])
    vid_mae = float(row[col["video_MAE"]])
    clip = float(row[col["roi_clip_percent"]])

    print(
        f"{tag:<10} {win_mae:7.2f} {vid_mae:7.2f} "
        f"{clip:6.2f} {np.median(v):16.3f} "
        f"{np.min(v):8.3f} - {np.max(v):.3f}"
    )

print("\nSaved: baseline_comparison_full.csv, visibility_per_subject.csv")
