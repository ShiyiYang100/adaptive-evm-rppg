# -------------------------
# POS heart rate estimation and baseline evaluation
#
# For each method and subject (video):
#   step1: load the extracted RGB signals
#   step2: extract and filter the pulse signal using POS
#   step3: resample and filter the ground truth PPG
#   step4: estimate HR in sliding windows
#   step5: calculate error metrics and compare methods
#
# Outputs:
#   pos_window_results_{TAG}.csv  HR estimates for each window
#   pos_evaluation_{TAG}.png      pulse signals and HR curves
#   pos_summary_{TAG}.csv         per-subject evaluation metrics
#   baseline_comparison.csv      overall metrics for each method
#   baseline_coverage.csv        valid window counts for each method
# -------------------------

from pathlib import Path
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, periodogram, find_peaks
from scipy.stats import pearsonr

root = Path(__file__).resolve().parent.parent.parent
results_dir = root / "results"
results_dir.mkdir(exist_ok=True)

dataset_root = Path(os.environ.get("RPPG_DATA", r"C:\UT\2026Fall\CSC2529\Data\DATASET_2"))

# set SUBJECTS = None to process all subjects
SUBJECTS = None

# (signal file, method tag, EVM alpha)
RUNS = [
    ("rgb_signal.csv", "nomag", None),
    ("evm_a10_signal.csv", "evm_a10", 10),
    ("evm_a50_signal.csv", "evm_a50", 50),
    ("evm_a100_signal.csv", "evm_a100", 100),
]

POS_WIN_SEC = 1.6
EVAL_WIN_SEC = 15.0
EVAL_STEP_SEC = 1.0
EDGE_TRIM_SEC = 2.0

LOW_HZ = 0.7
HIGH_HZ = 4.0
NFFT = 8192  # zero-padding for finer spectral sampling (not true resolution)


def bandpass(signal, fs):
    if not np.isfinite(fs) or fs <= 2 * HIGH_HZ:
        raise ValueError("Invalid sampling frequency for band-pass filtering")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Non-finite samples in signal")
    sos = butter(
        3,
        [LOW_HZ, HIGH_HZ],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    filtered = sosfiltfilt(sos, signal)
    return filtered

def hr_from_peaks(signal, fs):
    min_distance = max(1, int(0.4 * fs))
    prominence = 0.5 * np.std(signal)

    if not np.all(np.isfinite(signal)) or prominence == 0:
        return np.nan

    peaks, _ = find_peaks(
        signal,
        distance=min_distance,
        prominence=prominence
    )
    if len(peaks) < 3:
        return np.nan
    intervals = np.diff(peaks) / fs
    mean_interval = np.mean(intervals)

    return 60.0 / mean_interval

def pos_method(rgb, fs, win_sec=1.6):
    N = len(rgb)
    L = int(np.ceil(win_sec * fs))
    if N < L:
        raise ValueError("Signal is too short for POS")

    H = np.zeros(N)
    projection = np.array(
        [[0, 1, -1], [-2, 1, 1]], dtype=np.float64
    )

    for start in range(N - L + 1):
        end = start + L
        C = rgb[start:end].T
        mean_color = np.mean(C, axis=1, keepdims=True)
        Cn = C / (mean_color + 1e-8)

        S = projection @ Cn
        s1 = S[0]
        s2 = S[1]

        alpha_pos = np.std(s1) / (np.std(s2) + 1e-8)
        h = s1 + alpha_pos * s2
        h -= np.mean(h)

        # standard POS overlap-add (do not confuse alpha_pos with EVM alpha).
        H[start:end] += h

    return H


def estimate_hr(signal, fs):
    if not np.all(np.isfinite(signal)):
        return np.nan

    signal = signal - np.mean(signal)

    if not np.any(signal):
        return np.nan
    nfft = max(NFFT, len(signal))

    freqs, psd = periodogram(
        signal,
        fs=fs,
        window="hann",
        nfft=nfft,
        detrend="constant",
    )
    mask = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
    if not np.any(mask):
        raise ValueError("No frequency bins in the configured heart-rate band")
    band_freqs = freqs[mask]
    band_psd = psd[mask]

    if np.max(band_psd) <= 0:
        return np.nan

    index = np.argmax(band_psd)
    peak_freq = band_freqs[index]

    return peak_freq * 60.0


def metrics(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(true)
    pred = pred[valid]
    true = true[valid]

    if len(pred) == 0:
        return np.nan, np.nan, np.nan

    err = pred - true

    if len(pred) > 2 and np.std(pred) > 0 and np.std(true) > 0:
        r = pearsonr(pred, true)[0]
    else:
        r = np.nan

    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    return mae, rmse, r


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

comparison = []
coverage = []

for SIGNAL_FILE, TAG, ALPHA in RUNS:
    print(f"\n########## {TAG} ({SIGNAL_FILE}) ##########")
    all_windows = []
    video_level = []
    summary_lines = []

    # process each subject
    for subject_dir in subject_dirs:
        name = subject_dir.name
        out_dir = results_dir / name

        # load RGB
        data = np.loadtxt(out_dir / SIGNAL_FILE, delimiter=",", skiprows=1)
        data = np.atleast_2d(data)

        frame_ids = data[:, 0].astype(int)
        time = data[:, 1]
        rgb = data[:, 2:5]

        if len(frame_ids) < 3:
            raise ValueError(f"{name}: Not enough RGB samples for POS")

        # POS assumes uniformly sampled, consecutive video frames.
        if np.any(np.diff(frame_ids) != 1):
            raise ValueError(
                f"{name}: Missing or non-consecutive frames detected; "
                "inspect timestamps before running POS"
            )

        time_steps = np.diff(time)
        median_step = np.median(time_steps)

        if (not np.all(np.isfinite(time)) or median_step <= 0
                or not np.all(time_steps > 0)
                or not np.allclose(time_steps, median_step, rtol=1e-3, atol=2e-6)):
            raise ValueError(f"{name}: Invalid or non-uniform video timestamps")

        if not np.all(np.isfinite(rgb)):
            raise ValueError(f"{name}: Non-finite RGB samples")

        fs = 1.0 / median_step
        pos_signal = pos_method(rgb, fs, win_sec=POS_WIN_SEC)
        filtered_signal = bandpass(pos_signal, fs)

        # load Ground Truth
        gt = np.loadtxt(subject_dir / "ground_truth.txt")
        if gt.ndim != 2 or gt.shape[0] != 3:
            raise ValueError(f"Unexpected Ground Truth format: {name}")

        # UBFC GT timestamps are NOT uniformly spaced (duplicates and gaps),
        # so resample the GT onto a uniform 30 Hz grid before any filtering.
        if gt.shape[1] < 2 or not np.all(np.isfinite(gt)):
            raise ValueError(f"{name}: Invalid ground truth samples")

        gt_time_raw = gt[2] - gt[2][0]
        gt_steps = np.diff(gt_time_raw)

        if np.any(gt_steps < 0):
            raise ValueError(f"{name}: Ground truth timestamps are decreasing")

        keep = np.concatenate(([True], gt_steps > 0))
        gt_time_raw = gt_time_raw[keep]
        gt_ppg_raw = gt[0][keep]
        gt_hr_raw = gt[1][keep]

        if len(gt_time_raw) < 2:
            raise ValueError(f"{name}: Not enough unique ground truth timestamps")

        gt_fs = 30.0
        gt_time = np.arange(0.0, gt_time_raw[-1], 1.0 / gt_fs)
        gt_ppg = np.interp(gt_time, gt_time_raw, gt_ppg_raw)
        gt_hr_oximeter = np.interp(gt_time, gt_time_raw, gt_hr_raw)
        gt_ppg_filtered = bandpass(gt_ppg, gt_fs)

        # window-based evaluation
        results = []
        common_end = min(time[-1], gt_time[-1]) - EDGE_TRIM_SEC
        start = EDGE_TRIM_SEC

        while start + EVAL_WIN_SEC <= common_end + 1e-9:

            end = start + EVAL_WIN_SEC
            video_mask = (time >= start) & (time < end)
            gt_mask = (gt_time >= start) & (gt_time < end)

            if (
                video_mask.sum() < 0.9 * fs * EVAL_WIN_SEC
                or gt_mask.sum() < 0.9 * gt_fs * EVAL_WIN_SEC
            ):
                start += EVAL_STEP_SEC
                continue

            # prediction: peak-based (primary) and spectral (literature standard)
            pred_hr = hr_from_peaks(filtered_signal[video_mask], fs)
            pred_hr_spec = estimate_hr(filtered_signal[video_mask], fs)
            # reference: HR from the GT PPG waveform (same peak-based estimator)
            true_hr = hr_from_peaks(gt_ppg_filtered[gt_mask], gt_fs)
            # keep original oximeter HR for a consistency check.
            oximeter_hr = np.mean(gt_hr_oximeter[gt_mask])

            abs_error = abs(pred_hr - true_hr)

            results.append([
                start, end, pred_hr, true_hr, oximeter_hr,
                abs_error, pred_hr_spec
            ])
            start += EVAL_STEP_SEC

        if not results:
            raise RuntimeError(f"No evaluation windows: {name}")
        results = np.asarray(results)

        np.savetxt(
            out_dir / f"pos_window_results_{TAG}.csv",
            results,
            delimiter=",",
            header="start_s,end_s,pred_hr_peak,gt_hr_ppg,gt_hr_oximeter,abs_error,pred_hr_spec",
            comments="",
            fmt="%.4f",
        )

        # video-level HR = median of window HRs (robust to HR drift within the video)
        valid_peak = np.isfinite(results[:, 2]) & np.isfinite(results[:, 3])
        valid_spec = np.isfinite(results[:, 6]) & np.isfinite(results[:, 3])
        n_valid_peak = int(np.sum(valid_peak))
        n_valid_spec = int(np.sum(valid_spec))

        if n_valid_peak > 0:
            video_pred = np.median(results[valid_peak, 2])
            video_gt = np.median(results[valid_peak, 3])
        else:
            video_pred = np.nan
            video_gt = np.nan

        coverage.append([TAG, name, len(results), n_valid_peak, n_valid_spec])

        # plot
        centers = (results[:, 0] + results[:, 1]) / 2
        fig, axes = plt.subplots(3, 1, figsize=(11, 9))

        axes[0].plot(time, filtered_signal)
        axes[0].set_title(f"POS Signal (Band-passed) - {name} [{TAG}]")
        axes[0].set_xlabel("Time (seconds)")

        axes[1].plot(gt_time, gt_ppg_filtered, color="tab:gray")
        axes[1].set_title("Ground Truth PPG (Band-passed)")
        axes[1].set_xlabel("Time (seconds)")

        axes[2].plot(centers, results[:, 2], label="Predicted HR (peaks)")
        axes[2].plot(centers, results[:, 6], ":", label="Predicted HR (spectral)")
        axes[2].plot(centers, results[:, 3], label="GT HR (from PPG)")
        axes[2].plot(centers, results[:, 4], "--", label="GT HR (oximeter)")
        axes[2].set_xlabel("Window Center (seconds)")
        axes[2].set_ylabel("Heart Rate (BPM)")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / f"pos_evaluation_{TAG}.png")
        plt.close(fig)

        mae, rmse, r = metrics(results[:, 2], results[:, 3])
        print(
            f"{name}: windows={len(results)}, valid={n_valid_peak}, "
            f"MAE={mae:.2f}, RMSE={rmse:.2f} | "
            f"video pred={video_pred:.1f}, GT={video_gt:.1f}"
        )

        all_windows.append(results)
        video_level.append([video_pred, video_gt])
        summary_lines.append(
            f"{name},{len(results)},{mae:.4f},{rmse:.4f},{r:.4f},"
            f"{video_pred:.4f},{video_gt:.4f}"
        )

    # overall metrics
    if not all_windows:
        raise RuntimeError("No subjects available for evaluation")

    all_windows = np.vstack(all_windows)
    video_level = np.asarray(video_level)
    win_mae, win_rmse, win_r = metrics(all_windows[:, 2], all_windows[:, 3])
    vid_mae, vid_rmse, vid_r = metrics(video_level[:, 0], video_level[:, 1])
    oxi_mae, _, _ = metrics(all_windows[:, 3], all_windows[:, 4])
    spec_mae, spec_rmse, spec_r = metrics(all_windows[:, 6], all_windows[:, 3])

    with open(results_dir / f"pos_summary_{TAG}.csv", "w", encoding="utf-8") as output_file:
        output_file.write(
            "subject,n_windows,MAE,RMSE,Pearson,video_pred_hr,video_gt_hr\n"
        )
        output_file.write("\n".join(summary_lines) + "\n")

    print(f"\n---- Evaluation Summary (POS, {TAG}) ----")
    print("Subjects:", len(subject_dirs))
    valid_peak = np.isfinite(all_windows[:, 2]) & np.isfinite(all_windows[:, 3])
    valid_spec = np.isfinite(all_windows[:, 6]) & np.isfinite(all_windows[:, 3])
    print(f"Valid peak windows: {np.sum(valid_peak)}/{len(all_windows)}")
    print(f"Valid spectral windows: {np.sum(valid_spec)}/{len(all_windows)}")
    print(f"Window-level: MAE={win_mae:.2f}, RMSE={win_rmse:.2f}, r={win_r:.3f}")
    print(f"Video-level : MAE={vid_mae:.2f}, RMSE={vid_rmse:.2f}, r={vid_r:.3f}")
    print(f"Window-level (spectral, for comparison): MAE={spec_mae:.2f}, RMSE={spec_rmse:.2f}, r={spec_r:.3f}")
    print(f"Check - GT(PPG) vs oximeter HR: MAE={oxi_mae:.2f}")

    # mean fraction of clipped values inside the ROIs (EVM only)
    if ALPHA is None:
        clip_mean = 0.0
    else:
        clips = []
        for subject_dir in subject_dirs:
            clip_path = results_dir / subject_dir.name / "evm_clip.csv"
            c = np.loadtxt(clip_path, delimiter=",", skiprows=1)
            c = np.atleast_2d(c)

            with open(clip_path, "r", encoding="utf-8") as input_file:
                header = input_file.readline().strip().split(",")

            index = header.index(f"roi_clip_a{ALPHA}")
            subject_clip = np.mean(c[:, index])
            clips.append(subject_clip)
        clip_mean = 100 * np.mean(clips)

    comparison.append([TAG, win_mae, win_rmse, win_r, vid_mae, vid_rmse, vid_r, spec_mae, clip_mean])


# Comparison table
with open(results_dir / "baseline_comparison.csv", "w", encoding="utf-8") as f:
    f.write("method,win_MAE,win_RMSE,win_r,video_MAE,video_RMSE,video_r,win_MAE_spectral,roi_clip_percent\n")
    for row in comparison:
        values = [row[0]]
        for value in row[1:]:
            values.append(f"{value:.4f}")

        f.write(",".join(values) + "\n")

with open(results_dir / "baseline_coverage.csv", "w", encoding="utf-8") as output_file:
    output_file.write("method,subject,n_windows,n_valid_peak,n_valid_spectral\n")

    for tag, name, n, n_peak, n_spec in coverage:
        output_file.write(f"{tag},{name},{n},{n_peak},{n_spec}\n")

print("\n---- Comparison (all runs) ----")
print(f"{'method':<10} {'winMAE':>7} {'winRMSE':>8} {'vidMAE':>7} {'vid_r':>6} {'clip%':>6}")
for row in comparison:
    print(f"{row[0]:<10} {row[1]:7.2f} {row[2]:8.2f} {row[4]:7.2f} {row[6]:6.3f} {row[8]:6.2f}")

print("\nResults saved!")