# -------------------------
# HR evaluation for synthetic perturbation experiments
#
# For each method and subject:
#   step1: load RGB signals from the experiment results
#   step2: use POS to extract the pulse signal
#   step3: load and filter the original ground truth PPG
#   step4: estimate HR in sliding windows
#   step5: calculate errors and save plots and CSV results
#
# Outputs:
#   pos_window_results_<method>.csv    HR results for each window
#   pos_evaluation_<method>.png        signal and HR comparison plots
#   pos_summary_<method>.csv           summary for each subject
#   baseline_comparison.csv            comparison across methods
# -------------------------

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, periodogram, find_peaks
from scipy.stats import pearsonr

from exp_config import CONDITION, results_dir, list_subjects


# Settings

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
NFFT = 8192


# Signal processing functions

def bandpass(signal, fs):

    sos = butter(
        3,
        [LOW_HZ, HIGH_HZ],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


def hr_from_peaks(signal, fs):

    peaks, _ = find_peaks(
        signal,
        distance=int(0.4 * fs),
        prominence=0.5 * np.std(signal)
    )

    if len(peaks) < 3:
        return np.nan

    intervals = np.diff(peaks) / fs
    return 60.0 / np.mean(intervals)


def pos_method(rgb, fs, win_sec=1.6):

    N = len(rgb)
    L = int(np.ceil(win_sec * fs))

    if N < L:
        raise ValueError("Signal is too short for POS")

    H = np.zeros(N)

    projection = np.array([
        [0, 1, -1],
        [-2, 1, 1]
    ], dtype=np.float64)

    for start in range(N - L + 1):
        end = start + L

        C = rgb[start:end].T  # RGB values in this POS window
        mean_color = np.mean(C, axis=1, keepdims=True)
        Cn = C / (mean_color + 1e-8)  # normalize each color channel

        S = projection @ Cn  # two projected signals
        s1 = S[0]
        s2 = S[1]

        alpha_pos = np.std(s1) / (np.std(s2) + 1e-8)
        pulse = s1 + alpha_pos * s2
        pulse -= np.mean(pulse)

        # add the overlapping POS window to H
        H[start:end] += pulse

    return H


def estimate_hr(signal, fs):

    signal = signal - np.mean(signal)
    nfft = max(NFFT, len(signal))

    freqs, power = periodogram(
        signal,
        fs=fs,
        window="hann",
        nfft=nfft,
        detrend="constant"
    )

    mask = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)

    if not np.any(mask):
        raise ValueError("No frequency bins in the heart-rate band")

    f = freqs[mask]
    p = power[mask]
    peak_freq = f[np.argmax(p)]

    return peak_freq * 60.0


def metrics(pred, true):

    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)

    # keep only windows where both predicted and reference HR are valid
    valid = np.isfinite(pred) & np.isfinite(true)
    pred = pred[valid]
    true = true[valid]

    if len(pred) == 0:
        return np.nan, np.nan, np.nan

    error = pred - true
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    if len(pred) > 2 and np.std(pred) > 0 and np.std(true) > 0:
        r = pearsonr(pred, true)[0]
    else:
        r = np.nan

    return mae, rmse, r


# Subjects and method comparison

subject_dirs = list_subjects()
comparison = []

for signal_file, tag, a in RUNS:

    print(f"\n########## {tag} ({signal_file}) ##########")

    all_windows = []
    video_level = []
    summary_lines = []

    for subject_dir in subject_dirs:

        name = subject_dir.name
        out_dir = results_dir / name

        # load RGB signals from this experiment condition
        rgb_path = out_dir / signal_file
        data = np.loadtxt(rgb_path, delimiter=",", skiprows=1)
        data = np.atleast_2d(data)

        frame_ids = data[:, 0].astype(int)
        time = data[:, 1]
        rgb = data[:, 2:5]

        if len(frame_ids) < 3:
            raise ValueError(f"{name}: Not enough RGB samples for POS")

        if np.any(np.diff(frame_ids) != 1):
            raise ValueError(f"{name}: Missing or non-consecutive frames")

        dt = np.diff(time)
        if np.any(~np.isfinite(dt)) or np.any(dt <= 0):
            raise ValueError(f"{name}: Invalid RGB timestamps")

        fs = 1.0 / np.median(dt)

        # POS converts RGB into a pulse signal; bandpass keeps 0.7-4 Hz
        H = pos_method(rgb, fs, win_sec=POS_WIN_SEC)
        filtered = bandpass(H, fs)

        # load the original ground truth. Perturbations do not modify it
        gt = np.loadtxt(subject_dir / "ground_truth.txt")

        if gt.ndim != 2 or gt.shape[0] != 3:
            raise ValueError(f"Unexpected Ground Truth format: {name}")

        gt_time_raw = gt[2] - gt[2][0]

        # remove repeated timestamps before interpolating at 30 Hz
        keep = np.concatenate(([True], np.diff(gt_time_raw) > 0))
        gt_time_raw = gt_time_raw[keep]

        gt_fs = 30.0
        gt_time = np.arange(0.0, gt_time_raw[-1], 1.0 / gt_fs)
        gt_ppg = np.interp(gt_time, gt_time_raw, gt[0][keep])
        gt_hr_oximeter = np.interp(gt_time, gt_time_raw, gt[1][keep])
        gt_ppg_filtered = bandpass(gt_ppg, gt_fs)

        # estimate heart rate for each evaluation window
        results = []
        start = EDGE_TRIM_SEC
        common_end = min(time[-1], gt_time[-1]) - EDGE_TRIM_SEC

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

            pred_hr = hr_from_peaks(filtered[video_mask], fs)
            pred_hr_spec = estimate_hr(filtered[video_mask], fs)
            true_hr = hr_from_peaks(gt_ppg_filtered[gt_mask], gt_fs)
            oximeter_hr = np.mean(gt_hr_oximeter[gt_mask])

            results.append([
                start,
                end,
                pred_hr,
                true_hr,
                oximeter_hr,
                abs(pred_hr - true_hr),
                pred_hr_spec
            ])

            start += EVAL_STEP_SEC

        if not results:
            raise RuntimeError(f"No evaluation windows: {name}")

        results = np.asarray(results)

        np.savetxt(
            out_dir / f"pos_window_results_{tag}.csv",
            results,
            delimiter=",",
            header="start_s,end_s,pred_hr_peak,gt_hr_ppg,gt_hr_oximeter,abs_error,pred_hr_spec",
            comments="",
            fmt="%.4f"
        )

        # use paired valid windows for the video-level median HR
        valid = (
            np.isfinite(results[:, 2])
            & np.isfinite(results[:, 3])
        )

        if np.any(valid):
            video_pred = np.median(results[valid, 2])
            video_gt = np.median(results[valid, 3])
        else:
            video_pred = np.nan
            video_gt = np.nan

        # plot the POS signal, GT PPG, and predicted/reference HR
        centers = (results[:, 0] + results[:, 1]) / 2
        fig, axes = plt.subplots(3, 1, figsize=(11, 9))

        axes[0].plot(time, filtered)
        axes[0].set_title(f"POS Signal (Band-passed) - {name} [{tag}]")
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
        fig.savefig(out_dir / f"pos_evaluation_{tag}.png")
        plt.close(fig)

        mae, rmse, r = metrics(results[:, 2], results[:, 3])
        n_valid = int(np.sum(valid))
        print(
            f"{name}: valid windows={n_valid}/{len(results)}, "
            f"MAE={mae:.2f}, RMSE={rmse:.2f} | "
            f"video pred={video_pred:.1f}, GT={video_gt:.1f}"
        )

        all_windows.append(results)
        video_level.append([video_pred, video_gt])
        summary_lines.append(
            f"{name},{len(results)},{mae:.4f},{rmse:.4f},{r:.4f},"
            f"{video_pred:.4f},{video_gt:.4f}"
        )

    # calculate overall metrics for this method
    if not all_windows:
        raise RuntimeError("No subjects available for evaluation")

    all_windows = np.vstack(all_windows)
    video_level = np.asarray(video_level)

    win_mae, win_rmse, win_r = metrics(all_windows[:, 2], all_windows[:, 3])
    vid_mae, vid_rmse, vid_r = metrics(video_level[:, 0], video_level[:, 1])
    oxi_mae, _, _ = metrics(all_windows[:, 3], all_windows[:, 4])
    spec_mae, spec_rmse, spec_r = metrics(all_windows[:, 6], all_windows[:, 3])

    with open(results_dir / f"pos_summary_{tag}.csv", "w", encoding="utf-8") as output_file:
        output_file.write("subject,n_windows,MAE,RMSE,Pearson,video_pred_hr,video_gt_hr\n")
        output_file.write("\n".join(summary_lines) + "\n")

    print(f"\n---- Evaluation Summary (POS, {tag}, {CONDITION}) ----")
    print("Subjects:", len(subject_dirs))
    print(f"Window-level: MAE={win_mae:.2f}, RMSE={win_rmse:.2f}, r={win_r:.3f}")
    print(f"Video-level : MAE={vid_mae:.2f}, RMSE={vid_rmse:.2f}, r={vid_r:.3f}")
    print(f"Window-level (spectral): MAE={spec_mae:.2f}, RMSE={spec_rmse:.2f}, r={spec_r:.3f}")
    print(f"Check - GT(PPG) vs oximeter HR: MAE={oxi_mae:.2f}")

    # read the clipping values generated by Fixed EVM
    if a is None:
        clip_mean = 0.0
    else:
        clips = []

        for subject_dir in subject_dirs:
            clip_path = results_dir / subject_dir.name / "evm_clip.csv"
            clip_data = np.loadtxt(clip_path, delimiter=",", skiprows=1)
            clip_data = np.atleast_2d(clip_data)

            with open(clip_path, "r", encoding="utf-8") as clip_file:
                clip_header = clip_file.readline().strip().split(",")

            clip_column = clip_header.index(f"roi_clip_a{a}")
            clips.append(np.mean(clip_data[:, clip_column]))

        clip_mean = 100.0 * np.mean(clips)

    comparison.append([
        tag,
        win_mae,
        win_rmse,
        win_r,
        vid_mae,
        vid_rmse,
        vid_r,
        spec_mae,
        clip_mean
    ])


# Save the comparison table across all methods

with open(results_dir / "baseline_comparison.csv", "w", encoding="utf-8") as output_file:
    output_file.write(
        "method,win_MAE,win_RMSE,win_r,video_MAE,video_RMSE,"
        "video_r,win_MAE_spectral,roi_clip_percent\n"
    )

    for row in comparison:
        values = ",".join(f"{value:.4f}" for value in row[1:])
        output_file.write(row[0] + "," + values + "\n")

print(f"\n---- Comparison (all runs, {CONDITION}) ----")
print(f"{'method':<10} {'winMAE':>7} {'winRMSE':>8} {'vidMAE':>7} {'vid_r':>6} {'clip%':>6}")

for row in comparison:
    print(f"{row[0]:<10} {row[1]:7.2f} {row[2]:8.2f} {row[4]:7.2f} {row[6]:6.3f} {row[8]:6.2f}")

print("\nResults saved!")
