# -------------------------
# Evaluate adaptive EVM against fixed EVM baselines
#
# For each method and subject:
#   step1: load RGB signals and ground truth PPG
#   step2: estimate HR using POS and peak detection in 15 s windows
#   step3: calculate HR error, pulse/noise visibility, and clipping
#   step4: summarize results across subjects
#
# Outputs:
#   comparison.csv    HR accuracy, clipping, visibility, and mean alpha
# -------------------------

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.stats import pearsonr

from adp_config import CONDITION, exp_results_dir, adp_results_dir, list_subjects, VARIANTS

# Baselines and adaptive variants
RUNS = [
    ("nomag", "exp", "rgb_signal.csv", None),
    ("evm_a10", "exp", "evm_a10_signal.csv", ("evm_clip.csv", "roi_clip_a10")),
    ("evm_a50", "exp", "evm_a50_signal.csv", ("evm_clip.csv", "roi_clip_a50")),
    ("evm_a100", "exp", "evm_a100_signal.csv", ("evm_clip.csv", "roi_clip_a100")),
] + [
    (f"adp_{v}", "adp", f"adp_{v}_signal.csv", ("adp_clip.csv", f"roi_clip_{v}"))
    for v in VARIANTS
]

# Same settings as the baseline HR evaluation
POS_WIN_SEC = 1.6
EVAL_WIN_SEC = 15.0
EVAL_STEP_SEC = 1.0
EDGE_TRIM_SEC = 2.0
LOW_HZ = 0.7
HIGH_HZ = 4.0
PULSE_HALF_BW = 0.15


def bandpass(x, fs, low=LOW_HZ, high=HIGH_HZ):
    sos = butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def hr_from_peaks(x, fs):
    peaks, _ = find_peaks(x, distance=int(0.4 * fs), prominence=0.5 * np.std(x))
    if len(peaks) < 3:
        return np.nan
    return 60 / np.mean(np.diff(peaks) / fs)


def pos_method(rgb, fs, win_sec=POS_WIN_SEC):
    N = len(rgb)
    L = int(np.ceil(win_sec * fs))
    H = np.zeros(N)
    P = np.array([[0, 1, -1], [-2, 1, 1]], dtype=np.float64)

    for start in range(N - L + 1):
        end = start + L
        C = rgb[start:end].T
        Cn = C / (np.mean(C, axis=1, keepdims=True) + 1e-8)
        S = P @ Cn
        a = np.std(S[0]) / (np.std(S[1]) + 1e-8)
        h = S[0] + a * S[1]
        H[start:end] += h - np.mean(h)
    return H


def metrics(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    ok = ~(np.isnan(pred) | np.isnan(true))
    pred, true = pred[ok], true[ok]
    err = pred - true
    r = pearsonr(pred, true)[0] if len(pred) > 2 and np.std(pred) > 0 and np.std(true) > 0 else np.nan
    return np.mean(np.abs(err)), np.sqrt(np.mean(err ** 2)), r


def load_gt(subject_dir):
    gt = np.loadtxt(subject_dir / "ground_truth.txt")
    t_raw = gt[2] - gt[2][0]
    keep = np.concatenate(([True], np.diff(t_raw) > 0))
    t_raw = t_raw[keep]
    fs = 30.0
    time = np.arange(0, t_raw[-1], 1 / fs)
    ppg = np.interp(time, t_raw, gt[0][keep])
    return time, bandpass(ppg, fs), fs


def mean_clip(folder, clip_file, column):
    with open(folder / clip_file, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.loadtxt(folder / clip_file, delimiter=",", skiprows=1))
    return float(np.mean(data[:, header.index(column)]))


def mean_alpha(folder, variant):
    with open(folder / "adp_alpha.csv", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.loadtxt(folder / "adp_alpha.csv", delimiter=",", skiprows=1))
    cols = [i for i, h in enumerate(header) if h.startswith(f"{variant}_")]
    return float(np.mean(data[:, cols]))


def main():
    subject_dirs = list_subjects()
    gt_cache = {s.name: load_gt(s) for s in subject_dirs}
    rows = []

    for label, where, signal_file, clip_info in RUNS:
        win_pred, win_true, vid_pred, vid_true = [], [], [], []
        clips, pulses, noises, alphas = [], [], [], []

        for subject_dir in subject_dirs:
            name = subject_dir.name
            folder = (exp_results_dir if where == "exp" else adp_results_dir) / name
            data = np.atleast_2d(np.loadtxt(folder / signal_file, delimiter=",", skiprows=1))
            time, rgb = data[:, 1], data[:, 2:5]
            fs = 1 / np.median(np.diff(time))
            pulse_sig = bandpass(pos_method(rgb, fs), fs)
            green = rgb[:, 1]
            green_bp = bandpass(green, fs)

            gt_time, gt_ppg, gt_fs = gt_cache[name]
            common_end = min(time[-1], gt_time[-1]) - EDGE_TRIM_SEC
            start = EDGE_TRIM_SEC
            s_pred, s_true, s_pulse, s_noise = [], [], [], []

            # same 15 s windows as the baseline HR evaluation
            while start + EVAL_WIN_SEC <= common_end + 1e-9:
                end = start + EVAL_WIN_SEC
                vm = (time >= start) & (time < end)
                gm = (gt_time >= start) & (gt_time < end)

                if vm.sum() >= 0.9 * fs * EVAL_WIN_SEC and gm.sum() >= 0.9 * gt_fs * EVAL_WIN_SEC:
                    p = hr_from_peaks(pulse_sig[vm], fs)
                    t = hr_from_peaks(gt_ppg[gm], gt_fs)
                    s_pred.append(p)
                    s_true.append(t)

                    # GT is used only for evaluation, not to choose alpha
                    if not np.isnan(t):
                        f0 = t / 60
                        seg = green_bp[vm]
                        narrow = bandpass(green[vm], fs, max(f0 - PULSE_HALF_BW, 0.5), f0 + PULSE_HALF_BW)
                        level = np.mean(green[vm])
                        total_var = np.var(seg)
                        pulse_var = min(np.var(narrow), total_var)
                        s_pulse.append(100 * np.sqrt(pulse_var) / level)
                        s_noise.append(100 * np.sqrt(total_var - pulse_var) / level)
                start += EVAL_STEP_SEC

            win_pred += s_pred
            win_true += s_true
            vid_pred.append(np.nanmedian(s_pred))
            vid_true.append(np.nanmedian(s_true))
            pulses.append(np.mean(s_pulse))
            noises.append(np.mean(s_noise))
            clips.append(0.0 if clip_info is None else mean_clip(folder, *clip_info))

            if where == "adp":
                alphas.append(mean_alpha(folder, label[len("adp_"):]))

        w_mae, w_rmse, _ = metrics(win_pred, win_true)
        v_mae, _, v_r = metrics(vid_pred, vid_true)
        if alphas:
            alpha = np.mean(alphas)
        elif label == "nomag":
            alpha = 0.0
        else:
            alpha = float(label.split("_a")[1])

        rows.append([
            label, w_mae, w_rmse, v_mae, v_r,
            100 * np.mean(clips), np.median(pulses), np.median(noises), alpha,
        ])

    # save the same CSV columns as the original script
    with open(adp_results_dir / "comparison.csv", "w", encoding="utf-8") as f:
        f.write("method,win_MAE,win_RMSE,video_MAE,video_r,roi_clip_percent,"
                "pulse_vis_percent,noise_vis_percent,mean_alpha\n")
        for r in rows:
            f.write(r[0] + "," + ",".join(f"{v:.4f}" for v in r[1:]) + "\n")

    print(f"\n---- Adaptive vs baselines ({CONDITION}, {len(subject_dirs)} subjects) ----")
    print(f"{'method':<15}{'winMAE':>7}{'winRMSE':>8}{'vidMAE':>7}{'vid_r':>7}"
          f"{'clip%':>7}{'pulse%':>8}{'noise%':>8}{'alpha':>7}")
    for r in rows:
        print(f"{r[0]:<15}{r[1]:7.2f}{r[2]:8.2f}{r[3]:7.2f}{r[4]:7.3f}"
              f"{r[5]:7.2f}{r[6]:8.3f}{r[7]:8.3f}{r[8]:7.1f}")
    print(f"\nSaved: {adp_results_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
