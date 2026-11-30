# -------------------------
# Final evaluation for fixed and adaptive EVM
#
# For each subject and method:
#   step1: load RGB signals and ground-truth PPG
#   step2: extract POS signals and estimate HR in 15-second windows
#   step3: calculate HR error and pulse/noise visibility
#   step4: load clipping, alpha, and background change metrics
#   step5: save window-level and per-subject results
#
# Outputs:
#   windows.csv       predicted and true HR for each window
#   per_subject.csv   HR errors and other metrics for each subject
# -------------------------

import csv
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

from final_config import (
    CONDITION, RUN, exp_results_dir, adp_results_dir, final_results_dir,
    list_subjects, n_workers, METHODS, subject_set,
)

# Evaluation settings (same as the EXP and adaptive evaluations)
POS_WIN_SEC = 1.6
EVAL_WIN_SEC = 15.0
EVAL_STEP_SEC = 1.0
EDGE_TRIM_SEC = 2.0
LOW_HZ = 0.7
HIGH_HZ = 4.0
PULSE_HALF_BW = 0.15


def bandpass(signal, fs, low=LOW_HZ, high=HIGH_HZ):
    sos = butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def hr_from_peaks(signal, fs):
    peaks, _ = find_peaks(signal, distance=int(0.4 * fs), prominence=0.5 * np.std(signal))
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


def load_gt(subject_dir):
    gt = np.loadtxt(subject_dir / "ground_truth.txt")
    t_raw = gt[2] - gt[2][0]
    keep = np.concatenate(([True], np.diff(t_raw) > 0))
    t_raw = t_raw[keep]
    fs = 30.0
    time = np.arange(0.0, t_raw[-1], 1 / fs)
    ppg = np.interp(time, t_raw, gt[0][keep])
    return time, bandpass(ppg, fs), fs


def read_column_mean(path, column):
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))
    return float(np.mean(data[:, header.index(column)]))


def mean_alpha(path, variant):
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1))
    cols = [i for i, h in enumerate(header) if h.startswith(f"{variant}_")]
    return float(np.mean(data[:, cols]))


def read_background(path):
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return {
            r["method"]: (float(r["bg_change_percent"]), float(r["roi_change_percent"]))
            for r in csv.DictReader(f)
        }


# Evaluate all methods for one subject

def process_subject(subject_dir):
    name = subject_dir.name
    group = subject_set(name)
    gt_time, gt_ppg, gt_fs = load_gt(subject_dir)
    background = read_background(final_results_dir / name / "background.csv")

    win_rows, subj_rows, missing = [], [], []
    for label, where, signal_file, clip_info in METHODS:
        folder = {"exp": exp_results_dir, "adp": adp_results_dir}[where] / name
        if not (folder / signal_file).is_file():
            missing.append(label)
            continue

        data = np.atleast_2d(np.loadtxt(folder / signal_file, delimiter=",", skiprows=1))
        time, rgb = data[:, 1], data[:, 2:5]
        fs = 1 / np.median(np.diff(time))
        pulse_sig = bandpass(pos_method(rgb, fs), fs)
        green = rgb[:, 1]
        green_bp = bandpass(green, fs)

        # 15-second windows, shifted by 1 second; trim 2 seconds at both ends
        common_end = min(time[-1], gt_time[-1]) - EDGE_TRIM_SEC
        start = EDGE_TRIM_SEC
        preds, trues, pulses, noises = [], [], [], []

        while start + EVAL_WIN_SEC <= common_end + 1e-9:
            end = start + EVAL_WIN_SEC
            vm = (time >= start) & (time < end)
            gm = (gt_time >= start) & (gt_time < end)

            if vm.sum() >= 0.9 * fs * EVAL_WIN_SEC and gm.sum() >= 0.9 * gt_fs * EVAL_WIN_SEC:
                p = hr_from_peaks(pulse_sig[vm], fs)
                t = hr_from_peaks(gt_ppg[gm], gt_fs)
                preds.append(p)
                trues.append(t)
                win_rows.append([name, group, label, f"{start:.1f}", f"{p:.4f}", f"{t:.4f}"])

                # visibility at the GT heart-rate frequency (evaluation only)
                if not np.isnan(t):
                    f0 = t / 60
                    narrow = bandpass(green[vm], fs, max(f0 - PULSE_HALF_BW, 0.5), f0 + PULSE_HALF_BW)
                    level = np.mean(green[vm])
                    total_var = np.var(green_bp[vm])
                    pulse_var = min(np.var(narrow), total_var)
                    pulses.append(100 * np.sqrt(pulse_var) / level)
                    noises.append(100 * np.sqrt(total_var - pulse_var) / level)
            start += EVAL_STEP_SEC

        preds, trues = np.asarray(preds), np.asarray(trues)
        ok = ~(np.isnan(preds) | np.isnan(trues))
        win_mae = float(np.mean(np.abs(preds[ok] - trues[ok]))) if ok.any() else np.nan

        clip = 0.0 if clip_info is None else 100 * read_column_mean(folder / clip_info[0], clip_info[1])
        if where == "adp":
            alpha = mean_alpha(folder / "adp_alpha.csv", label[len("adp_"):])
        else:
            alpha = 0.0 if label == "nomag" else float(label.split("_a")[1])
        bg, roi = background.get(label, (np.nan, np.nan))

        subj_rows.append([
            name, group, label, int(ok.sum()), win_mae,
            np.nanmedian(preds) if len(preds) else np.nan,
            np.nanmedian(trues) if len(trues) else np.nan,
            clip,
            np.mean(pulses) if pulses else np.nan,
            np.mean(noises) if noises else np.nan,
            alpha, bg, roi,
        ])

    note = f" (missing: {', '.join(missing)})" if missing else ""
    if not background:
        note += " (no background.csv - run final_background.py first)"
    full = next((r for r in subj_rows if r[2] == "adp_full"), None)
    text = f"adp_full win MAE {full[4]:.2f}" if full else "no adp_full"
    return win_rows, subj_rows, f"{name} [{group}]: {text}{note}"


def main():
    subject_dirs = list_subjects()
    workers = n_workers(len(subject_dirs))
    print(f"{len(subject_dirs)} subjects, {workers} parallel workers ({CONDITION}, {RUN})")

    if workers == 1:
        results = [process_subject(s) for s in subject_dirs]
    else:
        with Pool(workers) as pool:
            results = pool.map(process_subject, subject_dirs, chunksize=1)

    with open(final_results_dir / "windows.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "set", "method", "start_s", "pred_bpm", "true_bpm"])
        for win_rows, _, _ in results:
            w.writerows(win_rows)

    with open(final_results_dir / "per_subject.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "set", "method", "n_windows", "win_MAE", "video_pred", "video_true",
                    "roi_clip_percent", "pulse_vis_percent", "noise_vis_percent", "mean_alpha",
                    "bg_change_percent", "roi_change_percent"])
        for _, subj_rows, _ in results:
            for r in subj_rows:
                w.writerow(r[:4] + [f"{v:.5f}" for v in r[4:]])

    for _, _, line in results:
        print(line)
    print(f"\nFinal evaluation done! ({CONDITION}) -> {final_results_dir}")


if __name__ == "__main__":
    main()
