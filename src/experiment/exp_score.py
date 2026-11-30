# Compute motion score M and signal-quality score Q for each face region.

# Inputs: face_boxes.csv, rgb_regions.csv, evm_B_regions.csv
# Outputs: scores.csv and scores.png for each subject

# M: average optical-flow magnitude (pixels/frame).
# Q: fraction of 0.7-4 Hz spectral power near the dominant frequency
#    and its second harmonic, computed without ground-truth heart rate.


import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.signal import butter, sosfiltfilt, periodogram

from exp_config import CONDITION, results_dir, list_subjects, n_workers, perturb_frame


# Settings

REGIONS = {
    "forehead": (0.30, 0.08, 0.70, 0.22),
    "left_cheek": (0.18, 0.48, 0.38, 0.68),
    "right_cheek": (0.62, 0.48, 0.82, 0.68),
}

FLOW_SCALE = 0.5
FACE_MARGIN = 0.15

Q_WIN_SEC = 8.0
Q_STEP_SEC = 0.5
Q_PEAK_HZ = 0.15
Q_ALPHA = 50

POS_WIN_SEC = 1.6
LOW_HZ = 0.7
HIGH_HZ = 4.0


# Signal and ROI helpers

def region_boxes(box, frame_shape):
    x, y, w, h = box
    H, W = frame_shape[:2]
    boxes = {}

    for r, (fx0, fy0, fx1, fy1) in REGIONS.items():
        x0 = int(np.clip(round(x + fx0 * w), 0, W - 1))
        y0 = int(np.clip(round(y + fy0 * h), 0, H - 1))
        x1 = int(np.clip(round(x + fx1 * w), x0 + 1, W))
        y1 = int(np.clip(round(y + fy1 * h), y0 + 1, H))
        boxes[r] = (x0, y0, x1, y1)

    return boxes


def bandpass(signal, fs):
    sos = butter(3, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def pos_method(rgb, fs, win_sec=POS_WIN_SEC):
    N = len(rgb)
    L = int(np.ceil(win_sec * fs))
    H = np.zeros(N)

    if N < L:
        raise ValueError("Not enough RGB samples for POS")

    projection = np.array([[0, 1, -1], [-2, 1, 1]], dtype=np.float64)

    for start in range(N - L + 1):
        end = start + L
        C = rgb[start:end].T
        Cn = C / (np.mean(C, axis=1, keepdims=True) + 1e-8)
        S = projection @ Cn
        alpha_pos = np.std(S[0]) / (np.std(S[1]) + 1e-8)
        h = S[0] + alpha_pos * S[1]
        H[start:end] += h - np.mean(h)

    return H


def quality_score(pulse, time, fs):
    # calculate Q every 0.5 s with an 8-second sliding window
    half = Q_WIN_SEC / 2
    centers = np.arange(time[0] + half, time[-1] - half + 1e-9, Q_STEP_SEC)

    if len(centers) == 0:
        return np.full(len(time), np.nan)

    q_values = []

    for c in centers:
        m = (time >= c - half) & (time < c + half)
        seg = pulse[m] - np.mean(pulse[m])

        freqs, psd = periodogram(seg, fs=fs, window="hann", nfft=4096)
        band = (freqs >= LOW_HZ) & (freqs <= HIGH_HZ)
        total = np.sum(psd[band])

        if total <= 0:
            q_values.append(0.0)
            continue

        # find the dominant frequency, then count power near f0 and 2*f0
        f0 = freqs[band][np.argmax(psd[band])]
        peak_band = band & (
            (np.abs(freqs - f0) <= Q_PEAK_HZ)
            | (np.abs(freqs - 2 * f0) <= Q_PEAK_HZ)
        )
        q = np.sum(psd[peak_band]) / total
        q_values.append(q)

    # interpolate Q to every frame; use edge values near the video boundaries
    return np.interp(time, centers, np.asarray(q_values))


# Process one subject

def process_subject(subject_dir):
    cv2.setNumThreads(1)
    name = subject_dir.name
    out_dir = results_dir / name

    # load the face positions detected by exp_extract_rgb.py
    fb = np.loadtxt(out_dir / "face_boxes.csv", delimiter=",", skiprows=1)
    fb = np.atleast_2d(fb)
    box_of = {int(row[0]): row[1:5] for row in fb}

    # Step 1: compute motion M using optical flow
    cap = cv2.VideoCapture(str(subject_dir / "vid.avi"))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {name}")

    names_m = list(REGIONS) + ["face"]
    motion = {r: [] for r in names_m}
    frame_ids = []
    prev_gray = None
    i = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = perturb_frame(frame, i, fps)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if i in box_of:
            H, W = gray.shape
            x, y, w, h = box_of[i]

            # crop an area around the face, with a 15% margin
            cx0 = int(max(0, x - FACE_MARGIN * w))
            cy0 = int(max(0, y - FACE_MARGIN * h))
            cx1 = int(min(W, x + (1 + FACE_MARGIN) * w))
            cy1 = int(min(H, y + (1 + FACE_MARGIN) * h))

            if prev_gray is None:
                for r in names_m:
                    motion[r].append(0.0)
            else:
                # use exactly the same crop location in two consecutive frames
                a = cv2.resize(
                    prev_gray[cy0:cy1, cx0:cx1], None,
                    fx=FLOW_SCALE, fy=FLOW_SCALE,
                    interpolation=cv2.INTER_AREA
                )
                b = cv2.resize(
                    gray[cy0:cy1, cx0:cx1], None,
                    fx=FLOW_SCALE, fy=FLOW_SCALE,
                    interpolation=cv2.INTER_AREA
                )

                flow = cv2.calcOpticalFlowFarneback(
                    a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                mag = np.linalg.norm(flow, axis=2) / FLOW_SCALE

                # average motion inside the whole face box
                fx0 = int((x - cx0) * FLOW_SCALE)
                fy0 = int((y - cy0) * FLOW_SCALE)
                fx1 = int((x + w - cx0) * FLOW_SCALE)
                fy1 = int((y + h - cy0) * FLOW_SCALE)
                face_mag = mag[max(fy0, 0):fy1, max(fx0, 0):fx1]
                motion["face"].append(float(np.mean(face_mag)))

                # average motion inside each skin ROI
                boxes = region_boxes(box_of[i], frame.shape)
                for r, (x0, y0, x1, y1) in boxes.items():
                    rx0 = max(int((x0 - cx0) * FLOW_SCALE), 0)
                    ry0 = max(int((y0 - cy0) * FLOW_SCALE), 0)
                    rx1 = max(int((x1 - cx0) * FLOW_SCALE), rx0 + 1)
                    ry1 = max(int((y1 - cy0) * FLOW_SCALE), ry0 + 1)
                    motion[r].append(float(np.mean(mag[ry0:ry1, rx0:rx1])))

            frame_ids.append(i)

        prev_gray = gray
        i += 1

    cap.release()

    if not frame_ids:
        raise RuntimeError(f"No face boxes available: {name}")

    frame_ids = np.asarray(frame_ids)
    time = frame_ids / fps

    # Step 2: compute quality Q using cached RGB and band-passed B signals
    I_reg = np.loadtxt(out_dir / "rgb_regions.csv", delimiter=",", skiprows=1)
    B_reg = np.loadtxt(out_dir / "evm_B_regions.csv", delimiter=",", skiprows=1)
    I_reg = np.atleast_2d(I_reg)
    B_reg = np.atleast_2d(B_reg)

    I_of = {int(row[0]): row[2:] for row in I_reg}
    B_of = {int(row[0]): row[2:] for row in B_reg}
    keep = np.array([f in I_of and f in B_of for f in frame_ids])

    if np.sum(keep) < 2:
        raise RuntimeError(f"Not enough aligned RGB samples for Q: {name}")

    I_all = np.array([I_of[f] for f in frame_ids[keep]])
    B_all = np.array([B_of[f] for f in frame_ids[keep]])
    t_q = time[keep]
    fs = 1.0 / np.median(np.diff(t_q))

    quality = {}
    evm_signals = []

    for k, r in enumerate(REGIONS):
        # use alpha=50 to create a proxy signal for assessing spectral quality
        rgb = I_all[:, 3 * k:3 * k + 3] + Q_ALPHA * B_all[:, 3 * k:3 * k + 3]
        evm_signals.append(rgb)
        pulse = bandpass(pos_method(rgb, fs), fs)
        q = quality_score(pulse, t_q, fs)
        quality[r] = np.interp(time, t_q, q)

    # as in the original code, combined Q uses an unweighted ROI average
    combined = np.mean(evm_signals, axis=0)
    pulse = bandpass(pos_method(combined, fs), fs)
    q = quality_score(pulse, t_q, fs)
    quality["combined"] = np.interp(time, t_q, q)

    # Step 3: save per-frame M and Q values
    names_q = list(REGIONS) + ["combined"]
    columns = [frame_ids, time]
    header = ["frame", "time_s"]

    for r in names_m:
        columns.append(np.asarray(motion[r]))
        header.append(f"M_{r}")

    for r in names_q:
        columns.append(quality[r])
        header.append(f"Q_{r}")

    np.savetxt(
        out_dir / "scores.csv",
        np.column_stack(columns),
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.5f"
    )

    # compare M to the known synthetic translation, if available
    corr_text = ""
    params_path = out_dir / "perturb_params.csv"
    true_speed = None

    if params_path.is_file() and "motion" in CONDITION:
        p = np.loadtxt(params_path, delimiter=",", skiprows=1)
        p = np.atleast_2d(p)
        p_of = {int(row[0]): row[1:3] for row in p}
        shifts = np.array([p_of[f] for f in frame_ids])
        true_speed = np.r_[0.0, np.linalg.norm(np.diff(shifts, axis=0), axis=1)]

        m_face = np.asarray(motion["face"])
        if len(true_speed) > 2 and np.std(true_speed[1:]) > 0 and np.std(m_face[1:]) > 0:
            r_val = np.corrcoef(true_speed[1:], m_face[1:])[0, 1]
            corr_text = f", corr(M_face, true speed)={r_val:.2f}"

    # Step 4: plot the motion and quality scores
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    for r in names_m:
        axes[0].plot(time, motion[r], label=r, lw=0.8)
    if true_speed is not None:
        axes[0].plot(time, true_speed, "k:", lw=0.8, label="true speed (perturbation)")

    axes[0].set_ylabel("M (pixels / frame)")
    axes[0].set_title(f"Motion score - {name} [{CONDITION}]")
    axes[0].legend(fontsize=8)

    for r in names_q:
        axes[1].plot(time, quality[r], label=r, lw=1.0)

    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Q (0-1)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Signal-quality score")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "scores.png")
    plt.close(fig)

    m_text = " ".join(f"{r}={np.mean(motion[r]):.2f}" for r in names_m)
    q_text = " ".join(
        f"{r}={np.nanmean(quality[r]):.2f}" if np.any(np.isfinite(quality[r]))
        else f"{r}=nan"
        for r in names_q
    )
    return f"{name}: mean M [{m_text}] | mean Q [{q_text}]{corr_text}"


# Run all subjects in parallel
if __name__ == "__main__":
    subject_dirs = list_subjects()
    workers = n_workers(len(subject_dirs))
    print(f"{len(subject_dirs)} subjects, {workers} parallel workers ({CONDITION})")

    if workers == 1:
        lines = []
        for subject_dir in subject_dirs:
            lines.append(process_subject(subject_dir))
    else:
        with Pool(workers) as pool:
            lines = pool.map(process_subject, subject_dirs, chunksize=1)

    for line in lines:
        print(line)

    print(f"\nScores done! ({CONDITION}) -> {results_dir}")
