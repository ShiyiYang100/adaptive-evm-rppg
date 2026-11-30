# -------------------------
# Create a clean 2-row video comparison figure for the poster
#
# For each condition:
#   step1: load the saved 3-panel demo video
#   step2: select a clean frame or a strong motion-artifact frame
#   step3: split input, fixed EVM, and adaptive EVM into three panels
#   step4: save the comparison without small captions or timestamps
#
# Outputs:
#   video_comparison.png   clean + motion video frames for the poster
# -------------------------

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "results_final" / "figures"
OUT_PATH = FIG_DIR / "video_comparison.png"

VIDEO_START_SEC = 5.0      # start time of the demo video
HEADER_PX = 30             # remove labels embedded in the demo video

ROWS = [
    {"condition": "clean", "mode": "time", "time_sec": 10.0},
    {"condition": "motion", "mode": "peak", "time_sec": None},
]


def split_frame(frame):
    """Separate the input / fixed / adaptive panels."""
    H, W = frame.shape[:2]
    if W % 3 != 0:
        raise ValueError(f"Expected 3 equal-width panels; got width {W}")
    if H <= HEADER_PX:
        raise ValueError("Frame is smaller than the header strip")
    w = W // 3
    return [frame[HEADER_PX:, k * w:(k + 1) * w] for k in range(3)]


def select_frame(path, mode, time_sec=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {path}")

    if mode == "time":
        i = max(0, int(round((time_sec - VIDEO_START_SEC) * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Cannot read t={time_sec:.1f}s from {path}")
        return frame, VIDEO_START_SEC + i / fps

    if mode != "peak":
        cap.release()
        raise ValueError('mode must be "time" or "peak"')

    best, best_score, best_i = None, -1.0, -1
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        I, fixed, _ = split_frame(frame)
        score = float(cv2.absdiff(I, fixed).mean())
        if score > best_score:
            best, best_score, best_i = frame.copy(), score, i
        i += 1
    cap.release()

    if best is None:
        raise RuntimeError(f"No frames in video: {path}")
    return best, VIDEO_START_SEC + best_i / fps


def main():
    rows = []
    for spec in ROWS:
        cond = spec["condition"]
        path = FIG_DIR / f"demo_{cond}.mp4"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run fin_visualize.py first")
        frame, t = select_frame(path, spec["mode"], spec["time_sec"])
        rows.append((cond, split_frame(frame), t))

    labels = ["Input", "Fixed EVM (α = 50)", "Adaptive EVM (ours)"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5))

    for c, label in enumerate(labels):
        axes[0, c].set_title(label, fontsize=15, fontweight="bold", pad=9)

    for r, (cond, imgs, t) in enumerate(rows):
        for c, img in enumerate(imgs):
            axes[r, c].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[r, c].axis("off")

        axes[r, 0].text(
            -0.09, 0.5, cond.capitalize(),
            transform=axes[r, 0].transAxes,
            ha="center", va="center", rotation=90,
            fontsize=14, fontweight="bold",
        )

        print(f"{cond}: selected t = {t:.2f}s")

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.02,
                        hspace=0.18, wspace=0.02)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=240, facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
