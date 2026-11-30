# -------------------------
# Settings for the final evaluation pipeline
#
# For each run:
#   step1: use the same EXP and adaptive settings
#   step2: select development or final result folders
#   step3: define methods for evaluation
#   step4: label development and test subjects separately
#
# Outputs:
#   results_final_dev/<condition>/   development results
#   results_final/<condition>/       final results
# -------------------------

import sys
from pathlib import Path

# Reuse the adaptive and experiment settings
ADP_DIR = Path(__file__).resolve().parents[1] / "adaptive"
sys.path.insert(0, str(ADP_DIR))

from adp_config import (
    CONDITION, RUN, root, dataset_root, exp_results_dir, adp_results_dir,
    list_subjects, n_workers, perturb_frame, VARIANTS, REGION_NAMES,
)

CONDITIONS = ["clean", "motion", "illum", "motion_illum"]
DEV_SUBJECTS = ["subject3", "subject10", "subject20", "subject30", "subject45", "subject48"]
FIXED_ALPHAS = [10, 50, 100]

# Keep development and final evaluation outputs separate
final_root = root / ("results_final" if RUN == "final" else "results_final_dev")
final_results_dir = final_root / CONDITION
final_results_dir.mkdir(parents=True, exist_ok=True)

# (method, result folder, RGB file, clipping information)
METHODS = [
    ("nomag", "exp", "rgb_signal.csv", None),
    ("evm_a10", "exp", "evm_a10_signal.csv", ("evm_clip.csv", "roi_clip_a10")),
    ("evm_a50", "exp", "evm_a50_signal.csv", ("evm_clip.csv", "roi_clip_a50")),
    ("evm_a100", "exp", "evm_a100_signal.csv", ("evm_clip.csv", "roi_clip_a100")),
] + [
    (f"adp_{v}", "adp", f"adp_{v}_signal.csv", ("adp_clip.csv", f"roi_clip_{v}"))
    for v in VARIANTS
]


def subject_set(name):
    return "dev" if name in DEV_SUBJECTS else "test"
