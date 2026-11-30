# -------------------------
# Run adaptive EVM for all experiment conditions
#
# For each condition:
#   step1: optionally run the EXP pipeline and compute scores
#   step2: run adaptive EVM
#   step3: evaluate the adaptive methods against the baselines
#   step4: combine the results from all conditions
#
# Outputs:
#   results_adaptive[_final]/<condition>/comparison.csv
#   results_adaptive[_final]/comparison_all.csv
# -------------------------

import os
import subprocess
import sys
from pathlib import Path

from adp_config import RUN, root

CONDITIONS = ["clean", "motion", "illum", "motion_illum"]
RUN_PIPELINE = False

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiment"
OUT = root / ("results_adaptive_final" if RUN == "final" else "results_adaptive")

PIPELINE = [
    EXP / "exp_extract_rgb.py",
    EXP / "exp_evm_fixed.py",
    EXP / "exp_estimate_hr_pos.py",
    EXP / "exp_compute_visibility.py",
    EXP / "exp_score.py",
]
ADAPTIVE = [HERE / "adp_evm.py", HERE / "adp_evaluate.py"]


def run(script, condition):
    print(f"\n----- [{condition}] {script.name} -----", flush=True)
    env = dict(os.environ, RPPG_CONDITION=condition)
    result = subprocess.run([sys.executable, str(script)], env=env, cwd=script.parent)
    if result.returncode != 0:
        raise SystemExit(f"Stopped: {script.name} failed for {condition}")


def main():
    steps = (PIPELINE if RUN_PIPELINE else []) + ADAPTIVE

    for condition in CONDITIONS:
        print(f"\n---------- {condition} ----------", flush=True)
        for script in steps:
            run(script, condition)

    # combine the comparison tables from all four conditions
    rows = []
    header = None
    for condition in CONDITIONS:
        path = OUT / condition / "comparison.csv"
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if not lines:
            raise ValueError(f"Empty comparison file: {path}")
        if header is None:
            header = lines[0]
        elif lines[0] != header:
            raise ValueError(f"Different CSV columns in {path}")
        rows += [f"{condition},{line}" for line in lines[1:]]

    out_path = OUT / "comparison_all.csv"
    out_path.write_text("condition," + header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    print("\n---------- ALL CONDITIONS ----------")
    print(f"{'condition':<13}{'method':<19}{'winMAE':>8}{'vidMAE':>8}"
          f"{'clip%':>8}{'pulse%':>9}{'noise%':>9}{'alpha':>8}")
    for line in rows:
        condition, method, win_mae, _, vid_mae, _, clip, pulse, noise, alpha = line.split(",")
        print(f"{condition:<13}{method:<19}{float(win_mae):8.2f}{float(vid_mae):8.2f}"
              f"{float(clip):8.2f}{float(pulse):9.3f}{float(noise):9.3f}{float(alpha):8.1f}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
