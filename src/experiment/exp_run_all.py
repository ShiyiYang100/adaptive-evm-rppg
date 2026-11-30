# -------------------------
# Run the whole experiment pipeline for every condition
#
# For each condition (clean, motion, illum, motion_illum):
#   step1: exp_extract_rgb.py        face boxes + RGB signals (perturbed video)
#   step2: exp_evm_fixed.py          fixed-alpha EVM signals
#   step3: exp_estimate_hr_pos.py    POS heart rate + error metrics
#   step4: exp_compute_visibility.py pulse visibility
#   step5: exp_score(s).py           motion score M and quality score Q
#
# Each script runs as its own process; the condition is passed through the
# environment variable RPPG_CONDITION (read by exp_config.py), so none of the
# experiment scripts need to be changed.
#
# Run from the project root:
#   .\.venv\Scripts\python.exe .\src\experiment\exp_run_all.py
# -------------------------

import os
import subprocess
import sys
import time
from pathlib import Path

CONDITIONS = ["clean", "motion", "illum", "motion_illum"]

here = Path(__file__).resolve().parent

# the scores script may be called exp_scores.py or exp_score.py
scores = here / "exp_scores.py"
if not scores.is_file():
    scores = here / "exp_score.py"

STEPS = [
    here / "exp_extract_rgb.py",
    here / "exp_evm_fixed.py",
    here / "exp_estimate_hr_pos.py",
    here / "exp_compute_visibility.py",
    scores,
]

for script in STEPS:
    if not script.is_file():
        raise SystemExit(f"Missing script: {script}")

t_start = time.time()

for condition in CONDITIONS:
    env = dict(os.environ)
    env["RPPG_CONDITION"] = condition

    for script in STEPS:
        print(f"\n---- [{condition}] {script.name} ----", flush=True)
        t0 = time.time()

        result = subprocess.run([sys.executable, str(script)], env=env, cwd=str(here))

        if result.returncode != 0:
            raise SystemExit(f"Stopped: {script.name} failed for '{condition}'")

        print(f"[{condition}] {script.name} done ({(time.time() - t0) / 60:.1f} min)", flush=True)

print(f"\nAll conditions done in {(time.time() - t_start) / 60:.1f} min")