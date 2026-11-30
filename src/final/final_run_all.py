# -------------------------
# Run the final evaluation pipeline for all conditions
#
# For each condition:
#   step1: run EXP and adaptive EVM (final mode only)
#   step2: measure background changes
#   step3: evaluate each method and subject
#   step4: summarize all conditions and save results
#
# Modes:
#   test    use the 6 development subjects and existing EXP/ADP results
#   final   process all subjects and save results in separate folders
#
# Outputs:
#   results_final_dev/   development evaluation
#   results_final/       full evaluation
#   _done/               markers for completed steps
#   run_log.txt          run history
# -------------------------

import os
import subprocess
import sys
import time
from pathlib import Path

MODE = "final"       # "test" or "final"
CONDITIONS = ["clean", "motion", "illum", "motion_illum"]
WORKERS = None       # None = automatic, otherwise number of parallel subjects

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiment"
ADP = HERE.parent / "adaptive"
ROOT = HERE.parents[1]

SCORES = EXP / "exp_score.py"

if MODE == "final":
    STEPS = [
        EXP / "exp_extract_rgb.py",
        EXP / "exp_evm_fixed.py",
        SCORES,
        ADP / "adp_evm.py",
        HERE / "final_background.py",
        HERE / "final_evaluate.py",
    ]
    OUT = ROOT / "results_final"
elif MODE == "test":
    STEPS = [
        HERE / "final_background.py",
        HERE / "final_evaluate.py",
    ]
    OUT = ROOT / "results_final_dev"
else:
    raise SystemExit('MODE must be "test" or "final"')

DONE = OUT / "_done"
LOG = OUT / "run_log.txt"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(script, condition=None):
    # each script reads the condition/run mode through exp_config.py
    env = dict(os.environ, RPPG_RUN="final" if MODE == "final" else "dev")
    if condition is not None:
        env["RPPG_CONDITION"] = condition
    if WORKERS is not None:
        env["RPPG_WORKERS"] = str(WORKERS)

    t0 = time.time()
    tag = condition or "all"
    log(f"START [{tag}] {script.name}")
    result = subprocess.run([sys.executable, str(script)], env=env, cwd=str(script.parent))
    minutes = (time.time() - t0) / 60

    if result.returncode != 0:
        log(f"FAILED [{tag}] {script.name} after {minutes:.1f} min")
        raise SystemExit(f"Stopped: {script.name} failed for '{tag}'")

    log(f"done   [{tag}] {script.name} ({minutes:.1f} min)")


def main():
    # check script paths before starting a long run
    for script in STEPS + [HERE / "final_summary.py"]:
        if not script.is_file():
            raise SystemExit(f"Missing script: {script}")

    DONE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"---- MODE = {MODE}, conditions = {CONDITIONS} ----")

    for condition in CONDITIONS:
        for script in STEPS:
            marker = DONE / f"{condition}__{script.stem}.txt"
            if marker.is_file():
                # resume after an interrupted run; markers do not verify outputs
                log(f"skip   [{condition}] {script.name} (already done)")
                continue

            run(script, condition)
            marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")

    # always regenerate the summary from the available evaluation CSVs
    run(HERE / "final_summary.py")
    log(f"---- ALL DONE in {(time.time() - t0) / 3600:.2f} h -> {OUT / 'summary'} ----")


if __name__ == "__main__":
    main()
