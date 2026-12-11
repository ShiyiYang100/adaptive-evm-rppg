# Quality-Aware Adaptive Color Magnification for Motion-Robust rPPG

Shiyi Yang — CSC2529: Computational Imaging, University of Toronto, Fall 2026

## Overview

In this project, I implemented a training-free adaptive color magnification method for remote photoplethysmography (rPPG). The method uses signal quality (Q), motion intensity (M), and brightness headroom (H) to adjust the amplification factor for each facial region over time. I evaluated pulse-band visibility, heart rate estimation accuracy, ROI clipping, and background changes under four experimental conditions: clean, synthetic motion, synthetic illumination, and combined synthetic motion and illumination.

## 1. Installation

I ran the experiments on Windows with Python 3.14. The package versions are listed in `requirements.txt`. Please use the specified version of OpenCV (4.14.0.94), as the face detection code uses `cv2.CascadeClassifier`.

Run the following commands from the project root (the directory containing `src/` and `requirements.txt`).

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS/Linux (the full experiment has not been tested on these platforms):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The main libraries used in this project are NumPy, SciPy, OpenCV, and Matplotlib. Face detection uses the Haar cascade provided by OpenCV, so there is no need to download another model. The OpenCV installation needs to support AVI input, MJPG/AVI previews, and MP4 demo output.

## 2. Dataset and configuration

I used `DATASET_2` of the UBFC-rPPG dataset (Bobbia et al.) for the experiments. The dataset can be requested through its [official website](https://sites.google.com/view/ybenezeth/ubfcrppg). Please follow the dataset usage conditions and keep the original subject folder names and ground truth files.

Expected layout (example; subject numbers do not need to be consecutive):

```text
DATASET_2/
  subject3/
    vid.avi
    ground_truth.txt
  subject5/
    vid.avi
    ground_truth.txt
  ...
```

Before running the code, set `RPPG_DATA` to the absolute path of `DATASET_2` on your computer. This replaces the default local path in the configuration. Set `RPPG_RUN` to `final` to reproduce the final experiments.

Windows (PowerShell):

```powershell
$env:RPPG_DATA = "C:\path\to\DATASET_2"
$env:RPPG_RUN = "final"
$env:RPPG_WORKERS = "1"
```

macOS/Linux:

```bash
export RPPG_DATA="/path/to/DATASET_2"
export RPPG_RUN=final
export RPPG_WORKERS=1
```

`RPPG_WORKERS` is optional. I recommend starting with 1 worker to reduce memory usage. If it is not set, the code uses approximately half of the available CPU cores, up to the number of subjects. You can increase the number of workers if enough memory is available. The pipeline processes videos multiple times and saves intermediate results, so it requires time and disk space.

### Experimental settings

- Development subjects: `subject3`, `subject10`, `subject20`, `subject30`, `subject45`, `subject48`.
- Final mode processes all available subjects with `vid.avi`. I used 42 subjects in total: 6 for development and 36 for held-out testing. The results in the report are from the test set (`set = test`).
- Conditions: `clean`, `motion`, `illum`, `motion_illum`. Clean means no additional synthetic perturbation. The synthetic perturbations are applied to frames in memory; ground truth is unchanged.
- Fixed EVM amplification factors: 10, 50, 100. Face-only fixed amplification: 35. Maximum adaptive amplification: 50.
- Band-pass frequency range: 0.7–4.0 Hz. Heart rate evaluation: 15-second windows, 1-second step, and 2-second trimming at both temporal boundaries.

The main configuration files are:

- `src/experiment/exp_config.py`: perturbation parameters and subject selection.
- `src/adaptive/adp_config.py`: adaptive amplification settings and ablation variants.
- `src/final/final_config.py`: method list and development/test split.

## 3. Reproduce the final experiments

After setting up the environment and dataset path, run `src/final/final_run_all.py`. The `MODE` variable is already set to `"final"`.

```powershell
.\.venv\Scripts\python.exe .\src\final\final_run_all.py
```

On macOS/Linux, replace the Python executable and path separators as follows:

```bash
.venv/bin/python src/final/final_run_all.py
```

The runner calls the following scripts in order for each experimental condition. There is no need to run them individually.

| Script | Purpose |
| --- | --- |
| `experiment/exp_extract_rgb.py` | Apply the selected perturbation, detect and track the face, and extract regional RGB signals. |
| `experiment/exp_evm_fixed.py` | Run fixed global Eulerian Video Magnification (EVM) and measure ROI clipping. |
| `experiment/exp_score.py` | Compute signal quality and motion scores. |
| `adaptive/adp_evm.py` | Compute brightness headroom and adaptive amplification, reconstruct frames, and extract magnified RGB signals and clipping metrics for all four variants. |
| `final/final_background.py` | Measure changes inside and outside the facial bounding box. |
| `final/final_evaluate.py` | Evaluate heart rate, pulse-band visibility, remaining in-band variation, clipping, and other metrics for each method. |

After processing all four conditions, the runner calls `final/final_summary.py` to summarize the results for the development and test sets, perform paired Wilcoxon signed-rank tests with Holm correction, and generate summary figures. The earlier experiment runners are not required for the final results.

### Resume or rerun

The runner saves its progress in `results_final/run_log.txt` and uses completion markers in `results_final/_done/` to skip completed steps. It regenerates the summary on each run.

- To resume an interrupted run, keep both the markers and the intermediate results.
- To start a new experiment, back up and move `results_exp_final/`, `results_adaptive_final/`, and `results_final/` out of the project folder before running the code again.

The markers do not check whether the output files exist or whether the configuration has changed. Do not keep old markers when the corresponding results have been removed or the configuration has changed.

## 4. Generate figures for the report and poster

After the experiments are complete, run the following scripts to generate the figures. Run them from the project root and keep `RPPG_RUN=final`.

```powershell
.\.venv\Scripts\python.exe .\src\final\final_figures.py
.\.venv\Scripts\python.exe .\src\final\final_hr_mae_wide.py
.\.venv\Scripts\python.exe .\src\final\final_clipping_figure.py
.\.venv\Scripts\python.exe .\src\final\final_visualize.py
.\.venv\Scripts\python.exe .\src\final\final_video_comparison.py
```

For macOS/Linux, use `.venv/bin/python` and forward-slash paths.

The first three scripts only need `results_final/summary/summary_long.csv`. To generate the qualitative results, `final_visualize.py` also needs the original video, face boxes, scores, and adaptive alpha values. I used `subject5` for the final visualization. The last script is only needed for the poster and must be run after `final_visualize.py`, as it reads the generated demo videos.

| Script | Output under `results_final/figures/` |
| --- | --- |
| `final_figures.py` | `hr_mae.png`, `background.png`, `tradeoff.png` |
| `final_hr_mae_wide.py` | `hr_mae_wide.png`, `hr_mae_wide.svg` |
| `final_clipping_figure.py` | `clipping_compact.png`, `clipping_compact.svg` |
| `final_visualize.py` | `comparison_frames.png`, `alpha_timeline.png`, `demo_clean.mp4`, `demo_motion.mp4`, `demo_illum.mp4` |
| `final_video_comparison.py` | `video_comparison.png` (poster) |

Figures 2–6 in the report are `hr_mae_wide.png`, `tradeoff.png`, `clipping_compact.png`, `comparison_frames.png`, and `alpha_timeline.png`, respectively. Figure 1 is the method overview diagram and is not generated by these scripts.

## 5. Code and output structure

```text
project/
  README.md
  requirements.txt
  src/
    baseline/       # Initial dataset inspection and baseline experiments
    experiment/     # Synthetic perturbations, face/ROI extraction, EVM, Q/M scores
    adaptive/       # Q/M/H-based amplification and ablation variants
    final/          # Final runner, evaluation, statistics and visualization
```

The following output directories are generated when running the final pipeline. They are not needed before starting a fresh run.

| Directory | Contents |
| --- | --- |
| `results_exp_final/<condition>/<subject>/` | RGB signals, face boxes, detection status, fixed EVM outputs, scores and inspection previews |
| `results_adaptive_final/<condition>/<subject>/` | Regional amplification factors, adaptive RGB signals, clipping measurements and selected previews |
| `results_final/<condition>/` | Background measurements, `per_subject.csv`, and `windows.csv` |
| `results_final/summary/` | `tables.txt`, `summary_long.csv`, `stats.txt`, `hr_mae.png`, `tradeoff.png`, `background.png` |
| `results_final/figures/` | Additional report and poster figures and demo videos |

### Method names in the output CSV files

| Method label | Description |
| --- | --- |
| `nomag` | No magnification |
| `evm_a10`, `evm_a50`, `evm_a100` | Fixed global EVM |
| `adp_fixed_match` | Face-only fixed amplification (alpha = 35) |
| `adp_head_only` | Brightness headroom only |
| `adp_full_nohead` | Adaptive amplification without brightness headroom |
| `adp_full` | Full adaptive method |

To find the results reported in the report, check the test section of `tables.txt` and `stats.txt`, or filter `summary_long.csv` by `set = test`. The code also saves separate summaries for the development set and all subjects. With the complete dataset used in this project, the final test results should cover 36 subjects, four conditions, and eight methods. Check the subject counts and run log if any results are missing.

### Earlier experiments (optional)

I kept the scripts in `baseline/` from the initial experiments. They are not needed to reproduce the final results. The `inspect_dataset.py` script was used to inspect `DATASET_1`; change its local dataset path if you want to use it.

To run only the development experiments, set `RPPG_RUN=dev` and run `src/experiment/exp_run_all.py`, followed by `src/adaptive/adp_run_all.py` in the same Python environment. `adp_run_all.py` has `RUN_PIPELINE=False`, so it requires the experiment outputs from the first script.

For final evaluation of the development set, change `MODE` to `"test"` in `src/final/final_run_all.py` and run it. Change it back to `"final"` for the complete evaluation. The development results are saved separately in `results_exp/`, `results_adaptive/`, and `results_final_dev/`. These steps are optional and are not needed for the report results.

## 6. Dataset privacy

Due to participant privacy and data usage considerations, I did not include the UBFC-rPPG dataset, generated demo videos, or other identifiable inspection previews in the code package. I kept the corresponding code so that users with authorized access to the dataset can reproduce the results. Please note that running the code may generate facial images, video previews, and participant-level measurements. These outputs should be handled according to the dataset usage conditions and should not be shared without appropriate authorization. The qualitative figures in the report use subject5, one of the UBFC-rPPG subjects who agreed to show their images in reports and publications (as noted in Li et al., npj Cardiovascular Health, 2024).

## 7. References and AI acknowledgement

The method and evaluation are described in the accompanying final report. The main references are Eulerian Video Magnification (Wu et al., 2012), the POS algorithm (Wang et al., 2017), and the UBFC-rPPG dataset (Bobbia et al., 2019).

I used AI tools to assist with code development, debugging, visualization, and README drafting. More details about the use of AI are provided in the final report.
