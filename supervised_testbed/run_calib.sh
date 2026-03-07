#!/usr/bin/env bash
set -euo pipefail

# ./run_calib.sh 2>&1 | tee calibration_log_0222262.txt
source /opt/scratch/labs/bjr/miniconda3/etc/profile.d/conda.sh

# ---- 2) Activate environment ----
conda activate blueberry

which python
python --version

python -u calibration_analysis.py \
      --oof_dir results_new/runs/251214_165105_6dd73827/oof \
      --out_dir results_new/calibration4 \
      --ablation "D+P+H+T" \
      --n_boot 1000 \
      --n_jobs 20
