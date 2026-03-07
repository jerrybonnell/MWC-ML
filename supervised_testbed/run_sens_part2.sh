#!/usr/bin/env bash
set -euo pipefail

# ---- 1) Initialize conda (non-interactive shell) ----
source /opt/scratch/labs/bjr/miniconda3/etc/profile.d/conda.sh

# ---- 2) Activate environment ----
conda activate blueberry

which python
python --version

python -u sensitivity_comparison.py \
      --oof_dir results_new/runs/sens_260221_173839_e90d76bd/oof \
      --out_dir results_new/sensitivity_results3 \
      --ablation "D+P+H+T" \
      --n_boot 1000 \
      --n_jobs 10
