#!/usr/bin/env bash
set -euo pipefail

source /opt/scratch/labs/bjr/miniconda3/etc/profile.d/conda.sh

# ---- 2) Activate environment ----
conda activate blueberry

which python
python --version

python lasso_sensitivity.py \
        --oof_dir results_new/runs/lassoC_260222_163752_622044b6/oof \
        --out_dir results_new/lasso_sensitivity1 \
        --n_boot 1000 \
        --n_jobs 10
