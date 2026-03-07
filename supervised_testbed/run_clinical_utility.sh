#!/usr/bin/env bash
set -euo pipefail

source /opt/scratch/labs/bjr/miniconda3/etc/profile.d/conda.sh

# ---- 2) Activate environment ----
conda activate blueberry

which python
python --version

python clinical_utility.py \
      --oof_dir results_new/runs/251214_165105_6dd73827/oof \
      --out_dir results_new/clinical_utility \
      --ablation "D+P+H+T"
