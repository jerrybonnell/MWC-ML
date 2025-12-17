#!/usr/bin/env bash
set -euo pipefail

source /opt/scratch/labs/bjr/miniconda3/etc/profile.d/conda.sh
conda activate myenv
which python
python --version
RID="$(date +%y%m%d_%H%M%S)_$(uuidgen | cut -d- -f1)"
echo "RID = $RID"

SCRIPT=supervised_ml.py

PPS=(
  ../integrated/MWC_full_wide_person_period_102325_sliding_4.parquet
  ../integrated/MWC_full_wide_person_period_102325_sliding_12.parquet
  ../integrated/MWC_full_wide_person_period_102325_expanding_None.parquet
  ../integrated/MWC_full_wide_person_period_102325_frozen_None.parquet
  ../integrated/MWC_full_wide_person_period_102325_recent_None.parquet
)

MODELS=(LASSO CATBOOST)
OUTCOMES=(ERorHosp symp_burden)

parallel --ungroup -j 4 \
  'G=$(( ({%}-1) % 4 ));
   export CUDA_VISIBLE_DEVICES=$G;
   python '"$SCRIPT"' \
     --run_id '"$RID"' \
     --model CATBOOST \
     --outcome {1} \
     --pp_path {2} \
     --seed 2025 \
     --n_boot 1000 \
     --n_splits 20' \
  ::: "${OUTCOMES[@]}" \
  ::: "${PPS[@]}" &

PID_CB=$!

parallel --ungroup -j 20 \
  'export CUDA_VISIBLE_DEVICES=-1;
   python '"$SCRIPT"' \
     --run_id '"$RID"' \
     --model LASSO \
     --outcome {1} \
     --pp_path {2} \
     --seed 2025 \
     --n_boot 1000 \
     --n_splits 20' \
  ::: "${OUTCOMES[@]}" \
  ::: "${PPS[@]}" &

PID_LASSO=$!

wait $PID_CB
wait $PID_LASSO
