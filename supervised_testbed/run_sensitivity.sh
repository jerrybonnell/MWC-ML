#!/usr/bin/env bash

set -euo pipefail

# ── 1) Initialize conda ────────────────────────────────────────
source /opt/scratch/labs/bjr/miniconda3/etc/profile.d/conda.sh
conda activate blueberry

which python
python --version

# ── 2) Config ──────────────────────────────────────────────────
SCRIPT=supervised_ml.py
RID="sens_$(date +%y%m%d_%H%M%S)_$(uuidgen | cut -d- -f1)"
echo "RID = $RID"

SEED=2025
N_SPLITS=20
N_BOOT=1000

# Top config per outcome
declare -A PP_MAP
PP_MAP["ERorHosp"]="../integrated/MWC_full_wide_person_period_102325_sliding_4.parquet"
PP_MAP["symp_burden"]="../integrated/MWC_full_wide_person_period_102325_sliding_12.parquet"

STRATEGIES=(
    "undersample|0.05"
    "undersample|0.10"
    "undersample|0.20"
    "class_weight|0.0"
    "none|0.0"
)


JOBFILE=$(mktemp)
for OUTCOME in ERorHosp symp_burden; do
    PP_PATH="${PP_MAP[$OUTCOME]}"
    for STRAT in "${STRATEGIES[@]}"; do
        IFS="|" read -r BMODE SRATIO <<< "$STRAT"
        echo "${OUTCOME}|${PP_PATH}|${BMODE}|${SRATIO}" >> "$JOBFILE"
    done
done

echo "Total jobs: $(wc -l < "$JOBFILE")"
cat "$JOBFILE"

# ── 4) CATBOOST (GPU): 1 job per GPU, 4 GPUs ──────────────────
parallel --ungroup --colsep '\|' -j 4 \
  'G=$(( ({%}-1) % 4 ));
   export CUDA_VISIBLE_DEVICES=$G;
   python '"$SCRIPT"' \
     --run_id '"$RID"' \
     --model CATBOOST \
     --outcome {1} \
     --pp_path {2} \
     --balance_mode {3} \
     --sampling_strategy {4} \
     --seed '"$SEED"' \
     --n_boot '"$N_BOOT"' \
     --ablation D+P+H+T \
     --n_splits '"$N_SPLITS"'' \
  :::: "$JOBFILE" &

PID_CB=$!

# ── 5) LASSO (CPU): go wide ───────────────────────────────────
parallel --ungroup --colsep '\|' -j 10 \
  'export CUDA_VISIBLE_DEVICES=-1;
   python '"$SCRIPT"' \
     --run_id '"$RID"' \
     --model LASSO \
     --outcome {1} \
     --pp_path {2} \
     --balance_mode {3} \
     --sampling_strategy {4} \
     --seed '"$SEED"' \
     --n_boot '"$N_BOOT"' \
     --ablation D+P+H+T \
     --n_splits '"$N_SPLITS"'' \
  :::: "$JOBFILE" &

PID_LASSO=$!

# ── 6) Wait ───────────────────────────────────────────────────
wait $PID_CB
wait $PID_LASSO

rm -f "$JOBFILE"

