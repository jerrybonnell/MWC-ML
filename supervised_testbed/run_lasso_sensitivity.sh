#!/usr/bin/env bash

set -euo pipefail

# ── 1) Conda ───────────────────────────────────────────────────
source /opt/scratch/labs/bjr/miniconda3/etc/profile.d/conda.sh
conda activate blueberry

which python
python --version

# ── 2) Config ──────────────────────────────────────────────────
SCRIPT=supervised_ml.py
RID="lassoC_$(date +%y%m%d_%H%M%S)_$(uuidgen | cut -d- -f1)"
echo "RID = $RID"

SEED=2025
N_SPLITS=20
N_BOOT=1000

declare -A PP_MAP
PP_MAP["ERorHosp"]="../integrated/MWC_full_wide_person_period_102325_sliding_4.parquet"
PP_MAP["symp_burden"]="../integrated/MWC_full_wide_person_period_102325_sliding_12.parquet"

C_VALUES=(0.001 0.01 0.1 1.0 10.0)

# ── 3) Build job list ──────────────────────────────────────────
JOBFILE=$(mktemp)
for OUTCOME in ERorHosp symp_burden; do
    PP_PATH="${PP_MAP[$OUTCOME]}"
    for C in "${C_VALUES[@]}"; do
        echo "${OUTCOME}|${PP_PATH}|${C}" >> "$JOBFILE"
    done
done

echo "LASSO jobs: $(wc -l < "$JOBFILE")"
cat "$JOBFILE"

# ── 4) LASSO (CPU): go wide ───────────────────────────────────
parallel --ungroup --colsep '\|' -j 10 \
  'export CUDA_VISIBLE_DEVICES=-1;
   python '"$SCRIPT"' \
     --run_id '"$RID"' \
     --model LASSO \
     --outcome {1} \
     --pp_path {2} \
     --lasso_C {3} \
     --ablation D+P+H+T \
     --seed '"$SEED"' \
     --n_boot '"$N_BOOT"' \
     --n_splits '"$N_SPLITS"'' \
  :::: "$JOBFILE" &

PID_LASSO=$!

# ── 5) CatBoost reference (one per outcome) ───────────────────
for OUTCOME in ERorHosp symp_burden; do
    PP_PATH="${PP_MAP[$OUTCOME]}"
    G=$(( RANDOM % 4 ))
    CUDA_VISIBLE_DEVICES=$G python "$SCRIPT" \
        --run_id "$RID" \
        --model CATBOOST \
        --outcome "$OUTCOME" \
        --pp_path "$PP_PATH" \
        --ablation D+P+H+T \
        --seed $SEED \
        --n_boot $N_BOOT \
        --n_splits $N_SPLITS &
done

# ── 6) Wait ───────────────────────────────────────────────────
wait

rm -f "$JOBFILE"
