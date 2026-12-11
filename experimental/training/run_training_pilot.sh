#!/usr/bin/env bash
set -euo pipefail
cd /GenSIvePFS/users/yzhding/srt
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
PY=.venv-gpu/bin/python
OUT=results/training_pilot_20261116
mkdir "$OUT"
"$PY" experimental/training/evaluate_frozen_baselines.py --model mace-mp --output "$OUT/frozen_mace" > logs/pilot_frozen_mace_20261116.log 2>&1 &
MACE_PID=$!
"$PY" experimental/training/evaluate_frozen_baselines.py --model chgnet --output "$OUT/frozen_chgnet" > logs/pilot_frozen_chgnet_20261116.log 2>&1 &
CHG_PID=$!
wait "$MACE_PID"
wait "$CHG_PID"
"$PY" experimental/training/train_magnetic_mace.py --config configs/training/pilot_efs_seed17.json --output "$OUT/efs_seed17" > logs/pilot_train_efs_20261116.log 2>&1
"$PY" experimental/training/train_magnetic_mace.py --config configs/training/pilot_fusion_seed17.json --output "$OUT/fusion_seed17" > logs/pilot_train_fusion_20261116.log 2>&1
printf 'Both frozen baselines and both training pilots finished.\n'
