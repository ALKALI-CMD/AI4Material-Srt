#!/usr/bin/env bash
set -euo pipefail
cd /GenSIvePFS/users/yzhding/srt
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p results/training_capacity_20261116
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/capacity_20261116/capacity_seed17.json --output results/training_capacity_20261116/seed17 > logs/capacity_train_seed17.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/capacity_20261116/capacity_seed29.json --output results/training_capacity_20261116/seed29 > logs/capacity_train_seed29.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/capacity_20261116/capacity_seed43.json --output results/training_capacity_20261116/seed43 > logs/capacity_train_seed43.log 2>&1
printf 'Capacity control matrix completed.\n'
