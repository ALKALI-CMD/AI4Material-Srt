#!/usr/bin/env bash
set -euo pipefail
cd /GenSIvePFS/users/yzhding/srt
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p results/training_ablation_20261116
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/magnetic_seed17.json --output results/training_ablation_20261116/magnetic_seed17 > logs/ablation_magnetic_seed17.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/auxiliary_seed17.json --output results/training_ablation_20261116/auxiliary_seed17 > logs/ablation_auxiliary_seed17.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/efs_seed29.json --output results/training_ablation_20261116/efs_seed29 > logs/ablation_efs_seed29.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/magnetic_seed29.json --output results/training_ablation_20261116/magnetic_seed29 > logs/ablation_magnetic_seed29.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/auxiliary_seed29.json --output results/training_ablation_20261116/auxiliary_seed29 > logs/ablation_auxiliary_seed29.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/fusion_seed29.json --output results/training_ablation_20261116/fusion_seed29 > logs/ablation_fusion_seed29.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/efs_seed43.json --output results/training_ablation_20261116/efs_seed43 > logs/ablation_efs_seed43.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/magnetic_seed43.json --output results/training_ablation_20261116/magnetic_seed43 > logs/ablation_magnetic_seed43.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/auxiliary_seed43.json --output results/training_ablation_20261116/auxiliary_seed43 > logs/ablation_auxiliary_seed43.log 2>&1
.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config configs/training/ablation_20261116/fusion_seed43.json --output results/training_ablation_20261116/fusion_seed43 > logs/ablation_fusion_seed43.log 2>&1
printf 'Ablation queue finished.\n'
