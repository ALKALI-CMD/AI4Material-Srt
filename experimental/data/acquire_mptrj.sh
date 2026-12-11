#!/usr/bin/env bash
set -euo pipefail
cd /GenSIvePFS/users/yzhding/srt
mkdir -p data/mptrj logs
curl --fail --location --retry 5 --continue-at - \
  https://ndownloader.figshare.com/files/41619375 \
  --output data/mptrj/MPtrj_2022.9_full.json
printf '%s  %s\n' 50ead5f27f9a4f6beb7564c4188f1e9f data/mptrj/MPtrj_2022.9_full.json | md5sum --check
.venv-gpu/bin/python experimental/data/extract_mptrj_materials.py
