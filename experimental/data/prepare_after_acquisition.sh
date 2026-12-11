#!/usr/bin/env bash
set -euo pipefail
cd /GenSIvePFS/users/yzhding/srt
# Observe the confirmed acquisition process; never restart its download.
while kill -0 4039037 2>/dev/null; do
  sleep 20
done
test -f data/mptrj/selection_manifest.json
.venv-gpu/bin/python experimental/training/prepare_training_data.py
