#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# The compatible torch wheel is installed in an isolated environment first.
PY_TRAIN=${PY_TRAIN:-.venv-gpu/bin/python}
"$PY_TRAIN" -m pip install --no-deps -e repro/mace -e repro/chgnet
"$PY_TRAIN" - <<'PY'
from pathlib import Path
import site
# Reuse already installed Python dependencies, while isolated torch takes priority.
for directory in site.getsitepackages():
    if '.venv-gpu' in directory:
        Path(directory, 'srt_validation_dependencies.pth').write_text(str(Path('.venv/lib/python3.12/site-packages').resolve())+'\n')
PY
"$PY_TRAIN" - <<'PY'
import torch,mace,chgnet
print('mace source:',mace.__file__)
print('chgnet source:',chgnet.__file__)
print('torch:',torch.__version__,'CUDA:',torch.cuda.is_available())
assert torch.cuda.is_available(), 'GPU runtime must work before training'
x=torch.randn(32,32,device='cuda',requires_grad=True)
x.square().mean().backward()
print('GPU forward/backward passed:',torch.cuda.get_device_name(0))
PY
