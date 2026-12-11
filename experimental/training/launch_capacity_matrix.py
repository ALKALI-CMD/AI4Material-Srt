import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path

folder = Path('configs/training/capacity_20261116')
folder.mkdir(exist_ok=False)
template = json.loads(Path('configs/training/pilot_efs_seed17.json').read_text())
runs = []
commands = ['#!/usr/bin/env bash','set -euo pipefail','cd /GenSIvePFS/users/yzhding/srt',
            'export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'mkdir -p results/training_capacity_20261116']
for seed in [17,29,43]:
    config = dict(template,seed=seed,variant='capacity',purpose='Parameter-matched nonmagnetic energy-readout control; test sealed')
    file = folder/f'capacity_seed{seed}.json'
    file.write_text(json.dumps(config,indent=2)+'\n')
    output = f'results/training_capacity_20261116/seed{seed}'
    runs.append(dict(seed=seed,config=str(file),output=output))
    commands.append(f'.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config {file} --output {output} > logs/capacity_train_seed{seed}.log 2>&1')
commands.append("printf 'Capacity control matrix completed.\\n'")
Path('experimental/training/run_capacity_matrix.sh').write_text('\n'.join(commands)+'\n')
(folder/'matrix.json').write_text(json.dumps(dict(runs=runs),indent=2)+'\n')
