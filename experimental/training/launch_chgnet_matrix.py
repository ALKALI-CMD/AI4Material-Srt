import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path

folder = Path('configs/training/chgnet_20261116')
folder.mkdir(exist_ok=False)
template = json.loads(Path('configs/training/pilot_fusion_seed17.json').read_text())
commands = ['#!/usr/bin/env bash','set -euo pipefail','cd /GenSIvePFS/users/yzhding/srt',
            'export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'mkdir -p results/training_chgnet_20261116']
runs = []
for seed in [17,29,43]:
    config = dict(template,variant='chgnet_efsm',energy_reference='mp2020_corrected',seed=seed,
                  purpose='Native CHGNet pilot, same splits, optimizer steps and E/F/S/M loss weights')
    path = folder/f'chgnet_seed{seed}.json'
    path.write_text(json.dumps(config,indent=2)+'\n')
    output = f'results/training_chgnet_20261116/seed{seed}'
    runs.append(dict(seed=seed,config=str(path),output=output))
    commands.append(f'.venv-gpu/bin/python experimental/training/train_chgnet_pilot.py --config {path} --output {output} > logs/chgnet_train_seed{seed}.log 2>&1')
commands.append("printf 'CHGNet matrix completed.\\n'")
Path('experimental/training/run_chgnet_matrix.sh').write_text('\n'.join(commands)+'\n')
(folder/'matrix.json').write_text(json.dumps(dict(runs=runs),indent=2)+'\n')
