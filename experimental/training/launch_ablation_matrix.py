"""Freeze the three-seed, four-variant pilot matrix before queue execution."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path

root = Path('.')
folder = root/'configs/training/ablation_20261116'
folder.mkdir(exist_ok=False)
template = json.loads((root/'configs/training/pilot_efs_seed17.json').read_text())
runs = []
for seed in [17,29,43]:
    for variant in ['efs','magnetic','auxiliary','fusion']:
        if seed==17 and variant in ['efs','fusion']:
            config_path = f'configs/training/pilot_{variant}_seed17.json'
            output_path = f'results/training_pilot_20261116/{variant}_seed17'
            completed = json.loads((root/output_path/'completed.json').read_text())
            assert completed['test_status'].startswith('not evaluated')
            reuse = True
        else:
            config = dict(template,variant=variant,seed=seed,
                          purpose='Fixed three-seed four-variant ablation pilot; test sealed')
            config['weights'] = dict(template['weights'],magnetic=.1 if variant in ['magnetic','fusion'] else 0.)
            config_path = str(folder/f'{variant}_seed{seed}.json')
            (root/config_path).write_text(json.dumps(config,indent=2)+'\n')
            output_path = f'results/training_ablation_20261116/{variant}_seed{seed}'
            reuse = False
        runs.append(dict(seed=seed,variant=variant,config=config_path,output=output_path,reuse_completed_pilot=reuse))
(folder/'matrix.json').write_text(json.dumps(dict(runs=runs,scope='Pilot ablation; capacity control, CHGNet fine-tuning and independent DFT remain pending'),indent=2)+'\n')
commands = ['#!/usr/bin/env bash','set -euo pipefail','cd /GenSIvePFS/users/yzhding/srt',
            'export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'mkdir -p results/training_ablation_20261116']
for run in runs:
    if not run['reuse_completed_pilot']:
        commands.append(f'.venv-gpu/bin/python experimental/training/train_magnetic_mace.py --config {run["config"]} --output {run["output"]} > logs/ablation_{run["variant"]}_seed{run["seed"]}.log 2>&1')
commands.append("printf 'Ablation queue finished.\\n'")
(root/'experimental/training/run_ablation_matrix.sh').write_text('\n'.join(commands)+'\n')
print(json.dumps(dict(total_runs=len(runs),reuse=2,new_runs=10),indent=2))
