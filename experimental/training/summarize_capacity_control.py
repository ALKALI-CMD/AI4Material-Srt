"""Strict same-budget capacity control against the already-completed three-seed pilot."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matrix = json.loads(Path('configs/training/capacity_20261116/matrix.json').read_text())
prior = json.loads(Path('results/training_ablation_20261116/summary.json').read_text())
records = []
for run in matrix['runs']:
    folder = Path(run['output'])
    result = json.loads((folder/'completed.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    ref_path = Path(f'results/training_pilot_20261116/fusion_seed17' if run['seed']==17 else f'results/training_ablation_20261116/fusion_seed{run["seed"]}')
    reference = json.loads((ref_path/'manifest.json').read_text())
    assert manifest['split_sha256']==reference['split_sha256']
    assert manifest['initialization_state_dict_sha256']==reference['initialization_state_dict_sha256']
    assert manifest['scales']==reference['scales']
    for key in ['seed','epochs','learning_rate','gradient_clip','materials','energy_reference']:
        assert manifest['config'][key]==reference['config'][key]
    assert abs(manifest['trainable_parameters']-reference['trainable_parameters'])==2
    history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
    assert len(history)==5 and result['test_status'].startswith('not evaluated')
    fusion = json.loads((ref_path/'completed.json').read_text())
    records.append(dict(seed=run['seed'],best_epoch=result['best_epoch'],retained_initialization=result['retained_initialization'],
        best_validation=result['best_validation'],capacity=manifest['capacity_control'],
        fusion_minus_capacity=fusion['best_validation']['selection_efs_score']-result['best_validation']['selection_efs_score']))
assert sorted(r['seed'] for r in records)==[17,29,43]
scores = [r['best_validation']['selection_efs_score'] for r in records]
stats = dict(mean=float(np.mean(scores)),sample_std=float(np.std(scores,ddof=1)),n_seeds=3)
output = Path('results/training_capacity_20261116')
(output/'summary.json').write_text(json.dumps(dict(validation_score=stats,runs=records,
    same_budget_and_parameters_checked=True,scope='Three-seed five-epoch validation pilot, no magnetic supervision; capacity match is not identical optimization geometry',
    test_status='not evaluated'),indent=2)+'\n')
names = ['efs','magnetic','auxiliary','fusion','capacity']
values = [prior['by_variant'][name]['validation_score'] for name in names[:-1]]+[stats]
fig,ax = plt.subplots(figsize=(8,4),layout='constrained')
ax.errorbar(range(5),[r['mean'] for r in values],yerr=[r['sample_std'] for r in values],fmt='o',capsize=5)
ax.set(xticks=range(5),xticklabels=names,ylabel='Validation E/F/S score (lower is better)',title='Capacity control: 3 seeds, 5 epochs; mean and sample SD')
ax.grid(axis='y',alpha=.2)
fig.savefig(output/'capacity_comparison.png',dpi=180);fig.savefig(output/'capacity_comparison.pdf')
print(json.dumps(dict(validation_score=stats,paired_fusion_minus_capacity=[r['fusion_minus_capacity'] for r in records]),indent=2))
