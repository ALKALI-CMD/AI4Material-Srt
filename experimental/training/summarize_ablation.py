"""Strict complete-matrix aggregation; reports seed variation without significance claims."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matrix = json.loads(Path('configs/training/ablation_20261116/matrix.json').read_text())
assert len(matrix['runs'])==12
grouped = {}
reference = None
for run in matrix['runs']:
    folder = Path(run['output'])
    result = json.loads((folder/'completed.json').read_text())
    manifest = json.loads((folder/'manifest.json').read_text())
    history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
    config = manifest['config']
    assert len(history)==5 and [r['epoch'] for r in history]==list(range(1,6))
    assert config['seed']==run['seed'] and config['variant']==run['variant']
    assert result['test_status'].startswith('not evaluated')
    invariant = dict(splits=manifest['split_sha256'],initial=manifest['initialization_state_dict_sha256'],
                     learning_rate=config['learning_rate'],epochs=config['epochs'],scales=manifest['scales'])
    if reference is None:reference=invariant
    assert invariant==reference
    grouped.setdefault(run['variant'],[]).append(dict(seed=run['seed'],**result))
for runs in grouped.values():
    assert sorted(r['seed'] for r in runs)==[17,29,43]

def moments(values):
    return dict(mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)),n_seeds=len(values))

summary = dict(scope='Three training seeds, five epochs, one fixed MPtrj validation split; no independent DFT or significance claim',
    test_status='not evaluated',budget_and_initialization_verified=True,by_variant={},paired_fusion_vs_efs=[])
for variant,runs in grouped.items():
    values = [r['best_validation']['selection_efs_score'] for r in runs]
    metrics = {}
    for formula in runs[0]['best_validation']['by_formula']:
        metrics[formula] = {}
        for task in ['energy_eV_per_atom','forces_eV_per_A','stress_GPa','magnetic_muB']:
            scores = [r['best_validation']['by_formula'][formula][task]['structure_macro_MAE'] for r in runs]
            metrics[formula][task] = moments(scores) if all(v is not None for v in scores) else None
    summary['by_variant'][variant] = dict(validation_score=moments(values),by_formula=metrics,
        best_epochs=[dict(seed=r['seed'],epoch=r['best_epoch'],retained_initialization=r['retained_initialization']) for r in runs])
for seed in [17,29,43]:
    def score(variant):
        return next(r for r in grouped[variant] if r['seed']==seed)['best_validation']['selection_efs_score']
    summary['paired_fusion_vs_efs'].append(dict(seed=seed,difference=score('fusion')-score('efs'),fusion_lower=score('fusion')<score('efs')))
folder = Path('results/training_ablation_20261116')
(folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axis = plt.subplots(figsize=(7,4))
names = ['efs','magnetic','auxiliary','fusion']
for i,name in enumerate(names):
    values = [r['best_validation']['selection_efs_score'] for r in grouped[name]]
    axis.scatter([i]*3,values,label=name)
    axis.errorbar(i,np.mean(values),yerr=np.std(values,ddof=1),fmt='k_',capsize=5)
axis.set(xticks=range(4),xticklabels=names,ylabel='Best validation E/F/S score (lower is better)',
         title='Three-seed ablation pilot: points, mean and sample SD')
axis.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(folder/'ablation_scores.png',dpi=180);fig.savefig(folder/'ablation_scores.pdf')
print(json.dumps({k:v['validation_score'] for k,v in summary['by_variant'].items()},indent=2))
