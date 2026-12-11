"""Summarize completed pilot runs, keeping initialization retention explicit."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('results/training_pilot_20261116')
def read(path):
    return json.loads(path.read_text())

summary = dict(scope='Single-seed 5-epoch pilot on MPtrj; not independent physical validation',
               test_status='sealed; no test metrics', models={},comparisons={})
for name in ['frozen_mace','frozen_chgnet']:
    result = read(root/name/'completed.json')
    manifest = read(root/name/'manifest.json')
    summary['models'][name] = dict(by_formula=result['by_formula'],energy_reference=manifest['energy_reference'])
fig,axes = plt.subplots(1,2,figsize=(10,4))
for name in ['efs_seed17','fusion_seed17']:
    folder = root/name
    result = read(folder/'completed.json')
    manifest = read(folder/'manifest.json')
    initial = read(folder/'initial_validation.json')
    history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
    assert len(history)==manifest['config']['epochs']==5
    assert [r['epoch'] for r in history]==list(range(1,6))
    best = result['best_validation']['selection_efs_score']
    assert best<=initial['selection_efs_score']+1e-12
    assert result['test_status'].startswith('not evaluated')
    summary['models'][name] = dict(by_formula=result['best_validation']['by_formula'],
        energy_reference=manifest['config']['energy_reference'],best_epoch=result['best_epoch'],
        retained_initialization=result['retained_initialization'],initial_score=initial['selection_efs_score'],
        best_score=best,seconds=history[-1]['seconds'],peak_bytes=max(r['cuda_peak_bytes'] for r in history))
    epochs = [r['epoch'] for r in history]
    axes[0].plot(epochs,[r['train_loss'] for r in history],marker='o',label=name)
    axes[1].plot([0]+epochs,[initial['selection_efs_score']]+[r['validation']['selection_efs_score'] for r in history],marker='o',label=name)
    axes[1].axhline(initial['selection_efs_score'],color='grey',ls=':',lw=.7)
    summary['comparisons'][name] = dict(relative_validation_score_reduction=
        1-best/initial['selection_efs_score'] if initial['selection_efs_score'] else None)
left = read(root/'efs_seed17/manifest.json')
right = read(root/'fusion_seed17/manifest.json')
assert left['split_sha256']==right['split_sha256']
assert left['initialization_state_dict_sha256']==right['initialization_state_dict_sha256']
for key in ['epochs','learning_rate','seed','gradient_clip','materials','energy_reference']:
    assert left['config'][key]==right['config'][key]
summary['same_split_initialization_budget_verified'] = True
for axis,title in zip(axes,['Training loss (auxiliary tasks differ)','Common validation E/F/S score']):
    axis.set_title(title);axis.set_xlabel('Epoch');axis.legend();axis.grid(alpha=.2)
fig.tight_layout()
fig.savefig(root/'learning_curves.png',dpi=180)
fig.savefig(root/'learning_curves.pdf')
plt.close(fig)
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines = ['model\tformula\tenergy_reference\tenergy_MAE_eV_per_atom\tforce_MAE_eV_per_A\tstress_MAE_GPa\tmagnetic_MAE_muB']
for name,result in summary['models'].items():
    for formula,values in result['by_formula'].items():
        metrics = [values[key]['structure_macro_MAE'] for key in ['energy_eV_per_atom','forces_eV_per_A','stress_GPa','magnetic_muB']]
        lines.append('\t'.join([name,formula,result['energy_reference']]+[str(v) for v in metrics]))
(root/'validation_metrics.tsv').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:summary[k] for k in ['scope','comparisons','same_split_initialization_budget_verified']},indent=2))
