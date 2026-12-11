"""Combine complete MACE ablations and native CHGNet controls without opening test predictions."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(Path(path).read_text())


def moments(values):
    return dict(mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)),n=len(values))


def main():
    mace = read('results/training_ablation_20261116/summary.json')
    ref = read('results/training_pilot_20261116/fusion_seed17/manifest.json')
    matrix = read('configs/training/chgnet_20261116/matrix.json')
    rows = []
    for run in matrix['runs']:
        folder = Path(run['output'])
        result = read(folder/'completed.json')
        manifest = read(folder/'manifest.json')
        history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
        assert result['test_status'].startswith('not evaluated')
        assert manifest['split_sha256']==ref['split_sha256'] and manifest['scales']==ref['scales']
        for k in ['epochs','learning_rate','gradient_clip','materials','weights']:
            assert manifest['config'][k]==ref['config'][k], k
        assert len(history)==5 and history[-1]['optimizer_steps']==1300
        assert result['checkpoint_score_error']<1e-5
        rows.append(dict(seed=run['seed'],initial=read(folder/'initial_validation.json'),
                         seconds=history[-1]['seconds'],**result))
    assert sorted(r['seed'] for r in rows)==[17,29,43]
    scores = [r['best_validation']['selection_efs_score'] for r in rows]
    by_formula = {}
    for formula in ref['config']['materials']:
        by_formula[formula] = {}
        for task in ['energy_eV_per_atom','forces_eV_per_A','stress_GPa','magnetic_muB']:
            values = [r['best_validation']['by_formula'][formula][task]['structure_macro_MAE'] for r in rows]
            by_formula[formula][task] = moments(values) if all(v is not None for v in values) else None
    # Label coverage is reported on train/validation only; test predictions remain sealed.
    coverage = {}
    for split in ['train','validation']:
        data = [json.loads(line) for line in Path(f'data/mptrj/prepared/{split}.jsonl').read_text().splitlines()]
        coverage[split] = {}
        for formula in ref['config']['materials']:
            group = [r for r in data if r['formula']==formula]
            coverage[split][formula] = dict(structures=len(group),materials=len({r['material_id'] for r in group}),
                magnetic_labeled_structures=sum(any(r['magnetic_mask']) for r in group),
                force_max_below_1e_6=sum(int(np.max(np.abs(r['forces_eV_per_A']))<1e-6) for r in group))
    summary = dict(scope='Three-seed five-epoch pilot on one MPtrj split; not independent pretraining holdout or DFT validation',
        data_coverage=coverage,test_status='not evaluated',
        chgnet=dict(validation_score=moments(scores),by_formula=by_formula,runs=rows),mace=mace,
        comparison='Same examples, steps, Adam LR, E/F/S/M weights and scaling for fusion vs CHGNet; different pretrained models and native energy conventions',
        limitations=['Five epochs and sparse magnetic labels; no capacity-matched control yet',
                     'MACE source/checkpoint packages and CHGNet use different numerical precisions',
                     'Model agreement and attribution faithfulness do not validate physical bond energies'])
    output = Path('results/training_controls_20261116')
    output.mkdir(exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    names = ['efs','magnetic','auxiliary','fusion','chgnet']
    values = [mace['by_variant'][name]['validation_score'] for name in names[:-1]]+[moments(scores)]
    fig,ax = plt.subplots(figsize=(8,4),layout='constrained')
    ax.errorbar(range(len(names)),[v['mean'] for v in values],yerr=[v['sample_std'] for v in values],fmt='o',capsize=5)
    display = names[:-1]+['CHGNet\n(initial retained)'] if all(r['retained_initialization'] for r in rows) else names
    ax.set(xticks=range(len(names)),xticklabels=display,ylabel='Validation E/F/S score (lower is better)',
           title='5 epochs, 3 seeds: mean and sample SD')
    ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'controls.png',dpi=180);fig.savefig(output/'controls.pdf')
    print(json.dumps(dict(mace={name:mace['by_variant'][name]['validation_score'] for name in names[:-1]},
                          chgnet=moments(scores),data_coverage=coverage),indent=2))


if __name__=='__main__':
    main()
