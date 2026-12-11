"""Build reproducible figures from completed locked evaluations; never choose models."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import statistics

from evaluate_bounded_test import ROOT, dump, locked_runs, moment, read, sha

LABELS = {'frozen_mace':'Frozen MACE', 'efs':'MACE EFS', 'magnetic':'+ Magnetic head',
          'auxiliary':'+ Scalar input', 'fusion':'Fusion', 'capacity':'Capacity control',
          'chgnet_efsm':'Selected CHGNet', 'frozen_chgnet':'Frozen CHGNet'}
ORDER = list(LABELS)


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False, 'figure.dpi':150})
    selected, registration = locked_runs(ROOT)
    test_path = ROOT/'results/bounded_test_20261116/completed.json'
    cs_path = ROOT/'results/external_cspbi3_20261116/completed.json'
    near_path = ROOT/'results/near_duplicate_audit_20261116/completed.json'
    test, cs, near = map(read, [test_path, cs_path, near_path])
    if len(test['models']) != 20 or cs['models'] != 20:
        raise ValueError('Evaluations are incomplete')
    destination = ROOT/'results/bounded_evidence_20261116'
    destination.mkdir(exist_ok=True)
    table = {}
    for variant in ORDER:
        models = [m for m in test['models'] if m['run']['variant'] == variant]
        score = moment([m['test']['all_structures']['normalized_efs_score'] for m in models])
        if variant.startswith('frozen_'):
            source = next(r for r in selected if ('chgnet' in r['variant']) == ('chgnet' in variant))
            validation_scores = [read(ROOT/source['output']/'initial_validation.json')['selection_efs_score']]
        else:
            validation_scores = [r['score'] for r in selected if r['variant'] == variant]
        per_formula = {}
        for formula in models[0]['test']['by_formula']:
            metrics = models[0]['test']['by_formula'][formula]['metrics']
            per_formula[formula] = {task:None if metrics[task] is None else
                moment([m['test']['by_formula'][formula]['metrics'][task]['structure_macro_MAE'] for m in models])
                for task in metrics}
        table[variant] = dict(validation_score=moment(validation_scores), test_score=score,
                              test_physical_MAE_by_formula=per_formula)
    external = {}
    for variant in ORDER:
        names = [name for name in cs['common_coverage_by_model'] if name == variant or name.startswith(variant+'_seed')]
        external[variant] = {}
        for kind in ['distance_regime', 'provenance_group']:
            external[variant][kind] = {}
            for group in cs['common_coverage_by_model'][names[0]][kind]:
                values = [cs['common_coverage_by_model'][name][kind][group] for name in names]
                external[variant][kind][group] = dict(n_structures=values[0]['n_structures'],
                    metrics={task:moment([v['metrics'][task]['structure_macro_MAE'] for v in values])
                             for task in values[0]['metrics']})
    near_summary = {}
    for left,right in [('train','validation'), ('train','test'), ('validation','test')]:
        pairs = [p for p in near['near_pairs'] if (p['left_split'],p['right_split']) == (left,right)]
        near_summary[f'{left}/{right}'] = dict(pairs=len(pairs),
            left_frames=len({p['left']['frame_id'] for p in pairs}),
            right_frames=len({p['right']['frame_id'] for p in pairs}),
            by_formula={f:len({p['right']['frame_id'] for p in pairs if p['right']['formula']==f})
                        for f in ['CsPbI3','LaMnO3','SrMnO3']})
    record_paths = ROOT/'data/external/zenodo_8014365/prepared/records.jsonl'
    reference_rows = [json.loads(line) for line in record_paths.read_text().splitlines()]
    reference_energy = next(r['raw_energy_per_atom_eV'] for r in reference_rows if r['source_id']==3)
    phase_rows = [r for r in reference_rows if r['provenance_group']=='relaxed']
    curves_models = ['frozen_mace','efs','fusion']
    predictions, references = {}, {}
    for variant in curves_models:
        names = [name for name in cs['common_coverage_by_model'] if name == variant or name.startswith(variant+'_seed')]
        for name in names:
            predictions[name] = {r['source_id']:r for r in
                [json.loads(line) for line in (ROOT/f'results/external_cspbi3_20261116/{name}.predictions.jsonl').read_text().splitlines()]}
            references[name] = predictions[name][3]['predicted']['energy_eV_per_atom']
    def energies(variant, source_id):
        names = [n for n in predictions if n == variant or n.startswith(variant+'_seed')]
        return [predictions[n][source_id]['predicted']['energy_eV_per_atom']-references[n] for n in names]
    phase_energies = []
    for row in phase_rows:
        phase_energies.append(dict(source_id=row['source_id'], phase=row['phase'],
            dft_relative_eV_per_atom=row['raw_energy_per_atom_eV']-reference_energy,
            model_relative_eV_per_atom={variant:moment(energies(variant,row['source_id'])) for variant in curves_models}))
    dump(destination/'summary.json', dict(test=table, external_cspbi3=external, near_duplicates=near_summary,
        relaxed_phase_energies=phase_energies, cs_common_structures=cs['common_success_structures'],
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [test_path,cs_path,near_path,record_paths]},
        script_sha256=sha(Path(__file__)),
        scope='Descriptive fixed-split and external-source results; no test retuning. Phase values are single-point energies on published structures, not model-relaxed phases or finite-temperature free energies.'))
    x = np.arange(len(ORDER))
    fig, ax = plt.subplots(figsize=(12,4.7))
    for offset,key,color,label in [(-.18,'validation_score','#96a5b6','Validation'),(.18,'test_score','#315977','Held-out fine-tuning test')]:
        ax.bar(x+offset,[table[v][key]['mean'] for v in ORDER],width=.34,color=color,label=label,
               yerr=[table[v][key]['sample_std'] or 0 for v in ORDER],capsize=3)
    ax.set_xticks(x,[LABELS[v] for v in ORDER],rotation=20,ha='right')
    ax.set_ylabel('Normalized E/F/S score (lower is better)')
    ax.set_title('Locked 20-epoch budget, validation-selected checkpoints\nTrained variants: mean ± sample SD, n=3; frozen baselines: n=1')
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(destination/'validation_test.png');plt.close(fig)
    tasks = [('relative_energy_eV_per_atom',1000.,'Relative energy MAE (meV/atom)'),
             ('forces_eV_per_A',1.,'Force MAE (eV/Å)'), ('stress_GPa',1.,'Stress MAE (GPa)')]
    fig, axes = plt.subplots(1,3,figsize=(14,5),sharey=True)
    for ax,(task,scale,label) in zip(axes,tasks):
        stats = [external[v]['distance_regime']['d_ge_2A']['metrics'][task] for v in ORDER]
        ax.barh(x,[r['mean']*scale for r in stats],xerr=[(r['sample_std'] or 0)*scale for r in stats],
                color=['#315977' if v.startswith('frozen') else '#8eacbc' for v in ORDER],capsize=3)
        ax.set_xlabel(label);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_yticks(x,[LABELS[v] for v in ORDER]);axes[0].invert_yaxis()
    fig.suptitle('External CsPbI3: minimum-distance stratum ≥ 2 Å (510 of 529 structures)')
    fig.tight_layout();fig.savefig(destination/'external_cspbi3_dge2.png');plt.close(fig)
    volume_rows = [r for r in reference_rows if r['provenance_group']=='volume_scan']
    phases = sorted({r['phase'] for r in volume_rows})
    fig, axes = plt.subplots(2,3,figsize=(14,8))
    grid_minima = []
    colors = {'frozen_mace':'#315977','efs':'#9b9b9b','fusion':'#b56036'}
    for ax,phase in zip(axes.flat,phases):
        rows = sorted([r for r in volume_rows if r['phase']==phase],key=lambda r:r['volume_per_atom_A3'])
        volumes = [r['volume_per_atom_A3'] for r in rows]
        dft = [r['raw_energy_per_atom_eV']-reference_energy for r in rows]
        ax.plot(volumes,dft,'k.',ms=3,label='Published DFT')
        grid = dict(phase=phase,dft_minimum_source_id=rows[int(np.argmin(dft))]['source_id'],model_minimum_source_ids={})
        for variant in curves_models:
            means = [statistics.mean(energies(variant,r['source_id'])) for r in rows]
            stds = [statistics.stdev(energies(variant,r['source_id'])) if len(energies(variant,r['source_id']))>1 else 0. for r in rows]
            ax.plot(volumes,means,color=colors[variant],label=LABELS[variant],lw=1.2)
            ax.fill_between(volumes,np.array(means)-stds,np.array(means)+stds,color=colors[variant],alpha=.10)
            grid['model_minimum_source_ids'][variant] = rows[int(np.argmin(means))]['source_id']
        grid_minima.append(grid)
        ax.set_title(phase);ax.set_xlabel('Volume per atom (Å³)');ax.set_ylabel('Relative energy (eV/atom)')
    axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles,labels,loc='center',frameon=False)
    fig.suptitle('External CsPbI3: five published volume paths; common fixed energy reference')
    fig.tight_layout();fig.savefig(destination/'external_cspbi3_volume.png');plt.close(fig)
    dump(destination/'volume_grid_minima.json', dict(rows=grid_minima,
        scope='Lowest sampled point on each published volume path; no interpolation or model relaxation'))
    print(json.dumps(dict(output=str(destination),figures=3,test_models=len(test['models']),external_models=cs['models'])))


if __name__ == '__main__':
    main()
