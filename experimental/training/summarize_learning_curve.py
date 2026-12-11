"""Summarize physical validation errors on the same 51-structure validation set."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
from evaluate_bounded_test import ROOT,read,dump,sha,locked_runs,moment


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=ROOT/'results/learning_curve_20261116'
    completed=read(folder/'completed.json')
    registration_path=ROOT/'configs/training/learning_curve_20261116/preregistration.json'
    registration=read(registration_path)
    if sha(registration_path)!=completed['registration_sha256'] or len(completed['subset_runs'])!=18:
        raise ValueError('Learning-curve completion is not verified')
    selected,_=locked_runs(ROOT)
    if completed['full_data_runs'] != [r for r in selected if r['variant'] in registration['variants']]:
        raise ValueError('Full-data endpoint selection changed')
    runs=[]
    for run in completed['subset_runs']+completed['full_data_runs']:
        path=ROOT/run['output'];full='subset' not in run
        expected=run['best_checkpoint_sha256'] if full else run['checkpoint_sha256']
        if sha(path/'best.pt')!=expected:raise ValueError('Selected checkpoint changed')
        trained=read(path/'completed.json');manifest=read(path/'manifest.json')
        n=260 if full else registration['subsets'][run['subset']]['structures']
        history=[json.loads(line) for line in (path/'history.jsonl').read_text().splitlines()]
        if len(history)!=20:raise ValueError('Registered training budget incomplete')
        by_formula=trained['best_validation']['by_formula']
        if sum(v['n_structures'] for v in by_formula.values())!=51:raise ValueError('Validation coverage changed')
        runs.append(dict(variant=run['variant'],seed=run['seed'],training_structures=n,
            optimizer_updates=20*n,best_epoch=trained['best_epoch'],validation=by_formula,
            cumulative_training_seconds=history[-1]['seconds'],cuda_peak_bytes=history[-1]['cuda_peak_bytes'],
            scales=manifest['scales'],checkpoint_sha256=expected,output=run['output']))
    variants=['efs','auxiliary','fusion'];formulas=['SrMnO3','LaMnO3','CsPbI3']
    tasks=[('energy_eV_per_atom',1000.,'Energy MAE (meV/atom)'),('forces_eV_per_A',1.,'Force MAE (eV/Angstrom)'),('stress_GPa',1.,'Stress MAE (GPa)')]
    aggregates={};retained={}
    for n in [79,147,260]:
        aggregates[str(n)]={};retained[str(n)]={}
        for variant in variants:
            group=[r for r in runs if r['training_structures']==n and r['variant']==variant]
            if sorted(r['seed'] for r in group)!=[17,29,43]:raise ValueError('Incomplete seed coverage')
            retained[str(n)][variant]=sum(r['best_epoch']==0 for r in group)
            aggregates[str(n)][variant]={formula:{task:moment([r['validation'][formula][task]['structure_macro_MAE'] for r in group]) for task,_,_ in tasks} for formula in formulas}
    source=next(r for r in selected if r['variant']=='efs')
    frozen=read(ROOT/source['output']/'initial_validation.json')['by_formula']
    output=ROOT/'results/bounded_evidence_20261116'
    dump(output/'learning_curve_summary.json',dict(runs=runs,aggregates=aggregates,retained_initialization=retained,
        frozen_mace_validation=frozen,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [registration_path,folder/'completed.json']},
        scope='Same validation set, validation-selected checkpoints, three seeds, nested whole material groups. Physical units only; normalization scales differ by subset. This is not a held-out generalization curve.',
        budget='20 epochs at each size: 1580/2940/5200 updates; data and compute both change',
        composition='CsPbI3 training stays at 18 frames in all sizes; its validation set contains only 5 high-symmetry structures with near-zero forces',
        recovery=completed['verification_recovery']))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,3,figsize=(12,10))
    colors={'efs':'#506f96','auxiliary':'#c5913b','fusion':'#9b4855'}
    for i,formula in enumerate(formulas):
        for j,(task,scale,label) in enumerate(tasks):
            ax=axes[i,j]
            for variant in variants:
                vals=[aggregates[str(n)][variant][formula][task] for n in [79,147,260]]
                ax.errorbar([79,147,260],[v['mean']*scale for v in vals],yerr=[(v['sample_std'] or 0)*scale for v in vals],marker='o',capsize=3,color=colors[variant],label=variant)
            ax.axhline(frozen[formula][task]['structure_macro_MAE']*scale,color='#777',ls='--',lw=1,label='Frozen MACE')
            ax.set_title(formula);ax.set_ylabel(label);ax.set_xticks([79,147,260]);ax.set_xlabel('Total training structures')
            if formula=='CsPbI3' and task=='forces_eV_per_A':
                ax.set_ylim(0,1e-3)
                ax.text(.5,.55,'All mean MAEs < 1e-15 eV/Angstrom\nSymmetry dominated; no resolved comparison',ha='center',va='center',transform=ax.transAxes,fontsize=8)
            else:
                ax.set_ylim(bottom=0)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='upper center',bbox_to_anchor=(.5,.95),frameon=False)
    fig.suptitle('Physical validation learning curves (51 fixed validation structures)\nMean +/- sample SD over 3 seeds; 20 epochs per size',y=.995)
    fig.text(.5,.015,'CsPbI3: 18 training frames at every size; its 5 validation structures have near-zero forces.\nCheckpoints are selected using this validation set; these curves are not independent test estimates.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.92]);fig.savefig(output/'learning_curve_validation.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(runs=len(runs),retained_initialization=retained,output=str(output/'learning_curve_summary.json'))))


if __name__=='__main__':main()
