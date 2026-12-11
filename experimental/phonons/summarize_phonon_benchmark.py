"""Summarize fixed-geometry curvatures and explicitly retain convergence failures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
from evaluate_bounded_test import ROOT,read,dump,sha,moment,locked_runs


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    locked_runs(ROOT)
    parent=ROOT/'results/external_phonon_cspbi3_20261116'
    complete=read(parent/'completed.json');protocol=read(parent/'protocol.json')
    if complete['models']!=20 or complete['model_cases']!=100:raise ValueError('Phonon benchmark incomplete')
    if not read(parent/'independent_geometry_audit.json')['passed']:raise ValueError('Primitive atom order audit missing')
    source=ROOT/'data/external/mdr_89f94646_cspbi3_phonon/prepared'
    reference=np.load(source/'reference.npz');manifest=read(source/'manifest.json');count=manifest['grid_qpoints']
    for name,value in complete['results'].items():
        for case in protocol['cases']:
            prefix=parent/(name+'__'+case['name']);info=read(prefix.with_suffix('.json'))
            if sha(prefix.with_suffix('.npz'))!=info['arrays_sha256']:raise ValueError('Saved phonon arrays changed')
    variants=['frozen_mace','efs','magnetic','auxiliary','fusion','capacity','chgnet_efsm','frozen_chgnet']
    aggregate={};convergence={};per_model={}
    for name,value in complete['results'].items():
        f=np.load(parent/(name+'__sc352_d010.npz'))['frequencies_no_nac_THz'][:count]
        delta=f-reference['frequencies_no_nac_THz'][:count]
        per_model[name]=dict(run=value['run'],matched_supercell=value['primary']['no_nac'],
            shared_dft_nac=value['primary']['shared_dft_nac'],source_forces=value['primary']['published_forces'],
            largest_supercell=dict(sorted_frequency_RMSE_vs_reference_THz=float(np.sqrt(np.mean(delta**2))),
                minimum_frequency_THz=float(f.min()),modes_below_minus_0p1_THz=int((f<-.1).sum())),
            source_geometry_max_residual_force_eV_per_A=value['primary']['undisplaced_max_force_norm_eV_per_A'],
            convergence=value['convergence'])
    for variant in variants:
        values=[v for v in per_model.values() if v['run']['variant']==variant]
        aggregate[variant]=dict(matched_supercell={key:moment([v['matched_supercell'][key] for v in values]) for key in values[0]['matched_supercell']},
            largest_supercell_RMSE_THz=moment([v['largest_supercell']['sorted_frequency_RMSE_vs_reference_THz'] for v in values]),
            residual_force_eV_per_A=moment([v['source_geometry_max_residual_force_eV_per_A'] for v in values]))
    for key in next(iter(per_model.values()))['convergence']:
        values=[v['convergence'][key] for v in per_model.values()]
        convergence[key]=dict(passed=sum(v['passed'] for v in values),cases=len(values),
            max_frequency_difference_THz=max(v['max_frequency_difference_THz'] for v in values),
            max_RMS_frequency_difference_THz=max(v['RMS_frequency_difference_THz'] for v in values))
    followup=ROOT/'results/phonon_displacement_refinement_20261116/completed.json'
    refinement=read(followup) if followup.exists() else None
    if refinement is not None and (refinement['models']!=20 or refinement['cases']!=40):raise ValueError('Refinement incomplete')
    refinement_checks={}
    if refinement is not None:
        for name,value in refinement['results'].items():
            for case in ['sc352_d005','sc352_d0025']:
                prefix=followup.parent/(name+'__'+case);info=read(prefix.with_suffix('.json'))
                if info['run']!=value['run'] or sha(prefix.with_suffix('.npz'))!=info['arrays_sha256']:
                    raise ValueError('Refinement arrays or model identity changed')
        for key in next(iter(refinement['results'].values()))['comparisons']:
            values=[v['comparisons'][key] for v in refinement['results'].values()]
            refinement_checks[key]=dict(passed=sum(v['passed'] for v in values),cases=len(values),
                max_frequency_difference_THz=max(v['max_frequency_difference_THz'] for v in values),
                max_RMS_frequency_difference_THz=max(v['RMS_frequency_difference_THz'] for v in values))
        for variant in variants:
            values=[v for v in refinement['results'].values() if v['run']['variant']==variant]
            aggregate[variant]['refined600_RMSE_THz']=moment([v['comparisons']['sc352_d005__sc352_d0025']['sorted_frequency_RMSE_vs_published_DFT_THz'] for v in values])
    output=ROOT/'results/bounded_evidence_20261116'
    summary=dict(models=per_model,seed_aggregates=aggregate,convergence=convergence,refinement=refinement,refinement_checks=refinement_checks,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [parent/'completed.json',parent/'protocol.json',source/'manifest.json']+([followup] if refinement else [])},
        scope='Fixed-geometry delta-CsPbI3 PBEsol reference comparison; no model geometry relaxation; all models have appreciable residual forces at the reference geometry',
        convergence_scope='120-atom results match source supercell but fail model size convergence; 320-to-600 checks pass. DFT supercell convergence remains unverified.',
        interpretation='Negative frequencies at unrelaxed geometries or unconverged settings cannot establish thermodynamic or equilibrium dynamical instability.',
        functional_scope=manifest['limitations'],script_sha256=sha(Path(__file__)))
    dump(output/'phonon_benchmark_summary.json',summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    structure=read(source/'structure.json');cell=np.array(structure['lattice']['matrix'])
    q=reference['qpoints'][count:];cart=q@np.linalg.inv(cell).T
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(cart,axis=0),axis=1))]
    ticks=[distance[0]]+[distance[(i+1)*21-1] for i in range(9)]
    labels=[('\u0393' if s=='G' else s) for s in manifest['band_path']['labels']]
    fig,axes=plt.subplots(2,2,figsize=(13,9),sharey=True)
    for ax,variant,title in zip(axes.ravel(),['frozen_mace','efs','fusion','frozen_chgnet'],['Frozen MACE','MACE EFS (3-seed mean)','Fusion (3-seed mean)','Frozen CHGNet']):
        names=[name for name,v in per_model.items() if v['run']['variant']==variant]
        model=np.mean([np.load(parent/(name+'__sc231_d010.npz'))['frequencies_no_nac_THz'][count:] for name in names],axis=0)
        dft=reference['frequencies_no_nac_THz'][count:]
        for mode in range(model.shape[1]):
            ax.plot(distance,dft[:,mode],color='#a5a5a5',lw=.8,alpha=.8,label='PBEsol DFT' if mode==0 else None)
            ax.plot(distance,model[:,mode],color='#276582',lw=.7,alpha=.8,label='Model' if mode==0 else None)
        for tick in ticks:ax.axvline(tick,color='#dddddd',lw=.5)
        ax.axhline(0,color='black',lw=.6);ax.set_xlim(distance[0],distance[-1]);ax.set_xticks(ticks,labels);ax.set_ylabel('Frequency (THz)');ax.set_title(title)
    handles,legend=axes[0,0].get_legend_handles_labels();fig.legend(handles,legend,ncol=2,loc='upper center',bbox_to_anchor=(.5,.93),frameon=False)
    fig.suptitle('Delta-CsPbI3 curvature spectra at the published geometry\nMatched 120-atom supercell, 0.01 Angstrom displacement, no NAC; size convergence fails',y=.99)
    fig.text(.5,.015,'The same acoustic sum rule is applied to DFT and models. Models are not relaxed at this geometry.\nCurves compare fixed-geometry curvatures; these are not equilibrium-stability or transition-temperature predictions.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.89]);fig.savefig(output/'phonon_delta_cspbi3_matched_cell.png',dpi=160);plt.close(fig)
    x=np.arange(len(variants));short_labels=['Frozen\nMACE','EFS','Magnetic','Scalar','Fusion','Capacity','Selected\nCHGNet','Frozen\nCHGNet']
    fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    series=[(-.24,'matched','120 atoms, 0.01 A','#a4b9c8'),(0,'large','600 atoms, 0.01 A','#648aa4')]
    if refinement is not None:series.append((.24,'refined','600 atoms, 0.0025 A','#254d66'))
    for offset,key,label,color in series:
        values=[aggregate[v]['matched_supercell']['sorted_frequency_RMSE_THz'] if key=='matched' else
                aggregate[v]['largest_supercell_RMSE_THz' if key=='large' else 'refined600_RMSE_THz'] for v in variants]
        axes[0].bar(x+offset,[v['mean'] for v in values],width=.23,yerr=[v['sample_std'] or 0 for v in values],capsize=2,label=label,color=color)
    axes[0].set_ylabel('Frequency RMSE vs supplied DFT (THz)');axes[0].legend(frameon=False)
    values=[aggregate[v]['matched_supercell']['mean_degenerate_subspace_squared_overlap'] for v in variants]
    axes[1].bar(x,[v['mean'] for v in values],yerr=[v['sample_std'] or 0 for v in values],capsize=2,color='#477d79')
    axes[1].set_ylim(0,1);axes[1].set_ylabel('Mode subspace overlap (120 atoms)')
    for ax in axes:ax.set_xticks(x,short_labels,rotation=25,ha='right')
    fig.suptitle('Fixed-geometry phonon comparison: numerical size sensitivity retained')
    fig.text(.5,.015,'Trained variants: 3 seeds; frozen: 1. Supplied DFT reference remains at 120 atoms for both comparisons.\nCHGNet displacement sensitivity is reported separately; shared-DFT-NAC results are in the numerical summary.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.12,1,.92]);fig.savefig(output/'phonon_delta_cspbi3_metrics.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(models=20,convergence=convergence,refinement_complete=refinement is not None,
        rmse={k:v['matched_supercell']['sorted_frequency_RMSE_THz'] for k,v in aggregate.items()})))


if __name__=='__main__':main()
