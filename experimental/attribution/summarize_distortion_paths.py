"""Summarize registered model-only mode scans; retain integration failures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
from pathlib import Path
import numpy as np
from evaluate_bounded_test import dump,read,sha,moment

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/distortion_paths_20261116'
OUT=ROOT/'results/bounded_evidence_20261116'


def main():
    complete=read(SOURCE/'completed.json');protocol=read(SOURCE/'protocol.json')
    if sha(SOURCE/'protocol.json')!=complete['protocol_sha256'] or sha(SOURCE/'structures.json')!=complete['structures_sha256']:
        raise ValueError('Path protocol or geometries changed')
    models=collections.defaultdict(dict);failures=[];residuals=[];inversion=[];refinement=[]
    for key,digest in complete['result_sha256'].items():
        p=SOURCE/(key+'.json')
        if sha(p)!=digest:raise ValueError('Model path predictions changed')
        d=read(p);name=d['run']['variant']+(f"_seed{d['run']['seed']}" if d['run']['seed'] is not None else '')
        models[d['system']][name]=d
        for mode,curve in d['curves'].items():
            a=curve['attribution']['32'];residuals.append(a['relative_residual']);inversion.append(curve['inversion_max_energy_difference_eV_per_atom'])
            refinement.append(a['max_atom_difference_from_lower_quadrature_eV'])
            if not a['passed']:failures.append(dict(system=d['system'],model=name,mode=mode,attribution=a))
    summaries={};aggregates={}
    for system,rows in models.items():
        summaries[system]={};aggregates[system]={}
        for name,d in rows.items():
            summaries[system][name]={mode:dict(sampled_minimum_amplitude=c['sampled_minimum_amplitude'],
                central_curvature_eV_per_atom_per_parameter2=c['central_curvature_eV_per_atom_per_parameter2'],
                minimum_relative_energy_meV_per_atom=1000*min(x['relative_energy_eV_per_atom'] for x in c['values']),
                endpoint_relative_energy_meV_per_atom=1000*c['values'][-1]['relative_energy_eV_per_atom'],
                attribution_passed=c['attribution']['32']['passed']) for mode,c in d['curves'].items()}
        for variant in sorted({d['run']['variant'] for d in rows.values()}):
            members=[d for d in rows.values() if d['run']['variant']==variant]
            aggregates[system][variant]={mode:{field:moment([summaries[system][d['run']['variant']+(f"_seed{d['run']['seed']}" if d['run']['seed'] is not None else '')][mode][field] for d in members])
                for field in ['central_curvature_eV_per_atom_per_parameter2','minimum_relative_energy_meV_per_atom','endpoint_relative_energy_meV_per_atom']} for mode in protocol['amplitudes']}
    followup=None
    followup_path=ROOT/'results/distortion_attribution_refinement_20261116/completed.json'
    if followup_path.exists():
        refined=read(followup_path);refined_protocol=read(followup_path.parent/'protocol.json')
        if not refined['parent_unchanged'] or sha(SOURCE/'completed.json')!=refined_protocol['parent_completion_sha256']:
            raise ValueError('Refinement parent changed')
        followup=dict(original_failed_cases=len(failures),refined_cases=refined['cases'],passed_at_256=refined['passed_at_256'],
            passed_by_quadrature={str(n):sum(v['quadratures'][str(n)]['passed'] for v in refined['results'].values()) for n in [64,128,256]},
            maximum_relative_residual_at_256=max(v['quadratures']['256']['relative_residual'] for v in refined['results'].values()),
            maximum_128_to_256_atom_attribution_difference_eV=max(v['quadratures']['256']['max_atom_difference_from_previous_eV'] for v in refined['results'].values()),
            completion_sha256=sha(followup_path),
            scope='Post-benchmark numerical follow-up; original 32-point failures above are retained, not relabeled as initial passes.')
        dump(OUT/'distortion_attribution_refinement_summary.json',followup)
    dump(OUT/'distortion_paths_summary.json',dict(model_materials=complete['model_materials'],curves=complete['curves'],
        attribution_passed=complete['attribution_passed'],failures=failures,
        maximum_relative_completeness_residual=max(residuals),maximum_inversion_difference_eV_per_atom=max(inversion),
        maximum_16_to_32_atom_attribution_difference_eV=max(refinement),models=summaries,seed_aggregates=aggregates,
        source_sha256=dict(completion=sha(SOURCE/'completed.json'),protocol=sha(SOURCE/'protocol.json'),structures=sha(SOURCE/'structures.json')),
        scope=protocol['dft_reference_status'],geometry=protocol['geometry'],attribution_scope=protocol['attribution']['interpretation'],
        minima='Sampled points within finite parameter windows, not unconstrained relaxed phases or transition temperatures.',
        numerical_followup=followup,script_sha256=sha(Path(__file__))))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    variants=['frozen_mace','efs','fusion','frozen_chgnet'];colors=['#34739c','#8a9bac','#cc6a43','#5b9180']
    labels=['MACE pretrained','E/F/S fine-tune','Fusion','CHGNet pretrained']
    modes=list(protocol['amplitudes']);systems=list(protocol['sources'])
    fig,axes=plt.subplots(3,4,figsize=(14,9.5))
    for row,system in enumerate(systems):
        for col,mode in enumerate(modes):
            ax=axes[row,col]
            for variant,color,label in zip(variants,colors,labels):
                members=[d['curves'][mode] for d in models[system].values() if d['run']['variant']==variant]
                x=np.array([v['amplitude'] for v in members[0]['values']])
                y=np.array([[1000*v['relative_energy_eV_per_atom'] for v in d['values']] for d in members])
                ax.plot(x,y.mean(axis=0),color=color,label=label,linewidth=1.4)
                if len(y)>1:
                    sd=y.std(axis=0,ddof=1);ax.fill_between(x,y.mean(axis=0)-sd,y.mean(axis=0)+sd,color=color,alpha=.13)
            ax.axhline(0,color='#777',linewidth=.5);ax.grid(alpha=.15)
            ax.set_xlabel('Bond Q2 amplitude (A)' if mode=='Q2_xy' else 'Tangential rotation parameter (deg)',fontsize=8)
            if col==0:ax.set_ylabel(system.replace('_',' ')+'\nRelative energy (meV/atom)',fontsize=10)
            if row==0:ax.set_title(mode.replace('_',' '))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.965),ncol=4,fontsize=9)
    fig.suptitle('Common fixed-volume distortion paths — model predictions; matched DFT pending',fontsize=12,y=.997)
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'distortion_paths.png',dpi=180);plt.close(fig)
    print('Curves:',complete['curves'],'attribution passed:',complete['attribution_passed'],'max relative residual:',max(residuals))


if __name__=='__main__':main()
