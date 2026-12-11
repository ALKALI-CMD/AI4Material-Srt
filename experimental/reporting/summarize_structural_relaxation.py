"""Verify every relaxed artifact, then measure periodic geometry and plot it."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import json
from pathlib import Path
import statistics
import numpy as np
from ase import Atoms
from evaluate_bounded_test import dump,read,sha,locked_runs
from perovskite_geometry import make_reference,analyze,DEFINITIONS
from relax_physical_structures import initial_atoms

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/structural_relaxation_20261116'
OUT=ROOT/'results/bounded_evidence_20261116'


def load_atoms(path):
    d=read(path)
    return Atoms(numbers=d['numbers'],cell=d['cell_A'],scaled_positions=d['scaled_positions'],pbc=True)


def stats(values):
    return dict(mean=statistics.fmean(values),sample_std=statistics.stdev(values) if len(values)>1 else None,n=len(values))


def main():
    locked_runs(ROOT)
    protocol=read(SOURCE/'protocol.json');complete=read(SOURCE/'completed.json')
    if sha(SOURCE/'protocol.json')!=complete['protocol_sha256']:
        raise ValueError('Relaxation protocol changed')
    for key,digest in complete['result_sha256'].items():
        path=SOURCE/(key+'.json')
        if sha(path)!=digest:raise ValueError('Relaxation result changed')
        row=read(path)
        for name,digest in row['artifacts_sha256'].items():
            if sha(SOURCE/key/name)!=digest:raise ValueError('Relaxed artifact changed')
    references={};geometries={};models={};aggregates={}
    for system,source in protocol['source_structures'].items():
        a=initial_atoms(source,'published',protocol['settings'])
        is_cs=source['formula']=='CsPbI3'
        ref=make_reference(a,'Pb' if is_cs else 'Mn','I' if is_cs else 'O')
        references[system]=dict(provenance=source,geometry_reference=ref,observables=analyze(a,ref))
        geometries[system]={};models[system]={}
        for name,choice in complete['downstream_structures'][system].items():
            key=choice['chosen_case']
            if key is None:
                models[system][name]=dict(accepted=False);continue
            d=read(SOURCE/(key+'.json'))
            atoms=load_atoms(SOURCE/key/'final_structure.json')
            geometry=analyze(atoms,ref)
            if atoms.numbers.tolist()!=source['numbers']:raise ValueError('Source atom identity changed')
            history=[json.loads(x) for x in (SOURCE/key/'history.jsonl').read_text().splitlines()]
            if history[-1]['step']!=d['steps']:raise ValueError('History missing final step')
            for field in ['energy_total_eV','force_max_eV_per_A','stress_max_component_GPa','volume_A3']:
                if not np.isclose(history[-1][field],d['final'][field],rtol=0,atol=1e-9):raise ValueError('History/final disagreement')
            branches=[read(SOURCE/(system+'__'+name+'__'+branch+'.json')) for branch in protocol['settings']['branches']]
            difference=abs(branches[0]['final']['energy_eV_per_atom']-branches[1]['final']['energy_eV_per_atom'])
            geometries[system][name]=geometry
            models[system][name]=dict(accepted=d['accepted'],variant=d['run']['variant'],seed=d['run']['seed'],
                chosen_case=key,volume_change_percent=100*d['volume_change_fraction'],
                volume_per_atom_A3=d['final']['volume_per_atom_A3'],
                mean_rotation_magnitude_degrees=geometry['mean_rotation_magnitude_degrees'] if geometry['corner_sharing_topology'] else None,
                mean_JT_amplitude_A=geometry['mean_JT_amplitude_A'] if geometry['corner_sharing_topology'] else None,
                mean_BXB_angle_degrees=geometry['mean_BXB_angle_degrees'],
                corner_sharing_topology=geometry['corner_sharing_topology'],
                local_octahedron_quality=geometry['local_octahedron_quality'],
                R_vector_degrees=geometry['R_vector_degrees'],M_components_degrees=geometry['M_components_degrees'],
                force_max_eV_per_A=d['final']['force_max_eV_per_A'],stress_max_component_GPa=d['final']['stress_max_component_GPa'],
                final_symmetry=d['final_symmetry'],two_start_energy_difference_meV_per_atom=1000*difference)
        aggregates[system]={}
        for variant in sorted({d['variant'] for d in models[system].values() if d['accepted']}):
            members=[d for d in models[system].values() if d.get('variant')==variant and d['accepted']]
            aggregates[system][variant]={field:stats([d[field] for d in members]) if all(d[field] is not None for d in members) else None
                for field in ['volume_change_percent','mean_rotation_magnitude_degrees','mean_JT_amplitude_A','force_max_eV_per_A','stress_max_component_GPa','two_start_energy_difference_meV_per_atom']}
    dump(OUT/'relaxation_geometry_details.json',dict(reference=references,model_geometries=geometries,
        scripts_sha256={f:sha(Path(__file__).with_name(f)) for f in ['summarize_structural_relaxation.py','perovskite_geometry.py']},definitions=DEFINITIONS))
    summary=dict(attempts=complete['attempts'],accepted=complete['accepted'],models=models,seed_aggregates=aggregates,
        source_sha256={'completion':sha(SOURCE/'completed.json'),'protocol':sha(SOURCE/'protocol.json'),
                       'geometry_details':sha(OUT/'relaxation_geometry_details.json')},
        scope='Stationary structures from two common starts per model, zero applied stress; no proof of positive Hessian/global minimum.',
        limitations='DFT source settings differ from training; La reference is a starting frame, not assumed converged. Delta CsPbI3 is nonperovskite; no M/R tilt or JT interpretation is assigned.')
    dump(OUT/'relaxation_summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    variants=['frozen_mace','efs','fusion','frozen_chgnet']
    labels=['MACE\npretrained','E/F/S\nfine-tune','Fusion','CHGNet\npretrained']
    colors=['#34739c','#8a9bac','#cc6a43','#5b9180']
    systems=list(references)
    fig,axes=plt.subplots(1,4,figsize=(13.5,4))
    for ax,system in zip(axes,systems):
        vals=[aggregates[system][v]['volume_change_percent'] for v in variants]
        ax.bar(range(4),[v['mean'] for v in vals],yerr=[v['sample_std'] or 0 for v in vals],color=colors,capsize=3)
        ax.axhline(0,color='#555',linewidth=.7)
        ax.set_xticks(range(4),labels,fontsize=8);ax.set_title(system.replace('_',' '),fontsize=11)
        ax.set_ylabel('Volume change from source (%)');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Zero-pressure model relaxations; source DFT settings differ from training',fontsize=12)
    fig.tight_layout();fig.savefig(OUT/'relaxation_volume.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11.5,6.5))
    for column,system in enumerate(systems[:3]):
        for row,(field,ylabel) in enumerate([('mean_rotation_magnitude_degrees','Mean octahedral rotation (deg)'),('mean_JT_amplitude_A','Opposite-bond distortion amplitude (A)')]):
            ax=axes[row,column];vals=[aggregates[system][v][field] for v in variants]
            if any(v is None for v in vals):
                ax.text(.5,.5,'Invalid corner-sharing topology',ha='center',transform=ax.transAxes);continue
            ax.bar(range(4),[v['mean'] for v in vals],yerr=[v['sample_std'] or 0 for v in vals],color=colors,capsize=3)
            source=references[system]['observables'][field]
            ax.axhline(source,color='#303030',linestyle='--',linewidth=1,label='Published source')
            ax.set_xticks(range(4),labels,fontsize=8);ax.set_ylabel(ylabel,fontsize=9);ax.grid(axis='y',alpha=.15)
            if row==0:ax.set_title(system.replace('_',' '),fontsize=11)
            ax.legend(fontsize=7)
    fig.suptitle('Periodic geometric observables after relaxation; three fine-tuning seeds',fontsize=12)
    fig.tight_layout();fig.savefig(OUT/'relaxation_geometry.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(attempts=complete['attempts'],accepted=complete['accepted'],systems=systems,
                         geometry_metrics_by_family=aggregates),allow_nan=False))


if __name__=='__main__':main()
