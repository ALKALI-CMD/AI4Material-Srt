"""Report each oxide DFT condition separately, with physical units and coverage."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
from evaluate_bounded_test import ROOT,read,dump,sha,locked_runs,moment


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    locked_runs(ROOT)
    la_path=ROOT/'results/external_lamno3_20261116/completed.json'
    sr_path=ROOT/'results/external_srmno3_20261116/completed.json'
    la,sr=read(la_path),read(sr_path)
    if la['models']!=20 or la['model_group_results']!=120 or sr['models']!=20 or len(sr['groups'])!=7:
        raise ValueError('External evaluations are incomplete')
    for group in la['groups'].values():
        if group['common_success_structures']!=group['expected_structures'] or any(group['failure_counts'].values()):raise ValueError('Inspect failures before preparing complete-coverage plots')
    if any(sr['failure_counts'].values()) or any(g['common_structures']!=g['expected_structures'] for g in sr['groups'].values()):raise ValueError('Sr coverage incomplete')
    summary=dict(lamno3={key:dict(structures=g['common_success_structures'],metrics=g['common_coverage_seed_aggregates']) for key,g in la['groups'].items()},
        srmno3={key:dict(structures=g['common_structures'],metrics=g['seed_aggregates']) for key,g in sr['groups'].items()},
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [la_path,sr_path]},
        scope='Separate U/spin references; no pooled primary metric, no retraining or model selection. Models have no U or magnetic-order input.',
        limitations='Sr reference is PBEsol/QE and magnetic projections differ from VASP; FM relaxation groups have only 2 frames. La data have no site-magnetic or temperature labels.')
    output=ROOT/'results/bounded_evidence_20261116'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    variants=['frozen_mace','efs','fusion','frozen_chgnet'];labels=['Frozen MACE','MACE EFS','Fusion','Frozen CHGNet']
    colors=['#333333','#537ba6','#b15360','#b09b68']
    tasks=[('relative_energy_eV_per_atom',1000.,'Relative energy MAE (meV/atom)'),('forces_eV_per_A',1.,'Force MAE (eV/Angstrom)'),('stress_GPa',1.,'Stress MAE (GPa)')]
    def bars(material,groups,group_labels,title,footnote,filename):
        fig,axes=plt.subplots(1,3,figsize=(14,4.8))
        for ax,(task,scale,ylabel) in zip(axes,tasks):
            for j,(variant,label,color) in enumerate(zip(variants,labels,colors)):
                vals=[summary[material][g]['metrics'][variant][task] for g in groups]
                ax.bar(np.arange(len(groups))+(j-1.5)*.19,[v['mean']*scale for v in vals],width=.18,label=label,color=color,
                    yerr=[(v['sample_std'] or 0)*scale for v in vals],capsize=2)
            ax.set_xticks(np.arange(len(groups)),group_labels,rotation=35,ha='right');ax.set_ylabel(ylabel)
        handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,ncol=4,loc='upper center',bbox_to_anchor=(.5,.92),frameon=False)
        fig.suptitle(title);fig.text(.5,.02,footnote,ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.08,1,.86]);fig.savefig(output/filename,dpi=160);plt.close(fig)
    groups=list(la['groups'])
    bars('lamno3',groups,[g.replace('U-','U=').replace('3p5','3.5').replace('_','\n')+f"\nn={la['groups'][g]['expected_structures']}" for g in groups],
        'External LaMnO3: all 4,914 structures, six DFT conditions kept separate',
        'EFS/Fusion: mean +/- sample SD over 3 training seeds; frozen models: 1. Relative energy uses configuration 1 within each group.\nDifferent groups are different reference surfaces and structure distributions; these bars do not isolate a causal U effect.',
        'external_lamno3_groups.png')
    groups=[k for k in sr['groups'] if k.startswith('relaxation/')]
    bars('srmno3',groups,[g.split('/')[1]+f"\nn={sr['groups'][g]['expected_structures']}" for g in groups],
        'External SrMnO3: published PBEsol variable-cell relaxation paths',
        'Each group is referenced to its own final frame. FM paths have only 2 frames and negligible energy changes.\nPBEsol/QE reference settings differ from MPtrj; these are cross-condition diagnostics, not same-functional accuracy estimates.',
        'external_srmno3_relaxations.png')
    records_path=ROOT/'data/external/materialscloud_2019_0054/prepared/qha_records.jsonl'
    records=[json.loads(line) for line in records_path.read_text().splitlines()]
    source=ROOT/'results/external_srmno3_20261116'
    prediction_paths=sorted(source.glob('*.predictions.jsonl'))
    predictions={p.name.split('.predictions')[0]:[json.loads(line) for line in p.read_text().splitlines()] for p in prediction_paths}
    figure,axes=plt.subplots(1,3,figsize=(13,4.3));minima={}
    for ax,group in zip(axes,['GGA','GGA+eU','GGA+Uscf']):
        values=sorted([row for row in records if row['source_group']==group],key=lambda r:r['volume_per_atom_A3'])
        anchor=next(row for row in values if row['volume_index']==0)
        x=np.array([row['volume_per_atom_A3'] for row in values]);dft=np.array([row['raw_energy_per_atom_eV']-anchor['raw_energy_per_atom_eV'] for row in values])
        ax.plot(x,dft*1000.,'o-',color='black',ms=3,label='Published PBEsol DFT')
        minima[group]={'dft_grid_minimum_volume_per_atom_A3':float(x[dft.argmin()]),'models':{}}
        for variant,label,color in zip(variants,labels,colors):
            names=[name for name in predictions if name==variant or name.startswith(variant+'_seed')]
            lines=[]
            for name in names:
                lookup={row['source_id']:row for row in predictions[name] if row['evaluation_group']=='qha/'+group}
                lines.append([lookup[row['source_id']]['model_relative_energy_eV_per_atom'] for row in values])
            lines=np.array(lines);mean=lines.mean(axis=0);std=lines.std(axis=0,ddof=1) if len(lines)>1 else np.zeros(len(x))
            ax.plot(x,mean*1000.,color=color,label=label);ax.fill_between(x,(mean-std)*1000.,(mean+std)*1000.,color=color,alpha=.12)
            minima[group]['models'][variant]=dict(volume_per_atom_A3=moment([float(x[line.argmin()]) for line in lines]),
                minimum_at_sampled_boundary=[bool(line.argmin() in [0,len(x)-1]) for line in lines])
        ax.set_title(group+f' (n={len(x)})');ax.set_xlabel('Volume / atom (Angstrom^3)');ax.set_ylabel('Energy relative to source V0 (meV/atom)')
    handles,legend=axes[0].get_legend_handles_labels();figure.legend(handles,legend,ncol=5,loc='upper center',bbox_to_anchor=(.5,.92),frameon=False)
    figure.suptitle('SrMnO3 published AFM volume paths: relative-energy curves')
    figure.text(.5,.015,'Each curve uses the same published geometries and its own energy at source V0; no fitted energy offsets or model relaxation.\nBands: 3-seed sample SD. Grid minima are restricted to published sampled volumes.',ha='center',fontsize=8)
    figure.tight_layout(rect=[0,.1,1,.85]);figure.savefig(output/'external_srmno3_volume.png',dpi=160);plt.close(figure)
    summary['srmno3_volume_grid_minima']=minima
    summary['source_sha256'][str(records_path.relative_to(ROOT))]=sha(records_path)
    summary['script_sha256']=sha(Path(__file__))
    dump(output/'external_oxides_summary.json',summary)
    print(json.dumps(dict(lamno3_structures=sum(g['structures'] for g in summary['lamno3'].values()),srmno3_structures=sum(g['structures'] for g in summary['srmno3'].values()),output=str(output))))


if __name__=='__main__':main()
