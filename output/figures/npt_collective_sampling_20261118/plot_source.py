"""Plot the first independently checked Sr trajectory, with full provenance."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'artifacts/physical-study-20261117/npt_geometry403_registration_20261118.zip'
OUT=ROOT/'output/figures/npt_collective_sampling_20261118'
PREFIX='results/npt_geometry403_component_checks_20261118_v2/cases/000/'


def main():
    digest=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert digest=='bcf41a9ebbc8c4329955ed3fc80b2bc64aaa0047f5384303fdc8cc9e85b35226'
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest=json.loads(z.read('manifest.json'))
        payloads={name:z.read(PREFIX+name) for name in ['series.npz','audit.json']}
        for name,data in payloads.items():assert hashlib.sha256(data).hexdigest()==manifest[PREFIX+name]
    audit=json.loads(payloads['audit.json'])
    assert audit['case']['job']=='pilot__SrMnO3__frozen_mace__v37' and audit['case']['stage']['index']==0
    assert audit['preliminary_passed'] and not audit['all_six_mode_checks']
    with np.load(io.BytesIO(payloads['series.npz']),allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    stat=audit['statistics'];t=arrays['time_ps'];production=arrays['production']
    assert production.sum()==150 and arrays['fully_valid'][production].all()
    OUT.mkdir(parents=True,exist_ok=False)
    for name,data in payloads.items():(OUT/name).write_bytes(data)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13.8,4.8),gridspec_kw={'width_ratios':[1,1,1.15]})
    colors=['#2d6687','#b56641']
    for ax,key,label,color in zip(axes[:2],['mean_rotation_magnitude_degrees','R_1_degrees'],
                                 ['Mean local rotation magnitude (deg)','Collective R component, axis 1 (deg)'],colors):
        ax.axvspan(0,2,color='#e5e8eb',alpha=.8,label='Excluded equilibration')
        ax.plot(t,arrays[key],lw=1,color=color)
        ax.axvline(2,color='#727b85',lw=.8,ls='--')
        ax.set(xlabel='Time (ps)',ylabel=label,xlim=(0,5))
        ax.set_title(f"Production $n_{{eff}}$ = {stat[key]['effective_samples']:.2f}",fontsize=11)
        ax.grid(alpha=.14)
    keys=['mean_rotation_magnitude_degrees']+[f'{p}_{i}_degrees' for p in ['R','M'] for i in range(3)]
    labels=['Local\nmean']+[f'{p}{i}' for p in ['R','M'] for i in range(3)]
    values=[stat[k]['effective_samples'] for k in keys]
    bars=axes[2].bar(np.arange(7),values,color=[colors[0]]+[colors[1]]*6,width=.68)
    for bar,key,value in zip(bars,keys,values):
        if stat[key]['block_confidence_interval_95'] is None:
            bar.set_hatch('///');bar.set_edgecolor('#ffffff')
        axes[2].text(bar.get_x()+bar.get_width()/2,value+.7,f'{value:.1f}',ha='center',va='bottom',fontsize=9)
    axes[2].axhline(20,color='#62666c',ls='--',lw=1)
    axes[2].set_xticks(np.arange(7),labels)
    axes[2].set(ylabel='Effective production samples',ylim=(0,max(values)*1.28))
    axes[2].set_title('Same 150 saved production frames',fontsize=11)
    axes[2].grid(axis='y',alpha=.14)
    fig.suptitle('SrMnO$_3$ | frozen MACE | 300 K | 320 atoms | velocity seed 37',fontsize=14,y=.98)
    fig.text(.5,.09,'Statistics use 2 < t ≤ 5 ps at 0.02 ps spacing. Gray: excluded equilibration. Dashed: 20 effective samples.',ha='center',fontsize=10)
    fig.text(.5,.035,'Hatched bars: fewer than four prescribed blocks, so no block confidence interval. One illustrative trajectory; no phase or Tc inference.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.14,1,.93))
    fig.savefig(OUT/'local_vs_collective_sampling.png',dpi=200)
    fig.savefig(OUT/'local_vs_collective_sampling.pdf')
    plt.close(fig)
    provenance=dict(archive_sha256=digest,source_members={PREFIX+n:manifest[PREFIX+n] for n in payloads},
        selected_case=audit['case'],selection='First Sr trajectory in the fixed numeric population and component audit; illustrative, not a population-level effect estimate.',
        production_frames=150,preliminary_checks_passed=True,all_six_mode_checks=False,
        effective_samples={k:stat[k]['effective_samples'] for k in keys},
        source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Statistical distinction between local mean rotation and collective order parameters. No equilibrium, transition temperature, or physical model-accuracy claim.')
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(dict(output=str(OUT),effective_samples=provenance['effective_samples'])))


if __name__=='__main__':main()
