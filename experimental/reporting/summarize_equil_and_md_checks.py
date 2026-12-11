"""Audit completed numerical evidence and generate report-ready summaries."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import json
from pathlib import Path
import statistics
import numpy as np
from evaluate_bounded_test import read,sha,dump

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/bounded_evidence_20261116'
PH=ROOT/'results/equilibrium_phonons_asr_refinement_20261116'
MD=ROOT/'results/md_timestep_validation_20261116'


def checked_results(folder):
    complete=read(folder/'completed.json')
    if sha(folder/'protocol.json')!=complete['protocol_sha256']:raise ValueError('Protocol changed')
    for key,item in complete['results'].items():
        file=ROOT/item['path']
        if sha(file)!=item['sha256']:raise ValueError('Model/material summary changed')
        yield key,file.parent,read(file)


def main():
    phonons={};failed=[];negative=[];case_count=0
    for key,folder,group in checked_results(PH):
        for name,case in group['results'].items():
            directory=folder/name
            if sha(directory/'phonons.npz')!=case['arrays_sha256'] or sha(directory/'progress.json')!=case['progress_sha256']:raise ValueError('Phonon arrays or force-cache manifest changed')
            with np.load(directory/'phonons.npz') as a:
                f=a['frequencies_THz'];fc=a['asr_compact_force_constants']
                if abs(f.min()-case['minimum_frequency_THz'])>1e-12 or int((f<-.1).sum())!=case['modes_below_minus_0p1_THz']:raise ValueError('Mode summary differs from arrays')
                if abs(fc.sum(axis=1)).max()>1e-8:raise ValueError('ASR check fails')
            case_count+=1
        final=group['results']['size2_d0025'];row=dict(system=group['job']['system'],name=group['job']['name'],variant=group['job']['run']['variant'],
            convergence_passed=group['final_numerical_checks_passed'],comparisons=group['comparisons'],minimum_frequency_THz=final['minimum_frequency_THz'],
            minimum_qpoint=final['minimum_qpoint_fractional'],modes_below_minus_0p1_THz=final['modes_below_minus_0p1_THz'],max_ASR_correction_eV_per_A2=final['max_ASR_correction_eV_per_A2'],
            max_force_eV_per_A=final['undisplaced_max_force_eV_per_A'],supercell_atoms=final['supercell_atoms'],source_sha256=sha(folder/'completed.json'))
        phonons[key]=row
        if not row['convergence_passed']:failed.append(key)
        if row['modes_below_minus_0p1_THz']:negative.append(key)
    ph_summary=dict(model_materials=len(phonons),cases=case_count,converged_model_materials=len(phonons)-len(failed),failed_convergence=failed,
        negative_mode_candidates=negative,results=phonons,
        scope='Stationary model geometries; no NAC; 64 sampled reciprocal points. Primary 320 cases, ten ASR/permutation iterations. A negative mode in a failed numerical case is a candidate requiring follow-up, not an established physical instability.',
        initial_ASR_failure_preserved='results/equilibrium_phonons_20261116',followup='results/equilibrium_phonon_convergence_followup_20261117',
        limitations='No matching independent DFT phonon comparison yet; no whole-Brillouin-zone, global-minimum or thermal stability proof.',
        audit='Every saved frequency/FC array hash and force-cache manifest hash checked; frequencies and ASR residual recomputed from arrays. Raw individual force files were not all replayed through the models.',
        protocol_sha256=sha(PH/'protocol.json'),completion_sha256=sha(PH/'completed.json'))
    dump(OUT/'equilibrium_phonons_summary.json',ph_summary)
    dynamics={};count=0;passed=0
    for key,folder,group in checked_results(MD):
        reference=None;cases={}
        for name,c in group['cases'].items():
            directory=folder/name
            for filename,digest in c['artifacts_sha256'].items():
                if sha(directory/filename)!=digest:raise ValueError('NVE artifact changed')
            with np.load(directory/'initial_state.npz') as z:initial={k:z[k].copy() for k in z.files}
            if reference is None:reference=initial
            else:
                for k,v in reference.items():np.testing.assert_array_equal(v,initial[k])
            with np.load(directory/'trajectory.npz') as z:
                energy=z['total_energy_eV_per_atom'];times=z['time_ps'];slope=np.polyfit(times,energy-energy[0],1)[0]
                np.testing.assert_allclose([np.ptp(energy),slope],[c['energy_range_eV_per_atom'],c['energy_linear_drift_eV_per_atom_per_ps']],atol=1e-12,rtol=0)
                if len(times)!=c['planned_steps']+1 or abs(times[-1]-2)>1e-12:raise ValueError('NVE did not cover registered 2 ps')
            cases[name]={k:c[k] for k in ['timestep_fs','energy_range_eV_per_atom','energy_linear_drift_eV_per_atom_per_ps','energy_error_RMS_eV_per_atom','passed','seconds','n_atoms']}
            count+=1;passed+=c['passed']
        dynamics[key]=dict(system=group['job']['system'],name=group['job']['name'],variant=group['job']['run']['variant'],
            selected_timestep_fs=group['selected_timestep_fs'],identical_initial_state_verified=True,cases=cases,source_sha256=sha(folder/'completed.json'))
    worst={}
    for dt in [.5,1.,2.]:
        records=[c for r in dynamics.values() for c in r['cases'].values() if c['timestep_fs']==dt]
        worst[str(dt)]=dict(max_energy_range_eV_per_atom=max(c['energy_range_eV_per_atom'] for c in records),
            max_absolute_drift_eV_per_atom_per_ps=max(abs(c['energy_linear_drift_eV_per_atom_per_ps']) for c in records))
    md_summary=dict(model_materials=len(dynamics),cases=count,passed_cases=passed,selected_timesteps_fs=sorted(set(r['selected_timestep_fs'] for r in dynamics.values())),worst_by_timestep=worst,results=dynamics,
        scope='2 ps fixed-cell NVE time-step diagnostic from identical coordinates/momenta, initial 1000 K using 3N-3 DOF. Not an equilibrated 1000 K ensemble or heating/cooling study.',
        audit='Every NVE artifact hash checked; common starting coordinates/momenta across dt verified exactly; energy range/drift and 2 ps duration independently recomputed.',
        protocol_sha256=sha(MD/'protocol.json'),completion_sha256=sha(MD/'completed.json'))
    dump(OUT/'md_timestep_summary.json',md_summary)
    plot(phonons,dynamics)
    print(json.dumps(dict(phonon_cases=case_count,phonon_converged=len(phonons)-len(failed),phonon_failed=len(failed),negative_candidates=negative,
        NVE_cases=count,NVE_passed=passed,worst_NVE=worst)))


def plot(phonons,dynamics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    systems=['SrMnO3','LaMnO3','CsPbI3_black','CsPbI3_delta']
    labels=['SrMnO3','LaMnO3','CsPbI3 (black)','CsPbI3 (delta control)']
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.4),layout='constrained')
    for i,(s,label) in enumerate(zip(systems,labels)):
        records=sorted((r for r in phonons.values() if r['system']==s),key=lambda r:r['name'])
        for j,r in enumerate(records):
            offset=(j-9.5)*.026;colour='#2166ac' if r['convergence_passed'] else '#d97706';marker='o' if r['convergence_passed'] else 'x'
            axes[0].scatter(i+offset,r['minimum_frequency_THz'],s=22,c=colour,marker=marker)
            if r['minimum_frequency_THz']<-.1:
                axes[0].annotate(r['name'].replace('_',' ')+'\nneeds convergence check',
                    xy=(i+offset,r['minimum_frequency_THz']),xytext=(i+offset+.3,r['minimum_frequency_THz']+.14),
                    fontsize=8,arrowprops=dict(arrowstyle='-',color=colour))
            pairs=r['comparisons'];size=pairs['size1_d005__size2_d005'];step=pairs['size2_d005__size2_d0025']
            ratio=max(size['max_THz']/.05,size['RMS_THz']/.01,step['max_THz']/.02,step['RMS_THz']/.005)
            axes[1].scatter(i+offset,ratio,s=22,c=colour,marker=marker)
    axes[0].axhline(-.1,color='.5',linestyle='--',linewidth=1);axes[0].set_ylabel('Lowest sampled frequency (THz)')
    axes[0].set_title('Relaxed structures: 64 sampled q points')
    axes[0].legend(handles=[Line2D([],[],marker='o',linestyle='',color='#2166ac',label='Convergence checks pass'),
                           Line2D([],[],marker='x',linestyle='',color='#d97706',label='Further checks needed')],loc='center left',fontsize=8)
    axes[1].axhline(1,color='.5',linestyle='--',linewidth=1);axes[1].set_yscale('log');axes[1].set_ylabel('Worst convergence error / threshold');axes[1].set_title('69 / 80 pass; 11 require follow-up')
    for ax in axes:ax.set_xticks(range(4),labels,rotation=18,ha='right');ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'equilibrium_phonon_checks.png',dpi=180);plt.close(fig)
    colours={'frozen_mace':'#333333','efs':'#2878b5','fusion':'#c83c3c','frozen_chgnet':'#208055'}
    names={'frozen_mace':'Frozen MACE','efs':'MACE E/F/S (3 seeds)','fusion':'Fusion (3 seeds)','frozen_chgnet':'Frozen CHGNet'}
    fig,axes=plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
    for ax,s,label in zip(axes,systems[:3],labels[:3]):
        for variant,colour in colours.items():
            values=[]
            for dt in [.5,1,2]:
                rows=[c['energy_range_eV_per_atom']*1000 for r in dynamics.values() if r['system']==s and r['variant']==variant for c in r['cases'].values() if c['timestep_fs']==dt]
                values.append(statistics.fmean(rows))
                ax.scatter([dt]*len(rows),rows,c=colour,s=12,alpha=.5)
            ax.plot([.5,1,2],values,'o-',color=colour,label=names[variant],markersize=3)
        ax.set_title(label);ax.set_xlabel('Time step (fs)');ax.set_xticks([.5,1,2]);ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('2 ps energy range (meV / atom)');axes[-1].legend(fontsize=7,loc='lower right')
    fig.savefig(OUT/'md_timestep_checks.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
