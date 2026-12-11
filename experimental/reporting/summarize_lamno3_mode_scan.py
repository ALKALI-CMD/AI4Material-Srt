"""Independent replay of direct-mode raw E/F records and a scientific figure."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/lamno3_softmode_energy_20261118'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protocol=read(BASE/'protocol.json');result=read(BASE/'completed.json');curve=read(BASE/'energy_curve.json')
assert sha(BASE/'protocol.json')==result['protocol_sha256']
assert sha(BASE/'force_samples.npz')==result['force_samples_sha256']
assert sha(BASE/'energy_curve.json')==result['energy_curve_sha256']
assert sha(BASE/'directions.npz')==protocol['directions_sha256']
proof={}; group={}
with np.load(BASE/'force_samples.npz') as forces, np.load(BASE/'directions.npz') as patterns:
    for mode in protocol['modes']:
        direction=patterns[mode]
        rows={r['Q_A']:r for r in curve['rows'] if r['mode']==mode}
        assert len(rows)==16 and set(rows)=={s*h for s in [-1,1] for h in protocol['amplitudes_A']}
        for q,row in rows.items():
            raw=forces[mode+'_'+str(q)]
            assert raw.shape==direction.shape and np.isfinite(raw).all()
            np.testing.assert_allclose(np.sum(raw*direction),row['projected_force_eV_per_A'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(row['energy_eV']-curve['baseline_energy_eV'],row['delta_energy_eV'],atol=1e-12,rtol=0)
        checks=[]
        for old in result['comparisons'][mode]['curvatures']:
            h=old['amplitude_A'];plus,minus=rows[h],rows[-h]
            ke=(plus['energy_eV']+minus['energy_eV']-2*curve['baseline_energy_eV'])/h**2
            kf=-(plus['projected_force_eV_per_A']-minus['projected_force_eV_per_A'])/(2*h)
            target=protocol['modes'][mode]['predicted_curvature_eV_per_A2']
            tol=max(.001,.01*abs(target))
            passed=abs(ke-target)<=tol and abs(kf-target)<=tol
            np.testing.assert_allclose([ke,kf],[old['energy_curvature_eV_per_A2'],old['force_curvature_eV_per_A2']],atol=1e-12,rtol=0)
            assert passed==old['matches_harmonic_prediction']
            checks.append(dict(amplitude_A=h,energy_curvature=ke,force_curvature=kf,
                               energy_relative_error=abs(ke-target)/abs(target),force_relative_error=abs(kf-target)/abs(target),matches=passed))
        smallest=min(rows.values(),key=lambda r:r['delta_energy_eV'])
        proof[mode]=dict(curvature_replay=checks,passed=result['comparisons'][mode]['passed'],
                        minimum_sampled_Q_A=smallest['Q_A'],minimum_sampled_delta_eV=smallest['delta_energy_eV'],
                        minimum_sampled_delta_meV_per_atom=1000*smallest['delta_energy_eV']/curve['atoms'])
        group[mode]=rows
fig,axes=plt.subplots(1,3,figsize=(12,3.6),constrained_layout=True)
for ax,mode,limit,title in zip(axes,['soft','soft','positive_control'],[.08,.02,.08],
        ['Soft mode: full scan','Soft mode: local energy lowering','Positive-frequency control']):
    rows=group[mode]
    qs=np.array(sorted([0.]+[q for q in rows if abs(q)<=limit]))
    es=np.array([0. if q==0 else rows[q]['delta_energy_eV'] for q in qs])*1000/curve['atoms']
    ax.plot(qs,es,'o-',color='#315e81',ms=4,label='Direct model energy')
    x=np.linspace(-limit,limit,301)
    k=protocol['modes'][mode]['predicted_curvature_eV_per_A2']
    g=result['comparisons'][mode]['baseline_projected_force_eV_per_A']
    ax.plot(x,(.5*k*x*x-g*x)*1000/curve['atoms'],'--',color='#bd6b4c',label='Saved harmonic curvature')
    ax.axhline(0,color='black',lw=.5);ax.set_title(title,fontsize=10)
    ax.set_xlabel('Max atomic displacement Q (Å)');ax.set_ylabel('ΔE (meV / atom)')
    ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2));ax.grid(alpha=.15)
axes[0].legend(fontsize=8)
fig.savefig(BASE/'mode_energy_scan.png',dpi=220);plt.close(fig)
audit=dict(completion_sha256=sha(BASE/'completed.json'),proof=proof,figure_sha256=sha(BASE/'mode_energy_scan.png'),
           scope='Raw energy differences, projected forces and reported curvatures replayed. No fresh model inference. Full original acceptance remains false; the 0.002 A soft-mode force curvature exceeds the fixed 1 percent limit. Sampled minimum is not a relaxed minimum or a physical barrier.')
(BASE/'independent_curve_audit.json').write_text(json.dumps(audit,indent=2))
files=[BASE/n for n in ['protocol.json','completed.json','energy_curve.json','directions.npz','force_samples.npz',
                        'independent_curve_audit.json','mode_energy_scan.png','launch.json']]
files += [ROOT/'experimental/.original'/n for n in ['validate_lamno3_softmode_energy.py','phonon_mode_direction.py','test_phonon_mode_direction.py','summarize_lamno3_mode_scan.py']]
manifest={str(p.relative_to(ROOT)):sha(p) for p in files}
with zipfile.ZipFile(BASE/'mode_scan_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
    for path in files:z.write(path,str(path.relative_to(ROOT)))
    z.writestr('manifest.json',json.dumps(manifest,indent=2))
print(json.dumps(dict(archive_sha256=sha(BASE/'mode_scan_evidence.zip'),proof=proof)))
