"""Exploratory post-hoc truncation analysis; never changes the original verdict."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/lamno3_softmode_energy_20261118'
result=json.loads((BASE/'completed.json').read_text())
protocol=json.loads((BASE/'protocol.json').read_text())
before=hashlib.sha256((BASE/'completed.json').read_bytes()).hexdigest()
analysis={}
fig,axes=plt.subplots(1,2,figsize=(9,3.7),constrained_layout=True)
for ax,(name,mode) in zip(axes,result['comparisons'].items()):
    rows={r['amplitude_A']:r for r in mode['curvatures']}
    extrapolated=[]
    for h in [.001,.002]:
        small,large=rows[h/2],rows[h]
        for field in ['energy_curvature_eV_per_A2','force_curvature_eV_per_A2']:
            extrapolated.append(dict(coarse_amplitude_A=h,estimator=field,
                                     zero_amplitude_curvature_eV_per_A2=(4*small[field]-large[field])/3))
    # For E(Q)=E0 + a Q + k Q^2/2 + b Q^4 + ...,
    # k_E(h)=k+2 b h^2+..., k_F(h)=k+4 b h^2+... .
    quartic=[dict(amplitude_A=h,b_eV_per_A4=(rows[h]['force_curvature_eV_per_A2']-rows[h]['energy_curvature_eV_per_A2'])/(2*h*h))
             for h in [.0005,.001,.002]]
    for field,label,color in [('energy_curvature_eV_per_A2','Energy central difference','#315e81'),
                              ('force_curvature_eV_per_A2','Projected force derivative','#65a6a1')]:
        ax.plot([h*h*1e6 for h in [.0005,.001,.002]],[rows[h][field] for h in [.0005,.001,.002]],'o-',label=label,color=color)
    target=protocol['modes'][name]['predicted_curvature_eV_per_A2']
    ax.axhline(target,ls='--',color='#bd6b4c',label='Saved harmonic prediction')
    ax.set_title(name.replace('_',' '));ax.set_xlabel('Squared amplitude ($10^{-6}$ Å²)');ax.set_ylabel('Curvature (eV / Å²)');ax.grid(alpha=.15)
    ax.ticklabel_format(useOffset=False,axis='y')
    values=[r['zero_amplitude_curvature_eV_per_A2'] for r in extrapolated]
    analysis[name]=dict(richardson=extrapolated,quartic_coefficients=quartic,
                        extrapolated_curvature_range=[min(values),max(values)],
                        harmonic_prediction=target,maximum_relative_disagreement=max(abs(v-target) for v in values)/abs(target))
axes[0].legend(fontsize=7)
fig.savefig(BASE/'curvature_scaling.png',dpi=220);plt.close(fig)
proof=dict(source_completion_sha256=before,source_curve_sha256=hashlib.sha256((BASE/'energy_curve.json').read_bytes()).hexdigest(),
           original_acceptance_passed=result['passed'],analysis=analysis,
           formula='Richardson k0=[4 k(h/2)-k(h)]/3 cancels O(h^2). b=(kF-kE)/(2h^2) assumes a smooth local expansion E=E0+aQ+kQ^2/2+bQ^4+... .',
           scope='Post-hoc interpretation using already observed amplitudes, not a new independent validation or a replacement for the failed original three-amplitude criterion. No thermal free energy, physical barrier, or DFT claim.',
           figure_sha256=hashlib.sha256((BASE/'curvature_scaling.png').read_bytes()).hexdigest())
with (BASE/'posthoc_anharmonicity.json').open('x') as stream:json.dump(proof,stream,indent=2)
assert hashlib.sha256((BASE/'completed.json').read_bytes()).hexdigest()==before
print(json.dumps(proof))
