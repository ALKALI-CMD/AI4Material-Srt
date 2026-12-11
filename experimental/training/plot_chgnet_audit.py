"""Plot the audited five convergence comparisons without treating seeds as independent weights."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
OUT = ROOT/'results/solver_phonon_review_20261117T155436Z'
audit = json.loads((OUT/'audit.json').read_text())['chgnet']
protocol_path = ROOT/'results/chgnet_large_cell_float64_20261117/protocol.json'
assert hashlib.sha256(protocol_path.read_bytes()).hexdigest() == audit['protocol_sha256']
protocol = json.loads(protocol_path.read_text())
labels = ['3³ → 4³\nh = 0.00015625 Å', '4³ → 5³\nh = 0.00015625 Å',
          '4³ → 5³\nh = 0.0003125 Å', 'h → h/2\n4³ cell', 'h → h/2\n5³ cell']
fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, constrained_layout=True)
x = np.arange(5)
for ax, field, label in zip(axes, ['max_THz', 'RMS_THz'], ['Maximum frequency difference (THz)', 'RMS frequency difference (THz)']):
    for i, job in enumerate(audit['jobs']):
        rows = job['comparisons']
        ax.bar(x+(i-.5)*.32, [r[field] for r in rows], width=.32,
               label=['Frozen CHGNet', 'Seed 17: retained initialization'][i], color=['#315e81','#65a6a1'][i])
    limits = [protocol['thresholds'][r['kind']+'_'+field] for r in audit['jobs'][0]['comparisons']]
    ax.scatter(x, limits, marker='_', s=450, c='#b05b43', linewidths=2, label='Registered limit', zorder=5)
    ax.set_yscale('log'); ax.set_ylabel(label); ax.grid(axis='y', alpha=.15)
    ax.set_ylim(1e-6 if field == 'RMS_THz' else 1e-5, .12 if field == 'max_THz' else .03)
axes[0].set_title('SrMnO3 CHGNet: convergence with float64 forces')
axes[0].legend(loc='upper right', fontsize=8, ncol=3)
axes[1].set_xticks(x, labels, fontsize=8)
fig.savefig(OUT/'chgnet_convergence.png', dpi=200)
plt.close(fig)
proof = dict(audit_sha256=hashlib.sha256((OUT/'audit.json').read_bytes()).hexdigest(),
             protocol_sha256=audit['protocol_sha256'],
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             image_sha256=hashlib.sha256((OUT/'chgnet_convergence.png').read_bytes()).hexdigest())
(OUT/'chgnet_convergence.figure.json').write_text(json.dumps(proof, indent=2))
print(json.dumps(proof))
