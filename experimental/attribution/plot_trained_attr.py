"""Scientific figures for the fixed five-material-ID validation panel."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('results/interpretability_posttraining_pilot_20261116')
completed = json.loads((root/'completed.json').read_text())
models = ['pretrained','efs','fusion']
n = completed['samples']
data = {name:[json.loads((root/f'{name}_sample{i}.json').read_text()) for i in range(n)] for name in models}
analysis = dict(samples=n,max_relative_residual=completed['max_relative_residual'],
                max_channel_sum_error=completed['max_channel_sum_error'],by_model={},
                scope='Descriptive fixed validation panel; no independent material-physics claim')
fig,axes = plt.subplots(1,3,figsize=(15,4),layout='constrained')
for name in ['efs','fusion']:
    rows = [r for r in completed['comparisons'] if r['model']==name]
    axes[0].plot(range(n),[r['spearman_absolute'] for r in rows],marker='o',label=name)
axes[0].set(ylim=(.9,1.005),xlabel='Fixed validation case',ylabel='Spearman (absolute attribution)',title='Ranking vs pretrained MACE')
axes[0].legend();axes[0].grid(alpha=.2)
for index,name in enumerate(models):
    fidelity = [r['faithfulness']['rows'][0] for r in data[name]]
    ratios = [r['delta_top']/r['delta_random'] if r['delta_random'] else np.nan for r in fidelity]
    axes[1].scatter(np.full(n,index),ratios,alpha=.7)
    analysis['by_model'][name] = dict(top_exceeds_random_mean=sum(r['delta_top']>r['delta_random'] for r in fidelity),
        cases=n,median_top_to_random_mean=float(np.nanmedian(ratios)),
        all_integrals_pass=all(r['integral_pass'] for r in data[name]))
axes[1].axhline(1,color='grey',ls=':')
axes[1].set(xticks=range(3),xticklabels=models,ylabel='Top-10 / random mean response',title='Gate intervention (30 random draws)')
axes[1].grid(axis='y',alpha=.2)
shares = np.array([np.mean([np.array(r['channel_absolute_share']).flatten() for r in data[name]],axis=0) for name in models])
im = axes[2].imshow(shares,vmin=0,vmax=1,cmap='Blues',aspect='auto')
axes[2].set(yticks=range(3),yticklabels=models,xticks=range(8),
            xticklabels=[f'{layer}:{channel}' for layer in range(2) for channel in ['l0','l1','l2','l3']],
            title='Mean absolute share (5 cases)',xlabel='Layer : angular channel')
plt.setp(axes[2].get_xticklabels(),rotation=45,ha='right')
for i in range(3):
    for j in range(8):
        if shares[i,j]>.01:
            axes[2].text(j,i,f'{shares[i,j]:.0%}',ha='center',va='center',color='white' if shares[i,j]>.5 else 'black')
fig.colorbar(im,ax=axes[2],shrink=.7,label='Absolute attribution share')
fig.savefig(root/'comparison.png',dpi=180)
fig.savefig(root/'comparison.pdf')
(root/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
print(json.dumps(analysis,indent=2))
