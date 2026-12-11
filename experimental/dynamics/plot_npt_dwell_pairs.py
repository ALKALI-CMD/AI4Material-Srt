"""Plot frozen paired dwell diagnostics without selecting favorable stages."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json,sys,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

source=Path(sys.argv[1]);out=source.with_suffix('.png')
data=json.loads(source.read_text());rows=data['pairs']
fig,ax=plt.subplots(figsize=(6.8,4.8),layout='constrained')
colors={'frozen_mace':'#3D6685','frozen_chgnet':'#A4613C','efs_seed17':'#668369'}
plotted=[]
for name,color in colors.items():
    selected=[r for r in rows if '__'+name+'__' in r['job']]
    x=[];y=[]
    for row in selected:
        m=row['metrics']['mean_rotation_magnitude_degrees']
        a,b=m['short'].get('effective_samples'),m['long'].get('effective_samples')
        if a is None or b is None:continue
        x.append(a);y.append(b);plotted.append((a,b))
    ax.scatter(x,y,color=color,label=name,s=48,alpha=.85)
limit=max([20]+[v for pair in plotted for v in pair])*1.1
ax.plot([0,limit],[0,limit],color='#777777',ls='--',lw=1,label='Equal effective samples')
ax.axhline(20,color='#999999',ls=':',lw=1);ax.axvline(20,color='#999999',ls=':',lw=1)
ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='Rotation effective samples at 5 ps dwell',ylabel='Rotation effective samples at 10 ps dwell',title='CsPbI3 matched dwell diagnostics')
ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=9)
fig.savefig(out,dpi=220);plt.close(fig)
manifest=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),figure_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),pairs=len(rows),plotted_pairs=len(plotted),scope='Partial paired panel. Dashed diagonal compares effective samples; dotted lines mark 20-sample criterion. Other sampling and topology checks remain required. Shared trajectories and temperatures are not independent repetitions.')
out.with_suffix('.figure.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(dict(figure=str(out),**manifest)))
