"""Scientific figures computed only from the frozen report evidence."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
out = root / 'figures'
out.mkdir(exist_ok=True)
ev = root / 'evidence/results'
def read(path): return json.loads((ev/path).read_text())
summary = read('bounded_evidence_20261116/summary.json')
oxides = read('bounded_evidence_20261116/external_oxides_summary.json')
attr = read('attribution_external_panel_20261117/summary.json')
hpo = read('auxiliary_search_snapshot_20261117/summary.json')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':11,'figure.facecolor':'white'})
colors=['#708499','#3D6685','#A4613C']
variants=['frozen_mace','efs','fusion']
labels=['Frozen MACE','E/F/S','Fusion']
fig,axs=plt.subplots(1,3,figsize=(8,2.65),layout='constrained')
series=[('Fixed-split test','Normalized E/F/S score', [summary['test'][v]['test_score'] for v in variants]),
        ('External CsPbI$_3$','Force MAE (eV / Angstrom)',[summary['external_cspbi3'][v]['distance_regime']['d_ge_2A']['metrics']['forces_eV_per_A'] for v in variants]),
        ('External LaMnO$_3$','Force MAE (eV / Angstrom)',[oxides['lamno3']['U-3p5_AFM']['metrics'][v]['forces_eV_per_A'] for v in variants])]
for ax,(title,yl,vals) in zip(axs,series):
    y=[v['mean'] for v in vals]; err=[v['sample_std'] or 0 for v in vals]
    ax.bar(range(3),y,color=colors,width=.6)
    ax.errorbar([1,2],y[1:],yerr=err[1:],fmt='none',color='black',capsize=4,elinewidth=1)
    ax.set_xticks(range(3),labels,rotation=18,ha='right'); ax.set_title(title);ax.set_ylabel(yl)
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True);ax.set_ylim(0,max(np.array(y)+err)*1.23)
fig.savefig(out/'prediction_comparison.png',dpi=240);plt.close(fig)

fig,ax=plt.subplots(figsize=(8,2.55),layout='constrained')
materials=['CsPbI3','LaMnO3','SrMnO3']; names=['CsPbI$_3$','LaMnO$_3$','SrMnO$_3$']
left=np.zeros(3)
for key,label,color in [('wins','Larger energy change','#3D6685'),('ties','Tie within tolerance','#BAC4CC'),('losses','Smaller energy change','#AF795A')]:
    count=np.array([attr['by_formula'][m]['top10_vs_nearest'][key] for m in materials])
    values=100*count/np.array([attr['by_formula'][m]['cases'] for m in materials])
    ax.barh(names,values,left=left,label=label,color=color,height=.56)
    for i,(val,n) in enumerate(zip(values,count)):
        if val>5: ax.text(left[i]+val/2,i,str(n),ha='center',va='center',color='white' if key!='ties' else '#111111',fontsize=11)
    left+=values
ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Share of structure-model combinations (%)')
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.2),ncol=3,frameon=False,fontsize=9)
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
fig.savefig(out/'attribution_nearest_control.png',dpi=240);plt.close(fig)

weights=[0,.001,.01,.1,1.]
fig,axs=plt.subplots(1,3,figsize=(8,2.75),sharey=True,layout='constrained')
for ax,variant,title in zip(axs,['magnetic','fusion','chgnet_efsm'],['Magnetic head','Full fusion','CHGNet E/F/S/M']):
    for lr,color,marker in [(1e-5,'#899AA9','o'),(1e-4,'#3D6685','s')]:
        vals=[next(row['validation_efs_score'] for row in hpo['candidate_rows'] if row['variant']==variant and row['learning_rate']==lr and row['magnetic_weight']==w) for w in weights]
        ax.plot(range(5),vals,marker=marker,ms=4,color=color,lw=1.3,label=f'LR {lr:.0e}')
    selected=hpo['selected'][variant]
    ax.scatter(weights.index(selected['magnetic_weight']),selected['validation_efs_score'],marker='*',s=100,color='#A4613C',zorder=5)
    ax.set_xticks(range(5),['0','.001','.01','.1','1']);ax.set_title(title);ax.set_xlabel('Magnetic loss weight')
    ax.grid(axis='y',alpha=.2);ax.set_ylim(.045,.070)
axs[0].set_ylabel('Validation E/F/S score');axs[0].legend(frameon=False,fontsize=9,loc='lower left')
fig.savefig(out/'auxiliary_weight_grid.png',dpi=240);plt.close(fig)
print(json.dumps({'figures':[p.name for p in out.glob('*.png')]}))
