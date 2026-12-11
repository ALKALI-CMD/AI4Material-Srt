"""Generate publication figures, tables, and audit from completed raw experiments."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ase.io import read

ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'results/validation';REPORT=ROOT/'report'
MODELS=['mace-mp','chgnet'];COLORS=['#2264A5','#BC4B35']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':300,
                     'pdf.fonttype':42,'ps.fonttype':42,'axes.titlepad':12})

def save(fig,name):
    fig.savefig(REPORT/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(REPORT/'figures'/f'{name}.png',bbox_inches='tight')
    plt.close(fig)


def main():
    (REPORT/'figures').mkdir(parents=True,exist_ok=True)
    datasets={m:[json.loads(p.read_text()) for p in sorted((DATA/m/'samples').glob('*.json'))] for m in MODELS}
    for m,ds in datasets.items():
        completed=json.loads((DATA/m/'completed.json').read_text())
        assert len(ds)==completed['expected']==120,(m,len(ds))
        assert len({d['meta']['id'] for d in ds})==120
        assert len(list((DATA/m).glob('size_n*.json')))==5
        assert len(list((DATA/m).glob('symmetry_*.json')))==4
        assert len(list((DATA/m).glob('convergence_*.json')))==2
        assert sum('faithfulness' in d for d in ds)==12
        assert all(len(d['faithfulness'])==3 and all(len(r['random'])==30 for r in d['faithfulness']) for d in ds if 'faithfulness' in d)
        assert all(np.isfinite(d['result']['attribution']).all() for d in ds)
    summary={};rows=[]
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    for index,m in enumerate(MODELS):
        ds=datasets[m];res=np.array([d['result']['relative_residual'] for d in ds])
        points=np.array([d['points'] for d in ds]);channel=[d['channels']['edge_sum_max_error'] for d in ds if 'channels' in d]
        sym=[r for p in (DATA/m).glob('symmetry_*.json') for r in json.loads(p.read_text())['rows']]
        faithful=[d for d in ds if 'faithfulness' in d]
        summary[m]=dict(n=len(ds),residual_median=float(np.median(res)),residual_max=float(max(res)),
                        tolerance_pass=int(sum(res<=.001)),points_max=int(max(points)),
                        channel_sum_max=float(max(channel)) if channel else None,
                        symmetry_energy_max=max(r['energy_error'] for r in sym),
                        symmetry_attr_max=max(r['attribution_max_error'] for r in sym),
                        symmetry_complete=all(r['n_common']==r['n_base'] for r in sym),faithfulness_cases=len(faithful))
        axs[0].plot(np.arange(1,len(res)+1),np.sort(res),'o',markersize=3,color=COLORS[index],label=m)
        convergence=[json.loads(p.read_text()) for p in sorted((DATA/m).glob('convergence_*.json'))]
        for j,c in enumerate(convergence):
            axs[1].loglog([r['points'] for r in c['rows']],[max(r['relative_residual'],1e-12) for r in c['rows']],
                         marker='o',color=COLORS[index],linestyle=['-','--'][j],label=f'{m}, {c["meta"]["angle"]} deg')
        rows.append(f"{m} & {len(ds)} & {np.median(res):.2e} & {max(res):.2e} & {sum(res<=.001)}/120 & {max(points)} " + chr(92)*2)
    axs[0].set_yscale('log');axs[0].axhline(.001,color='#777777',ls='--',lw=1)
    axs[0].set(xlabel='Structure rank (sorted within model)',ylabel='Relative completeness residual',title='(a) Expanded structure matrix')
    axs[1].set(xlabel='Integration points',ylabel='Relative completeness residual',title='(b) Integral convergence')
    for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.18)
    fig.tight_layout();save(fig,'completeness')
    (REPORT/'metrics.tex').write_text('\\begin{tabular}{lrrrrr}\\toprule\n模型 & 构型数 & 残差中位数 & 残差最大值 & 达到数值目标 & 最大积分点' + chr(92)*2 + '\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n')
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    rng=np.random.default_rng(1234)
    for index,m in enumerate(MODELS):
        cases=[d for d in datasets[m] if 'faithfulness' in d]
        ks=[5,10,20]
        for name,color in [('top',COLORS[index]),('random','#777777'),('distance','#568C57'),('norm','#9C74B2')]:
            if name=='norm' and m!='mace-mp':continue
            values=np.array([[np.mean(r['random']) if name=='random' else r[name] for r in d['faithfulness']] for d in cases])
            draws=np.mean(values[rng.integers(0,len(values),(4000,len(values)))],axis=1)
            mean=values.mean(axis=0);lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
            axs[index].plot(ks,mean,'o-',color=color,label=name)
            axs[index].fill_between(ks,lo,hi,color=color,alpha=.12)
        axs[index].set(xlabel='Number of gated pairs',ylabel='Absolute total-energy change / eV',title=f'({chr(97+index)}) {m}')
        axs[index].legend(fontsize=8);axs[index].grid(alpha=.18)
        diffs=np.array([d['faithfulness'][1]['top']-np.mean(d['faithfulness'][1]['random']) for d in cases])
        summary[m]['top_random_positive_k10']=int(sum(diffs>0))
        summary[m]['top_random_mean_difference_k10']=float(diffs.mean())
    fig.tight_layout();save(fig,'faithfulness')
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    for i,m in enumerate(MODELS):
        for strain,ls in [(-.02,'--'),(0,'-'),(.02,':')]:
            ds=[d for d in datasets[m] if d['meta']['state']=='perfect' and d['meta']['seed'] is None and d['meta']['strain']==strain]
            ds=sorted(ds,key=lambda d:d['meta']['angle'])
            energy=np.array([d['result']['energy_full'] for d in ds]);energy=(energy-energy[0])/8
            axs[i].plot([d['meta']['angle'] for d in ds],energy,'o',ls=ls,color=COLORS[i],label=f'strain {strain:+.0%}')
        axs[i].set(xlabel='Constructed tilt angle / deg',ylabel='Energy change per formula unit / eV',title=f'({chr(97+i)}) {m}')
        axs[i].legend(fontsize=8);axs[i].grid(alpha=.18)
    fig.tight_layout();save(fig,'energy_surface')
    channels=[d for d in datasets['mace-mp'] if 'channels' in d]
    fractions=[]
    for d in channels:
        a=np.array(d['channels']['attribution']);magnitudes=np.abs(a).sum(axis=0)
        fractions.append(magnitudes/magnitudes.sum())
    fractions=np.array(fractions)
    fig,ax=plt.subplots(figsize=(7.5,3.5))
    im=ax.imshow(fractions.mean(axis=0),cmap='Blues',vmin=0,vmax=max(.1,fractions.mean(axis=0).max()),aspect='auto')
    ax.set_xticks(range(4),['l=0','l=1','l=2','l=3']);ax.set_yticks(range(2),['Layer 0','Layer 1'])
    for layer in range(2):
        for l in range(4):ax.text(l,layer,f'{100*fractions[:,layer,l].mean():.1f}%',ha='center',va='center',color='black')
    ax.set_title('Mean share of absolute channel attribution (12 structures)')
    fig.colorbar(im,ax=ax,label='Normalized absolute attribution');fig.tight_layout();save(fig,'channels')
    fig,ax=plt.subplots(figsize=(7.5,3.8))
    for i,m in enumerate(MODELS):
        size=[json.loads((DATA/m/f'size_n{n}.json').read_text()) for n in [2,3,4,5,6]]
        ax.plot([r['atoms_vacancy'] for r in size],[r['unrelaxed_reference_energy'] for r in size], 'o-',color=COLORS[i],label=m)
    ax.set(xlabel='Atoms in vacancy supercell',ylabel='Unrelaxed vacancy + model I2 reference / eV',title='Finite-size comparison at fixed geometry')
    ax.grid(alpha=.18);ax.legend();fig.tight_layout();save(fig,'size')
    from scipy.stats import spearmanr
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    stability={}
    for index,m in enumerate(MODELS):
        def key_map(d):
            return {(k[0],k[1],tuple(k[2])):v for k,v in zip(d['result']['keys'],d['result']['attribution'])}
        bases={(d['meta']['angle'],d['meta']['strain'],d['meta']['state']):d for d in datasets[m] if d['meta']['seed'] is None}
        rho=[];jaccard=[];overlap=[]
        for d in datasets[m]:
            if d['meta']['seed'] is None:continue
            b=bases[(d['meta']['angle'],d['meta']['strain'],d['meta']['state'])]
            bm,dm=key_map(b),key_map(d);common=sorted(set(bm)&set(dm))
            x=np.array([bm[k] for k in common]);y=np.array([dm[k] for k in common])
            rho.append(float(spearmanr(x,y).statistic))
            topx=set(np.argsort(-abs(x))[:10]);topy=set(np.argsort(-abs(y))[:10])
            jaccard.append(len(topx&topy)/len(topx|topy));overlap.append(len(common)/len(bm))
        stability[m]=dict(n_comparisons=len(rho),rho_median=float(np.median(rho)),rho_min=float(min(rho)),
                          jaccard_median=float(np.median(jaccard)),key_overlap_min=float(min(overlap)))
        for ax,values in zip(axs,[rho,jaccard]):
            parts=ax.violinplot(values,positions=[index+1],showmedians=True)
            for body in parts['bodies']:body.set_facecolor(COLORS[index]);body.set_alpha(.3)
            offsets=np.random.default_rng(91).uniform(-.08,.08,len(values))
            ax.scatter(index+1+offsets,values,s=9,c=COLORS[index],alpha=.55)
    for ax in axs:ax.set_xticks([1,2],MODELS);ax.grid(axis='y',alpha=.18)
    axs[0].set(ylabel='Signed attribution Spearman',title='(a) Paired position perturbations')
    axs[1].set(ylabel='Top-10 Jaccard',title='(b) Ranking-set overlap')
    fig.tight_layout();save(fig,'stability')
    # Periodic bond endpoints from canonical lattice image, not nearest-image guessing.
    name='a08_s+00_r17_vacancy';d=next(x for x in datasets['mace-mp'] if x['meta']['id']==name)
    atoms=read(DATA/'mace-mp/samples'/f'{name}.extxyz');a=np.array(d['result']['attribution']);order=np.argsort(-np.abs(a))[:20]
    fig=plt.figure(figsize=(8,5));ax=fig.add_subplot(111,projection='3d')
    cmap={'Cs':'#A3A4AA','Pb':'#546D8A','I':'#CD9B64'}
    for symbol in ['Cs','Pb','I']:
        pos=atoms.positions[np.array(atoms.get_chemical_symbols())==symbol]
        ax.scatter(*pos.T,s={'Cs':50,'Pb':70,'I':25}[symbol],c=cmap[symbol],label=symbol,alpha=.8,edgecolor='white',linewidth=.3)
    for p in order:
        i,j,shift=d['result']['keys'][p];pos=np.array([atoms.positions[i],atoms.positions[j]+np.array(shift)@atoms.cell.array])
        ax.plot(*pos.T,color='#B23B43',lw=1+2*abs(a[p])/max(abs(a)),alpha=.8)
    ax.set(xlabel='x / Å',ylabel='y / Å',zlabel='z / Å');ax.set_box_aspect((1,1,1));ax.view_init(elev=24,azim=35)
    ax.legend(loc='upper left',fontsize=8);ax.set_title('MACE: top 20 gated pairs in a perturbed vacancy structure')
    save(fig,'structure')
    dump={ 'stability':stability,'summary':summary,'bootstrap_seed':1234,'bootstrap_draws':4000,'bootstrap_scope':'descriptive structure-resampling interval of the fixed 12-case panel; not a population confidence claim'}
    (REPORT/'summary.json').write_text(json.dumps(dump,indent=2)+'\n')
    text=[]
    for m,s in summary.items():
        text.append(f"{m} 的 120 个结构中，{s['tolerance_pass']} 个达到预设积分目标；"
                    f"几何变换的最大能量差为 {s['symmetry_energy_max']:.3g} eV，"
                    f"最大逐边归因差为 {s['symmetry_attr_max']:.3g} eV。"
                    f"在 k=10 的 12 个对照案例中，{s['top_random_positive_k10']} 个的 top-k 响应大于随机均值，"
                    f"平均差为 {s['top_random_mean_difference_k10']:.4f} eV。")
    text.append(f"MACE 分层通道归因与整边归因的最大逐边加和差为 {summary['mace-mp']['channel_sum_max']:.3g} eV。")
    (REPORT/'findings.tex').write_text('\n\n'.join(text)+'\n')
    audit=dict(sample_files=240,expected=240,all_residuals_under_target=all(s['tolerance_pass']==120 for s in summary.values()),
               periodic_symmetry_alignment_complete=all(s['symmetry_complete'] for s in summary.values()),
               layer_channel_sum_error=summary['mace-mp']['channel_sum_max'])
    (REPORT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(dump,indent=2))

if __name__=='__main__':main()
