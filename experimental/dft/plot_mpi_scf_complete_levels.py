"""Compare every layout and repeat at two fully audited SCF thresholds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.font_manager import FontProperties

LAYOUTS=[(1,1),(2,1),(2,2),(4,2)]
LEVELS=['original','strict14']
FIELDS=['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']


def main(audit_path,archive,out):
    a=json.loads(audit_path.read_text())
    assert a['registered_cases']==24 and a['registered_comparisons']==276
    with zipfile.ZipFile(archive) as z:
        capture=json.loads(z.read('capture.json'))
        protocol_raw=z.read('results/qe_mpi_scf_sensitivity_20261119/protocol.json')
    assert hashlib.sha256(protocol_raw).hexdigest()==a['protocol_sha256']
    protocol=json.loads(protocol_raw);meta={c['name']:c for c in protocol['cases']}
    required={c['name'] for c in protocol['cases'] if c['level'] in LEVELS}
    assert len(required)==16 and all(a['cases'].get(n,{}).get('state')=='independently_replayed' for n in required)
    ratios=np.zeros((2,3,4,4));counts={}
    for k,level in enumerate(LEVELS):
        rows=[r for r in a['comparisons'] if r['same_threshold'] and meta[r['left']]['level']==level]
        assert len(rows)==28 and all(r['available'] for r in rows)
        counts[level]={}
        for field_ix,field in enumerate(FIELDS):
            for i,li in enumerate(LAYOUTS):
                for j,lj in enumerate(LAYOUTS):
                    selected=[r for r in rows if {
                        (meta[r['left']]['MPI_ranks'],meta[r['left']]['pools']),
                        (meta[r['right']]['MPI_ranks'],meta[r['right']]['pools'])}=={li,lj}]
                    assert len(selected)==(1 if i==j else 4)
                    ratios[k,field_ix,i,j]=max(r['differences'][field] for r in selected)/1e-7
            same=[r for r in rows if r['same_layout']];cross=[r for r in rows if not r['same_layout']]
            counts[level][field]={'repeat_passed':sum(r['differences'][field]<=1e-7 for r in same),
                                  'repeat_total':4,'cross_passed':sum(r['differences'][field]<=1e-7 for r in cross),
                                  'cross_total':24,'cross_min':min(r['differences'][field] for r in cross),
                                  'cross_max':max(r['differences'][field] for r in cross)}
    assert np.isfinite(ratios).all() and (ratios>=0).all()
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(15.2,10.2))
    fig.subplots_adjust(left=.15,right=.88,top=.79,bottom=.22,hspace=.66,wspace=.28)
    labels=['1 / 1','2 / 1','2 / 2','4 / 2']
    titles=['总能量差 / 原容差','最大力分量差 / 原容差','最大应力分量差 / 原容差']
    cmap=matplotlib.colormaps['RdBu_r'].copy();cmap.set_bad('#edf0f3')
    norm=TwoSlopeNorm(vmin=-3,vcenter=0,vmax=3.5)
    for k,level in enumerate(LEVELS):
        for m,field in enumerate(FIELDS):
            ax=axes[k,m];values=ratios[k,m]
            log=np.ma.masked_all((4,4));positive=values>0;log[positive]=np.log10(values[positive])
            im=ax.imshow(log,cmap=cmap,norm=norm)
            ax.set_xticks(range(4),labels);ax.set_yticks(range(4),labels)
            ax.set_xticks(np.arange(-.5,4),minor=True);ax.set_yticks(np.arange(-.5,4),minor=True)
            ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='both',length=0)
            for spine in ax.spines.values():spine.set_visible(False)
            if k==0:ax.set_title(titles[m],fontsize=13,pad=14)
            for i in range(4):
                for j in range(4):
                    value=values[i,j];dark=value>0 and abs(np.log10(value))>1.8
                    if value==0:label='0'
                    elif value>=1000:label=f'{value/1000:.2g}k'
                    elif value<.001:label=f'{value:.0e}'.replace('e-0','e-')
                    elif value<1:label=f'{value:.2g}'.removeprefix('0')
                    else:label=f'{value:.3g}'
                    ax.text(j,i,label,ha='center',va='center',fontsize=11,
                            color='white' if dark else '#23313b')
            c=counts[level][field]
            ax.text(.5,-.20,f"重复通过 {c['repeat_passed']}/4；跨布局通过 {c['cross_passed']}/24",
                    ha='center',va='top',transform=ax.transAxes,fontsize=10.5)
        pos=axes[k,0].get_position()
        fig.text(.025,pos.y0+pos.height*.5,r'$10^{-10}$ Ry' if k==0 else r'$10^{-14}$ Ry',fontsize=15,va='center')
    cax=fig.add_axes([.91,.30,.015,.43]);bar=fig.colorbar(im,cax=cax)
    bar.set_ticks([-3,-2,-1,0,1,2,3],labels=['0.001','0.01','0.1','1','10','100','1000'])
    bar.ax.axhline(0,color='black',lw=1);bar.ax.set_ylabel('差值 / 原容差',fontsize=12)
    fig.text(.06,.955,'SCF 阈值加严后的完整四布局复核',fontsize=22,weight='bold')
    fig.text(.06,.905,r'$\mathrm{CsPbI_3}$ 五原子畸变胞；每档四布局 × 两次独立启动，共 16 份原始输出。',fontsize=13,color='#53616c')
    fig.text(.06,.86,'坐标为 MPI 进程 / k 点池。非对角格取两布局之间四项比较的最大值；对角格为同布局的重复差。',fontsize=11.5,color='#53616c')
    fig.text(.06,.14,r'格内大于 1 即未通过；k 表示千倍。原容差分别为 $10^{-7}$ eV、$10^{-7}$ eV/Å、$10^{-7}$ GPa；灰格为零差。',fontsize=11.5,color='#53616c')
    fig.text(.06,.095,'每档 24 项跨布局比较来自四布局的两次重复，并非 24 个独立材料样本；不据此判断物理准确度。',fontsize=11.5,color='#53616c')
    when=datetime.datetime.fromisoformat(capture['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    fig.text(.06,.05,f'快照：{when:%Y-%m-%d %H:%M:%S} JST。全部 24 案例、276 配对与原三材料研究保留；更严格一档另行复核。',fontsize=11,color='#53616c')
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'complete_layout_thresholds.pdf');fig.savefig(out/'complete_layout_thresholds.png',dpi=180);plt.close(fig)
    result=dict(audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                capture_utc=capture['at_utc'],levels=LEVELS,fields=FIELDS,layouts=LAYOUTS,ratios_to_original_limit=ratios.tolist(),counts=counts,
                rule='Off-diagonal maximum across four repeat combinations; diagonal difference of two same-layout repeats.',
                selected_cases=16,selected_comparisons=56,scope='Two completed SCF thresholds, not the entire three-threshold study or physical accuracy.')
    (out/'plot_data.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'counts':counts,'figure':str(out/'complete_layout_thresholds.pdf')}))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('audit',type=Path);ap.add_argument('archive',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args();main(args.audit,args.archive,args.output)
