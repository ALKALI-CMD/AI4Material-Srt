"""One matched layout pair at two thresholds, with original failure visible."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import datetime
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'releases/mpi_scf_sensitivity_20261119/first_strict_pair_independently_verified.json'
OUT=ROOT/'report/output/figures/mpi_scf_sensitivity_20261119'


def main():
    r=json.loads(SOURCE.read_text());rows=[]
    archive=ROOT/'artifacts/physical-study-20261117/qe_mpi_scf_first_strict_pair_20261119.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='60b6c84eeb7d2ae8f5c3e2abc8ab834106916324edeeec80706ba19bd4c777fa'
    with zipfile.ZipFile(archive) as z:capture=json.loads(z.read('capture.json'))
    when=datetime.datetime.fromisoformat(capture['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    for level in ['original','strict14']:
        q=next(x for x in r['comparisons'] if x['left']==level+'__r1_p1_repeat1' and x['right']==level+'__r2_p1_repeat1')
        assert q['available'] and q['passed'] is False
        rows.append(q['differences'])
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':12,'axes.unicode_minus':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(12.8,7.2))
    fig.subplots_adjust(left=.08,right=.96,bottom=.31,top=.74,wspace=.38)
    specs=[('energy_total_eV','总能量差','eV'),('forces_eV_per_A','最大力分量差','eV/Å'),('stress_tension_positive_GPa','最大应力分量差','GPa')]
    for ax,(key,title,unit) in zip(axes,specs):
        values=[row[key] for row in rows];ratios=[v/1e-7 for v in values]
        ax.bar([0,1],ratios,width=.57,color=['#8da2b5','#397d67'])
        ax.set_yscale('log');ax.set_ylim(.003,10000)
        ax.axhline(1,color='#a3403d',ls='--',lw=1.4)
        ax.set_xticks([0,1],[r'$10^{-10}$ Ry',r'$10^{-14}$ Ry'])
        ax.set_title(title,pad=14,fontsize=14)
        ax.set_xlabel('SCF 收敛阈值',labelpad=10)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e3e8ec',lw=.6)
        ax.spines[['top','right']].set_visible(False)
        for i,(v,ratio) in enumerate(zip(values,ratios)):
            ax.text(i,ratio*1.5,f'{v:.3g}\n{unit}',ha='center',va='bottom',fontsize=10.5)
    axes[0].set_ylabel('配置差值 / 原容差')
    fig.text(.06,.93,'更严格的 SCF 缩小了首组并行差异，尚未通过原容差',fontsize=20,weight='bold')
    fig.text(.06,.865,r'$\mathrm{CsPbI_3}$ 五原子畸变胞；同为 k2、40/320 Ry、固定 FFTW，每个 MPI 进程 1 线程。',fontsize=12,color='#53616c')
    fig.text(.06,.807,'每个柱比较同档阈值的 (1 进程，1 池) 与 (2 进程，1 池)；均为各配置首次独立启动。',fontsize=11,color='#53616c')
    reduction_F=rows[0]['forces_eV_per_A']/rows[1]['forces_eV_per_A']
    reduction_S=rows[0]['stress_tension_positive_GPa']/rows[1]['stress_tension_positive_GPa']
    fig.text(.06,.20,f'最大力差缩小 {reduction_F:.1f} 倍，应力差缩小 {reduction_S:.1f} 倍；新差值仍为原容差的 3.75 倍和 92.0 倍。',fontsize=12)
    fig.text(.06,.145,r'红虚线为原容差；三项容差分别为 $10^{-7}$ eV、$10^{-7}$ eV/Å、$10^{-7}$ GPa，均未调整。',fontsize=11,color='#53616c')
    fig.text(.06,.09,'这是首组匹配结果，不能代表其余布局、重复或更严格一档；数值敏感性不能单独定位差异根因。',fontsize=11,color='#53616c')
    fig.text(.06,.04,f'快照：{when:%Y-%m-%d %H:%M:%S} JST。复核原 8 例 + 新 2 例；新增 16 例及完整三材料研究继续保留。',fontsize=10.5,color='#53616c')
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/'first_matched_threshold_pair.pdf');fig.savefig(OUT/'first_matched_threshold_pair.png',dpi=180)
    plt.close(fig)
    (OUT/'plot_data.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),pairs=rows,
        force_reduction_factor=reduction_F,stress_reduction_factor=reduction_S,absolute_EFS_limits=1e-7,snapshot_utc=capture['at_utc'],
        scope='First matched (1,1) versus (2,1) comparison only; not the complete threshold study or physical accuracy.'),indent=2)+'\n')
    print(json.dumps({'force_reduction':reduction_F,'stress_reduction':reduction_S}))


if __name__=='__main__':main()
