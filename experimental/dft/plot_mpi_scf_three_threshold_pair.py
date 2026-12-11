"""Show the first matched layout pair at all three registered thresholds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'releases/mpi_scf_first_strict18_pair_20261119/local_verified.json'
ARCHIVE=ROOT/'artifacts/physical-study-20261117/qe_mpi_scf_first_strict18_pair_20261119.zip'
OUT=ROOT/'report/output/figures/mpi_scf_three_threshold_pair_20261119'
LEVELS=['original','strict14','strict18']


def main():
    a=json.loads(SOURCE.read_text());assert a['registered_cases']==24 and a['registered_comparisons']==276
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()=='79fb2357a46696778b07d3a1edd3c3a5a7f62f5d2f6170a2b3f1191231dd9da3'
    with zipfile.ZipFile(ARCHIVE) as z:capture=json.loads(z.read('capture.json'))
    when=datetime.datetime.fromisoformat(capture['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    pairs=[]
    for level in LEVELS:
        q=next(q for q in a['comparisons'] if q['left']==level+'__r1_p1_repeat1' and q['right']==level+'__r2_p1_repeat1')
        assert q['available'];pairs.append(q)
    assert [q['passed'] for q in pairs]==[False,False,True]
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':12,'axes.unicode_minus':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(14.2,8.0))
    fig.subplots_adjust(left=.075,right=.965,bottom=.32,top=.74,wspace=.30)
    specs=[('energy_total_eV','总能量差','eV'),('forces_eV_per_A','最大力分量差','eV/Å'),('stress_tension_positive_GPa','最大应力分量差','GPa')]
    for ax,(field,title,unit) in zip(axes,specs):
        vals=[q['differences'][field] for q in pairs];ratios=[v/1e-7 for v in vals]
        ax.bar(range(3),ratios,width=.6,color=['#8da2b5','#90b0b4','#397d67'])
        ax.set_yscale('log');ax.set_ylim(.003,10000);ax.axhline(1,color='#a3403d',ls='--',lw=1.4)
        ax.set_xticks(range(3),[r'$10^{-10}$',r'$10^{-14}$',r'$10^{-18}$']);ax.set_xlabel('SCF 阈值 / Ry',labelpad=10)
        ax.set_title(title,fontsize=14,pad=14);ax.set_axisbelow(True);ax.grid(axis='y',color='#e3e8ec',lw=.6)
        ax.spines[['top','right']].set_visible(False)
        for i,(v,t) in enumerate(zip(vals,ratios)):ax.text(i,t*1.5,f'{v:.3g}\n{unit}',ha='center',va='bottom',fontsize=10.5)
    axes[0].set_ylabel('配置差值 / 原容差')
    fig.text(.06,.94,r'$10^{-18}$ Ry：首组匹配布局的 E/F/S 差值均通过原容差',fontsize=20,weight='bold')
    fig.text(.06,.875,r'$\mathrm{CsPbI_3}$ 五原子畸变胞；k2、40/320 Ry、固定 FFTW，每个 MPI 进程 1 线程。',fontsize=12,color='#53616c')
    fig.text(.06,.817,'每柱比较同档阈值的 (1 进程，1 池) 与 (2 进程，1 池)；各配置均为首次独立启动。',fontsize=11.5,color='#53616c')
    fig.text(.06,.205,r'最严格一档的力差为原容差的 0.0457 倍，应力差为 0.0440 倍；前两档的失败记录完整保留。',fontsize=12)
    fig.text(.06,.15,r'红虚线为原容差：$10^{-7}$ eV、$10^{-7}$ eV/Å、$10^{-7}$ GPa。图值由 XML 重算；文本按打印舍入范围核对。',fontsize=11,color='#53616c')
    fig.text(.06,.095,'当前仅证明这一布局对在固定小体系中的数值一致性；该档其余布局和重复尚未完整复核。',fontsize=11,color='#53616c')
    fig.text(.06,.045,f'快照：{when:%Y-%m-%d %H:%M:%S} JST。18 例已重放、完整 24 例与 276 配对保留；不代表物理准确度或生产资源验收。',fontsize=10.5,color='#53616c')
    OUT.mkdir(parents=True,exist_ok=True);fig.savefig(OUT/'first_pair_three_thresholds.pdf');fig.savefig(OUT/'first_pair_three_thresholds.png',dpi=180);plt.close(fig)
    (OUT/'plot_data.json').write_text(json.dumps(dict(audit_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        capture_utc=capture['at_utc'],levels=LEVELS,pairs=pairs,absolute_EFS_limits=1e-7,
        scope='First repeat only, (1,1) versus (2,1) at three matched thresholds. Full strict18 repeatability and layouts remain pending.'),indent=2)+'\n')
    print(json.dumps({'figure':str(OUT/'first_pair_three_thresholds.pdf'),'matched_pairs':3}))


if __name__=='__main__':main()
