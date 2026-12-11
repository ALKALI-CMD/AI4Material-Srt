"""Plot the verified intersection of temporal screening and spatial warnings."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'output/figures/npt_joint440_20261118'


def main():
    source = ROOT/'artifacts/physical-study-20261117/npt_joint440_diagnostic_20261118.zip'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == '6ee270992d437aa10f2adac64e02ffa609cac035799387e0b783d221687e836a'
    with zipfile.ZipFile(source) as z:
        manifest = json.loads(z.read('manifest.json'))
        for name, digest in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        summary = json.loads(z.read('results/npt_joint440_diagnostic_20261118/summary.json'))
    assert summary['stages'] == len(summary['rows']) == 440
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={'width_ratios':[1,1.13]})
    systems = ['SrMnO3','LaMnO3','CsPbI3_black']
    table = [summary['by_system'][s] for s in systems]
    expected = [(78,4,0),(86,77,25),(0,0,0)]
    for r, (pre, rm, own) in zip(table, expected):
        assert (r['preliminary_passed'],r['temporal_RM_screen'],r['fields']['Q2']['with_own_time_condition']) == (pre,rm,own)
    positions = np.arange(3)
    for j, color, label in [(0,'#8eabb6','Original preliminary checks'),
                             (1,'#286986','Also all 6 R/M time conditions'),
                             (2,'#b05d38','Also Q2 time condition')]:
        values = [r[j] for r in expected]
        centers = positions+(j-1)*.24
        axes[0].bar(centers, values, width=.22, color=color, label=label)
        for x, value in zip(centers, values):
            axes[0].text(x, value+2, str(value), ha='center', va='bottom', fontsize=9)
    axes[0].set_xticks(positions, ['SrMnO$_3$\n131 stages','LaMnO$_3$\n134 stages','CsPbI$_3$\n175 stages'])
    axes[0].set_ylim(0,130)
    axes[0].set_ylabel('Number of selected trajectory stages')
    axes[0].set_title('Time conditions are observable-specific',fontsize=11)
    axes[0].legend(frameon=False, fontsize=8.5, loc='upper left')
    axes[0].grid(axis='y',alpha=.15)
    axes[0].set_axisbelow(True)
    plotted, omitted = [], []
    for system, marker, color in [('SrMnO3','s','#286986'),('LaMnO3','o','#b05d38')]:
        candidates = [r for r in summary['rows'] if r['system']==system and r['temporal_RM_screen']]
        for adequate in [False, True]:
            selected = []
            for row in candidates:
                field = row['fields']['Q2']
                if field['own_time_condition'] != adequate:
                    continue
                x,y = field['effective_samples'],field['max_xi_over_periodic_height']
                if x is None or y is None or x<=0 or y<=0:
                    omitted.append(row['case']);continue
                selected.append((x,y));plotted.append(dict(case=row['case'],system=system,adequate=adequate,x=x,y=y))
            if selected:
                x,y=np.array(selected).T
                axes[1].scatter(x,y,s=35,marker=marker,facecolors=color if adequate else 'none',
                                edgecolors=color,linewidths=1,alpha=.85)
        axes[1].scatter([],[],marker=marker,s=35,c=color,label='SrMnO$_3$' if system=='SrMnO3' else 'LaMnO$_3$')
    assert sum(r['adequate'] for r in plotted)==25
    assert all(r['y']>=.25 for r in plotted if r['adequate'])
    assert len(plotted)+len(omitted)==81
    axes[1].axvline(20,ls='--',lw=1,color='#777777')
    axes[1].axhline(.25,ls='--',lw=1,color='#8d3030')
    axes[1].set_xscale('log');axes[1].set_yscale('log')
    axes[1].set_xlim(min(r['x'] for r in plotted)*.75,max(r['x'] for r in plotted)*1.3)
    axes[1].set_ylim(min(min(r['y'] for r in plotted)*.65,.12),max(max(r['y'] for r in plotted)*1.5,.6))
    axes[1].set_xlabel('Q2 effective-sample estimate')
    axes[1].set_ylabel('Largest available finite-q length / box height')
    axes[1].set_title('Within the 81 R/M-screened stages',fontsize=11)
    axes[1].legend(frameon=False,fontsize=9,loc='upper right')
    axes[1].grid(alpha=.15)
    fig.tight_layout(rect=(0,.08,1,1))
    fig.text(.54,.018,'Filled: Q2 time condition met; open: not met.\nSingle-q length is conditional; stages are not independent replicates.',fontsize=8.5)
    fig.savefig(OUT/'time_space_screening.pdf')
    fig.savefig(OUT/'time_space_screening.png',dpi=200)
    plt.close(fig)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'plot_values.json').write_text(json.dumps(dict(plotted=plotted,omitted=omitted),indent=2))
    caption='''固定440段轨迹的时间/空间联合诊断（2026-11-18）

左图：原初步检查 → 同时满足全部六个R/M分量的时间条件 → 再满足Q2自身的
有效样本量与分块条件。SrMnO3的计数为78 → 4 → 0，LaMnO3为86 → 77 → 25，
CsPbI3为0 → 0 → 0。材料总体分别为131、134、175段，合计440段。

右图只看通过原初步检查和全部六个R/M时间条件的81段。横轴为Q2有效样本量
估计；纵轴为可用方向中最大的有限波矢长度/相应盒高。实心点还满足Q2自身
的有效样本量及分块条件，空心点不满足。横虚线为原诊断的四分之一盒高，
竖虚线为有效样本量20；竖线没有替代完整分块条件。

25段同时满足Q2时间条件的LaMnO3轨迹均处在300 K，且均至少有一个方向超过
四分之一盒高；其中4段仍有部分方向的长度不可用。它们来自相关的模型、
温程和种子，不能当作25个独立重复。该结果支持继续做尺寸检验，不能证明
相关长度发散、平衡、真实相变或临界温度。

有限波矢长度使用单个最小波矢、Lorentzian形式及平均晶胞约定；不是对实空间
相关函数进行拟合得到的热力学相关长度。本图是事后诊断交集，不修改既有
轨迹、判据或通过标签。几何邻居识别并未在本轮重新独立实现。
'''
    (OUT/'caption_zh.txt').write_text(caption,encoding='utf-8')
    shutil.copy2(Path(__file__),OUT/'plot_source.py')
    path=OUT.with_suffix('.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for item in sorted(OUT.iterdir()):
            if item.is_file():
                z.write(item,item.name);manifest[item.name]=hashlib.sha256(item.read_bytes()).hexdigest()
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),files=len(manifest),
                         plotted=len(plotted),omitted=len(omitted),Q2_temporally_screened=25)))


if __name__=='__main__':main()
