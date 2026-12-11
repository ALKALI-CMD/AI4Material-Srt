"""Plot every model weight against the incomplete, independently decoded DFT panel."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/figures/partial_dft_sentinels_20261118'


def main():
    source=ROOT/'artifacts/physical-study-20261117/partial_dft_sentinel_comparison_20261118_v2.zip'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='a421b1ad2a9d56d9c127fdac650170e3b647f1ddffa6cbe07a4990b61d0df9a8'
    with zipfile.ZipFile(source) as z:
        m=json.loads(z.read('manifest.json'))
        for name,digest in m.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
        data=json.loads(z.read('results/partial_dft_sentinel_comparison_20261118_v2/comparison.json'))
    OUT.mkdir(exist_ok=True)
    variants=['frozen_mace','frozen_chgnet','efs','magnetic','auxiliary','fusion','capacity','chgnet_efsm']
    labels=['MACE\nfrozen','CHGNet\nfrozen','E/F/S','Magnetic','Scalar','Fusion','Capacity','CHGNet\ntuned*']
    colors=['#286986','#638e89','#899eaa','#857397','#8b985a','#b05d38','#a18c72','#638e89']
    metrics=['relative_energy_meV_per_atom','directional_derivative_meV_per_atom_per_degree']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12.4,7.4),sharex=True)
    plot=[]
    for i,system in enumerate(['SrMnO3','CsPbI3_black']):
        row=data['results'][system]
        assert len(row['models'])==20 and row['energy_sign_agreement_at_k3']==20
        for j,metric in enumerate(metrics):
            ax=axes[i,j];reference=row['DFT']['cut2_k3'][metric]
            levels=[r[metric] for r in row['DFT'].values()]
            ax.axhspan(min(levels),max(levels),color='#d7d1c5',alpha=.52,zorder=0,label='Range across 4 completed DFT settings')
            ax.axhline(reference,color='#403b33',ls='--',lw=1.3,label='DFT: highest completed paired k grid (3x3x3)')
            all_values=list(levels)
            for x,(variant,color) in enumerate(zip(variants,colors)):
                members=[m for m in row['models'] if m['variant']==variant]
                values=np.array([m[metric] for m in members]);assert len(values)==(1 if variant.startswith('frozen_') else 3)
                offsets=np.linspace(-.12,.12,len(values)) if len(values)>1 else [0]
                ax.scatter(x+np.array(offsets),values,s=27,color=color,edgecolors='white',linewidths=.4,zorder=4)
                if len(values)>1:
                    ax.errorbar(x,values.mean(),yerr=values.std(ddof=1),fmt='_',color=color,lw=1.25,capsize=4,markersize=11,zorder=3)
                all_values.extend(values)
                plot.append(dict(system=system,metric=metric,variant=variant,values=values.tolist(),
                                 mean=float(values.mean()),sample_sd=float(values.std(ddof=1)) if len(values)>1 else None,
                                 reference=reference,DFT_setting_range=[min(levels),max(levels)]))
            span=max(all_values)-min(all_values);ax.set_ylim(min(all_values)-span*.16,max(all_values)+span*.22)
            ax.set_xticks(range(8),labels,fontsize=8)
            ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
            ax.set_ylabel('Energy difference (meV / atom)' if j==0 else 'Energy slope (meV / atom / degree)')
            system_label='SrMnO$_3$: PBEsol + U, G-AFM' if system=='SrMnO3' else 'CsPbI$_3$: PBE, nonspin, no SOC'
            ax.set_title(system_label,fontsize=11)
    handles,legend_labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=2,frameon=False,fontsize=9)
    fig.suptitle('One fixed 6-degree coupled distortion per material: exploratory DFT comparison',fontsize=13,y=.995)
    fig.text(.055,.035,'Dots: all 20 locked weights per material. Error bars: training-seed sample SD, not confidence intervals.\n'
             'Shading is DFT setting sensitivity, not a converged uncertainty bound. Two geometries per material; no accuracy ranking.\n'
             '* Selected CHGNet checkpoints remain at epoch 0; matching predictions do not demonstrate a training gain.',fontsize=9)
    fig.tight_layout(rect=(0,.105,1,.92))
    fig.savefig(OUT/'partial_dft_comparison.pdf');fig.savefig(OUT/'partial_dft_comparison.png',dpi=180)
    plt.close(fig)
    (OUT/'comparison.json').write_text(json.dumps(data,indent=2))
    (OUT/'plot_values.json').write_text(json.dumps(plot,indent=2))
    shutil.copy2(Path(__file__),OUT/'plot_source.py')
    text='''独立DFT哨兵与全部模型权重的探索性对照（2026-11-18）

范围：SrMnO3和CsPbI3各一对40原子固定晶胞结构：cubic，以及R_xy_M_z路径的6度耦合畸变。
模型原始数据来自已完成的相同结构路径，全部20组锁定权重均纳入；没有重新训练、筛选模型或改变原验收阈值。
DFT保留四套已完成成对设置。Sr为PBEsol+U=3 eV、G-AFM；Cs为PBE、非自旋极化、不含SOC。

左列：畸变相对同一模型/DFT设置下立方结构的每原子能量差。
右列：畸变参数6度处的能量斜率，由-F与该参数的坐标切向量点积得到，再除以40原子。
虚线：目前最高已完成成对k网格3x3x3。灰带：四套已完成DFT设置的最小值到最大值。
灰带不是置信区间或收敛误差界。点为所有权重，误差棒为同一训练配置3种子的样本标准差。
CHGNet微调所选检查点仍是epoch 0，重合不能解释成训练提升。

暂定观察：
Sr的k3相对能为+15.9214 meV/原子；Cs为-15.0072 meV/原子。
两种材料的20组模型均与各自DFT的相对能符号一致。但Sr的k2→k3相对能变化
约5.57445 meV/原子，Cs约2.26994 meV/原子；均超过原0.5 meV/原子限值。
因此暂不确定模型精度排名，不把这两个点称作完整独立测试集。

尚未完成：最终k3→k4的成对比较、LaMnO3对应参照、完整正负幅度曲线、
极小值与曲率比较、独立DFT声子，以及有限温度物理验证。
记录沿用登记协议的ASE CODATA2006能量/力单位口径；新XML几何核对使用QE7.5
实际NIST2018 Bohr常量。该单位区分已在Cs审计中记录，原始失败检查保留。

证据：partial_dft_sentinel_comparison_20261118_v2.zip
SHA256 a421b1ad2a9d56d9c127fdac650170e3b647f1ddffa6cbe07a4990b61d0df9a8
归档包含54项：全部40个模型输出、结构、协议、两份独立DFT核验包及分析源码。
图中所有数值另见plot_values.json；完整数据见comparison.json。
'''
    (OUT/'图表说明.txt').write_text(text,encoding='utf-8')
    archive=OUT.with_suffix('.zip');manifest={}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file():z.write(p,p.name);manifest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        z.writestr('manifest.json',json.dumps(manifest,indent=2,ensure_ascii=False))
    print(json.dumps(dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(manifest))))


if __name__=='__main__':main()
