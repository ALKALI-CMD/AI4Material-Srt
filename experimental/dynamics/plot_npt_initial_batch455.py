"""Render descriptive NPT panels from the hash-verified 455-stage summary."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':10, 'axes.unicode_minus':False, 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False})
    systems = ['SrMnO3','LaMnO3','CsPbI3_black']
    names = data['model_order']
    labels = [x.replace('frozen_mace','MACE 冻结').replace('frozen_chgnet','CHGNet 冻结*')
              .replace('chgnet_efsm_seed','CHGNet* / ').replace('_seed',' / ') for x in names]
    colors = ['#e1e5e9','#dba84b','#799ec8','#267d75']
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-.5,4.5,1),4)
    fig, axes = plt.subplots(1,3,figsize=(12.8,8.5),sharey=True)
    fig.subplots_adjust(left=.16,right=.98,bottom=.24,top=.82,wspace=.16)
    values = {}
    count_labels = []
    for ax, system in zip(axes,systems):
        rows = [r for r in data['cases'] if r['system']==system and r['tier']=='pilot']
        assert len(rows)==140
        indexed = {(r['model'],r['stage']['index']):r for r in rows}
        assert len(indexed)==140
        grid = np.array([[int(indexed[(name,k)]['preliminary_passed']) +
                          2*int(indexed[(name,k)]['all_six_mode_checks']) for k in range(7)] for name in names])
        ax.imshow(grid,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
        ts = [indexed[(names[0],k)]['stage'] for k in range(7)]
        ax.set_xticks(range(7),[str(t['temperature_K'])+'\n'+('升' if t['direction']=='heating' else '降') for t in ts],fontsize=9)
        ax.set_xlabel('登记温度 / K 与升降温方向',fontsize=9,labelpad=8)
        ax.set_title(system.replace('_black','（黑相起点）'),fontsize=12,pad=10)
        ax.set_yticks(range(20),labels,fontsize=9)
        ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,20,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.8)
        ax.tick_params(which='both',length=0)
        for spine in ax.spines.values():spine.set_visible(False)
        for y in [1.5,4.5,7.5,10.5,13.5,16.5]:ax.axhline(y,color='white',linewidth=2.3)
        s=data['pilot'][system]
        assert int((grid==3).sum())==s['both_passed']
        assert int(((grid==1)|(grid==3)).sum())==s['preliminary_passed']
        bounds = ax.get_position()
        count_labels.append(fig.text((bounds.x0+bounds.x1)/2,.145,
                f"初步检查 {s['preliminary_passed']}/140；联合通过 {s['both_passed']}/140",
                ha='center',va='center',fontsize=9))
        values[system]=grid.tolist()
    fig.suptitle('首批升降温轨迹：数值完成与统计通过分别检查',fontsize=17,y=.96)
    fig.text(.16,.90,'420 段首批轨迹全部通过数值核验；每种材料 20 个模型条目 × 7 个温度段',fontsize=11)
    fig.text(.16,.865,'每段 5 ps，其中后 3 ps 用于统计；2 × 2 × 2 超胞；初速度种子 37',fontsize=10,color='#555555')
    legend = fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,
        ['两项均未通过','仅初步检查通过','仅六个 R/M 分量通过','两项均通过'])],
        loc='lower center',bbox_to_anchor=(.56,.084),ncol=4,frameon=False,fontsize=9.3)
    fig.text(.16,.063,'初步检查包含温度、体积、局域畸变及配位有效性；R/M 条件检查各分量的有效样本量和分块数。',fontsize=9)
    fig.text(.16,.035,'* CHGNet 的三个微调条目选中 epoch 0，权重与冻结基线相同。温度段相互关联，不能作为独立重复。',fontsize=9)
    fig.text(.16,.009,'本图未检验空间尺寸或独立 DFT 一致性；颜色不表示物相或相变温度。Cs 的额外 35 段延长采样未混入。',fontsize=9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert all(not t.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer)) for t in count_labels)
    fig.savefig(args.output/'pilot420_sampling.pdf')
    fig.savefig(args.output/'pilot420_sampling.png',dpi=180)
    plt.close(fig)

    pairs=data['Cs_matched_validity_pairs']
    matched_names=[n for n in names if n in {r['model'] for r in pairs}]
    fig, axes=plt.subplots(2,1,figsize=(10.5,7.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.23,right=.87,bottom=.20,top=.84,hspace=.24)
    cs_values={}
    for ax, key, title in zip(axes,['short_valid_fraction','long_valid_fraction'],
                             ['5 ps / 段；统计窗口 3 ps','10 ps / 段；统计窗口 6 ps']):
        indexed={(r['model'],r['stage_index']):r for r in pairs}
        z=np.array([[indexed[(n,k)][key] for k in range(7)] for n in matched_names])
        assert z.shape==(5,7) and np.isfinite(z).all() and (z>=0).all() and (z<=1).all()
        im=ax.imshow(z,vmin=0,vmax=1,cmap='cividis',aspect='auto')
        for i in range(5):
            for j in range(7):
                label=f'{100*z[i,j]:.0f}%' if z[i,j] in [0,1] else f'{100*z[i,j]:.1f}%'
                ax.text(j,i,label,ha='center',va='center',fontsize=10,color='white' if z[i,j]<.4 else '#111111')
        ax.set_yticks(range(5),[labels[names.index(n)].replace('*','') for n in matched_names],fontsize=10)
        ax.set_title(title,loc='left',fontsize=11)
        ax.tick_params(which='both',length=0)
        ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.8)
        for spine in ax.spines.values():spine.set_visible(False)
        cs_values[key]=z.tolist()
    axes[-1].set_xticks(range(7),[str(indexed[(matched_names[0],k)]['temperature_K'])+'\n'+('升' if k<4 else '降') for k in range(7)])
    axes[-1].set_xlabel('登记温度 / K 与升降温方向')
    cax=fig.add_axes([.90,.29,.018,.49]);fig.colorbar(im,cax=cax,label='全部 B 位配位均有效的生产帧比例')
    fig.suptitle('CsPbI3：延长采样与配位有效性',fontsize=16,y=.96)
    fig.text(.23,.90,'同一组 5 个模型条目、初速度种子和超胞；分别列出 35 个温度段',fontsize=10)
    fig.text(.23,.108,'配对只匹配设置，不要求两条随机动力学轨迹逐帧对应。分母为各段生产帧数。',fontsize=9)
    fig.text(.23,.076,'这是固定轨迹的描述性比例，没有按独立样本计算误差条；不同段共享同一升降温历史。',fontsize=9)
    fig.text(.23,.044,'配位有效是使用局域倾斜序参量的前提；本图不能用于判断熔化、平衡物相或相变温度。',fontsize=9)
    fig.savefig(args.output/'Cs_dwell_geometry.pdf')
    fig.savefig(args.output/'Cs_dwell_geometry.png',dpi=180)
    plt.close(fig)
    receipt={'source_summary_sha256':hashlib.sha256(args.summary.read_bytes()).hexdigest(),
             'source_archive_sha256':data['source_archive_sha256'],
             'pilot_status_codes':values,'Cs_geometry_fractions':cs_values,
             'files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*') if p.suffix in ['.pdf','.png']}}
    (args.output/'figure_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(args.output.resolve()),'figure_files':len(receipt['files_sha256'])}))


if __name__=='__main__':main()
