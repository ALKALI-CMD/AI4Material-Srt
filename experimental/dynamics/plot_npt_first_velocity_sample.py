"""Original time-sampling checks for the first complete Sr velocity pair."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--statistics',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    data=json.loads(args.statistics.read_text(encoding='utf-8'));assert data['stages']==14
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':10,'pdf.fonttype':42,'axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(11.8,6.4),sharey=True)
    fig.subplots_adjust(left=.15,right=.97,top=.76,bottom=.34,wspace=.19)
    matrices={};colors=['#e4e8ec','#2b8178'];cmap=ListedColormap(colors);norm=BoundaryNorm([-.5,.5,1.5],2)
    names=['初步检查',r'$R_x$',r'$R_y$',r'$R_z$',r'$M_x$',r'$M_y$',r'$M_z$','联合条件']
    for ax,seed in zip(axes,[37,73]):
        key=('pilot' if seed==37 else 'velocity_replicates')+'__SrMnO3__frozen_mace__v'+str(seed)
        rows=sorted([r for r in data['rows'] if r['case']['job']==key],key=lambda r:r['case']['stage']['index']);assert len(rows)==7
        grid=np.array([[r['preliminary_passed'] for r in rows]]+[[r['mode_effective_sample_checks'][f'{letter}_{axis}_degrees'] for r in rows] for letter in ['R','M'] for axis in range(3)]+[[r['preliminary_passed'] and r['all_six_mode_checks'] for r in rows]],dtype=int)
        assert grid.shape==(8,7)
        ax.imshow(grid,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
        ax.set_yticks(range(8),names)
        ax.set_xticks(range(7),[str(r['case']['stage']['temperature_K'])+'\n'+('升' if r['case']['stage']['direction']=='heating' else '降') for r in rows],fontsize=9)
        ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,8,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='both',length=0)
        for s in ax.spines.values():s.set_visible(False)
        ax.axhline(.5,color='white',linewidth=3);ax.axhline(6.5,color='white',linewidth=3)
        ax.set_title(f'初速度种子 {seed}：联合条件 {int(grid[-1].sum())}/7 段',fontsize=12,pad=10)
        ax.set_xlabel('设定温度 / K 与升降温方向',labelpad=9)
        matrices[str(seed)]=grid.tolist()
    fig.suptitle(r'SrMnO$_3$：体积均值接近，序参量采样仍受限',fontsize=16,y=.96)
    fig.text(.15,.88,'相同冻结模型与 320 原子超胞；两条完整升降温循环；每段后 3 ps 用于统计',fontsize=10)
    legend=fig.legend(handles=[Patch(facecolor=colors[1],label='条件满足'),Patch(facecolor=colors[0],label='条件未满足或统计不可用')],loc='lower center',bbox_to_anchor=(.55,.17),ncol=2,frameon=False)
    notes=[fig.text(.15,.133,'R/M 各分量使用原条件：有效样本量至少 20，完整分块至少 4 个；无效几何会使分量统计不可用。',fontsize=9),
        fig.text(.15,.091,'初步检查还包括温度、体积、局域畸变及配位有效性；联合条件要求初步检查与六个分量均满足。',fontsize=9),
        fig.text(.15,.049,'两条循环只有两个初速度种子，14 段并非独立重复。颜色不表示物相，也不证明时间或尺寸收敛。',fontsize=9)]
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for ax in axes:
        assert all(not ax.xaxis.label.get_window_extent(renderer).overlaps(n.get_window_extent(renderer)) for n in notes)
        assert not ax.xaxis.label.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer))
    for t in fig.findobj(match=matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            box=t.get_window_extent(renderer);assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,t.get_text()
    args.output.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output/'Sr_first_velocity_sampling.pdf');fig.savefig(args.output/'Sr_first_velocity_sampling.png',dpi=180);plt.close(fig)
    receipt=dict(statistics_sha256=hashlib.sha256(args.statistics.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matrices=matrices)
    (args.output/'sampling_figure_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
