"""Plot the complete two-seed Sr thermodynamic diagnostic without inference."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(args.summary.read_text(encoding='utf-8'))
    assert data['stages']==data['numeric_passed_stages']==14 and data['verified_series']==56
    rows={(r['velocity_seed'],r['stage']['index']):r for r in data['rows']}
    assert set(rows)=={(seed,index) for seed in [37,73] for index in range(7)}
    args.output.mkdir(parents=True,exist_ok=True)
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11.8,8.4),sharex=True)
    fig.subplots_adjust(left=.10,right=.97,bottom=.26,top=.80,hspace=.38,wspace=.27)
    fields=['volume_A3_per_atom','temperature_K_dof3N','pressure_with_kinetic_GPa','potential_eV_per_atom']
    labels=['平均体积 / (Å³/atom)','平均温度与设定值之差 / K','平均压力 / GPa','平均势能 / (eV/atom)']
    plotted={}
    for ax,field,label in zip(axes.flat,fields,labels):
        values={}
        for seed,color,marker in [(37,'#356a96','o'),(73,'#b45f34','s')]:
            y=np.array([rows[(seed,i)]['statistics'][field]['mean'] for i in range(7)])
            if field=='temperature_K_dof3N':
                y-=np.array([rows[(seed,i)]['stage']['temperature_K'] for i in range(7)])
            assert np.isfinite(y).all()
            ax.plot(range(7),y,color=color,marker=marker,label=f'初速度种子 {seed}',linewidth=1.7,markersize=5)
            values[str(seed)]=y.tolist()
        ax.set_ylabel(label,labelpad=7)
        ax.grid(axis='y',color='#dddddd',linewidth=.6)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        if field in ['temperature_K_dof3N','pressure_with_kinetic_GPa']:
            ax.axhline(0,color='#777777',linewidth=.8,linestyle='--')
        ax.set_xticks(range(7),[f"{rows[(37,i)]['stage']['temperature_K']}\n"+('升' if rows[(37,i)]['stage']['direction']=='heating' else '降') for i in range(7)],fontsize=9)
        plotted[field]=values
    for ax in axes[-1]:ax.set_xlabel('设定温度 / K 与升降温方向',labelpad=8)
    handles,labels_=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels_,loc='upper center',bbox_to_anchor=(.54,.86),ncol=2,frameon=False)
    fig.suptitle(r'SrMnO$_3$：首个完整初速度重复的热力学观测',fontsize=17,y=.97)
    fig.text(.10,.91,'冻结 MACE；320 原子；相同初始结构、胞、温度序列与模拟参数；仅初速度种子改变',fontsize=10)
    notes=[fig.text(.10,.125,'每段 5 ps，后 3 ps 的均值；每条完整循环含 7 段，段与段之间连续传递动力学状态。',fontsize=10),
        fig.text(.10,.087,'连线表示模拟顺序。这里只比较两条循环的观测值，不能将 14 段当作 14 个独立重复。',fontsize=10),
        fig.text(.10,.049,'时间相关与分块统计保存在配套 JSON；宏观均值接近还需要结合局域序参量与采样充分性解释。',fontsize=10)]
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in axes[-1]:
        assert all(not ax.xaxis.label.get_window_extent(renderer).overlaps(note.get_window_extent(renderer)) for note in notes)
    for obj in fig.findobj(match=matplotlib.text.Text):
        if obj.get_visible() and obj.get_text():
            box=obj.get_window_extent(renderer)
            assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1, obj.get_text()
    fig.savefig(args.output/'Sr_first_velocity_pair.pdf')
    fig.savefig(args.output/'Sr_first_velocity_pair.png',dpi=180)
    plt.close(fig)
    receipt=dict(summary_sha256=hashlib.sha256(args.summary.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),plotted_values=plotted,
        scope='Production means only. No hypothesis test or claim of seed, time, size or phase convergence.')
    (args.output/'figure_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
