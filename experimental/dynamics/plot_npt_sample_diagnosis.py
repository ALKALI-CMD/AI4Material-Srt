"""Plot every focused observable and keep unavailable statistics visible."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch,Rectangle


def main(source,out):
    d=json.loads(source.read_text());assert d['passed'] and d['focused_stages']==210 and d['focused_groups']==10
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'pdf.fonttype':42,'axes.unicode_minus':False})
    models=['frozen_mace','frozen_chgnet','efs_seed17','efs_seed29','efs_seed43']
    names=['冻结 MACE','冻结 CHGNet','E/F/S 17','E/F/S 29','E/F/S 43']
    systems=['SrMnO3','LaMnO3'];fields=d['fields']
    field_labels=[r'$JT$',r'$|\theta|$',r'$B-X-B$',r'$Q_2$',r'$Q_2^{stag}$',r'$T$',r'$V/N$',
                  r'$R_x$',r'$R_y$',r'$R_z$',r'$M_x$',r'$M_y$',r'$M_z$']
    assert fields==['mean_JT_amplitude_A','mean_rotation_magnitude_degrees','mean_BXB_angle_degrees',
        'mean_Q2_A','mean_Q2_staggered_xy_A','temperature_K_dof3N','volume_A3_per_atom']+[
        f'{p}_{i}_degrees' for p in ['R','M'] for i in range(3)]
    groups={(g['system'],g['model']):g for g in d['groups']}
    fig=plt.figure(figsize=(17.5,11.5),facecolor='white')
    fig.text(.055,.952,'温度均值达标后，模态采样检查仍可能失败',fontsize=23,weight='bold')
    fig.text(.055,.913,'Sr / La × 五份固定权重 × 三初速度 × 七个温度阶段；全部 210 段温度均值在目标值 ±5% 内。',fontsize=12,color='#52616b')
    colors=['#397d67','#c68843','#d6dde3'];kinds=['all_passed','available_but_failed','one_or_more_unavailable']
    fig.legend([Patch(facecolor=c) for c in colors],['六个 M/R 分量均通过','统计可用，但至少一个分量未通过','至少一个分量统计不可用'],
               loc='lower left',bbox_to_anchor=(.048,.855),ncol=3,frameon=False,fontsize=11.5)
    for i,system in enumerate(systems):
        ax=fig.add_axes([.16+.49*i,.593,.30,.235]);left=np.zeros(5)
        for kind,color in zip(kinds,colors):
            values=np.array([groups[(system,m)]['mode_partition'][kind] for m in models]);ax.barh(range(5),values,left=left,color=color,height=.68)
            for j,value in enumerate(values):
                if value:ax.text(left[j]+value/2,j,str(value),ha='center',va='center',fontsize=11,color='white' if color==colors[0] else '#263844')
            left+=values
        assert np.array_equal(left,np.full(5,21))
        ax.set_yticks(range(5),names);ax.set_ylim(4.6,-.6);ax.set_xlim(0,21)
        ax.set_xticks([0,7,14,21]);ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_xlabel('每份权重 21 个阶段；三类互斥且覆盖全部阶段',fontsize=10.5)
        totals=d['systems'][system]['mode_partition']
        ax.set_title(system+f"：通过 {totals['all_passed']} / 105 段",loc='left',fontsize=15,pad=13)
    fig.text(.055,.527,'十三项观测量逐项核对：格内为“通过 / 统计可用阶段数”，颜色按同一比例绘制。',fontsize=12)
    ax=fig.add_axes([.16,.188,.80,.303]);ordered=[groups[(s,m)] for s in systems for m in models]
    labels=[('Sr | ' if i<5 else 'La | ')+names[i%5] for i in range(10)]
    cmap=plt.get_cmap('YlGnBu');table=[]
    for i,g in enumerate(ordered):
        values=[]
        for j,f in enumerate(fields):
            counts=g['field_categories'][f];available=21-counts['unavailable'];passed=counts['passed']
            assert 0<=passed<=available<=21 and sum(counts.values())==21
            ratio=passed/available if available else 0
            color=cmap(.08+.78*ratio) if available else '#d6dde3'
            ax.add_patch(Rectangle((j-.48,i-.44),.96,.88,facecolor=color,edgecolor='white'))
            ax.text(j,i,f'{passed}/{available}',ha='center',va='center',fontsize=10,color='white' if ratio>.7 else '#263844')
            values.append(dict(field=f,passed=passed,available=available,unavailable=21-available))
        table.append(dict(system=g['system'],model=g['model'],values=values))
    ax.axhline(4.5,color='#75828a',linewidth=1.1);ax.set_xlim(-.5,12.5);ax.set_ylim(9.5,-.5)
    ax.set_yticks(range(10),labels);ax.set_xticks(range(13),field_labels);ax.tick_params(length=0,pad=7)
    for spine in ax.spines.values():spine.set_visible(False)
    lines=[
        r'原条件：$N_{eff}\geq20$ 且至少四个完整分块可计算区间；上图六模态通过不包含其他预检查，也不包含 $Q_2$ 条件。',
        '统计不可用与统计可用但采样不足分开保留。沿用原几何有效性掩码；未重估自相关，未判断结构失稳或相变。',
        '阶段先后相连、权重共享结构；不同模型起始结构不同。这些计数用于诊断，不是独立样本统计或训练准确度排名。',
    ]
    for i,line in enumerate(lines):fig.text(.055,.117-.029*i,line,fontsize=10.5,color='#52616b')
    dt=datetime.datetime.fromisoformat(d['capture']['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    fig.text(.055,.027,f'快照：{dt:%Y-%m-%d %H:%M:%S} JST。原计划仍为 63 组，已完整复核 15 组；全部时长、尺寸及其余模型对照继续保留。',fontsize=10.5,color='#52616b')
    out.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(out/('sampling_diagnosis.'+ext),dpi=180)
    plt.close(fig)
    (out/'diagnostic_plot_data.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        archive_sha256=d['source_archive_sha256'],capture=d['capture'],field_counts=table,
        mode_partitions={s:d['systems'][s]['mode_partition'] for s in systems},scope=d['scope']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.source,a.out)
