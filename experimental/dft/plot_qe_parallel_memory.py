"""Three-page, source-calibrated capacity and existing-resource supplement."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
import fitz

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'releases/qe_parallel_memory_20261119'
OUT=ROOT/'report/output/figures/qe_parallel_memory_20261119'
PDF=OUT/'AtomLens_DFT容量推导与现有资源核验_20261119.pdf'
GIB=1024**3
NAVY='#15344a';BLUE='#357ca5';TEAL='#26908b';GRAY='#687783';ORANGE='#c57632'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def text(fig,x,y,s,size=11,**kw):
    return fig.text(x,y,s,fontsize=size,color=kw.pop('color',NAVY),va='top',**kw)


def page(title,sub,n):
    fig=plt.figure(figsize=(11.7,8.3),facecolor='white')
    text(fig,.055,.95,title,21,weight='bold')
    text(fig,.055,.90,sub,10.5,color=GRAY)
    text(fig,.055,.035,'AtomLens | 原始立方输入；QE 7.5 源码估计；不代表实测峰值内存或物理收敛',8.5,color=GRAY)
    text(fig,.94,.035,str(n),9,color=GRAY)
    return fig


def build():
    assert not (OUT/'visual_qa.json').exists(), 'Reviewed delivery is immutable; use a new output folder.'
    OUT.mkdir(parents=True,exist_ok=True)
    a=read(DATA/'local_analysis.json');b=read(DATA/'remote_analysis.json');assert a==b and a['passed']
    resource=read(DATA/'resource_summary.json');rows=a['rows'];assert len(rows)==144
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42,'font.size':10})
    find=lambda sys,case,r,p,io:next(x for x in rows if (x['system'],x['case'],x['MPI_ranks'],x['pools'],x['disk_io'])==(sys,case,r,p,io))
    visible=a['machine_reference']['visible_host_memory_bytes']/GIB
    figures=[]
    fig=page('为什么进程更多，节点内存仍然不够？','把波函数缓存、Davidson 工作数组、每进程占用与跨进程加和分开计算。',1)
    text(fig,.055,.835,'1  从平面波基组到内存分量',13,weight='bold')
    text(fig,.055,.785,r'$N_G\simeq\mathrm{NINT}\!\left(\frac{\Omega E_{\rm cut}^{3/2}}{6\pi^2}\right),\quad n_G=\lfloor N_G/Q\rfloor$',16)
    text(fig,.055,.715,r'$w=16\,N_b n_G,\qquad Q=R/P$',17)
    text(fig,.055,.664,'Ω 用 bohr³，截断能用 Ry；R 为总进程数，P 为 k 点池数。\nQ 为每池进程数；w 为单份复数波函数数组的字节数。',10.3)
    text(fig,.055,.615,r'$m_p=w(b_p+6),\qquad M_{\rm sum}=Q\sum_{p=0}^{P-1}m_p$',16)
    text(fig,.055,.537,'minimal：池内 k 点数 > 1 时，'+r'$b_p=n_{k,p}+1$'+'。\nmedium 或 '+r'$n_{k,p}=1$'+'：'+r'$b_p=1$'+'。默认 Davidson 的\nψ、Hψ、Sψ 各占 2w，因此这里只额外计入 6w。',10.3)
    text(fig,.56,.835,'2  CsPbI3，320 原子，假设 medium I/O',12.3,weight='bold')
    ax=fig.add_axes([.615,.535,.325,.235])
    layouts=[(1,1),(2,1),(2,2),(4,2)];selected=[find('CsPbI3_black','sc2_d005',r,p,'medium') for r,p in layouts]
    x=np.arange(4);w=.34
    maximum=np.array([r['max_rank_partial_arrays_bytes']/GIB for r in selected]);summed=np.array([r['sum_rank_partial_arrays_bytes']/GIB for r in selected])
    ax.bar(x-w/2,maximum,w,label='最大单进程',color=BLUE)
    ax.bar(x+w/2,summed,w,label='跨进程加和',color=TEAL)
    for xpos,values in [(x-w/2,maximum),(x+w/2,summed)]:
        for xx,v in zip(xpos,values):ax.text(xx,v+5,f'{v:.1f}',ha='center',fontsize=8)
    ax.axhline(visible,color=ORANGE,ls='--',lw=1.2)
    ax.text(-.48,visible+8,'当前可见内存 227.1 GiB',fontsize=8,color=ORANGE)
    ax.set(xticks=x,xticklabels=['1 / 1','2 / 1','2 / 2','4 / 2'],ylabel='所列数组估计 / GiB',xlabel='进程数 R / 池数 P',ylim=(0,460))
    ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper left',frameon=False,fontsize=8.5)
    text(fig,.56,.458,'减少每进程占用 ≠ 减少节点总需求。池数增加还会复制\n求解器工作数组。上图为相同节点内的估算情景。',10.2)
    text(fig,.055,.395,'3  单进程、单池：完整基准尺寸的部分数组加和（GiB）',12.5,weight='bold')
    table=[]
    for sys in ['SrMnO3','LaMnO3','CsPbI3_black']:
        table.append([sys.replace('_black','')]+[f"{find(sys,case,1,1,io)['sum_rank_partial_arrays_bytes']/GIB:.2f}" for case in ['sc1_d010','sc2_d005','sc3_d005'] for io in ['minimal','medium']])
    tax=fig.add_axes([.055,.19,.89,.175]);tax.axis('off')
    tab=tax.table(cellText=table,colLabels=['材料','40 / minimal','40 / medium','320 / minimal','320 / medium','1080 / minimal','1080 / medium'],cellLoc='center',bbox=[0,0,1,1],colWidths=[.16]+[.14]*6)
    tab.auto_set_font_size(False);tab.set_fontsize(9.4)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#dce4ea');cell.set_facecolor('#edf3f7' if r==0 else 'white')
    text(fig,.055,.147,'13 份原始输出、65 项打印内存估计全部复现；最大舍入差 0.004799 MiB。',10.3)
    text(fig,.055,.11,'只计波函数缓存和三组 Davidson 数组；未计投影子、子空间矩阵、密度、增广、初始化等。\nmedium 尚未做数值重复性和存储性能验证；这张表不能单独用于决定生产内存配额。',10,color=GRAY)
    figures.append(fig)

    fig=page('完整矩阵：18 个原面板 × 4 种布局 × 2 种 I/O','每个数值均为 GiB。两图显示同一套 144 场景，分别取最大单进程与跨进程加和；均非峰值 RSS。',2)
    ordered=[]
    for row in rows:
        key=(row['system'],row['case'])
        if key not in ordered:ordered.append(key)
    cols=[(r,p,io) for io in ['minimal','medium'] for r,p in layouts]
    labels=[]
    distances={'sc1_d010':'.010','sc1_d005':'.005','sc2_d005':'.005','sc3_d005':'.005','sc3_d0025':'.0025','sc3_d00125':'.00125'}
    for sys,case in ordered:
        row=find(sys,case,1,1,'minimal');labels.append(sys.replace('MnO3','').replace('CsPbI3_black','Cs')+f"  {row['atoms']:4d} / {distances[case]}")
    matrices=[]
    for j,(field,title) in enumerate([('max_rank_partial_arrays_bytes','最大单进程估计'),('sum_rank_partial_arrays_bytes','跨进程加和估计')]):
        ax=fig.add_axes([.205+j*.385,.20,.34,.60])
        matrix=np.array([[find(sys,case,r,p,io)[field]/GIB for r,p,io in cols] for sys,case in ordered]);matrices.append(matrix.tolist())
        im=ax.imshow(matrix,aspect='auto',norm=LogNorm(vmin=.2,vmax=10000),cmap='Blues')
        ax.set_xticks(range(8),['1/1','2/1','2/2','4/2']*2,fontsize=9)
        ax.xaxis.tick_top();ax.tick_params(length=0)
        ax.set_yticks(range(18),labels if j==0 else ['']*18,fontsize=8.7)
        for i in range(18):
            for k in range(8):
                v=matrix[i,k];label=f'{v:.1f}' if v<100 else f'{v:.0f}'
                ax.text(k,i,label,ha='center',va='center',fontsize=7.9,color='white' if v>90 else NAVY)
        for y in [5.5,11.5]:ax.axhline(y,color='white',lw=2)
        ax.axvline(3.5,color='white',lw=2)
        text(fig,.205+j*.385,.872,title+' / GiB',12,weight='bold')
        text(fig,.23+j*.385,.847,'minimal',9.5);text(fig,.405+j*.385,.847,'medium',9.5)
        ax.spines[:].set_visible(False)
    cbax=fig.add_axes([.22,.127,.7,.017]);cb=fig.colorbar(im,cax=cbax,orientation='horizontal',ticks=[1,10,100,1000,10000]);cb.ax.tick_params(labelsize=8)
    text(fig,.055,.185,'行：材料缩写 / 原子数 / 位移 Å；列：R/P。相同尺寸的位移对照保留，故内存估计会重复。',9.5)
    text(fig,.055,.09,'全部基于原立方结构、截断能和 k 网格。磁性体系先将 k 点乘以两个自旋通道，再分配到池。\n例如 54 个自旋-k 条目分为 27/27；非磁性 27 个条目分为 14/13。整数余数已计入。',10,color=GRAY)
    figures.append(fig)

    fig=page('现有资源：集群容量、队列配额与当前环境','火山 OpenAPI 只读核验，2026-11-19 15:46–15:47 JST，北京区域。数据是该时点快照。',3)
    text(fig,.055,.835,'当前环境',12,weight='bold')
    text(fig,.055,.79,'lab01yzhding：1 张 A100、14 CPU、245 GiB 申请规格；\nAPI 的 SSH 地址与当前项目连接一致。容器可见内存记录约 227 GiB。',11)
    text(fig,.055,.715,'预付费 HPC 资源组共 12 台，每台 8 张 A100、1960 GiB 内存。\n下图是四个现有队列的账面容量分配，不能直接视作可调度的连续内存。',11)
    ax=fig.add_axes([.20,.39,.70,.25]);queues=resource['queues'];y=np.arange(len(queues));left=np.zeros(len(queues))
    for key,label,color in [('allocated_GiB','已分配',BLUE),('system_GiB','系统分配',GRAY),('bookkeeping_difference_GiB','账面差额',TEAL)]:
        values=np.array([q[key] for q in queues]);ax.barh(y,values,left=left,label=label,color=color,height=.58);left+=values
    ax.set_yticks(y,[q['name'] for q in queues]);ax.invert_yaxis();ax.set(xlabel='队列内存容量 / GiB',xlim=(0,15500))
    for i,q in enumerate(queues):ax.text(q['capability_GiB']+140,i,str(q['capability_GiB']),va='center',fontsize=9)
    ax.legend(ncols=3,loc='lower right',frameon=False,fontsize=9);ax.spines[['top','right']].set_visible(False)
    text(fig,.055,.315,'可据此决定的下一步',12.5,weight='bold')
    text(fig,.055,.27,'• 当前开发队列不支持 Job；训练队列 sia-thu 支持 Job，拥有 4 台节点的容量。\n• 该训练队列账面差额为 1035 GiB，API 未返回其逐节点空闲量，不能保证立即满足分配。\n• API 提供 CPU / 内存灵活配比字段；尚未进行分配预检或跨节点 MPI 实测。\n• 1080 原子 Cs 案例的 medium 部分数组估计约 2176 GiB，仍超过单节点 1960 GiB 规格。',10.7,linespacing=1.6)
    text(fig,.055,.125,'现有 DFT / NPT 继续运行。原 18 面板和 4329 个正式 SCF 范围保留；本轮未创建新资源或提交生产作业。',10.1)
    text(fig,.055,.085,'来源：固定 SHA 的 QE 7.5 源码及 13 份输出；GetDevInstance / GetResourceGroup / GetResourceQueue / GetInstanceType。\nQE 方法说明：quantum-espresso.org/Doc/INPUT_PW.html；pw_user_guide/node18.html。详细来源与全量数值见配套证据包。',9,color=GRAY)
    figures.append(fig)
    with PdfPages(PDF) as pdf:
        for i,fig in enumerate(figures,1):pdf.savefig(fig);plt.close(fig)
    checks=[]
    with fitz.open(PDF) as doc:
        assert len(doc)==3
        for i,p in enumerate(doc,1):
            for block in p.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    for span in line['spans']:
                        assert (p.rect+(-1,-1,1,1)).contains(fitz.Rect(span['bbox'])),(i,span)
            p.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(OUT/f'page_{i}.png')
            checks.append(dict(page=i,no_out_of_bounds_text=True,extracted_characters=len(p.get_text())))
    (OUT/'plotted_data.json').write_text(json.dumps(dict(analysis_sha256=sha(DATA/'local_analysis.json'),resource_summary_sha256=sha(DATA/'resource_summary.json'),page1_table=table,page2_row_keys=ordered,page2_columns=cols,page2_matrices_GiB=matrices,page3_queues=queues),indent=2))
    (OUT/'pdf_checks.json').write_text(json.dumps(dict(pages=3,pdf_sha256=sha(PDF),checks=checks,visual_review_complete=False),indent=2))
    print(json.dumps(dict(pages=3,pdf_sha256=sha(PDF),scenarios=144,calibration_fields=65)))


if __name__=='__main__':build()
