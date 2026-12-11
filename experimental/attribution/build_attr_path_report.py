"""Build the four-page measured-path supplement after full audited plots exist."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from fractions import Fraction
import argparse
import hashlib
import json
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
FIG=ROOT/'report/output/figures/attribution_path_audit_20261119'
OUT=ROOT/'report/output/pdf/teacher_attribution_paths_20261119'
ARCHIVE=ROOT/'artifacts/physical-study-20261117/attribution_path_full_audit_completed_20261119.zip'
LATEX=Path('D:/CS/ALL NOTES/texlive/2024/bin/windows/xelatex.exe')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

TEX=r'''\documentclass[UTF8,a4paper,landscape,11pt,fontset=fandol]{ctexart}
\usepackage[margin=12mm,top=15mm,bottom=14mm]{geometry}
\usepackage{amsmath,amssymb,bm,booktabs,graphicx,xcolor,fancyhdr,hyperref}
\hypersetup{colorlinks=true,urlcolor=blue!50!black,pdftitle={AtomLens：归因路径实测核验}}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{AtomLens｜完整归因路径核验}\fancyhead[R]{2026年11月19日}\fancyfoot[C]{\thepage}
\setlength{\headheight}{15pt}\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}
\newcommand{\heading}[1]{{\Large\bfseries #1}\par\vspace{1mm}}
\begin{document}
\heading{1｜全图归因与局部删边：完整实测对照}
16 份原权重 $\times$ 42 个原结构，完整 672 组；保留原两套前十边，以 33/65/129 点嵌套网格同时计算全图和删边路径。
\begin{center}\vspace{-3mm}\includegraphics[width=.98\linewidth,height=146mm,keepaspectratio]{figures/signed_paths_and_refinement.pdf}\end{center}
\vspace{-3mm}\small
\textbf{核验范围。}全部节点已独立重算；原结果复现失败 <<REPLAY_FAIL>> 组，最细网格路径闭合失败 <<CLOSURE_FAIL>> 组，均保留原判定。这里比较的是固定模型的内部响应；重复使用相同源结构，不能视为 672 个独立材料样本。图 c 的加密变化仅是经验诊断，不是积分误差界。

\clearpage
\heading{2｜差异来自哪些结构与权重？}
\begin{center}\vspace{-2mm}\includegraphics[width=.99\linewidth,height=158mm,keepaspectratio]{figures/signed_gap_full_matrix.pdf}\end{center}
\vspace{-3mm}\small
每列固定一个原结构，每行固定一份原权重；两幅图共用带符号色标。黑点表示归因与距离基线选择同一套边，叉号保留数值失败。\textbf{原始 1344 套选边中，每套十个已存储归因值均为负；符号抵消反例不是这批选择集合的直接解释。}

\clearpage
\heading{3｜实测差值与两类积分路径}
\small
\begin{center}\begin{tabular}{llrrrrr}\toprule
材料 & 选边 & \shortstack{负号端点响应\\/ 总数} & \shortstack{$|\widehat B_{129}-\widehat D|$\\中位数 / eV} & \shortstack{$|\widehat B_{129}-\widehat B_{65}|$\\中位数 / eV} & \shortstack{$|\widehat T_{129}-\widehat D|$\\最大值 / eV} & \shortstack{加密量 / 差值\\中位数}\\\midrule
<<TABLE>>
\bottomrule\end{tabular}\end{center}
\normalsize
\begin{minipage}[t]{.485\linewidth}\vspace{0pt}
\textbf{A．先把计算目标和可观察量分开}

固定结构与权重，$\bm g\in[0,1]^M$ 为边门控，$\bm\chi_S$ 为原选边集合的示性向量。若相关路径上 $E\in C^1$，则
\begin{align}
B_S&=\int_0^1\bm\chi_S^\top\nabla E(t\bm1)\,dt,\notag\\
D_S&=E(\bm1)-E(\bm1-\bm\chi_S)\notag\\
&=\int_0^1\bm\chi_S^\top\nabla E(\bm1-t\bm\chi_S)\,dt.\label{targets}
\end{align}
$\widehat B_n,\widehat T_n$ 分别为全图与删边路径的已计算积分，$\widehat D$ 为已计算的端点差。它们满足代数分解
\begin{equation}
\widehat B_n-\widehat D=
(\widehat B_n-\widehat T_n)+(\widehat T_n-\widehat D).\label{decomposition}
\end{equation}
右侧第二项检验删边路径的积分闭合；第一项比较两个路径的梯度积分。即使第二项很小，也不能把第一项等同于真实化学键能或物理因果作用。

本次额外观察了
\begin{equation}
q_S=|\widehat B_{129}-\widehat B_{65}|.\label{empirical}
\end{equation}
$q_S$ 只描述这两档离散化的变化。完整性总残差、两档接近或较小的 $q_S$，都不能单独给出任意选边子集的严格积分误差界。
\end{minipage}\hfill
\begin{minipage}[t]{.485\linewidth}\vspace{0pt}
\textbf{B．路径差只需要考察集合之间的混合导数}

令 $\bm\chi_{\bar S}=\bm1-\bm\chi_S$，并定义二维限制函数
\begin{equation}
h(x,y)=E(x\bm\chi_S+y\bm\chi_{\bar S}).\label{restricted}
\end{equation}
全图路径取 $x=y=t$，但 $B_S$ 仅积分所选边方向的 $h_x$；删边路径反向参数化后固定 $y=1$。若 $h\in C^2$，由微积分基本定理，
\begin{align}
B_S-D_S&=\int_0^1[h_x(t,t)-h_x(t,1)]\,dt\notag\\
&=-\int_0^1\!\int_t^1 h_{xy}(t,y)\,dy\,dt.\label{triangle}
\end{align}
其中 $h_{xy}=\bm\chi_S^\top H_E\bm\chi_{\bar S}$。只在 $S$ 内或只在其补集内的非线性，不会独自产生这个路径差。
\end{minipage}
\par\small
\textbf{解释范围。}式\eqref{triangle}刻画固定网络在门控空间的集合间耦合。对每个选边集合，本次仅计算相关路径的梯度与端点，没有直接测量 Hessian，也未建立严格积分误差界；不能把有限网格下的差值直接等同于精确混合导数积分或真实化学键相互作用。

\clearpage
\heading{4｜路径图、解析验证与严格误差界的条件}
\begin{minipage}[t]{.485\linewidth}\vspace{0pt}
\includegraphics[width=\linewidth,height=91mm,keepaspectratio]{figures/gate_space_triangle.pdf}

\textbf{为何 $E$ 是标量函数，部分归因仍依赖路径？}
$dh=h_x\,dx+h_y\,dy$ 的闭合路径积分为零；$B_S$ 只保留 $h_x\,dx$。沿图中三角形，左边界 $dx=0$，所以 Green 公式给出式\eqref{triangle}，并不违反完整梯度场的路径无关性。

\textbf{解析检查。}取
\[
h(x,y)=-8x-3y+2xy+3x^2y-xy^2.
\]
精确积分给出 $B_S=-16/3$、$D_S=-4$，而三角形内 $h_{xy}=2+6x-2y$ 的积分为 $4/3$，满足 $B_S-D_S=-4/3$。加性多项式与双线性项也已用有理数独立验证；这些均是解析例，不是材料数据。
\end{minipage}\hfill
\begin{minipage}[t]{.485\linewidth}\vspace{0pt}
\textbf{严格误差界还需要哪些条件？}

令 $f_S(t)=\bm\chi_S^\top\nabla E(t\bm1)$。若 $E\in C^3$，且有已验证的界
\begin{equation}\begin{aligned}
M_S&\ge\sup_{0\le t\le1}|f_S''(t)|,\\
f_S''(t)&=\bm\chi_S^\top\nabla^3E(t\bm1)[\bm1,\bm1],
\end{aligned}\label{third}\end{equation}
复合梯形法对精确节点值的误差至多为 $M_S/[12(n-1)^2]$。再设每个投影导数节点误差不超过 $\varepsilon_g$，积分累加误差不超过 $\varepsilon_\Sigma$，两端总能量各有误差界 $\varepsilon_E$，减法误差界为 $\varepsilon_-$，则
\begin{align}
|(B_S-D_S)&-(\widehat B_n-\widehat D)|\notag\\
&\le\frac{M_S}{12(n-1)^2}+\varepsilon_g+\varepsilon_\Sigma
       +2\varepsilon_E+\varepsilon_-.\label{conditional}
\end{align}
\textbf{这是条件性结论。}本次没有验证 $M_S$、模型梯度或端点能量相对精确评价的统一误差界，因此不能把式\eqref{conditional}变成已知的材料数值界。复核器的浮点求和比较容差也不能代替这些未知量。

\small\textbf{可复核的数学检查。}采用有理数精确计算，$f(t)=t^2$ 的梯形误差在 33/65/129 点均严格等于 $2/[12(n-1)^2]$；加入同向节点误差和最不利端点误差后，达到相应条件界。这是解析验证，不是真实模型的误差测量。
\end{minipage}
\par\vspace{1mm}\footnotesize
证据：完整原节点及独立审计归档 SHA-256 前缀 \texttt{<<ARCHIVE_SHA>>}。本地再次重算全部 672 组；图表、逐组数值、源码与核验记录随附。原 18 页报告及 4 页补充保持冻结版本；本补充没有给出完整 Hessian、真实键能或独立 DFT 物理精度结论。
\end{document}
'''


def conditional_bound_examples():
    results=[]
    for n in [33,65,129]:
        nodes=[Fraction(i,n-1)**2 for i in range(n)]
        trapezoid=sum((a+b)/2 for a,b in zip(nodes,nodes[1:]))/(n-1)
        bias=trapezoid-Fraction(1,3);bound=Fraction(2,12*(n-1)**2)
        assert bias==bound
        eg=Fraction(1,10**8);ee=Fraction(1,10**9)
        numerical_nodes=[v+eg for v in nodes]
        evaluated=sum((a+b)/2 for a,b in zip(numerical_nodes,numerical_nodes[1:]))/(n-1)
        endpoint_difference=-2*ee
        actual=(evaluated-endpoint_difference)-Fraction(1,3)
        total_bound=bound+eg+2*ee
        assert actual==total_bound
        results.append(dict(points=n,exact_quadrature_bias=str(bias),exact_conditional_bound=str(total_bound),equality_verified=True))
    return results


def triangle_identity_examples():
    polynomials={'additive':{(1,0):-8,(3,0):3,(0,2):-2},
                 'bilinear':{(1,1):2},
                 'mixed':{(1,0):-8,(0,1):-3,(1,1):2,(2,1):3,(1,2):-1}}
    results=[]
    for name,terms in polynomials.items():
        global_sum=sum((Fraction(c*x,x+y) for (x,y),c in terms.items() if x),Fraction())
        deletion=sum((Fraction(c) for (x,y),c in terms.items() if x),Fraction())
        # Integrate the mixed derivative over 0 <= x <= y <= 1.
        area=sum((Fraction(c*x*y,y)*(Fraction(1,x)-Fraction(1,x+y))
                  for (x,y),c in terms.items() if x and y),Fraction())
        assert global_sum-deletion==-area
        if name=='mixed':assert (global_sum,deletion,area)==(Fraction(-16,3),Fraction(-4),Fraction(4,3))
        if name=='additive':assert area==0
        results.append(dict(polynomial=name,global_sum=str(global_sum),deletion_response=str(deletion),mixed_derivative_area=str(area),identity_verified=True))
    return results


def number(value):
    if value is None:return '--'
    if value==0:return '0'
    if .001<=abs(value)<10000:return f'{value:.5g}'
    mantissa,power=f'{value:.3e}'.split('e')
    return '$'+mantissa+r'\times10^{'+str(int(power))+'}$'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-math-only',action='store_true');args=parser.parse_args()
    math_checks=dict(conditional_bounds=conditional_bound_examples(),triangle_identity=triangle_identity_examples())
    if args.check_math_only:print(json.dumps(math_checks,indent=2));return
    manifest=json.loads((FIG/'manifest.json').read_text());data=json.loads((FIG/'plotted_data.json').read_text());evidence=data['evidence']
    assert evidence['locally_reduced_cases']==672 and len(data['case_records'])==672
    assert not evidence['integration_error_bound_established'] and not evidence['physical_validation_complete']
    assert sha(ARCHIVE)==evidence['archive_sha256']
    assert all(r['selected'][s]['original_negative_edges']==10 for r in data['case_records'] for s in ['top','nearest'])
    assert data['source_sha256']==sha(ROOT/'experimental/attribution/plot_attr_path_audit.py')
    for name,digest in manifest.items():assert sha(FIG/name)==digest
    assert not OUT.exists(),'Preserve any previous report output for inspection'
    OUT.mkdir(parents=True);(OUT/'figures').mkdir();(OUT/'evidence').mkdir()
    inputs={}
    for name in ['signed_paths_and_refinement.pdf','signed_gap_full_matrix.pdf','gate_space_triangle.pdf','plotted_data.json','阅读说明.txt']:
        target=OUT/('figures' if name.endswith('.pdf') else 'evidence')/name
        shutil.copyfile(FIG/name,target);inputs[target.relative_to(OUT).as_posix()]=sha(target)
    lines=[]
    labels={'SrMnO3':r'SrMnO$_3$','LaMnO3':r'LaMnO$_3$','CsPbI3':r'CsPbI$_3$'}
    for material,label in labels.items():
        group=data['summary'][material]
        for name,selection in [('top','归因前十'),('nearest','最短距离十边')]:
            stats=group[name]
            values=[label,selection,f"{stats['endpoint_negative']}/{group['cases']}",number(stats['absolute_gap_129_eV']['median']),
                    number(stats['global_change_65_to_129_eV']['median']),number(stats['deletion_closure_absolute_eV']['maximum']),number(stats['empirical_change_to_gap_ratio'].get('median'))]
            lines.append(' & '.join(values)+r'\\')
    tex=TEX.replace('<<TABLE>>','\n'.join(lines)).replace('<<REPLAY_FAIL>>',str(evidence['original_replay_failures'])).replace('<<CLOSURE_FAIL>>',str(evidence['finest_closure_failures'])).replace('<<ARCHIVE_SHA>>',evidence['archive_sha256'][:12])
    assert '<<' not in tex
    (OUT/'main.tex').write_text(tex,encoding='utf-8')
    (OUT/'input_manifest.json').write_text(json.dumps(inputs,indent=2)+'\n',encoding='utf-8')
    (OUT/'math_checks.json').write_text(json.dumps(math_checks,indent=2)+'\n',encoding='utf-8')
    for i in range(2):
        proc=subprocess.run([str(LATEX),'-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=OUT,capture_output=True)
        (OUT/f'compile{i+1}.txt').write_bytes(proc.stdout+proc.stderr)
        if proc.returncode:raise RuntimeError('XeLaTeX failed; preserve logs')
    log=(OUT/'main.log').read_text(encoding='utf-8',errors='replace')
    assert all(x not in log for x in ['Missing character:','Overfull \\vbox','Overfull \\hbox'])
    import fitz
    doc=fitz.open(OUT/'main.pdf');assert len(doc)==4
    qa=OUT/'qa';qa.mkdir()
    for i,page in enumerate(doc):page.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(qa/f'page_{i+1}.png')
    target=OUT/'AtomLens_归因路径实测核验_20261119.pdf';shutil.copyfile(OUT/'main.pdf',target)
    (OUT/'build_checks.json').write_text(json.dumps(dict(pages=4,math_examples=6,archive_sha256=evidence['archive_sha256'],input_sha256=inputs,
        pdf_sha256=sha(target),builder_sha256=sha(Path(__file__)),visual_review_complete=False),indent=2)+'\n',encoding='utf-8')
    print('Built four pages; inspect every rendered PNG before delivery: '+str(target))


if __name__=='__main__':main()
