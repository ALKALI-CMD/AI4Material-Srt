# AtomLens 项目进展报告

[项目报告 PDF](main.pdf) 和 [LaTeX 源码](main.tex) 以预训练模型可解释性为主线，综合现有归因干预与 DFT 结果。报告更新于 2026 年 12 月 11 日，各实验采用各自的记录时间。

在本目录安装 XeLaTeX、ctex 和 Droid Sans Fallback 字体后，运行两次：

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

详细图表与原始资料见正文末尾。

## 其他报告

- [完整研究报告](research_report/main.pdf)及[LaTeX 源码](research_report/main.tex)：原有图文、推导和专题补充。该报告的编译说明见 [research_report/README.md](research_report/README.md)。
- [历史报告归档](archive/)：按原交付批次保存的报告、补充、源码及核验材料。

[阶段报告与记录](notes/)集中保存在本目录。`output/figures/` 为绘图数据和图表资源，`output/interactive/` 为交互工具；实验原始数据仍在 `../results/`。
