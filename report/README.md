# 本地编译

使用 XeLaTeX（TeX Live 或 MiKTeX），在本目录执行两次：

```bash
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

保留 `main.tex`、`metrics.tex`、`findings.tex` 和 `figures/` 的目录关系。中文字体使用 Fandol，不需要本机安装微软雅黑等专有字体。无需 BibTeX 或 Biber。

`summary.json` 记录由原始数据生成的统计，`audit.json` 记录实验覆盖及数值检查。原始结果位于仓库 `results/validation/`，图表生成脚本是 `scripts/build_validation_report.py`。
