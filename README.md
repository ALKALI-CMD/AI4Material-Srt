# AtomLens：原子级模型归因与物理验证

AtomLens 研究预训练机器学习力场如何利用原子、周期邻接边和局域环境预测能量、力与应力。项目以 MACE 和 CHGNet 为主要模型，在 SrMnO₃、LaMnO₃ 和 CsPbI₃ 结构上开展归因分析、干预对照和数值验证。

核心目标是建立可复核的原子级归因方法及分析工具。归因分数描述指定模型、输出目标和积分路径下的响应，不直接等于真实键能或物理因果作用。

## 功能与入口

| 内容 | 入口 | 范围 |
| --- | --- | --- |
| 当前可解释性报告 | [报告 PDF](report/main.pdf) · [LaTeX 源码](report/main.tex) | 预训练模型拆解、现有干预与 DFT 对照、研究结论和资源约束 |
| 归因与 DFT 图表 | [冻结 MACE 选边对照](report/output/figures/interpretability_overview/frozen_attribution.png) · [冻结模型与 DFT](report/output/figures/interpretability_overview/dft_sentinel.png) | 分开展示冻结模型、距离基线和所选结构上的 DFT 计算；完整解释见报告 |
| 坐标路径归因 | [核心实现](src/atomlens/attribution.py) · [命令行](src/atomlens/cli.py) | 沿结构路径积分力，分析模型能量差及数值完整性 |
| 周期消息边归因 | [结构文件工具与用法](tools/structure_attribution/README.md) | 读取 CIF、POSCAR、extxyz，使用本地权重计算边归因和删边响应 |
| 交互式结果浏览 | [离线浏览器](report/output/interactive/atomlens_attribution_20261119/index.html) · [使用说明](report/output/interactive/atomlens_attribution_20261119/阅读说明.txt) | 16 份 MACE 系列权重 × 42 个结构；其中 1 份为冻结预训练权重，其余包括微调权重 |
| 实验与 DFT 证据 | [结果整理索引](results/整理索引.md) · [实验脚本](experimental/README.md) · [资产索引](report/reference/artifact_index.md) | 查看归因、DFT、历史训练及相关审计，按各记录中的完成状态解读 |

离线浏览器是本地 HTML 文件，请在文件管理器中打开 `report/output/interactive/atomlens_attribution_20261119/index.html`。如果当前界面不能直接预览该链接，可复制文件路径到本机浏览器；浏览器展示已有结果，不会运行模型。

坐标路径和周期边门控是不同的归因定义，输出不能直接混用。实验目录中的权重、数据和历史环境并不一定随源码分发；具体以[资产索引](report/reference/artifact_index.md)及实际文件为准。

## 本地运行

建议使用独立虚拟环境。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,viz]"
atomlens smoke --calculator harmonic --steps 65 --out results/local_smoke.json
python -m pytest -q tests tools/structure_attribution/test_attribute_structure.py
```

上述谐振子检查不需要 GPU 或模型权重，只验证工具链。实际 MACE/CHGNet 推理需要相应依赖和已有权重，详见[环境说明](report/reference/environment.md)和[结构文件工具](tools/structure_attribution/README.md)。远端工作目录及每进程最多两张 GPU 的约束见[远端运行说明](report/reference/remote_runbook.md)。

## 结果与边界

冻结 MACE 和 CHGNet 的 CsPbI₃ 扩展实验分别在 120 个构型上达到预设积分残差目标。42 结构面板中，冻结 MACE 的归因前十边相对最近距离基线并非处处更强；16 份权重的 672 个组合包含微调模型和重复结构，不能看作独立样本。

已有 DFT 结果包括 CsPbI₃ 的计算参数的收敛检查和固定晶胞畸变扫描，以及 SrMnO₃ 的网格检查和失败记录；相应计算状态及已有模型对照见[当前报告](report/main.pdf)。积分检查和模型内部干预不等于真实键能的直接验证，DFT 对照也应按材料和计算条件分别解释。

## 项目报告

报告统一放在 [report/](report/) 目录：

- [当前项目进展报告](report/main.pdf)及[LaTeX 源码](report/main.tex)，以预训练模型可解释性为主线，含归因图表、DFT 对照和现有证据判断。
- [较完整的研究报告](report/research_report/main.pdf)及[源码](report/research_report/main.tex)，保留原有图文推导。
- [历次报告与专题补充](report/archive/)保留在归档目录。

报告和相关资源统一保存在 `report/`；`report/output/figures/` 保存绘图资产，`report/output/interactive/` 保存交互工具。

历史实验脚本按主题放在 [experimental/](experimental/README.md)；[图表生成脚本](scripts/plot_interpretability_overview.py)使用当前工作区已有结果。`scripts/` 在本工作区被 Git 忽略，分发时需确认所需文件已包含。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `src/atomlens/` | 可安装的核心 Python 包 |
| `tools/structure_attribution/` | 结构文件推理与周期边归因工具 |
| `tests/`、`experimental/` 中的实验测试 | 单元与专题验证 |
| `experimental/`、`scripts/`、`configs/` | 历史实验脚本、当前报告绘图脚本与实验配置 |
| `report/reference/` | 方法、环境、实验记录与资产索引 |
| `results/` | 运行产生的结构化数值结果 |
| `report/output/figures/` | 实验图表及绘图数据；报告共用这些资源 |
| `report/output/interactive/` | 交互式结果展示 |
| `report/` | 报告源码、PDF 和历史报告归档 |
| `releases/` | 当前保留的部分冻结资产和校验记录 |

文件存放与清理规则见[目录约定](report/reference/repository_layout.md)。

## 研究文档

- [方法笔记](report/reference/project_detailed_notes.md)与[文献基础](report/reference/literature_support.md)保留早期设计背景。
- [报告目录说明](report/README.md)列出报告入口和编译方法。
