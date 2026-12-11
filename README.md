# AtomLens：原子级模型归因与物理验证

AtomLens 研究预训练机器学习力场如何利用原子、周期邻接边和局域环境预测能量、力与应力。项目以 MACE 和 CHGNet 为主要模型，在 SrMnO₃、LaMnO₃ 和 CsPbI₃ 结构上开展归因分析、干预对照和数值验证。

核心目标是建立可复核的原子级归因方法及分析工具。归因分数描述指定模型、输出目标和积分路径下的响应，不直接等于真实键能或物理因果作用。

## 功能与入口

| 内容 | 入口 | 范围 |
| --- | --- | --- |
| 坐标路径归因 | `src/atomlens/`，命令 `atomlens` | 力积分、完整性、积分网格比较、结构导出 |
| 周期消息边归因 | [结构文件工具](tools/structure_attribution/README.md) | 读入 CIF、POSCAR、extxyz；使用显式本地权重计算边归因与删边响应 |
| 交互式结果浏览 | [离线浏览器](output/interactive/atomlens_attribution_20261119/index.html) | 浏览已冻结的 16 份 MACE 系列权重 × 42 个结构结果 |
| 训练与物理验证 | `scripts/`、`configs/`、`releases/` | 训练对照、归因干预、声子数值检查、DFT 和有限温度采样分析 |

根目录 Python 包保留坐标路径方法；周期消息边工具复用经过哈希校验的门控实现。两种归因定义和输出不可直接混用。完整历史训练实现与权重记录见[实验资产索引](docs/artifact_index.md)，不能只凭当前最小包重现全部研究。

## 本地运行

建议使用独立虚拟环境。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,viz]"
atomlens smoke --calculator harmonic --steps 65 --out results/local_smoke.json
python -m pytest -q tests tools/structure_attribution/test_attribute_structure.py
```

上述谐振子检查不需要 GPU 或模型权重，只验证工具链。实际 MACE/CHGNet 推理需要相应依赖和已有权重，详见[环境说明](docs/environment.md)和[结构文件工具](tools/structure_attribution/README.md)。远端工作目录及每进程最多两张 GPU 的约束见[远端运行说明](docs/remote_runbook.md)。

## 结果与边界

历史实验已保存真实微调、同预算对照、三随机种子评估、周期边干预及数值复算记录。归因相对距离基线的表现依赖材料；磁性辅助与融合输入尚未显示稳定的跨种子收益。独立 DFT 物理参照和有限温度的时长、尺寸收敛在归档时仍未完成。

积分完整性、重复性和接口检查通过，不等于模型物理准确，也不等于归因排序最优。历史状态以各证据的时间和适用范围为准；本次目录整理没有重新运行远端实验。

## 扩展归因验证报告

扩展验证使用 120 个 CsPbI3 构型，比较 MACE 和 CHGNet，并检查积分收敛、随机/距离/范数干预对照、分层通道加和、周期对齐后的对称性和最高 1080 原子的尺寸效应。

- [LaTeX 报告源码](report/main.tex)、[编译说明](report/README.md)和[报告 PDF](report/main.pdf)。
- [原始验证数据](results/validation/)及[运行脚本](scripts/run_validation.py)、[图表生成](scripts/build_validation_report.py)、[独立覆盖核查](scripts/audit_validation.py)。

该工作继续研究预训练力场归因；没有独立 DFT 标签，因此不据此宣称物理预测精度得到验证。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `src/atomlens/` | 可安装的核心 Python 包 |
| `tools/structure_attribution/` | 结构文件推理与周期边归因工具 |
| `tests/`、`scripts/test_*.py` | 单元与专题验证 |
| `scripts/`、`configs/` | 计算、分析、绘图脚本与实验配置 |
| `docs/` | 方法、环境、资产索引与可编辑研究报告 |
| `results/` | 运行产生的结构化数值结果 |
| `output/figures/` | 实验图表及绘图数据；报告共用这些资源 |
| `output/interactive/` | 交互式结果展示 |
| `output/reports/` | 当前研究报告的唯一 PDF 输出位置 |
| `output/build/` | 编译辅助文件，可重新生成 |
| `artifacts/`、`releases/` | 原始归档、冻结实验资产和校验记录 |
| `dist/`、`tmp/` | 当前导出包、临时工作文件 |

文件存放与清理规则见[目录约定](docs/repository_layout.md)。

## 研究文档

- [方法笔记](docs/project_detailed_notes.md)与[文献基础](docs/literature_support.md)：保留早期设计背景，具体实现以代码和验证记录为准。
- [研究报告 TeX 源码](docs/research_report/main.tex)与[编译说明](docs/research_report/README.md)：XeLaTeX 编译，正文与公式可编辑。
- [当前编译结果](output/reports/research_report.pdf)：各部分采用原有证据截止时间。

在根目录运行 `powershell -ExecutionPolicy Bypass -File docs/research_report/build.ps1` 可重新编译。最终文件固定写入 `output/reports/research_report.pdf`；源码目录不再保存 PDF，不再使用 `output/pdf/`。旧文档构建材料集中保存在 `releases/document_history_20261208.zip`，不作为日常运行入口。
