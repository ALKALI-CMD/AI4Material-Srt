# AtomLens：原子级模型归因与物理验证

AtomLens 研究预训练机器学习力场如何利用原子、周期邻接边和局域环境预测能量、力与应力。项目以 MACE 和 CHGNet 为主要模型，在 SrMnO₃、LaMnO₃ 和 CsPbI₃ 结构上开展归因分析、干预对照和数值验证。

核心目标是建立可复核的原子级归因方法及分析工具。归因分数描述指定模型、输出目标和积分路径下的响应，不直接等于真实键能或物理因果作用。

## 功能与入口

| 内容 | 入口 | 范围 |
| --- | --- | --- |
| 坐标路径归因 | `src/atomlens/`，命令 `atomlens` | 力积分、完整性、积分网格比较、结构导出 |
| 周期消息边归因 | [结构文件工具](tools/structure_attribution/README.md) | 读入 CIF、POSCAR、extxyz；使用显式本地权重计算边归因与删边响应 |
| 交互式结果浏览 | [离线浏览器](report/output/interactive/atomlens_attribution_20261119/index.html) | 浏览已冻结的 16 份 MACE 系列权重 × 42 个结构结果 |
| 训练与物理验证 | `experimental/`、`configs/`、`releases/` | 训练对照、归因干预、声子数值检查、DFT 和有限温度采样分析 |

根目录 Python 包保留坐标路径方法；周期消息边工具复用经过哈希校验的门控实现。两种归因定义和输出不可直接混用。完整历史训练实现与权重记录见[实验资产索引](report/reference/artifact_index.md)，不能只凭当前最小包重现全部研究。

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

历史实验已保存真实微调、同预算对照、三随机种子评估、周期边干预及数值复算记录。归因相对距离基线的表现依赖材料；磁性辅助与融合输入尚未显示稳定的跨种子收益。独立 DFT 物理参照和有限温度的时长、尺寸收敛在归档时仍未完成。

积分完整性、重复性和接口检查通过，不等于模型物理准确，也不等于归因排序最优。历史状态以各证据的时间和适用范围为准；本次目录整理没有重新运行远端实验。

## 项目报告

报告统一放在 [report/](report/) 目录：

- [当前项目进展报告](report/main.pdf)及[LaTeX 源码](report/main.tex)，含早期 CsPbI₃ 验证和最新进展。
- [较完整的研究报告](report/research_report/main.pdf)及[源码](report/research_report/main.tex)，保留原有图文推导。
- [历次报告与专题补充](report/archive/)保留在归档目录。

报告和相关资源统一保存在 `report/`；`report/output/figures/` 保存绘图资产，`report/output/interactive/` 保存交互工具。

实验脚本按主题放在 `experimental/`，文件名对照和用法见该目录的 `README.md`。该目录已加入 Git 忽略规则。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `src/atomlens/` | 可安装的核心 Python 包 |
| `tools/structure_attribution/` | 结构文件推理与周期边归因工具 |
| `tests/`、`experimental/` 中的实验测试 | 单元与专题验证 |
| `experimental/`、`configs/` | 计算、分析、绘图脚本与实验配置 |
| `report/reference/` | 方法、环境、实验记录与资产索引 |
| `results/` | 运行产生的结构化数值结果 |
| `report/output/figures/` | 实验图表及绘图数据；报告共用这些资源 |
| `report/output/interactive/` | 交互式结果展示 |
| `report/` | 报告源码、PDF 和历史报告归档 |
| `report/output/build/` | 部分报告的编译辅助文件，可重新生成 |
| `artifacts/`、`releases/` | 原始归档、冻结实验资产和校验记录 |
| `dist/`、`tmp/` | 当前导出包、临时工作文件 |

文件存放与清理规则见[目录约定](report/reference/repository_layout.md)。

## 研究文档

- [方法笔记](report/reference/project_detailed_notes.md)与[文献基础](report/reference/literature_support.md)保留早期设计背景。
- [报告目录说明](report/README.md)列出报告入口和编译方法。
