# 实验资产与复现入口

以下路径按当前工作区目录核对。结果与归档可能没有纳入 Git；换机器或只取得源码时，请先确认文件和权重存在。实验状态以各自记录时间为准。

| 资产 | 入口 | 用途与限制 |
| --- | --- | --- |
| 核心归因实现 | [源码](../../src/atomlens/) | 坐标路径力积分与数值检查 |
| 周期消息边工具 | [工具说明](../../tools/structure_attribution/README.md) | 结构文件与本地权重推理 |
| 预训练模型验证 | [实验数据](../../results/validation/) · [结果表](../metrics.tex) | MACE、CHGNet 的 120 个 CsPbI₃ 构型数值验证 |
| 外部结构归因 | [面板汇总](../../results/attribution_external_panel_20261117/summary.json) · [路径复算](../../results/attribution_path_full_audit_20261119/) | 42 个来源结构、16 份 MACE 权重；仅其中一份为冻结预训练权重 |
| 结构文件接口核验 | [验证收据](../archive/structure_file_cli_20261119/verified.json) · [实际输出](../../results/structure_file_cli_validation_20261119/completed.json) | 六个真实模型接口案例，不是物理精度基准 |
| DFT 与实验目录 | [结果整理索引](../../results/整理索引.md) | 按主题浏览结果；登记、完成与通过检查应分别判断 |
| 历史训练输入 | [输入归档](../../results/reproduction_inputs_delivery_20261118/inputs.zip) · [范围说明](../../results/reproduction_inputs_delivery_20261118/delivery.json) | 含数据划分和环境锁，不包含全部原始数据与权重 |
| 历史训练源码 | [源码归档](../../results/reproduction_sources_delivery_20261117.zip) · [清单](../../results/reproduction_sources_delivery_20261117/manifest.json) | 历史源码快照，不等同当前最小包 |
| 主实验重放 | [重放记录](../../results/primary_panel_replay_20261118/) | 保留不同运行模式及历史不一致结果 |
| 报告与图表 | [当前报告](../main.pdf) · [图表](../output/figures/) · [完整研究报告](../research_report/main.pdf) | 图表及证据按各自时间记录 |
| 交互浏览 | [离线 HTML](../output/interactive/atomlens_attribution_20261119/index.html) · [阅读说明](../output/interactive/atomlens_attribution_20261119/阅读说明.txt) | 需在本地浏览器打开；展示冻结面板，不执行新推理 |

旧文档中的 `releases/training_inputs_20261118/`、`releases/structure_file_cli_20261119/` 等路径在当前目录中不存在；上表指向目前保留的归档和核验记录，不能默认它们与旧目录逐文件相同。
