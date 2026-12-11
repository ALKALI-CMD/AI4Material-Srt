# 实验资产与复现入口

本索引区分当前工具、冻结实验和派生文档。所有实验状态以记录中的截止时间为准。

| 资产             | 位置                                                          | 用途与限制                                       |
| ---------------- | ------------------------------------------------------------- | ------------------------------------------------ |
| 核心归因实现     | `src/atomlens/`                                               | 坐标路径力积分与数值检查                         |
| 周期消息边工具   | `tools/structure_attribution/`                                | 显式结构与权重推理；内部 vendor 文件保持哈希校验 |
| 冻结训练源码     | `releases/training_sources_20261117/`                         | 历史训练实现，不等同于根目录最小包               |
| 训练输入与环境   | `releases/training_inputs_20261118/`                          | 数据划分、初始权重关联和环境锁                   |
| 完整主实验复算   | `releases/primary_model_panel_20261118/replay_summary.json`   | 20 个模型条目的复算记录，保留历史不一致结果      |
| 归因路径数据     | `releases/attribution_path_gap_20261119/`                     | 固定结构、权重、选边集合与路径细化证据           |
| 结构文件接口核验 | `releases/structure_file_cli_20261119/verified.json`          | 六个真实模型接口案例，不是新的物理精度基准       |
| 科学图表         | `report/output/figures/`                                             | 图、数据与绘图核验记录                           |
| 交互式归因浏览   | `report/output/interactive/atomlens_attribution_20261119/index.html` | 离线浏览已冻结案例                               |
| 研究报告源码     | `report/research_report/`                                       | 当前可编辑文档入口                               |
| 历史文档归档     | `releases/document_history_20261208.zip`                      | 旧排版、源码副本、旧首页和构建记录               |

原始大型实验归档继续保存在 `artifacts/` 与 `releases/` .
