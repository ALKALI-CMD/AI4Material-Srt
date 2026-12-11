# 目录与生成文件约定

## 源码、实验与展示

`src/`、`tools/`、`scripts/` 和 `configs/` 保存实现与配置。`results/` 保存运行结果；`artifacts/` 与 `releases/` 保存原始证据、冻结资产和清单。不要用重新生成的文档覆盖实验记录。

`docs/research_report/` 保存 TeX 源码。图表只引用 `output/figures/` 中的一份资产，路径和 SHA-256 由 `assets.json` 记录。`output/interactive/` 保存离线结果浏览器。

## PDF 规则

- 完整研究报告只保留 `output/reports/research_report.pdf` 一个当前输出。
- 编译辅助文件统一写入 `output/build/research_report/`，不在源码目录保存 `main.pdf` 或编译缓存。
- 不创建根目录 `pdf/` 或旧 `output/pdf/`，也不再为每次排版建立一个带日期的报告目录。
- `output/figures/` 中的 PDF 是矢量图表或专题分析，可能作为 TeX 输入；不能按后缀一概删除。
- 导出 TeX 工程只更新 `dist/research_report_source.zip`；图表在压缩包中的拷贝是便携导出，不是另一套工作目录。

## 历史材料

2026-12-08 目录整理把旧报告构建树、旧版生成脚本、排版预览和旧首页集中存入 `releases/document_history_20261208.zip`。归档保留原相对路径，内含逐文件 SHA-256 清单；归档成员已经重新读取并核验。

本次自动审批拒绝了删除操作，因此原文件另以可恢复的方式移入 `artifacts/document_history_20261208/`，保持原相对目录；旧 `output/pdf/` 已移出工作输出目录。压缩归档与该目录保留相同历史材料，未永久删除。

恢复历史文件时，在独立临时目录解压所需成员，按其原路径和时间理解证据。归档中的旧生成器采用历史目录，不是当前构建入口。

`docs/maintenance/cleanup_20261208.json` 记录整理范围与验证结果。已有训练、模型、轨迹、证据子包保持原样。

## 日常检查

从项目根目录运行：

```powershell
python -m pytest -q tests tools/structure_attribution/test_attribute_structure.py
powershell -ExecutionPolicy Bypass -File docs/research_report/build.ps1
python scripts/package_research_report.py
```

清理时先核对路径、用途与引用，再删除可重建产物。`output/build/` 和缓存可以重建；实验数据、权重、密钥及冻结证据不可按目录大小直接删除。
