# 环境与运行范围

## 本地开发

`pyproject.toml` 定义 Python ≥ 3.10，以及 ASE、NumPy、SciPy、PyTorch 依赖。`dev` 增加 pytest，`viz` 增加绘图库，`models` 增加 MACE/CHGNet。建议分别管理本地工具环境和远端模型环境，不要把当前最小安装声明当成历史训练的锁定环境。

2026-12-08 本机实际检查：Python 3.13.3、atomlens 0.1.0、PyTorch 2.12.0、ASE 3.28.0、NumPy 2.2.5、SciPy 1.15.3、pytest 9.0.3。当前解释器未安装 mace-torch 或 chgnet；已运行的 18 项检查只覆盖核心工具和结构文件组件。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,viz]"
python -m pytest -q tests tools/structure_attribution/test_attribute_structure.py
```

## 模型推理与历史复现

历史训练环境信息保存在[输入归档](../../results/reproduction_inputs_delivery_20261118/inputs.zip)的 `environment/` 中，包括 `requirements.torch.lock`、`requirements.non_torch.lock`、导入检查与协议。旧的 `releases/training_inputs_20261118/environment/` 路径在当前工作区不存在。安装模型依赖前，按目标平台和这些记录选择环境；不要在现有实验环境中直接升级所有包。

结构文件工具需要显式 `--checkpoint`，不会自动下载权重。支持的是 MACE 模型对象和 CHGNet `from_file` 文件；训练得到的任意状态字典不能直接充当该接口权重。

本次整理没有连接远端、启动训练或修改服务器环境。远端资源和运行状态需在下一次计算前重新核验。

## 文档编译

研究报告使用 XeLaTeX 和 xdvipdfmx。本机为 TeX Live 2024，中文使用 Windows 系统 TrueType 字体。入口为 `report/research_report/build.ps1`，详细路径与字体配置见同目录 README。

## 本地文件

`.venv/`、缓存、编译产物、临时目录、导出包和本地 SSH 密钥不属于源码。忽略规则见 `.gitignore`。当前工作目录没有 `.git` 元数据；本次整理没有初始化 Git，也没有改动外部虚拟环境。
