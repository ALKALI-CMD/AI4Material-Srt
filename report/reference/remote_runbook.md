# 远端运行说明

项目远端工作目录为 `/GenSIvePFS/users/yzhding/srt`。代码、数据、模型缓存和输出都应放在该用户目录下。每个训练过程最多使用两张 GPU；可并行的任务仍须分别检查设备占用。

本地目录整理不会同步到远端，也不会重启任务。重新运行计算前应核验实际登录状态、解释器、驱动和可用设备。

## 已有模型环境

历史环境及依赖锁见 `releases/training_inputs_20261118/environment/`。结构文件工具的调用方式见 `tools/structure_attribution/README.md`；该说明区分本地入口与历史服务器部署路径。

```bash
cd /GenSIvePFS/users/yzhding/srt
bash experimental/utilities/check_remote_gpu.sh
```

确认工作目录和环境后，再按具体实验协议运行。不要把安装模型依赖、运行训练和归因推理混为一个步骤。

## 初始工具链

`experimental/utilities/bootstrap_remote.sh`、`run_remote_model_smoke.sh` 与 `run_remote_parallel.sh` 保留早期工具链入口。它们不代表完整训练与物理验证流程。初始包通过 `experimental/reporting/package_project.ps1` 或 `.sh` 导出，上传时显式指定 `/GenSIvePFS/users/yzhding/srt` 作为目标，不使用上传脚本的历史默认目录。

## 数据与证据

模型调用日志及数值结果写入 `results/`；原始证据按实验协议归档。需要复现特定历史结果时，先按 `report/reference/artifact_index.md` 找到对应源码、权重、输入和环境记录，再执行该实验入口。
