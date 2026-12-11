# 从结构文件计算消息边归因

这个入口接受 ASE 可读的 CIF、POSCAR、extxyz 等结构文件，调用已有的 MACE 或 CHGNet 预训练权重，计算周期消息边的积分梯度归因，并导出排名、结构和统计图。它复用 `vendor/` 中逐字节保留的原门控实现，导入前校验哈希；不修改项目的冻结实验。

与离线归因浏览器的区别：本入口会对输入文件执行新的模型推理；浏览器展示已经完成的 16 份 MACE 系列权重 × 42 个结构的历史结果。这里的检查不会改变原实验的判定。

## 本地代码入口

当前项目中的入口是 `tools/structure_attribution/attribute_structure.py`。安装模型依赖并准备相应本地权重后，在项目根目录运行：

```powershell
python tools/structure_attribution/attribute_structure.py --structure tools/structure_attribution/examples/SrMnO3.extxyz --model mace-mp --checkpoint <本地模型文件> --device cpu --out results/my_structure_mace
```

`<本地模型文件>` 必须替换为实际预训练模型路径。环境与历史依赖锁见 `report/reference/environment.md`。下方带日期的工具路径是历史服务器部署位置，与当前本地源码位置不同。

## 在已有服务器环境中运行

工作目录是 `/GenSIvePFS/users/yzhding/srt`，解释器为 `.venv-gpu/bin/python`。新增入口位于 `tools/structure_attribution_20261119/`。例如：

```bash
CUDA_VISIBLE_DEVICES=0 XDG_CACHE_HOME=/GenSIvePFS/users/yzhding/srt/.cache/structure_file_tool MPLCONFIGDIR=/GenSIvePFS/users/yzhding/srt/.cache/structure_file_tool/matplotlib .venv-gpu/bin/python tools/structure_attribution_20261119/attribute_structure.py \
  --structure tools/structure_attribution_20261119/examples/SrMnO3.extxyz \
  --model mace-mp \
  --checkpoint .model-assets/attribution_mace_mp0_20231210.model \
  --device cuda --steps 33 65 129 --out results/my_structure_mace
```

CHGNet 使用项目虚拟环境内已有的原始预训练文件：

```bash
CUDA_VISIBLE_DEVICES=0 XDG_CACHE_HOME=/GenSIvePFS/users/yzhding/srt/.cache/structure_file_tool MPLCONFIGDIR=/GenSIvePFS/users/yzhding/srt/.cache/structure_file_tool/matplotlib .venv-gpu/bin/python tools/structure_attribution_20261119/attribute_structure.py \
  --structure tools/structure_attribution_20261119/examples/LaMnO3.extxyz \
  --model chgnet \
  --checkpoint .venv-gpu/lib/python3.12/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar \
  --device cuda --steps 33 65 129 --out results/my_structure_chgnet
```

单次推理使用一个设备，默认两个 CPU 线程。运行大型结构前应检查显存，不要干扰正在进行的大尺寸轨迹。`validate_real_models.py` 中的项目验证会等待至少 60000 MiB 空闲显存，并避开正在运行的 `size_check` 轨迹；普通文件入口不会自动管理其他实验。

输入和权重均来自显式本地文件，不触发权重下载。`--checkpoint` 对 MACE 接受序列化的 MACE 模型文件，对 CHGNet 接受其 `from_file` 格式；项目训练产生的 `best.pt` 状态字典需使用原训练复现加载器，不可直接传给这个参数。

## 文件、帧与结果

- `--structure` 指定文件。多帧文件必须用 `--frame 0` 等选定一帧，支持负索引；不默认选择最后一帧。
- CIF 的无序占位和部分占位需先构造明确的有序结构。原子编号以 ASE 实际读入顺序为准，读入后的完整结构存入结果。
- CHGNet 接受三维周期晶体；MACE 可接受其模型支持的分子和周期结构。实际元素和局域环境适用性仍取决于所提供模型。
- `--steps` 指定嵌套积分网格，默认 33、65、129 点。各档都保存完整逐边值；加密变化是经验检查，不是严格误差界。
- `--top-k` 默认 10，比较归因绝对值前列与距离最近的同数量边，分别保存带符号删边响应。并列分数使用原图中稳定顺序。
- `--out` 必须是新目录。既有结果不会被覆盖；成功生成文件但完整性检查未通过时退出码为 3，检查失败的数值仍完整保留。运行异常写入 `failure.json`。

每次输出：

| 文件 | 内容 |
| --- | --- |
| `result.json` | 模型及输入哈希、读入结构、环境、完整周期边、各档积分和干预响应 |
| `edges.csv` | 全部边的带符号归因、排名、两端原子编号及元素、镜像位移、距离 |
| `attribution.png` | 三维结构和前列周期边、归因柱状图、积分完整性残差 |
| `attributed_structure.extxyz` | 结构及边分数向两端均分的显示数组 |
| `completed.json` | 文件哈希与数值检查结果；出现该文件不等于数值检查通过 |

周期边端点使用 `r_j + S @ cell`，保留同原子不同镜像、不同跨胞方向；不会只按原子对编号合并。extxyz 的原子数组只是边分数的等分显示，不是独立估计的原子归因。

## 方法范围

MACE 对消息张量积输出乘标量门，CHGNet 对对应键权重通道门控。不同网络的门控位置不同，不能仅凭数值大小直接比较两模型的真实相互作用强弱。图中的边也不自动等于化学键。

分数是全局同时开启各门路径上的积分；关闭一组边后的能量变化是另一个计算问题，两者单独记录。全关门能量通常不等于孤立原子能。完整性使用 `|sum(A) − (E_full−E_closed)| / max(|E_full−E_closed|, 1 eV)` 和原项目的 `1e-3` 条件；通过该条件不能证明物理正确或排序忠实。

## 验证

组件检查覆盖多帧输入、原子顺序、斜晶胞、自身镜像边、端点显示分配和非法边，另含 CIF、POSCAR 读入与部分占位拒绝，共十一项：

```bash
python -m pytest -q tools/structure_attribution/test_attribute_structure.py
```

真实验证完整覆盖 MACE/CHGNet × SrMnO3/LaMnO3/CsPbI3，每例用 33、65 点积分及两套前十边干预。MACE 的 33 点输出与原始冻结记录逐边复算比较；所有模型检查完整 CSV 导出。结果以验证收据为准，不把这六次接口检查当作新的材料精度基准。
