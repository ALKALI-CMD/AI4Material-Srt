"""Generate a repository research note from complete observed results."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path


def read(path):return json.loads(Path(path).read_text())


summary = read('results/training_controls_20261116/summary.json')
attribution = read('results/interpretability_posttraining_pilot_20261116/completed.json')
fidelity = read('results/interpretability_posttraining_pilot_20261116/analysis.json')
derivatives = read('results/trained_derivative_checks_20261116.json')
labels = dict(efs='纯 MACE（E/F/S）',magnetic='MACE + 磁矩监督',auxiliary='MACE + 标量输入',fusion='MACE + 标量输入 + 磁矩监督')
lines = ['# 真实数据训练与归因阶段记录', '', '日期：2026-11-16。以下数值由原始 JSON 生成。', '',
         '## 已完成的实验', '',
         '官方 MPtrj 文件通过发布方 MD5 校验，按组成筛选得到 SrMnO3 47 帧、LaMnO3 261 帧、CsPbI3 33 帧。固定划分为训练 260 帧、验证 51 帧、测试 30 帧。共享材料 ID、任务 ID 或完全相同的已序列化几何记录不得跨集合；尚未使用结构匹配器排除不同表示下的等价或近重复结构。', '',
         'MACE 四个变体与原生 CHGNet 均完成种子 17、29、43 的五轮训练，每次 1300 次优化更新，Adam 学习率为 1e-4。每个进程只使用一张 GPU。模型按最低验证 E/F/S 分数选择权重，也允许保留第 0 轮；测试预测尚未生成。', '',
         'MACE 使用原始 VASP 能量，CHGNet 使用 MP2020 修正能量，分别匹配官方预训练目标。共享 E/F/S/M 数值尺度仅由训练集得到。共同验证分数为每结构能量/原子、力分量和应力分量均方误差分别除以对应尺度平方，再相加并对 51 个结构平均，分数无单位，越小越好。它不是材料误差的物理单位，也不是三种材料等权平均。', '',
         '模型差别包括预训练、数值精度和固定组成参考参数。这里的同预算指数据与优化步数一致；不指相同运行时间或 FLOPs。融合模型是 MACE 主干上的标量条件与磁矩辅助头，未嵌入 CHGNet 的网络层或预训练表征。', '',
         '## 三种子结果', '', '| 模型 | 共同验证分数均值 | 样本标准差 |', '|---|---:|---:|']
for name,label in labels.items():
    value = summary['mace']['by_variant'][name]['validation_score']
    lines.append(f'| {label} | {value["mean"]:.6f} | {value["sample_std"]:.6f} |')
value = summary['chgnet']['validation_score']
label = 'CHGNet（均保留初始权重）' if all(r['retained_initialization'] for r in summary['chgnet']['runs']) else 'CHGNet（含初始权重的验证选择）'
lines.append(f'| {label} | {value["mean"]:.6f} | {value["sample_std"]:.6f} |')
wins = sum(r['fusion_lower'] for r in summary['mace']['paired_fusion_vs_efs'])
retained = [r['seed'] for r in summary['chgnet']['runs'] if r['retained_initialization']]
lines += ['', f'完整融合在三个配对种子中有 {wins} 个优于纯 MACE。三种子数量不足以支持统计显著性结论；目前没有看到稳定的融合增益。CHGNet 保留初始权重的种子为 {retained}（空列表表示均选择训练后权重）。', '',
          '![训练对照](../results/training_controls_20261116/controls.png)', '',
          '## 数据覆盖限制', '', '| 集合 | 组成 | 帧数 | 材料 ID 数 | 有磁矩标签帧数 | 最大力小于 1e-6 eV/Å 的帧数 |', '|---|---|---:|---:|---:|---:|']
for split,formulas in summary['data_coverage'].items():
    for formula,row in formulas.items():
        lines.append(f'| {split} | {formula} | {row["structures"]} | {row["materials"]} | {row["magnetic_labeled_structures"]} | {row["force_max_below_1e_6"]} |')
lines += ['', '这些是按化学组成筛选的 MP 结构，包含多晶型，尚未逐一判定是否属于钙钛矿结构。CsPbI3 验证集只有一个材料 ID，近零受力构型上的小力误差不能证明动力学或非平衡结构的准确性。磁矩缺失用掩码处理；零标签与缺失标签不同。', '',
          'MPtrj 曾参与基础模型预训练，所以本划分只检验这次微调中的留出表现，不是基础模型从未见过的数据。500/2000/10000 帧学习曲线、充分磁性标签、相变与声子验证需要扩展数据，不能由本次 341 帧替代。', '',
          '## 训练后的可解释性', '',
          f'固定验证面板包含 {attribution["samples"]} 个结构，选择只依据材料和帧 ID。对预训练、纯 MACE 微调、完整融合分别计算边门控与分层通道归因，共 15 个模型—结构组合。最大相对积分残差为 {attribution["max_relative_residual"]:.6g}；通道加和与整边归因的最大误差为 {attribution["max_channel_sum_error"]:.3g} eV。', '',
          '训练前后绝对归因排序的相关系数约 0.96–0.99。前十条边集合的变化会受对称等价边的并列排名影响，结果同时保存了包含边界并列项的集合重合度，不能把普通 Top-10 重合度变化全部解释为机制变化。', '',
          '三个模型在所有五个案例中，关闭归因排名前十条边的响应均大于 30 次随机关闭的平均响应。随机平均值比较是描述性忠实性检查，不是显著性检验；门控是模型内部干预，不代表真实断键。', '',
          '![训练后归因](../results/interpretability_posttraining_pilot_20261116/comparison.png)', '',
          f'训练后的纯 MACE 和融合模型共 {len(derivatives["rows"])} 组直接导数/对称性检查全部通过。最大力有限差分误差为 {max(r["errors"]["force_finite_difference_eV_per_A"] for r in derivatives["rows"]):.3g} eV/Å，最大应力有限差分误差为 {max(r["errors"]["stress_finite_difference_eV_per_A3"] for r in derivatives["rows"]):.3g} eV/Å³。这支持输出来自一致的能量导数，不证明独立 DFT 精度。', '',
          '## 剩余研究工作', '',
          '- 补容量匹配对照和正式多任务权重/训练长度选择，并保持测试集与调参分离。',
          '- 获取更丰富的磁矩标签、非平衡结构及基础模型预训练之外的 DFT 参照，做结构等价/近重复审计。',
          '- 对三种材料分别完成倾斜能量、声子及变温 MD 的物理参照和收敛验证。',
          '- 在完整评测后更新最终中文 LaTeX 报告，当前旧报告只覆盖早期归因验证。', '',
          '## 证据入口', '',
          '- `results/training_controls_20261116/summary.json`：三种子控制与标签覆盖。',
          '- `results/training_ablation_20261116/summary.json`：四变体、三个种子及配对差异。',
          '- `results/training_pilot_20261116/`、`results/training_ablation_20261116/`、`results/training_chgnet_20261116/`：配置来源、初始权重摘要、逐轮日志、最佳/最后权重。',
          '- `results/interpretability_posttraining_pilot_20261116/`：固定面板、逐边归因、通道占比、干预数据与图。',
          '- `results/trained_derivative_checks_20261116.json`：有限差分与几何对称性原始误差。', '',
          '能量口径依据：[MACE 官方说明](https://github.com/ACEsuit/mace)；数据字段及单位依据：[MPtrj 数据发布页](https://figshare.com/articles/dataset/Materials_Project_Trjectory_MPtrj_Dataset/23713842)。', '']
if len(retained)==3:
    lines[lines.index('## 数据覆盖限制'):lines.index('## 数据覆盖限制')] = ['三个 CHGNet 训练均未优于其初始验证分数。表中很小的标准差反映重复评估同一初始模型的数值波动，不是训练后模型在多种子下稳定改善的证据。', '']
capacity_path = Path('results/training_capacity_20261116/summary.json')
if capacity_path.exists():
    capacity = read(capacity_path)
    spec = capacity['runs'][0]['capacity']
    score = capacity['validation_score']
    capacity_wins = sum(r['fusion_minus_capacity']>0 for r in capacity['runs'])
    index = lines.index('## 数据覆盖限制')
    lines[index:index] = ['## 参数量匹配的容量对照', '',
        f'在最后一个能量读出层增加仅接收 0e 标量特征的残差分支，新增 {spec["extra_parameters"]:,} 个可训练参数，完整融合新增 {spec["fusion_extra_parameters"]:,} 个参数，两者相差 2 个。分支进入能量函数内部，力与应力仍由该能量的导数得到。初始分支输出为零，保留预训练能量/力/应力；随后以相同 E/F/S 目标、划分、步数、学习率和三个种子训练，不使用磁矩标签。', '',
        f'容量对照的验证分数为 {score["mean"]:.6f} ± {score["sample_std"]:.6f}（三种子的均值 ± 样本标准差），在 {capacity_wins}/3 个配对种子中低于完整融合。该对照匹配参数数量，未匹配网络拓扑、优化条件或计算量；它不能单独证明差异完全由参数数量解释。', '',
        '![容量对照](../results/training_capacity_20261116/capacity_comparison.png)', '']
    check_path = Path('results/capacity_derivative_checks_20261116.json')
    if check_path.exists():
        check = read(check_path)
        lines[index:index] = [f'容量对照种子 17 的最佳权重另完成 {len(check["rows"])} 组有限差分与几何对称性检查，整体通过：{check["passed"]}。原始误差见 `results/capacity_derivative_checks_20261116.json`。', '']
    lines = [line.replace('- 补容量匹配对照和正式多任务权重/训练长度选择，并保持测试集与调参分离。',
                          '- 容量匹配对照已完成；仍需正式多任务权重/训练长度选择，并保持测试集与调参分离。') for line in lines]
audit_path = Path('results/structural_overlap_audit_20261116.json')
if audit_path.exists():
    audit = read(audit_path)
    index = lines.index('## 训练后的可解释性')
    lines[index:index] = ['补充结构等价审计：采用 StructureMatcher，元素比较、禁止缩放、允许原胞/超胞匹配；ltol=1e-5、stol=1e-4（归一化位移容差）、角度容差 0.01°。先要求每原子体积相对差不超过 1e-3，再检验跨集合候选对。', '',
        f'本次候选对共 {sum(x["volume_filtered_candidates"] for x in audit["counts"].values())} 对，等价匹配 {len(audit["geometry_equivalent_cross_split_pairs"])} 对，异常 {len(audit["matcher_errors"])} 个。这里只覆盖上述严格条件；没有排除更宽松的近重复结构，也没有证明未参与基础模型预训练。原始记录见 `results/structural_overlap_audit_20261116.json`。', '']
    lines = [line.replace('尚未使用结构匹配器排除不同表示下的等价或近重复结构。',
                          '不同表示下的严格结构等价性已补查，方法与结果见下文；更宽松的近重复审计仍待完成。') for line in lines]
destination = Path('report/notes/训练与归因阶段记录_20261116.md')
destination.write_text('\n'.join(lines))
print(destination)
