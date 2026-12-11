"""Record verified physical-stage evidence without completing the project goal."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    relax=read(ROOT/'results/structural_relaxation_20261116/completed.json')
    replay=read(ROOT/'results/structural_relaxation_20261116/independent_replay_audit.json')
    paths=read(ROOT/'results/distortion_paths_20261116/completed.json')
    refine=read(ROOT/'results/distortion_attribution_refinement_20261116/completed.json')
    dft=read(ROOT/'results/qe_smoke_direct_20261116/decoded_audit.json')
    pseudo=read(ROOT/'data/external/sssp_1_3_0/prepared_manifest.json')
    for functional,elements in pseudo['selected'].items():
        for element,info in elements.items():
            if sha(ROOT/info['path'])!=info['sha256']:raise ValueError('Pseudopotential changed')
    if not (relax['accepted']==160 and replay['all_passed'] and replay['cases']==80 and paths['curves']==240
            and refine['passed_at_256']==12 and dft['passed'] and dft['independent_ASE_parser_agreement']):
        raise ValueError('Stage completion not established')
    worker_pids=[4054953,4056063,4056177,4056339,4056642,4056703,4056968,4057331,4057332]
    live=[]
    for pid in worker_pids:
        result=subprocess.run(['ps','-p',str(pid),'-o','stat=,args='],capture_output=True,text=True).stdout.strip()
        if result and not result.startswith('Z'):live.append(dict(pid=pid,process=result))
    checkpoint=ROOT/'results/project_checkpoint_20261116.json';state=read(checkpoint)
    state['updated_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    state['goal_complete']=False;state['active_jobs']=live
    state['completed'].update(structural_relaxation_attempts=160,structural_relaxation_accepted=160,
        relaxed_structures_independent_replay=80,distortion_curves=240,distortion_primary_integrals_passed=228,
        distortion_failed_integrals_refined_and_passed=12,qe_independent_SCF_smokes=1,new_physics_unit_checks=16)
    state['remaining']=['Independent DFT cutoff/k-point convergence and matched three-material tilt/distortion curves',
        'Three-material equilibrium-geometry phonon comparisons and independent references',
        'Three-material heating/cooling MD with multiple seeds, size/time checks and reference comparisons',
        'Final Chinese LaTeX report and reproducible delivery audit']
    state['next_action']='Register independent DFT convergence checks and magnetic input conventions; evaluate matched mode-path points; continue equilibrium phonons and temperature MD from verified relaxed structures.'
    state['runtime_notes']=dict(QE='7.5, isolated .physics-packages/qe-7.5; direct executable with 8 OMP threads works; conda OpenMPI mpiexec launch segfaults even for hostname.',
        DFT_audit='results/qe_smoke_direct_20261116/decoded_audit.json validates converged output; completed.json retains original parser failure, not a failed DFT calculation.',
        attribution='Primary 32-point checks 228/240; separate 256-point follow-up passes remaining 12. Do not erase primary failures.',
        data='SSSP 1.3.0 PBE seven elements and PBEsol Sr/Mn/O verified; interrupted initial download retained; validated range continuation completed.')
    checkpoint.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    note=ROOT/'report/notes/训练与归因阶段记录_20261116.md'
    title='## 三体系结构弛豫、受控畸变与独立 DFT 流程验证'
    if title not in note.read_text():
        text='''

## 三体系结构弛豫、受控畸变与独立 DFT 流程验证

本阶段完成模型平衡结构准备和受控路径预测，项目总体仍未完成。

- 所有 20 个固定模型，分别从公开结构和相同的 0.01 Å 扰动结构出发，对 SrMnO3、LaMnO3、黑相 CsPbI3 和独立的黄相 CsPbI3 声子对照做零外压全晶胞弛豫。160/160 次均通过预注册的优化器、最大原子力和应力阈值。每模型/体系按同模型内能量选择已收敛起点，并保留两条轨迹。
- 重新加载每个模型和选定结构，80/80 次独立 E/F/S 重算与保存结果一致。小残余力/应力仅证明驻点，不证明声子稳定、全局最低能或相变。
- 周期几何模块保留原子镜像，检查六配位、角共享连接、B 子晶格、M/R 模式的超胞奇偶兼容性。黄相 CsPbI3 不分配钙钛矿 M/R 序参量。Q2、Q3 由相对的键长对定义，只用作几何量。
- 新增物理检查共 16 项通过：弛豫 3 项、周期几何 6 项、路径及积分 5 项、QE 解析 2 项。

### 结构结果及适用范围

LaMnO3 所选公开参考构型的键长畸变幅度 sqrt(Q2²+Q3²) 约 0.2353 Å。弛豫后原始 MACE 为 0.4385 Å，普通 E/F/S 微调为 0.3718 ± 0.1153 Å，融合为 0.2300 ± 0.0252 Å；三个训练种子的离散度为样本标准差。融合在这个参考构型上的几何接近程度有所改善，不能据此宣称整体泛化、磁性机制或相变预测更准确。参考构型未按本项目精度重新做 DFT 弛豫，且泛函、U、自旋条件与训练并非完全一致。

相对所选公开参考体积，融合模型 SrMnO3 平均膨胀 7.970%，LaMnO3 膨胀 0.373%，黑相 CsPbI3 膨胀 0.193%，黄相对照膨胀 10.801%。这些是同一起点下的模型结构偏移；不能将跨泛函差异全部解释为网络架构错误。

### 受控路径与归因

同一公开参考体积下建立 2×2×2 理想立方超胞，计算 M_z、R_z、R_xy+M_z 和交替 Q2 四种路径，共 20 模型 × 3 体系 × 4 模式 = 240 条曲线。旋转参数表示线性切向位移，不是有限角度的严格刚性八面体转动；曲线极小值只是固定晶胞和其他坐标下的采样极小值。

32 点 Gauss 积分初验 228/240 通过。12 条失败均属于 CHGNet 的三组路径及其保留初始化的种子复制。保留初验失败后单独进行 64/128/256 点细化，分别有 8/8/12 条通过；256 点最大相对完备性残差约 0.01455%。本阶段曲线只移动 X 原子，A/B 坐标归因为零由路径选择决定，不能用来声称 A/B 相互作用不重要。

这些新路径尚无匹配的独立 DFT 标签，当前只能讨论模型的预测趋势和数值归因。前述外部数据、固定几何声子、内部测试各自的证据范围保持不变。

### 独立 DFT 执行与故障留痕

Quantum ESPRESSO 7.5 安装在项目 `.physics-packages/qe-7.5`，SSSP 1.3.0 PBE/PBEsol 赝势位于 `data/external/sssp_1_3_0`，归档与逐元素文件均核对发布 MD5，并记录 SHA256。首次下载中断后保留原日志和脚本，使用校验字节范围续传完成。

独立 MPI 启动器在两进程 hostname 测试也发生段错误，原失败保留。直接运行 pw.x、单 MPI 进程加 8 个 OpenMP 线程，完成公开 5 原子立方 CsPbI3 的 PBE 单点：60/480 Ry，4×4×4 k 点，无自旋极化/SOC，27 次 SCF 迭代，约 364 秒。

首次解析错误把高 verbosity 的各项力分量误计成额外原子。仅修正解析视图，保留原输出与失败记录，没有重跑 DFT。重解码 E/F/S 与 ASE 独立解析一致，验证见 `results/qe_smoke_direct_20261116/decoded_audit.json`。此单点只证明执行和解析流程跑通，不是截断能、k 网格、畸变能或声子收敛验证。

### 当前证据与后续工作

- 弛豫原始证据：`results/structural_relaxation_20261116/`。
- 受控路径：`results/distortion_paths_20261116/`；数值细化：`results/distortion_attribution_refinement_20261116/`。
- 汇总：`results/bounded_evidence_20261116/relaxation_summary.json`、`relaxation_geometry_details.json`、`distortion_paths_summary.json`，以及对应 PNG。
- 仍须完成：三体系独立 DFT 数值收敛及匹配畸变路径、平衡结构声子及独立参照、含尺寸/时间/升降温/多种子检查的 MD、最终中文 LaTeX 报告和完整交付审计。
'''
        with note.open('a') as stream:stream.write(text)
    print(json.dumps(dict(checkpoint_updated=True,active_jobs=live,goal_complete=False),ensure_ascii=False))


if __name__=='__main__':main()
