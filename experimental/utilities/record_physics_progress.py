"""Persist current evidence and live-process receipts without claiming completion."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import json
from pathlib import Path
import shutil
from evaluate_bounded_test import read,sha,dump

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=ROOT/'results/bounded_evidence_20261116'


def process(receipt):
    pid=receipt['pid'];p=Path('/proc')/str(pid)
    if not (p/'cmdline').exists():return dict(pid=pid,live=False)
    command=(p/'cmdline').read_bytes().replace(b'\x00',b' ').decode(errors='replace')
    expected=receipt['command'][1]
    live=expected in command and (p/'stat').read_text().split(') ',1)[1].split()[0]!='Z'
    return dict(pid=pid,live=live,command=command)


def main():
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    ph=read(EVIDENCE/'equilibrium_phonons_summary.json');md=read(EVIDENCE/'md_timestep_summary.json')
    qe=ROOT/'results/qe_distortion_convergence_continuation_20261117';follow=ROOT/'results/equilibrium_phonon_convergence_followup_20261117'
    jobs=[]
    for system,receipt in read(qe/'launch.json').items():
        jobs.append(dict(experiment='DFT convergence',system=system,**process(receipt),status=read(qe/system/'status.json')))
    jobs.append(dict(experiment='Equilibrium phonon convergence follow-up',**process(read(follow/'launch.json')),status=read(follow/'status.json')))
    converged_qe=[]
    for file in qe.glob('*/*/completed.json'):
        row=read(file)
        if row['passed'] and row.get('magnetic_audit',{}).get('passed'):
            if sha(ROOT/row['output_path'])!=row['output_sha256']:raise ValueError('DFT output changed')
            converged_qe.append(str(file.relative_to(ROOT)))
    progress=dict(updated_at_utc=now,goal_complete=False,
        completed=dict(equilibrium_phonon_cases=ph['cases'],equilibrium_phonon_model_systems=ph['model_materials'],
            equilibrium_phonon_converged_model_systems=ph['converged_model_materials'],NVE_timestep_cases=md['cases'],NVE_passed=md['passed_cases'],
            independently_computed_mode_DFT_converged=len(converged_qe),phonon_followup_cases=len(list(follow.glob('*/*/completed.json')))),
        registered=dict(DFT_convergence_cases=30,phonon_followup_cases=49,NVE_timestep_cases=180),
        observed_jobs=jobs,converged_DFT_receipts=converged_qe,
        phonon_negative_mode_candidates=ph['negative_mode_candidates'],phonon_primary_failed_checks=ph['failed_convergence'],
        NVE_worst_by_timestep=md['worst_by_timestep'],NVE_selected_timestep_fs=md['selected_timesteps_fs'],
        notes=['All 180 time-step trajectories are 2 ps fixed-cell NVE checks; temperature-dependent NPT and heating/cooling remain to run.',
               'LaMnO3 fusion seed17 has -0.72456 THz candidate modes, but its primary size/displacement checks failed; do not yet claim converged dynamical instability.',
               'Original QE time-limit exits and failed atomic-sphere magnetization decode retained. Six converged outputs reused; two copied SCF checkpoints continued with same physical settings and processor layout.',
               'Final Hubbard spin audit for SrMnO3 cubic passed: G-AFM signs, Mn-3d moments +/-2.8053 muB, zero net magnetization. This is a projector-dependent quantity.'],
        source_sha256={name:sha(EVIDENCE/name) for name in ['equilibrium_phonons_summary.json','md_timestep_summary.json']},
        remaining=['Complete DFT cutoff/kmesh convergence and matched distortion grids for all three materials',
                   'Finish phonon numerical follow-up and obtain matched independent DFT phonon references',
                   'Run three-material heating/cooling NPT with multiple initial seeds, compatible sizes, duration/rate checks and reference comparisons',
                   'Write, compile and visually verify final Chinese XeLaTeX report and reproducible delivery'])
    dump(ROOT/'results/physical_progress_20261117.json',progress)
    checkpoint=ROOT/'results/project_checkpoint_20261116.json';previous=read(checkpoint)
    archive=ROOT/'results/project_checkpoint_before_physics_20261117.json'
    if not archive.exists():shutil.copy2(checkpoint,archive)
    previous.update(updated_at_utc=now,goal_complete=False,active_jobs=[j for j in jobs if j['live']],remaining=progress['remaining'],
        next_action='Audit continued QE outputs and finish numerical phonon follow-up; register/run heating-cooling NPT from verified cells using the checked 1 fs time step, then size/time/seed checks and independent references.')
    previous['completed'].update(progress['completed']);previous['physics_progress_path']='results/physical_progress_20261117.json'
    previous['runtime_notes']['phonons']='Primary equilibrium phonons: 320 cases, 69/80 model-system checks pass, 11 in a separately registered 49-case follow-up. Initial ASR=1 failure and all original numerical failures retained.'
    previous['runtime_notes']['DFT_continuation']='Same QE binary and one MPI rank / 8 OMP threads. Verified clean max_seconds exits resumed from copied electronic checkpoints. New output folder results/qe_distortion_convergence_continuation_20261117.'
    dump(checkpoint,previous)
    doc=ROOT/'report/notes/训练与归因阶段记录_20261116.md';text=doc.read_text();marker='## 2026-11-17：平衡结构声子、时间步验证和 DFT 续算'
    if marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='20 个固定模型在三种主体系及黄相对照的 80 个已验证驻点完成 320 组声子计算。保留实际弛豫晶胞，不使用近似空间群对称化；每原子三个方向的正负位移，减去未位移基线力，使用紧凑力常数。最初一次 ASR/置换修正未收敛，独立后续采用 10 次修正并保持原 1e-8 eV/Å² 阈值，复用同一份位移力，原失败记录保留。解析 FCC 弹簧色散、多原子晶胞及实际失败案例的紧凑/完整力常数交叉检查均通过。\n\n'
        text+='主计算中 69/80 个模型—体系组合通过最后的超胞与位移检查，11 个未通过：SrMnO3 六个、LaMnO3 五个；黑相和黄相 CsPbI3 各 20 个均通过。LaMnO3 融合 seed17 在主计算中出现最低约 -0.72456 THz、11 个低于 -0.1 THz 的采样模式，但该案例尚未通过数值收敛，暂作软模候选。已经单独注册 49 组进一步位移/尺寸计算，阈值、权重和结构不变。\n\n'
        text+='三种主体系、20 个模型分别完成 0.5/1/2 fs、2 ps 的固定晶胞 NVE 检查，共 180 组，均通过预注册能量漂移/波动阈值。三档时间步从完全相同的位置与动量出发，逐案独立核验。初始动量按 1000 K、3N-3 个自由度生成，运行过程不控温；这不是平衡 1000 K 的采样。按预注册规则，60 个模型—体系组合均选 1 fs 供后续模拟。1 fs 下最差总能量范围约 0.12893 meV/atom，最差线性漂移约 0.02620 meV/atom/ps。变温 NPT、尺寸/时长/速率/初始种子检查仍未完成。\n\n'
        text+='独立 DFT 收敛网格已注册 30 个单点。Sr 使用 PBEsol、Mn-3d Ueff=3 eV、G-AFM 初态；La 使用 PBE、Ueff=3.5 eV、沿 z 的 A-AFM 初态；Cs 使用 PBE 非自旋极化。氧化物用 ortho-atomic 投影与 0.05 eV Gaussian 展宽；不宣称与 MPtrj 或不同投影的 VASP U 完全等价。当前六个已收敛输出经过独立 E/F/S 审计并复用。Sr 的最终 Mn-3d 投影磁矩为正负 2.8053 μB，G-AFM 符号和零总磁矩检查通过。两次计算确实触发 QE 的 14400 秒时限，已保留原始输出，逐文件校验并复制 restart 数据，在新目录续算；新时限为 86400 秒，泛函、赝势、U、电子收敛、k 点、截断能和并行布局未改动。\n\n'
        text+='证据：`results/bounded_evidence_20261116/equilibrium_phonons_summary.json`、`md_timestep_summary.json`、相邻 PNG，以及 `results/physical_progress_20261117.json`。这些记录不替代尚未完成的独立 DFT 畸变/声子参照或最终 LaTeX 报告。\n'
        doc.write_text(text)
    print(json.dumps(dict(updated_at=now,completed=progress['completed'],live_jobs=sum(j['live'] for j in jobs))))


if __name__=='__main__':main()
