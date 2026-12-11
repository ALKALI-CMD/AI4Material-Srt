"""Independent arithmetic replay of six completed Sr/La velocity groups.

No new physical acceptance criterion is introduced. All remaining groups stay
pending in the source snapshot; this figure is descriptive, not a ranking of
physical accuracy or a test across multiple training seeds.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[2]
NAME = 'npt_trained_velocity_snapshot_20261119'
ARCHIVE = ROOT / 'artifacts/physical-study-20261117' / (NAME + '.zip')
OUT = ROOT / 'releases/npt_trained_velocity_20261119'
FIG = ROOT / 'report/output/figures/npt_trained_velocity_20261119'
PANEL = 'results/npt_sensitivity_comparisons_20261119'
AUDIT = 'results/npt_full_plan_audit_20261119'
MD = 'results/npt_heating_cooling_20261117'
SYSTEMS = ['SrMnO3', 'LaMnO3']
MODELS = ['frozen_mace', 'frozen_chgnet', 'efs_seed17']
SEEDS = [37, 73, 109]
FIELDS = ['mean_JT_amplitude_A', 'mean_rotation_magnitude_degrees',
          'mean_BXB_angle_degrees', 'mean_Q2_A', 'mean_Q2_staggered_xy_A',
          'temperature_K_dof3N', 'volume_A3_per_atom'] + [
              f'{m}_{i}_degrees' for m in ['R', 'M'] for i in range(3)]
PROTOCOLS = {
    PANEL: '67e34251a5e2f0fcb252180e9b59b19c2ded19301733bda3ed3d5ca04875910a',
    AUDIT: 'bccda6f614a7537f92f6e3a92252ef2ea6f5722575ad94752a588269c25340fe',
    MD: 'b7b5821265720944b2bd2f5c3353fcc1062dc0d83c59a9a88f1d83ff99cd9ff3'}
sha = lambda data: hashlib.sha256(data).hexdigest()


def verify(expected_sha):
    assert sha(ARCHIVE.read_bytes()) == expected_sha
    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) and z.testzip() is None
        manifest = json.loads(z.read('manifest.json'))
        assert set(names) == set(manifest) | {'manifest.json'}
        raw = {n: z.read(n) for n in manifest}
        assert all(sha(raw[n]) == digest for n, digest in manifest.items())
    read = lambda p: json.loads(raw[p])
    for folder, digest in PROTOCOLS.items():
        assert manifest[folder + '/protocol.json'] == digest
    protocol = read(PANEL + '/protocol.json')
    coverage = read(PANEL + '/coverage.json')
    snapshot = read('results/' + NAME + '/summary.json')
    assert protocol['expected_groups'] == coverage['expected_groups'] == snapshot['expected_groups'] == 63
    declared = {g['key']: g for g in protocol['groups']}
    done, pending = set(coverage['groups']), set(coverage['pending_groups'])
    assert len(declared) == 63 and not done & pending and done | pending == set(declared)
    assert coverage['completed_groups'] == snapshot['completed_groups'] == len(done)
    assert coverage['pending_groups'] == snapshot['pending_groups']
    assert coverage['unavailable_groups'] == 0 and not coverage['failures']
    for key, info in coverage['groups'].items():
        assert manifest[info['path']] == info['sha256']
        group = read(info['path'])
        assert group['group'] == declared[key] and group['protocol_sha256'] == PROTOCOLS[PANEL]
    audit = read(AUDIT + '/protocol.json')
    assert manifest[AUDIT + '/carried_rows.json'] == audit['carried_rows_sha256']
    source = {}
    batches = [read(AUDIT + '/carried_rows.json')]
    for path in raw:
        if path.startswith(AUDIT + '/cycles/') and path.endswith('/completed.json'):
            value = read(path)
            assert value['parent_protocol_sha256'] == PROTOCOLS[AUDIT] and len(value['rows']) == 7
            batches.append(value['rows'])
    for batch in batches:
        for row in batch:
            key = row['case']['relative_folder']
            assert key not in source
            source[key] = row
    assert len(source) == coverage['source_audited_stages_loaded'] == snapshot['source_audited_stages']
    jobs = {j['key']: j for j in read(MD + '/protocol.json')['jobs']}
    count = 0

    def close(a, b):
        nonlocal count
        assert math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        count += 1

    summaries = []
    for system in SYSTEMS:
        for model in MODELS:
            key = f'velocity_replicates__{system}__{model}'
            assert key in done
            group = read(coverage['groups'][key]['path'])
            rows = group['rows']
            members = declared[key]['jobs']
            assert len(rows) == 21 and len(members) == 3
            assert {r['velocity_seed'] for r in rows} == set(SEEDS)
            by_job = {job: [] for job in members}
            for row in rows:
                assert row == source[row['case']['relative_folder']] and row['n_atoms'] == 320
                assert row['preliminary_passed'] == all(row['checks'].values())
                assert row['all_six_mode_checks'] == all(row['statistics'][f'{m}_{i}_degrees'].get('adequate_effective_samples', False) for m in ['R', 'M'] for i in range(3))
                assert row['both_passed'] == bool(row['preliminary_passed'] and row['all_six_mode_checks'])
                assert set(row['statistics']) == set(FIELDS)
                by_job[row['case']['job']].append(row)
            for job, own in by_job.items():
                own.sort(key=lambda r: r['case']['stage']['index'])
                assert [r['case']['stage'] for r in own] == jobs[job]['stages']
                fields = ['preliminary_passed', 'all_six_mode_checks', 'both_passed',
                          'production_frames', 'fully_valid_production_frames']
                assert {f: sum(r[f] for r in own) for f in fields} == group['sampling_counts_by_job'][job]
            joint, q2 = [], []
            assert len(group['stage_comparisons']) == 7
            for i, stage in enumerate(group['stage_comparisons']):
                own = [by_job[job][i] for job in members]
                assert stage['index'] == i
                assert stage['stages_by_job'] == {job: r['case']['stage'] for job, r in zip(members, own)}
                assert stage['all_members_both_passed'] == all(r['both_passed'] for r in own)
                joint.append(sum(r['both_passed'] for r in own))
                q2.append(sum(r['statistics']['mean_Q2_A'].get('adequate_effective_samples', False) for r in own))
                assert set(stage['fields']) == set(FIELDS)
                for field in FIELDS:
                    stats = [r['statistics'][field] for r in own]
                    stored = stage['fields'][field]
                    available = all(s.get('available', False) and 'mean' in s and math.isfinite(s['mean']) for s in stats)
                    assert stored['all_means_available'] == available
                    assert stored['time_condition_by_job'] == {job: bool(s.get('adequate_effective_samples', False)) for job, s in zip(members, stats)}
                    if not available:
                        assert 'means_by_job' not in stored
                        continue
                    means = [s['mean'] for s in stats]
                    assert stored['means_by_job'] == dict(zip(members, means))
                    close(stored['mean_of_three_means'], statistics.fmean(means))
                    close(stored['sample_SD_of_three_means'], statistics.stdev(means))
                    close(stored['maximum_pairwise_absolute_difference'], max(means) - min(means))
                    if field == 'volume_A3_per_atom':
                        close(stored['range_percent_of_pilot_mean'], 100 * (max(means) - min(means)) / means[0])
            assert len(group['within_cycle_heating_cooling']) == 9
            assert {(r['job'], r['temperature_K']) for r in group['within_cycle_heating_cooling']} == {(job, temp) for job in members for temp in [300, 600, 900]}
            for row in group['within_cycle_heating_cooling']:
                pair = {r['case']['stage']['direction']: r for r in by_job[row['job']] if r['case']['stage']['temperature_K'] == row['temperature_K']}
                assert set(row['cooling_minus_heating']) == set(FIELDS)
                for field in FIELDS:
                    a, b = [pair[d]['statistics'][field] for d in ['heating', 'cooling']]
                    available = all(v.get('available', False) and 'mean' in v and math.isfinite(v['mean']) for v in [a, b])
                    if available:
                        close(row['cooling_minus_heating'][field], b['mean'] - a['mean'])
                    else:
                        assert row['cooling_minus_heating'][field] is None
            summaries.append(dict(system=system, model=model, joint_by_stage=joint, Q2_time_by_stage=q2,
                joint_by_seed=[sum(r['both_passed'] for r in rows if r['velocity_seed'] == s) for s in SEEDS],
                Q2_time_by_seed=[sum(r['statistics']['mean_Q2_A'].get('adequate_effective_samples', False) for r in rows if r['velocity_seed'] == s) for s in SEEDS],
                initial_structure_sha256=jobs[members[0]]['structure_sha256'],
                all_three_joint_stages=sum(v == 3 for v in joint),
                all_three_Q2_time_stages=sum(v == 3 for v in q2)))
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=True,
        capture=snapshot, source_archive_sha256=expected_sha, groups=6, stages_compared=126,
        independent_scalar_checks=count, summaries=summaries,
        verifier_sha256=sha(Path(__file__).read_bytes()),
        scope='Audited rows and arithmetic replayed, not a re-estimation of trajectory autocorrelation. Three velocity seeds per fixed model; not three training seeds. Registered starting structures differ between models. No physical-accuracy ranking, causal training benefit, equilibrium, size/time convergence or transition-temperature claim.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'verified.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'font.size': 11,
                        'axes.unicode_minus': False, 'pdf.fonttype': 42})
    FIG.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 11.2), facecolor='white')
    names = ['冻结 MACE', '冻结 CHGNet', 'E/F/S 微调（种子 17）']
    ticks = ['升温\n300 K', '升温\n600 K', '升温\n900 K', '升温\n1200 K',
             '降温\n900 K', '降温\n600 K', '降温\n300 K']
    for row, system in enumerate(SYSTEMS):
        selected = [r for r in result['summaries'] if r['system'] == system]
        for col, (field, title) in enumerate([('joint_by_stage', '原联合采样条件'),
                                             ('Q2_time_by_stage', r'$Q_2$ 的原有效样本条件')]):
            ax = fig.add_axes([.205 + .385 * col, .69 - .26 * row, .34, .165])
            for i, values in enumerate(selected):
                for j, n in enumerate(values[field]):
                    ax.add_patch(Rectangle((j-.47, i-.43), .94, .86,
                        facecolor='#397d67' if n == 3 else '#bdcedc' if n else '#edf0f3',
                        edgecolor='white'))
                    ax.text(j, i, f'{n}/3', ha='center', va='center', fontsize=12,
                            color='white' if n == 3 else '#263844')
            ax.set_xlim(-.5, 6.5); ax.set_ylim(2.5, -.5)
            ax.set_yticks(range(3), names if col == 0 else [''] * 3)
            ax.set_xticks(range(7), ticks)
            ax.tick_params(length=0, pad=8, labelsize=10)
            for spine in ax.spines.values(): spine.set_visible(False)
            ax.set_title(system + ' | ' + title, loc='left', fontsize=14, pad=16)
    fig.text(.06, .955, 'Sr / La：首个微调权重的三初速度重复结果', fontsize=22, weight='bold')
    fig.text(.06, .913, '320 原子 · 初速度种子 37 / 73 / 109 · 每段 5 ps，后 3 ps 用于统计 · 固定训练种子 17', fontsize=12, color='#53616c')
    fig.text(.205, .347, '格内数字为满足对应原条件的初速度种子数 / 3；绿色表示全部满足。两列条件分别判断。', fontsize=10.5, color='#53616c')
    ax = fig.add_axes([.06, .115, .88, .19]); ax.axis('off')
    data = [[r['system'], names[i % 3], ' / '.join(map(str, r['joint_by_seed'])),
             f"{r['all_three_joint_stages']} / 7", ' / '.join(map(str, r['Q2_time_by_seed']))]
            for i, r in enumerate(result['summaries'])]
    table = ax.table(cellText=data, colLabels=['材料', '模型', '联合条件：各种子段数',
                     '三个种子共同通过阶段', r'$Q_2$ 条件：各种子段数'],
                     colWidths=[.13, .25, .21, .21, .20], cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False); table.set_fontsize(10)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor('#dbe1e6'); cell.set_linewidth(.5)
        cell.set_facecolor('#f1f4f6' if i == 0 else 'white')
    fig.text(.06, .075, r'$Q_2$ 沿用 $N_{\mathrm{eff}}\geq20$ 且分块区间可计算的条件；不可用数据不计通过。各模型采用登记起始结构。', fontsize=10.5, color='#53616c')
    fig.text(.06, .045, '这是固定权重的描述性重复检查，不判断真实物理准确度、训练因果收益、平衡状态或相变温度。', fontsize=10.5, color='#53616c')
    snapshot = result['capture']
    dt = datetime.datetime.fromisoformat(snapshot['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    fig.text(.06, .017, f"快照：{dt:%Y-%m-%d %H:%M} JST。全计划已完成 {snapshot['completed_groups']}/63 组、审核 {snapshot['source_audited_stages']}/1092 段；本图展示 6 个完整组。", fontsize=10, color='#53616c')
    fig.savefig(FIG / 'joint_and_Q2_sampling.png', dpi=180)
    fig.savefig(FIG / 'joint_and_Q2_sampling.pdf'); plt.close(fig)
    (FIG / 'source_data.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def write_explanation(result):
    captured = result['capture']
    dt = datetime.datetime.fromisoformat(captured['at_utc']).astimezone(datetime.timezone(datetime.timedelta(hours=9)))
    names = {'frozen_mace': '冻结 MACE', 'frozen_chgnet': '冻结 CHGNet',
             'efs_seed17': 'E/F/S 微调（训练种子 17）'}
    lines = ['SrMnO3 / LaMnO3 首个微调权重的三初速度重复结果',
        f'数据快照：{dt:%Y-%m-%d %H:%M:%S} JST。', '',
        '比较范围：两种材料各自的冻结 MACE、冻结 CHGNet、E/F/S 训练种子 17。',
        '每份固定权重包含初速度种子 37、73、109；这不是三个独立训练种子。',
        '320 原子，每个温度阶段 5 ps，前 2 ps 为平衡窗口，后 3 ps 用于统计。',
        '温度顺序：升温 300/600/900/1200 K，再降温 900/600/300 K。', '',
        '材料 | 模型 | 原联合条件通过段数（37/73/109） | 三速度共同通过阶段 | Q2 条件通过段数']
    for row in result['summaries']:
        lines.append(' | '.join([row['system'], names[row['model']],
            '/'.join(map(str, row['joint_by_seed'])), f"{row['all_three_joint_stages']}/7",
            '/'.join(map(str, row['Q2_time_by_seed']))]))
    lines += ['',
        '原联合条件包括温度、体积、畸变幅度、六个 R/M 分量及结构有效性等；',
        '它不等于全部 13 条时间序列均充分采样。Q2 单独使用原条件：有效样本数',
        '不少于 20，且分块置信区间可计算。不可用统计量不计为通过。',
        '各模型沿用其登记起始结构。因此本表不能单独识别训练造成的因果变化，',
        '也不能据此判断真实物理准确度、平衡相、相变温度或时长/尺寸收敛。', '',
        f"原全计划保留 63 个比较组；快照中完成 {captured['completed_groups']} 组，",
        f"待完成 {len(captured['pending_groups'])} 组，上游审核 {captured['source_audited_stages']}/1092 段。",
        f"本图选取其中 6 个完整组、126 个阶段，独立复算 {result['independent_scalar_checks']} 项标量。",
        '六组所有比较记录逐项对应已审核阶段；全归档 CRC、成员哈希和原协议已核验。',
        '本次重新计算比较统计，没有重新估计原始轨迹的自相关函数。', '',
        '图与作图数据：report/output/figures/npt_trained_velocity_20261119/。',
        '核验结果：releases/npt_trained_velocity_20261119/verified.json。',
        f'原始统计归档：artifacts/physical-study-20261117/{NAME}.zip。',
        f"归档 SHA-256：{result['source_archive_sha256']}。",
        '复现：python experimental/reporting/verify_plot_trained_velocity.py --sha256 ' + result['source_archive_sha256'],
        '本补充独立标记时间，不改写已有 26 页导师报告中的冻结快照。']
    (OUT / '结果与范围说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    result = verify(args.sha256)
    plot(result)
    write_explanation(result)
    print(json.dumps({k: result[k] for k in ['passed', 'groups', 'stages_compared', 'independent_scalar_checks', 'summaries']}))
