"""Compare the first complete trained-weight velocity group with frozen controls.

Replays arithmetic from already audited stage statistics. All other groups stay
in the registered full plan; this descriptive figure is not a convergence gate.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import math
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/physical-study-20261117'
OUT = ROOT / 'releases/npt_first_trained_velocity_20261119'
FIG = ROOT / 'report/output/figures/npt_first_trained_velocity_20261119'
BASELINE = 'npt_comparison_snapshot_20261119T0024.zip'
DELTA = 'npt_first_trained_velocity_20261119.zip'
HASHES = {BASELINE: 'b349a5de064e3222b4a1b2696f0a6dc7477b605603c073480008da89f53b05ee',
          DELTA: 'bcd619775f25c4c3bd58f6d95ff3ff1a013e3a0db8f8c2e1778501d2b92165cf'}
AUDIT = 'results/npt_full_plan_audit_20261119'
PANEL = 'results/npt_sensitivity_comparisons_20261119'
FIELDS = ['mean_JT_amplitude_A', 'mean_rotation_magnitude_degrees', 'mean_BXB_angle_degrees',
          'mean_Q2_A', 'mean_Q2_staggered_xy_A', 'temperature_K_dof3N', 'volume_A3_per_atom'] + [f'{m}_{i}_degrees' for m in ['R', 'M'] for i in range(3)]
MODELS = ['frozen_mace', 'frozen_chgnet', 'efs_seed17']
SEEDS = [37, 73, 109]
sha = lambda data: hashlib.sha256(data).hexdigest()


def load(name):
    path = ART / name
    assert sha(path.read_bytes()) == HASHES[name]
    with zipfile.ZipFile(path) as z:
        names = z.namelist(); manifest = json.loads(z.read('manifest.json'))
        assert len(names) == len(set(names)) and z.testzip() is None
        assert set(names) == set(manifest) | {'manifest.json'}
        raw = {n: z.read(n) for n in manifest}
        assert all(sha(raw[n]) == h for n, h in manifest.items())
    return raw, manifest


def verify():
    old, old_manifest = load(BASELINE); new, new_manifest = load(DELTA)
    j = lambda data, name: json.loads(data[name])
    assert new['protocol.json'] == old[PANEL + '/protocol.json']
    protocol = j(new, 'protocol.json'); coverage = j(new, 'coverage.json')
    assert protocol['expected_groups'] == 63 and coverage['completed_groups'] == 10
    assert len(coverage['groups']) == 10 and len(coverage['pending_groups']) == 53
    assert not coverage['failures'] and coverage['unavailable_groups'] == 0
    assert set(coverage['groups']) | set(coverage['pending_groups']) == {g['key'] for g in protocol['groups']}
    source_rows = {r['case']['relative_folder']: r for r in j(old, AUDIT + '/carried_rows.json')}
    for name in old:
        if name.startswith(AUDIT + '/cycles/') and name.endswith('/completed.json'):
            for row in j(old, name)['rows']:
                rel = row['case']['relative_folder']; assert rel not in source_rows; source_rows[rel] = row
    assert len(source_rows) == 518
    end = j(new, 'new_cycle/completed.json')
    assert end['parent_protocol_sha256'] == old_manifest[AUDIT + '/protocol.json'] and len(end['rows']) == 7
    for row in end['rows']:
        rel = row['case']['relative_folder']; assert rel not in source_rows; source_rows[rel] = row
    assert len(source_rows) == coverage['source_audited_stages_loaded'] == 525
    jobs = {r['key']: r for r in j(old, 'results/npt_heating_cooling_20261117/protocol.json')['jobs']}
    declared = {g['key']: g for g in protocol['groups']}; arithmetic_checks = 0; summaries = []

    def close(a, b):
        nonlocal arithmetic_checks
        assert math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        arithmetic_checks += 1  # Serialization/arithmetic agreement, not a physical acceptance gate.

    for model in MODELS:
        key = 'velocity_replicates__LaMnO3__' + model; group = j(new, 'groups/' + model + '.json')
        assert group['group'] == declared[key]
        assert sha(new['groups/' + model + '.json']) == coverage['groups'][key]['sha256']
        assert group['protocol_sha256'] == sha(new['protocol.json'])
        rows = group['rows']; members = group['group']['jobs']; assert len(rows) == 21 and len(members) == 3
        by_job = {job: [] for job in members}
        for r in rows:
            assert r == source_rows[r['case']['relative_folder']] and r['n_atoms'] == 320
            assert r['preliminary_passed'] == all(r['checks'].values())
            assert r['all_six_mode_checks'] == all(r['statistics'][f'{m}_{i}_degrees'].get('adequate_effective_samples', False) for m in ['R', 'M'] for i in range(3))
            assert r['both_passed'] == bool(r['preliminary_passed'] and r['all_six_mode_checks'])
            assert set(r['statistics']) == set(FIELDS)
            by_job[r['case']['job']].append(r)
        for job, own in by_job.items():
            own.sort(key=lambda r: r['case']['stage']['index'])
            assert [r['case']['stage'] for r in own] == jobs[job]['stages']
            counts = {k: sum(r[k] for r in own) for k in ['preliminary_passed', 'all_six_mode_checks', 'both_passed', 'production_frames', 'fully_valid_production_frames']}
            assert counts == group['sampling_counts_by_job'][job]
        assert len(group['stage_comparisons']) == 7
        joint = []; q2 = []
        for i, stage in enumerate(group['stage_comparisons']):
            own = [by_job[job][i] for job in members]
            assert stage['index'] == i and stage['stages_by_job'] == {job: r['case']['stage'] for job, r in zip(members, own)}
            assert stage['all_members_both_passed'] == all(r['both_passed'] for r in own)
            joint.append(sum(r['both_passed'] for r in own))
            q2.append(sum(r['statistics']['mean_Q2_A'].get('adequate_effective_samples', False) for r in own))
            assert set(stage['fields']) == set(FIELDS)
            for field in FIELDS:
                stats = [r['statistics'][field] for r in own]; stored = stage['fields'][field]
                available = all(s.get('available', False) and 'mean' in s and math.isfinite(s['mean']) for s in stats)
                assert stored['all_means_available'] == available
                assert stored['time_condition_by_job'] == {job: bool(s.get('adequate_effective_samples', False)) for job, s in zip(members, stats)}
                if not available:
                    assert 'means_by_job' not in stored; continue
                means = [s['mean'] for s in stats]; assert stored['means_by_job'] == dict(zip(members, means))
                close(stored['mean_of_three_means'], statistics.fmean(means))
                close(stored['sample_SD_of_three_means'], statistics.stdev(means))
                close(stored['maximum_pairwise_absolute_difference'], max(means) - min(means))
                if field == 'volume_A3_per_atom': close(stored['range_percent_of_pilot_mean'], 100 * (max(means) - min(means)) / means[0])
        expected_pairs = {(job, temp) for job in members for temp in [300, 600, 900]}
        assert len(group['within_cycle_heating_cooling']) == 9
        assert {(r['job'], r['temperature_K']) for r in group['within_cycle_heating_cooling']} == expected_pairs
        for r in group['within_cycle_heating_cooling']:
            pair = {v['case']['stage']['direction']: v for v in by_job[r['job']] if v['case']['stage']['temperature_K'] == r['temperature_K']}
            assert set(r['cooling_minus_heating']) == set(FIELDS)
            for field in FIELDS:
                a, b = [pair[d]['statistics'][field] for d in ['heating', 'cooling']]
                available = all(v.get('available', False) and 'mean' in v and math.isfinite(v['mean']) for v in [a, b])
                if available: close(r['cooling_minus_heating'][field], b['mean'] - a['mean'])
                else: assert r['cooling_minus_heating'][field] is None
        summaries.append(dict(model=model, joint_by_stage=joint, Q2_time_by_stage=q2,
            joint_by_seed=[sum(r['both_passed'] for r in rows if r['velocity_seed'] == s) for s in SEEDS],
            Q2_time_by_seed=[sum(r['statistics']['mean_Q2_A'].get('adequate_effective_samples', False) for r in rows if r['velocity_seed'] == s) for s in SEEDS],
            initial_structure_sha256=jobs[members[0]]['structure_sha256'],
            all_three_joint_stages=sum(v == 3 for v in joint), all_three_Q2_time_stages=sum(v == 3 for v in q2)))
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=True,
        capture=j(new, 'capture.json'), source_archives_sha256=HASHES, groups=3, stages_compared=63,
        full_plan_completed_groups=10, full_plan_groups=63, full_plan_audited_stages=525,
        independent_scalar_checks=arithmetic_checks, summaries=summaries,
        verifier_sha256=sha(Path(__file__).read_bytes()),
        scope='Audited-row provenance and comparison arithmetic replayed. Autocorrelations are not re-estimated here. Original joint and per-observable flags retained separately. Models retain their registered starting geometries. No accuracy ranking, causal training benefit, equilibrium, size/time convergence or transition-temperature claim.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'verified.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'font.size': 11, 'axes.unicode_minus': False, 'pdf.fonttype': 42})
    FIG.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 7.7), facecolor='white')
    names = ['冻结 MACE', '冻结 CHGNet', 'E/F/S 微调（训练种子 17）']
    ticks = ['升温\n300 K', '升温\n600 K', '升温\n900 K', '升温\n1200 K', '降温\n900 K', '降温\n600 K', '降温\n300 K']
    for panel, (field, title) in enumerate([('joint_by_stage', '原联合采样条件'), ('Q2_time_by_stage', r'$Q_2$ 的原有效样本条件')]):
        ax = fig.add_axes([.22 + .38 * panel, .44, .335, .31])
        for i, row in enumerate(result['summaries']):
            for j, count in enumerate(row[field]):
                color = '#397d67' if count == 3 else '#bdcedc' if count else '#edf0f3'
                ax.add_patch(Rectangle((j-.47, i-.43), .94, .86, facecolor=color, edgecolor='white'))
                ax.text(j, i, f'{count}/3', ha='center', va='center', color='white' if count == 3 else '#263844', fontsize=12)
        ax.set_xlim(-.5, 6.5); ax.set_ylim(2.5, -.5)
        ax.set_yticks(range(3), names if panel == 0 else [''] * 3)
        ax.set_xticks(range(7), ticks); ax.tick_params(length=0, pad=9, axis='both', labelsize=10)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(title, loc='left', fontsize=15, pad=18)
    fig.text(.065, .94, r'初速度重复：联合检查通过后，$Q_2$ 仍可能采样不足', fontsize=22, weight='bold')
    fig.text(.065, .882, r'$\mathrm{LaMnO_3}$ · 320 原子 · 初速度种子 37 / 73 / 109 · 每个种子 7 个温度阶段', fontsize=12, color='#53616c')
    fig.text(.22, .365, '格内数字：满足对应原条件的初速度种子数 / 3。绿色表示三个种子均满足，蓝色为部分满足。', fontsize=10.5, color='#53616c')
    ax = fig.add_axes([.065, .155, .87, .16]); ax.axis('off')
    data = [[names[i], ' / '.join(map(str, r['joint_by_seed'])), f"{r['all_three_joint_stages']} / 7", ' / '.join(map(str, r['Q2_time_by_seed']))] for i, r in enumerate(result['summaries'])]
    table = ax.table(cellText=data, colLabels=['模型', '联合条件：各种子通过段数', '三个种子共同通过的阶段', r'$Q_2$ 条件：各种子通过段数'], colWidths=[.28, .25, .23, .24], cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False); table.set_fontsize(10.5)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor('#dbe1e6'); cell.set_linewidth(.5); cell.set_facecolor('#f1f4f6' if i == 0 else 'white')
    fig.text(.065, .098, r'$Q_2$ 条件沿用 $N_{\mathrm{eff}}\geq20$ 且分块区间可计算；不可用数据不计通过。联合条件另含结构有效性检查。', fontsize=10.5, color='#53616c')
    fig.text(.065, .060, '各模型沿用登记起始结构。本图不判断真实物理准确度、训练的因果收益、平衡状态或相变温度。', fontsize=10.5, color='#53616c')
    fig.text(.065, .023, '快照：2026-11-19 10:04 JST。全计划已完成 10/63 比较组、审核 525/1092 段；本图展示其中 3 个完整组。', fontsize=10.2, color='#53616c')
    fig.savefig(FIG / 'joint_and_Q2_sampling.png', dpi=180)
    fig.savefig(FIG / 'joint_and_Q2_sampling.pdf'); plt.close(fig)
    (FIG / 'source_data.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    result = verify(); plot(result)
    print(json.dumps({k: result[k] for k in ['passed', 'groups', 'stages_compared', 'independent_scalar_checks', 'summaries']}))
