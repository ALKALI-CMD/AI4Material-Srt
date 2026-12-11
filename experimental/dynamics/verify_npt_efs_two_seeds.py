"""Independent arithmetic/provenance replay of every complete snapshot group.

Original trajectory statistics are inputs. Python statistics replays the
producer's NumPy reductions; no autocorrelation re-estimation or equilibrium
claim. The focused La comparison keeps model initialization and seed types.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path, PurePosixPath
from collections import Counter
import argparse
import datetime
import hashlib
import json
import math
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[2]
NAME = 'npt_efs_two_seeds_snapshot_20261119'
PANEL = 'results/npt_sensitivity_comparisons_20261119'
AUDIT = 'results/npt_full_plan_audit_20261119'
MD = 'results/npt_heating_cooling_20261117'
MODELS = ['frozen_mace', 'frozen_chgnet', 'efs_seed17', 'efs_seed29']
SEEDS = [37, 73, 109]
FIELDS = ['mean_JT_amplitude_A', 'mean_rotation_magnitude_degrees', 'mean_BXB_angle_degrees',
          'mean_Q2_A', 'mean_Q2_staggered_xy_A', 'temperature_K_dof3N', 'volume_A3_per_atom'] + [
          f'{a}_{i}_degrees' for a in ['R', 'M'] for i in range(3)]
PINS = {PANEL: '67e34251a5e2f0fcb252180e9b59b19c2ded19301733bda3ed3d5ca04875910a',
        AUDIT: 'bccda6f614a7537f92f6e3a92252ef2ea6f5722575ad94752a588269c25340fe',
        MD: 'b7b5821265720944b2bd2f5c3353fcc1062dc0d83c59a9a88f1d83ff99cd9ff3'}
sha = lambda b: hashlib.sha256(b).hexdigest()


def coverage_check(protocol, coverage, snapshot):
    declared = {g['key']: g for g in protocol['groups']}
    assert len(declared) == protocol['expected_groups'] == coverage['expected_groups'] == snapshot['expected_groups'] == 63
    assert Counter(g['kind'] for g in declared.values()) == {'velocity_replicates': 33, 'dwell_check': 15, 'size_check': 15}
    done, pending, failed = set(coverage['groups']), set(coverage['pending_groups']), set(coverage['failures'])
    assert not (done & pending or done & failed or pending & failed)
    assert done | pending | failed == set(declared)
    assert coverage['unavailable_groups'] == len(failed) == 0
    assert coverage['completed_groups'] == snapshot['completed_groups'] == len(done)
    assert snapshot['pending_groups'] == coverage['pending_groups']
    assert {f'velocity_replicates__LaMnO3__{model}' for model in MODELS} <= done
    return declared


def stage_flags(row):
    assert row['preliminary_passed'] == all(row['checks'].values())
    assert row['all_six_mode_checks'] == all(row['statistics'][f'{a}_{i}_degrees'].get('adequate_effective_samples', False)
                                            for a in ['R', 'M'] for i in range(3))
    assert row['both_passed'] == bool(row['preliminary_passed'] and row['all_six_mode_checks'])
    assert set(row['statistics']) == set(FIELDS)


def q2_pass(row):
    return bool(row['statistics']['mean_Q2_A'].get('adequate_effective_samples', False))


def verify(archive, expected_sha):
    assert sha(archive.read_bytes()) == expected_sha
    with zipfile.ZipFile(archive) as z:
        names = z.namelist(); assert len(names) == len(set(names)) and z.testzip() is None
        assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)
        manifest = json.loads(z.read('manifest.json')); assert set(names) == set(manifest) | {'manifest.json'}
        raw = {n: z.read(n) for n in manifest}
        assert all(sha(raw[n]) == h for n, h in manifest.items())
    data = {n: json.loads(v) for n, v in raw.items() if n.endswith('.json')}
    for path, digest in PINS.items(): assert manifest[path + '/protocol.json'] == digest
    protocol, coverage = [data[PANEL + '/' + n] for n in ['protocol.json', 'coverage.json']]
    snapshot = data['results/' + NAME + '/summary.json']
    declared = coverage_check(protocol, coverage, snapshot)
    audit = data[AUDIT + '/protocol.json']; carried = data[AUDIT + '/carried_rows.json']
    assert manifest[AUDIT + '/carried_rows.json'] == audit['carried_rows_sha256']
    source_rows = {r['case']['relative_folder']: r for r in carried}; assert len(source_rows) == len(carried)
    for path, value in data.items():
        if path.startswith(AUDIT + '/cycles/') and path.endswith('/completed.json'):
            assert value['parent_protocol_sha256'] == PINS[AUDIT] and len(value['rows']) == 7
            for row in value['rows']:
                key = row['case']['relative_folder']; assert key not in source_rows; source_rows[key] = row
    assert len(source_rows) == coverage['source_audited_stages_loaded'] == snapshot['source_audited_stages']
    md = data[MD + '/protocol.json']; jobs = {j['key']: j for j in md['jobs']}
    checks = 0; used = set(); summaries = []; selected = []
    def close(a, b):
        nonlocal checks
        assert math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)
        checks += 1
    for key, item in coverage['groups'].items():
        assert manifest[item['path']] == item['sha256']
        value = data[item['path']]; group = declared[key]; members = group['jobs']
        assert value['group'] == group and value['protocol_sha256'] == PINS[PANEL]
        assert len(members) == (3 if group['kind'] == 'velocity_replicates' else 2)
        assert len(value['rows']) == 7 * len(members)
        by_job = {j: [] for j in members}
        for row in value['rows']:
            rel = row['case']['relative_folder']; assert row == source_rows[rel]; used.add(rel)
            assert row['case']['job'] in by_job; stage_flags(row)
            by_job[row['case']['job']].append(row)
        for job, rows in by_job.items():
            rows.sort(key=lambda r: r['case']['stage']['index'])
            assert [r['case']['stage'] for r in rows] == jobs[job]['stages']
            expected = {field: sum(r[field] for r in rows) for field in ['preliminary_passed', 'all_six_mode_checks', 'both_passed', 'production_frames', 'fully_valid_production_frames']}
            assert value['sampling_counts_by_job'][job] == expected
        joint, q2 = [], []
        assert len(value['stage_comparisons']) == 7
        for i, stage in enumerate(value['stage_comparisons']):
            rows = [by_job[job][i] for job in members]
            assert stage['index'] == i and stage['direction'] == rows[0]['case']['stage']['direction']
            assert stage['temperature_K'] == rows[0]['case']['stage']['temperature_K']
            assert stage['stages_by_job'] == {j: r['case']['stage'] for j, r in zip(members, rows)}
            assert stage['all_members_both_passed'] == all(r['both_passed'] for r in rows)
            joint.append(sum(r['both_passed'] for r in rows)); q2.append(sum(q2_pass(r) for r in rows))
            assert set(stage['fields']) == set(FIELDS)
            for field in FIELDS:
                stats = [r['statistics'][field] for r in rows]; stored = stage['fields'][field]
                available = all(s.get('available', False) and 'mean' in s and math.isfinite(s['mean']) for s in stats)
                assert stored['all_means_available'] == available
                assert stored['time_condition_by_job'] == {j: bool(s.get('adequate_effective_samples', False)) for j, s in zip(members, stats)}
                if not available:
                    assert 'means_by_job' not in stored; continue
                means = [s['mean'] for s in stats]; assert stored['means_by_job'] == dict(zip(members, means))
                if group['kind'] == 'velocity_replicates':
                    close(stored['mean_of_three_means'], statistics.fmean(means))
                    close(stored['sample_SD_of_three_means'], statistics.stdev(means))
                    close(stored['maximum_pairwise_absolute_difference'], max(means) - min(means))
                else: close(stored['variant_minus_pilot'], means[1] - means[0])
                if field == 'volume_A3_per_atom': close(stored['range_percent_of_pilot_mean'], 100 * (max(means) - min(means)) / means[0])
        expected_pairs = set()
        for job, rows in by_job.items():
            for temperature in {r['case']['stage']['temperature_K'] for r in rows}:
                directions = {r['case']['stage']['direction'] for r in rows if r['case']['stage']['temperature_K'] == temperature}
                if directions == {'heating', 'cooling'}: expected_pairs.add((job, temperature))
        pairs = value['within_cycle_heating_cooling']
        assert {(r['job'], r['temperature_K']) for r in pairs} == expected_pairs and len(pairs) == len(expected_pairs)
        for row in pairs:
            pair = {r['case']['stage']['direction']: r for r in by_job[row['job']] if r['case']['stage']['temperature_K'] == row['temperature_K']}
            assert set(row['cooling_minus_heating']) == set(FIELDS)
            for field in FIELDS:
                a, b = [pair[d]['statistics'][field] for d in ['heating', 'cooling']]
                available = all(s.get('available', False) and 'mean' in s and math.isfinite(s['mean']) for s in [a, b])
                if available: close(row['cooling_minus_heating'][field], b['mean'] - a['mean'])
                else: assert row['cooling_minus_heating'][field] is None
        summaries.append(dict(key=key, kind=group['kind'], system=group['system'], model=group['model'],
                              members=len(members), joint_by_stage=joint, Q2_time_by_stage=q2,
                              all_members_joint_stages=sum(n == len(members) for n in joint),
                              sampling_counts_by_job=value['sampling_counts_by_job']))
        if key in {f'velocity_replicates__LaMnO3__{m}' for m in MODELS}:
            rows = value['rows']; seed_jobs = {jobs[j]['velocity_seed']: j for j in members}
            assert set(seed_jobs) == set(SEEDS)
            assert all(jobs[j]['n_atoms'] == 320 for j in members)
            assert len({jobs[j]['structure_sha256'] for j in members}) == 1
            assert all(s['duration_ps'] == 5. and s['equilibration_ps'] == 2. for j in members for s in jobs[j]['stages'])
            initial = jobs[seed_jobs[37]]
            selected.append(dict(model=group['model'], training_run=initial['run'],
                                 initial_structure_sha256=initial['structure_sha256'], initial_volume_A3=initial['initial_volume_A3'],
                                 joint_by_stage=joint, Q2_time_by_stage=q2,
                                 joint_by_velocity_seed=[sum(r['both_passed'] for r in by_job[seed_jobs[s]]) for s in SEEDS],
                                 Q2_by_velocity_seed=[sum(q2_pass(r) for r in by_job[seed_jobs[s]]) for s in SEEDS],
                                 all_three_joint_stages=sum(n == 3 for n in joint), all_three_Q2_stages=sum(n == 3 for n in q2)))
    assert len(used) == snapshot['unique_compared_stages']
    assert sum(7 * len(declared[k]['jobs']) for k in coverage['groups']) == snapshot['comparison_rows']
    assert len(selected) == 4; selected.sort(key=lambda r: MODELS.index(r['model']))
    assert [selected[i]['training_run']['seed'] for i in [2, 3]] == [17, 29]
    assert all(selected[i]['training_run']['variant'] == 'efs' for i in [2, 3])
    return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=True,
                source_archive_sha256=expected_sha, archive_members=len(manifest) + 1, capture=snapshot,
                independently_checked_groups=len(coverage['groups']), compared_unique_stages=len(used),
                independent_scalar_checks=checks, all_group_summaries=summaries,
                La_selected_groups=4, La_selected_stages=84, initial_velocity_seeds=SEEDS,
                La_selected_summaries=selected, verifier_sha256=sha(Path(__file__).read_bytes()),
                scope='All completed snapshot groups independently traced and arithmetic replayed. Original trajectory autocorrelation/statistics are reused. La shows two fixed trained checkpoints and two pretrained controls, each with three initial velocities and its registered starting geometry. This is not a causal training-gain, equilibrium, phase, time/size-convergence or independent-DFT accuracy result.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('archive', type=Path)
    parser.add_argument('--sha256', required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); result = verify(args.archive, args.sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({k: result[k] for k in ['passed', 'independently_checked_groups', 'compared_unique_stages', 'independent_scalar_checks', 'La_selected_summaries']}))
