"""Replay all snapshot arithmetic and validate explicitly chosen velocity groups."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import hashlib
import json
import re
import zipfile
import verify_npt_efs_two_seeds_20261119 as frozen

PARENT_SHA = '0d8e39eb606ffcb124f6c79f07599a111f5938d3e1869243a76a43ae85443e5a'
SEEDS = [37, 73, 109]
SYSTEM_ATOMS = {'SrMnO3': 320, 'LaMnO3': 320, 'CsPbI3_black': 160}


def select_groups(data, systems, models):
    assert systems and models and len(systems) == len(set(systems)) and len(models) == len(set(models))
    assert set(systems) <= set(SYSTEM_ATOMS)
    coverage = data[frozen.PANEL + '/coverage.json']
    declared = {g['key']: g for g in data[frozen.PANEL + '/protocol.json']['groups']}
    jobs = {j['key']: j for j in data[frozen.MD + '/protocol.json']['jobs']}
    required = {f'velocity_replicates__{s}__{m}' for s in systems for m in models}
    assert required <= set(coverage['groups']) and required <= set(declared)
    selected = []
    for system in systems:
        for model in models:
            key = f'velocity_replicates__{system}__{model}'
            group = data[coverage['groups'][key]['path']]
            assert group['group'] == declared[key]
            assert group['group']['system'] == system and group['group']['model'] == model
            assert group['group']['kind'] == 'velocity_replicates'
            members = group['group']['jobs']
            assert len(members) == len(set(members)) == 3
            seed_jobs = {jobs[j]['velocity_seed']: j for j in members}
            assert set(seed_jobs) == set(SEEDS)
            initial = jobs[seed_jobs[37]]
            assert all(jobs[j]['run'] == initial['run'] for j in members), 'Weights must match across velocities'
            assert all(jobs[j]['structure_sha256'] == initial['structure_sha256'] for j in members)
            assert all(jobs[j]['system'] == system and jobs[j]['name'] == model for j in members)
            assert all(jobs[j]['n_atoms'] == SYSTEM_ATOMS[system] for j in members)
            assert all(jobs[j]['repeat'] == [2, 2, 2] for j in members)
            assert all(len(jobs[j]['stages']) == 7 for j in members)
            assert all(s['duration_ps'] == 5. and s['equilibration_ps'] == 2. for j in members for s in jobs[j]['stages'])
            if model in ['frozen_mace', 'frozen_chgnet']:
                assert initial['run'] == dict(variant=model, seed=None)
            else:
                match = re.fullmatch('(efs|auxiliary|fusion)_seed(17|29|43)', model)
                assert match is not None
                assert initial['run']['variant'] == match[1] and initial['run']['seed'] == int(match[2])
                assert re.fullmatch('[0-9a-f]{64}', initial['run']['best_checkpoint_sha256'])
            assert len(group['rows']) == 21
            by_seed = {}
            for seed, job in seed_jobs.items():
                rows = sorted([v for v in group['rows'] if v['case']['job'] == job], key=lambda v: v['case']['stage']['index'])
                assert len(rows) == 7 and [v['case']['stage'] for v in rows] == jobs[job]['stages']
                for row in rows:
                    frozen.stage_flags(row)
                by_seed[seed] = rows
            joint = [sum(by_seed[s][i]['both_passed'] for s in SEEDS) for i in range(7)]
            q2 = [sum(frozen.q2_pass(by_seed[s][i]) for s in SEEDS) for i in range(7)]
            selected.append(dict(system=system, model=model, training_run=initial['run'],
                initial_structure_sha256=initial['structure_sha256'], initial_volume_A3=initial['initial_volume_A3'],
                atoms=initial['n_atoms'], stages=initial['stages'], joint_by_stage=joint, Q2_time_by_stage=q2,
                joint_by_velocity_seed=[sum(r['both_passed'] for r in by_seed[s]) for s in SEEDS],
                Q2_by_velocity_seed=[sum(frozen.q2_pass(r) for r in by_seed[s]) for s in SEEDS],
                all_three_joint_stages=sum(v == 3 for v in joint), all_three_Q2_stages=sum(v == 3 for v in q2)))
    assert len(selected) == len(required)
    return selected


def verify(archive, expected_sha, systems, models):
    assert hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest() == PARENT_SHA
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected_sha
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if re.fullmatch(r'results/npt_progress_snapshot_20261119_[a-z0-9_]+/summary.json', n)]
        assert len(names) == 1
        snapshot_name = names[0].split('/')[1]
    previous = frozen.NAME
    try:
        frozen.NAME = snapshot_name
        result = frozen.verify(archive, expected_sha)
    finally:
        frozen.NAME = previous
    with zipfile.ZipFile(archive) as z:
        data = {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}
    selected = select_groups(data, systems, models)
    canonical = {g['key']: g for g in result['all_group_summaries']}
    for row in selected:
        reference = canonical[f"velocity_replicates__{row['system']}__{row['model']}"]
        assert row['joint_by_stage'] == reference['joint_by_stage']
        assert row['Q2_time_by_stage'] == reference['Q2_time_by_stage']
    for name in ['La_selected_groups', 'La_selected_stages', 'La_selected_summaries']:
        del result[name]
    result.update(selected_groups=len(selected), selected_stages=len(selected) * 21, selected_summaries=selected,
        selected_systems=systems, selected_models=models, frozen_parent_sha256=PARENT_SHA,
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='All completed original groups and all comparison arithmetic retained and replayed. '
              'Focus groups validate fixed weights and initial geometry across three velocities; starting geometries differ across models. '
              'Original trajectory statistics reused. No causal training benefit, equilibrium, phase, time/size convergence or independent DFT accuracy claim.')
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('archive', type=Path)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--systems', nargs='+', required=True)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = verify(args.archive, args.sha256, args.systems, args.models)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ['independently_checked_groups', 'compared_unique_stages', 'independent_scalar_checks', 'selected_groups', 'selected_stages', 'selected_summaries']}))
