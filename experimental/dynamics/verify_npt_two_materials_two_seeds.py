"""Reuse frozen full arithmetic verification and audit eight required groups."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import hashlib
import json
import zipfile
import verify_npt_efs_two_seeds_20261119 as prior

NAME='npt_two_materials_two_seeds_snapshot_20261119'
PARENT_SHA='0d8e39eb606ffcb124f6c79f07599a111f5938d3e1869243a76a43ae85443e5a'
SYSTEMS=['SrMnO3','LaMnO3']
MODELS=['frozen_mace','frozen_chgnet','efs_seed17','efs_seed29']
SEEDS=[37,73,109]
sha=lambda b:hashlib.sha256(b).hexdigest()


def select_groups(data):
    coverage=data[prior.PANEL+'/coverage.json']
    required={f'velocity_replicates__{s}__{m}' for s in SYSTEMS for m in MODELS}
    assert required<=set(coverage['groups'])
    jobs={j['key']:j for j in data[prior.MD+'/protocol.json']['jobs']}
    selected=[]
    for system in SYSTEMS:
        for model in MODELS:
            key=f'velocity_replicates__{system}__{model}';entry=coverage['groups'][key]
            group=data[entry['path']];members=group['group']['jobs']
            assert group['group']['system']==system and group['group']['model']==model
            assert len(members)==3
            seed_jobs={jobs[j]['velocity_seed']:j for j in members};assert set(seed_jobs)==set(SEEDS)
            initial=jobs[seed_jobs[37]]
            assert all(jobs[j]['run']==initial['run'] for j in members), 'Fixed model must match across initial velocities'
            assert all(jobs[j]['structure_sha256']==initial['structure_sha256'] for j in members)
            assert all(jobs[j]['n_atoms']==320 for j in members)
            assert all(len(jobs[j]['stages'])==7 for j in members)
            assert all(s['duration_ps']==5. and s['equilibration_ps']==2. for j in members for s in jobs[j]['stages'])
            if model.startswith('efs_seed'):
                assert initial['run']['variant']=='efs' and initial['run']['seed']==int(model.removeprefix('efs_seed'))
                assert len(initial['run']['best_checkpoint_sha256'])==64
            else:assert initial['run']==dict(variant=model,seed=None)
            by_seed={}
            for seed,job in seed_jobs.items():
                rows=sorted([r for r in group['rows'] if r['case']['job']==job],key=lambda r:r['case']['stage']['index'])
                assert len(rows)==7 and [r['case']['stage'] for r in rows]==jobs[job]['stages']
                for row in rows:prior.stage_flags(row)
                by_seed[seed]=rows
            joint=[sum(by_seed[s][i]['both_passed'] for s in SEEDS) for i in range(7)]
            q2=[sum(prior.q2_pass(by_seed[s][i]) for s in SEEDS) for i in range(7)]
            selected.append(dict(system=system,model=model,training_run=initial['run'],
                initial_structure_sha256=initial['structure_sha256'],initial_volume_A3=initial['initial_volume_A3'],
                joint_by_stage=joint,Q2_time_by_stage=q2,
                joint_by_velocity_seed=[sum(r['both_passed'] for r in by_seed[s]) for s in SEEDS],
                Q2_by_velocity_seed=[sum(prior.q2_pass(r) for r in by_seed[s]) for s in SEEDS],
                all_three_joint_stages=sum(v==3 for v in joint),all_three_Q2_stages=sum(v==3 for v in q2)))
    assert len(selected)==8
    return selected


def verify(archive,expected_sha):
    assert sha(Path(prior.__file__).read_bytes())==PARENT_SHA
    previous_name=prior.NAME
    try:
        prior.NAME=NAME
        result=prior.verify(archive,expected_sha)
    finally:prior.NAME=previous_name
    assert prior.NAME==previous_name
    with zipfile.ZipFile(archive) as z:
        data={n:json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}
    selected=select_groups(data)
    canonical={r['key']:r for r in result['all_group_summaries']}
    for row in selected:
        expected=canonical[f"velocity_replicates__{row['system']}__{row['model']}"]
        assert row['joint_by_stage']==expected['joint_by_stage'] and row['Q2_time_by_stage']==expected['Q2_time_by_stage']
    for name in ['La_selected_groups','La_selected_stages','La_selected_summaries']:del result[name]
    result.update(selected_groups=8,selected_stages=168,selected_summaries=selected,
                  parent_verifier_sha256=PARENT_SHA,verifier_sha256=sha(Path(__file__).read_bytes()),
                  scope='Every completed original snapshot group is independently traced and its comparison arithmetic replayed. '
                        'Eight selected Sr/La groups comprise two fixed training seeds and two frozen controls, each with three velocities. '
                        'Weights and initial geometry match across velocities within each group; starting geometries differ across models. '
                        'Original trajectory statistics are reused. No training benefit, equilibrium, phase, time/size convergence or independent DFT accuracy claim.')
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('--sha256',required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();r=verify(args.archive,args.sha256)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps({k:r[k] for k in ['independently_checked_groups','compared_unique_stages','independent_scalar_checks','selected_summaries']}))
