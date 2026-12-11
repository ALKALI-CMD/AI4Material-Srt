"""Independent post-selection evaluation of the auxiliary-weight follow-up.

Register the data and metrics before the search finishes. Once all candidates
and replication seeds are complete, freeze the selected checkpoints, replay
validation, and evaluate all registered test/external data without reselection.
Original evaluators and primary results are never edited.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import auxiliary_weight_study as study
from dispatch_npt_remaining import process_state
from evaluate_bounded_test import read, sha, dump, aggregate, predict, restore, moment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/auxiliary_selection_evaluation_20261117'
PARENT = ROOT / 'results/auxiliary_weight_study_20261117'
PRIMARY_REG = ROOT / 'configs/training/bounded_20261116/preregistration.json'
STAGES = ['test', 'cspbi3', 'lamno3', 'srmno3']
EXTERNAL = dict(cspbi3='evaluate_external_cspbi3', lamno3='evaluate_external_lamno3', srmno3='evaluate_external_srmno3')
SCRIPTS = ['evaluate_auxiliary_selection.py', 'test_evaluate_auxiliary_selection.py',
           'dispatch_npt_remaining.py', 'auxiliary_weight_study.py', 'evaluate_bounded_test.py',
           'evaluate_external_cspbi3.py', 'evaluate_external_lamno3.py', 'evaluate_external_srmno3.py',
           'train_magnetic_mace.py', 'train_chgnet_pilot.py']


def now():
    return study.now()


def validate_selection(protocol, search, selection, replication, completion, parent_hash):
    """Require complete, matching outcomes and the original validation-only rule."""
    if search['failures'] or replication['failures']:
        raise ValueError('An unfinished candidate/replication set cannot be evaluated')
    rows = search['results']; replicas = replication['results']
    expected = {(v, w, lr, 17) for v in study.VARIANTS for w in study.WEIGHTS for lr in study.LRS}
    identity = lambda r: (r['variant'], r['magnetic_weight'], r['learning_rate'], r['seed'])
    if len(rows) != 30 or {identity(r) for r in rows} != expected:
        raise ValueError('Full registered candidate grid required')
    if selection['protocol_sha256'] != parent_hash or completion['protocol_sha256'] != parent_hash:
        raise ValueError('Selection belongs to another study')
    if selection['test_predictions_made'] is not False or selection.get('primary_test_already_observed') is not True:
        raise ValueError('Incorrect test-use disclosure')
    chosen = {v: study.choose(rows, v) for v in study.VARIANTS}
    if chosen != selection['selected'] or completion['selected'] != chosen:
        raise ValueError('Selection disagrees with the registered validation rule')
    expected_replicas = {(v, chosen[v]['magnetic_weight'], chosen[v]['learning_rate'], s)
                         for v in study.VARIANTS for s in study.REPLICATION_SEEDS}
    if len(replicas) != 6 or {identity(r) for r in replicas} != expected_replicas:
        raise ValueError('Selected configurations need both replication seeds')
    if completion['search_candidates'] != 30 or completion['replications'] != replicas:
        raise ValueError('Completion does not match the candidate/replication records')
    for row in rows + replicas:
        if row['test_predictions_made'] is not False or row['optimizer_steps'] != protocol['optimizer_steps_per_run']:
            raise ValueError('Test-scored or wrong-budget run is ineligible')
    return sorted(list(chosen.values()) + replicas, key=lambda r: (study.VARIANTS.index(r['variant']), r['seed']))


def verify_registration():
    protocol = read(OUT / 'protocol.json')
    for name, digest in protocol['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Evaluation source/data changed: ' + name)
    return protocol


def register():
    if OUT.exists(): raise FileExistsError('Evaluation already registered')
    parent = read(PARENT / 'protocol.json'); study.verify_inputs(parent)
    if sha(PARENT / 'protocol.json') != 'd5a100fa29eef241f3c9b7ff923ae16fc575ce8e0b68e3c5db0bb0642b7dded2':
        raise ValueError('Unexpected auxiliary-weight experiment')
    files = {ROOT / p for p in parent['source_sha256']}
    files.update(ROOT / p for p in parent['split_sha256'])
    files.update(ROOT / 'experimental/.original' / name for name in SCRIPTS)
    files.update([PARENT / 'protocol.json', PARENT / 'launch.json', PRIMARY_REG,
                  ROOT / 'configs/training/pilot_efs_seed17.json'])
    locations = ['zenodo_8014365', '4tu_428049a0', 'materialscloud_2019_0054']
    for location in locations:
        folder = ROOT / 'data/external' / location / 'prepared'
        files.update(folder.glob('*.json')); files.update(folder.glob('*.jsonl'))
    for name in ['bounded_test_20261116', 'external_cspbi3_20261116', 'external_lamno3_20261116', 'external_srmno3_20261116']:
        folder = ROOT / 'results' / name
        files.update([folder / 'protocol.json', folder / 'completed.json'])
    counts = dict(test=30, cspbi3=529, lamno3=4914, srmno3=66)
    protocol = dict(registered_at_utc=now(), parent_protocol_sha256=sha(PARENT / 'protocol.json'),
        dependency=read(PARENT / 'launch.json'), stages=STAGES, expected_structures_per_model=counts,
        selected_models=9, external_frozen_controls=2, validation_replay_structures=51,
        validation_replay_tolerance=dict(mace=1e-9, chgnet=1e-5),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},
        minimum_free_GPU_MiB_before_stage=18000, cuda_visible_devices='0', simultaneous_stage_workers=1,
        metrics='Reuse the primary E/F/S/M errors, train-only scales, within-DFT-group relative-energy anchors, all Cs distance/provenance strata, La U/spin groups, and Sr missing-target masks. No error-based exclusion. Save failures and common-success coverage.',
        validation='After selection and both replication seeds finish, reload each checkpoint and replay validation. A disagreement stops evaluation; it never changes selection.',
        interpretation='Post-primary-test sensitivity follow-up with a larger tuning budget. The original test/external results were already observed, so this is not a fresh blind confirmation and cannot replace the primary equal-budget comparison. Foundation-pretraining exclusion is not established.',
        zero_magnetic_weight='Report predicted moments and whether magnetic supervision was enabled. An untrained auxiliary head at zero weight is not evidence for successful magnetic prediction.',
        remaining_physical_scope='New weights require separate attribution, structure/distortion, phonon and MD checks; results from the original weight 0.1 cannot validate them.',
        no_new_selection=True, primary_results_preserved=True)
    OUT.mkdir(); (OUT / 'workers').mkdir(); dump(OUT / 'protocol.json', protocol)
    print(json.dumps(dict(registered=True, selected_models=9, stages=STAGES, counts=counts, protocol_sha256=sha(OUT / 'protocol.json'))))


def freeze_selection():
    registration = verify_registration(); parent = read(PARENT / 'protocol.json')
    inputs = {n:read(PARENT / n) for n in ['search_outcomes.json', 'selected.json', 'replication_outcomes.json', 'completed.json']}
    records = validate_selection(parent, inputs['search_outcomes.json'], inputs['selected.json'],
                                 inputs['replication_outcomes.json'], inputs['completed.json'], sha(PARENT / 'protocol.json'))
    study.verify_inputs(parent)
    # Every candidate receipt is bound to the files from which its stored score
    # was obtained. Selected checkpoints additionally undergo full budget replay.
    for row in inputs['search_outcomes.json']['results'] + inputs['replication_outcomes.json']['results']:
        for name, digest in row['artifact_sha256'].items():
            if sha(ROOT / row['output'] / name) != digest:
                raise ValueError('Candidate artifact changed: ' + row['output'] + '/' + name)
    template = read(ROOT / 'configs/training/pilot_efs_seed17.json')
    runs = []
    for row in records:
        config = study.make_config(template, row['variant'], row['magnetic_weight'], row['learning_rate'], row['seed'])
        verified = study.verify_run(ROOT / row['output'], config, parent)
        if any(verified[k] != row[k] for k in verified):
            raise ValueError('Selected run no longer matches its audited record')
        runs.append(dict(variant=row['variant'], seed=row['seed'], magnetic_weight=row['magnetic_weight'],
                         learning_rate=row['learning_rate'], output=row['output'], best_epoch=row['best_epoch'],
                         retained_initialization=row['retained_initialization'], score=row['validation_efs_score'],
                         best_checkpoint_sha256=row['artifact_sha256']['best.pt']))
    locked = dict(runs=runs, parent_protocol_sha256=sha(PARENT / 'protocol.json'),
                  evaluation_protocol_sha256=sha(OUT / 'protocol.json'),
                  parent_result_sha256={n:sha(PARENT / n) for n in inputs},
                  artifact_sha256={row['output']+'/'+name:digest for row in records for name,digest in row['artifact_sha256'].items()},
                  test_predictions_made_before_lock=False, primary_test_already_observed=True)
    target = OUT / 'selected_runs.json'
    if target.exists() and read(target) != locked: raise ValueError('Previously locked evaluation models changed')
    if not target.exists(): dump(target, locked)
    return locked


def selected_runs(root):
    if root != ROOT: raise ValueError('Unexpected evaluation root')
    verify_registration(); locked = read(OUT / 'selected_runs.json')
    if locked['evaluation_protocol_sha256'] != sha(OUT / 'protocol.json'):
        raise ValueError('Different evaluation registration')
    for name, digest in locked['parent_result_sha256'].items():
        if sha(PARENT / name) != digest: raise ValueError('Parent selection changed')
    for name, digest in locked['artifact_sha256'].items():
        if sha(ROOT / name) != digest: raise ValueError('Selected checkpoint/budget artifact changed')
    base = read(PRIMARY_REG)
    registration = dict(data_sha256=base['data_sha256'], source_sha256=read(PARENT / 'protocol.json')['source_sha256'],
        auxiliary_weight_protocol_sha256=locked['parent_protocol_sha256'], selected_runs_sha256=sha(OUT / 'selected_runs.json'),
        selection_scope='Complete auxiliary-weight grid and three seeds; validation-only selection after original primary test observed',
        primary_registration_sha256=sha(PRIMARY_REG), evaluation_protocol_sha256=sha(OUT / 'protocol.json'))
    return locked['runs'], registration


def check_coverage(expected, successful, failed):
    """Failures count as recorded attempts, never as successful predictions."""
    if len(expected) != len(set(expected)):
        raise ValueError('Reference IDs are duplicated')
    actual = successful + failed
    if len(actual) != len(expected) or len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError('Predictions/failures do not cover every registered record exactly once')
    return dict(expected=len(expected), successful=len(successful), failed=len(failed))


def verify_stage(name):
    """Check coverage and actual saved outputs, not just a completion flag."""
    runs, _ = selected_runs(ROOT); folder = OUT / name
    protocol, completed = read(folder / 'protocol.json'), read(folder / 'completed.json')
    expected_runs = runs if name == 'test' else runs + [dict(variant='frozen_mace', seed=None), dict(variant='frozen_chgnet', seed=None)]
    if protocol['runs'] != expected_runs: raise ValueError('Stage evaluated different models')
    model_name = lambda r: r['variant'] + (f"_seed{r['seed']}" if r['seed'] is not None else '')
    checks = []
    if name == 'test':
        if len(completed['models']) != len(runs): raise ValueError('Test model coverage incomplete')
        for run in runs:
            prefix = model_name(run); saved = read(folder / (prefix + '.json'))
            if saved['run'] != run or saved not in completed['models']: raise ValueError('Test model summary changed')
            for split in ['validation', 'test']:
                p = folder / (prefix + '.' + split + '.predictions.jsonl')
                if sha(p) != saved['predictions_sha256'][p.name]: raise ValueError('Test/replay predictions changed')
                rows = [json.loads(s) for s in p.read_text().splitlines()]
                reference = [json.loads(s)['frame_id'] for s in (ROOT / f'data/mptrj/prepared/{split}.jsonl').read_text().splitlines()]
                checks.append(dict(model=prefix, group=split, **check_coverage(reference, [r['frame_id'] for r in rows], [])))
                if aggregate(rows) != saved[split]: raise ValueError('Test aggregate disagrees with saved predictions')
    else:
        if completed['models'] != len(expected_runs): raise ValueError('External model coverage incomplete')
        if name == 'cspbi3':
            p = ROOT / 'data/external/zenodo_8014365/prepared/records.jsonl'
            groups = {'all':[json.loads(s)['source_id'] for s in p.read_text().splitlines()]}
        elif name == 'lamno3':
            prep = ROOT / 'data/external/4tu_428049a0/prepared'
            groups = {g:[json.loads(s)['frame_id'] for s in (prep / (g+'.jsonl')).read_text().splitlines()] for g in read(prep/'manifest.json')['groups']}
            if completed['model_group_results'] != len(expected_runs)*len(groups): raise ValueError('La group coverage incomplete')
        else:
            prep = ROOT / 'data/external/materialscloud_2019_0054/prepared'
            expected = []
            for kind in ['qha', 'relaxation']:
                for line in (prep/(kind+'_records.jsonl')).read_text().splitlines():
                    row=json.loads(line); expected.append((kind+'/'+row['source_group'],row['source_id']))
            groups = {'all':expected}
        if sum(map(len,groups.values())) != read(OUT/'protocol.json')['expected_structures_per_model'][name]:
            raise ValueError('External data count differs from registration')
        for run in expected_runs:
            for group, expected in groups.items():
                prefix = model_name(run) + ('__'+group if name == 'lamno3' else '')
                saved = read(folder/(prefix+'.json')); p=folder/(prefix+'.predictions.jsonl')
                if saved['run']!=run or sha(p)!=saved['predictions_sha256']: raise ValueError('External model/predictions changed')
                rows=[json.loads(s) for s in p.read_text().splitlines()]
                identity = (lambda r:(r['evaluation_group'],r['source_id'])) if name=='srmno3' else (lambda r:r['frame_id'] if name=='lamno3' else r['source_id'])
                checks.append(dict(model=model_name(run), group=group, **check_coverage(expected,[identity(r) for r in rows],[identity(r) for r in saved['failures']])))
    result=dict(at_utc=now(),stage=name,checks=checks,protocol_sha256=sha(folder/'protocol.json'),completion_sha256=sha(folder/'completed.json'))
    dump(OUT/(name+'_coverage_audit.json'),result)
    return result


def test_stage():
    import torch
    from train_magnetic_mace import load, train_scales, verify_splits
    out = OUT / 'test'; out.mkdir(exist_ok=False)
    runs, registration = selected_runs(ROOT)
    splits = {n:load(ROOT / f'data/mptrj/prepared/{n}.jsonl') for n in ['train','validation','test']}
    verify_splits(splits, ['SrMnO3','LaMnO3','CsPbI3'])
    if {n:len(v) for n,v in splits.items()} != dict(train=260, validation=51, test=30):
        raise ValueError('Unexpected test/replay coverage')
    scales = train_scales(splits['train'])
    dump(out / 'protocol.json', dict(runs=runs, checkpoint_registration=registration, scales=scales,
        parent_evaluation_protocol_sha256=sha(OUT / 'protocol.json'), selection_frozen=True))
    summaries = []
    for run in runs:
        name = f"{run['variant']}_seed{run['seed']}"
        dump(out / 'status.json', dict(at_utc=now(), phase='validation_replay', pid=os.getpid(), model=name))
        calc, model = restore(run, ROOT, splits['validation'][0]['formula'])
        if read(ROOT / run['output'] / 'manifest.json')['scales'] != scales:
            raise ValueError('Training scales changed')
        validation_rows = [predict(run, calc, model, row, scales) for row in splits['validation']]
        validation = aggregate(validation_rows)
        difference = abs(validation['all_structures']['normalized_efs_score'] - run['score'])
        tolerance = 1e-5 if 'chgnet' in run['variant'] else 1e-9
        if difference > tolerance: raise ValueError('Reloaded validation score disagrees; do not reselect')
        dump(out / 'status.json', dict(at_utc=now(), phase='test', pid=os.getpid(), model=name))
        rows = [predict(run, calc, model, row, scales) for row in splits['test']]
        artifacts = {}
        for tag, values in [('validation', validation_rows), ('test', rows)]:
            p = out / (name + '.' + tag + '.predictions.jsonl')
            with p.open('x') as stream:
                for row in values: stream.write(json.dumps(row, allow_nan=False)+'\n')
            artifacts[p.name] = sha(p)
        result = dict(run=run, validation=validation, test=aggregate(rows), validation_score_difference=difference,
                      validation_replay_tolerance=tolerance, predictions_sha256=artifacts,
                      magnetic_supervision_enabled=run['magnetic_weight'] > 0,
                      magnetic_scope='MACE zero-weight auxiliary heads received no moment supervision in this run; CHGNet may retain its pretrained moment head. No magnetic benefit implied by an available output.')
        dump(out / (name + '.json'), result); summaries.append(result)
        del calc, model; gc.collect(); torch.cuda.empty_cache()
    selected_runs(ROOT)
    by_variant = {v:dict(test_efs_score=moment([s['test']['all_structures']['normalized_efs_score'] for s in summaries if s['run']['variant']==v]),
                         material_balanced_efs_score=moment([s['test']['material_balanced_efs_score'] for s in summaries if s['run']['variant']==v])) for v in study.VARIANTS}
    dump(out / 'completed.json', dict(models=summaries, by_variant=by_variant, test_status='Post-selection replay; no test-based update'))
    dump(out / 'status.json', dict(phase='complete', pid=os.getpid(), models=len(summaries)))


def stage(name):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0': raise ValueError('This evaluation is registered on one GPU')
    import torch
    torch.set_num_threads(2)
    runs, _ = selected_runs(ROOT)
    if name == 'test':
        test_stage()
    else:
        module = importlib.import_module(EXTERNAL[name])
        # Explicit adapter replaces only the model-list provider. The frozen
        # official project evaluator supplies all data audits, metrics, failures
        # and relative-energy references unchanged; its source is hash-bound.
        module.locked_runs = selected_runs
        sys.argv = [module.__file__, '--output', str(OUT / name)]
        module.main()
    selected_runs(ROOT)


def run():
    import fcntl
    with (OUT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = verify_registration()
        if (OUT / 'completed.json').exists(): print('Evaluation complete; no new inference'); return
        try:
            while True:
                actual = process_state(protocol['dependency'])
                if not actual['live']:
                    if not (PARENT / 'completed.json').exists(): raise RuntimeError('Training worker exited incomplete; no evaluation')
                    break
                dump(OUT / 'status.json', dict(at_utc=now(), phase='waiting_for_locked_selection', pid=os.getpid(), dependency=actual))
                time.sleep(20)
            freeze_selection()
            for name in STAGES:
                verify_registration()
                receipt_path = OUT / 'workers' / (name + '.json'); child = None
                command = [str(ROOT / '.venv-gpu/bin/python'), 'experimental/training/evaluate_auxiliary_selection.py', '--stage', name]
                if receipt_path.exists():
                    receipt = read(receipt_path)
                    if receipt['command'] != command or receipt['stage'] != name:
                        raise ValueError('Evaluation child receipt has a different command/stage')
                else:
                    if (OUT / name).exists(): raise RuntimeError('Untracked partial evaluation; do not retry')
                    while True:
                        free = float(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                        if free >= protocol['minimum_free_GPU_MiB_before_stage']: break
                        dump(OUT / 'status.json', dict(at_utc=now(), phase='waiting_for_GPU_memory', pid=os.getpid(), stage=name, free_MiB=free))
                        time.sleep(20)
                    for p in Path('/proc').iterdir():
                        if p.name.isdigit() and process_state(dict(pid=int(p.name),command=command))['live']:
                            raise RuntimeError('Untracked live evaluation child; do not duplicate')
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
                    with (OUT / 'workers' / (name + '.log')).open('xb') as stream:
                        child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    receipt = dict(pid=child.pid,command=command,stage=name,at_utc=now(),cuda_visible_devices='0')
                    dump(receipt_path,receipt)
                while process_state(receipt)['live']:
                    dump(OUT / 'status.json',dict(at_utc=now(),phase='evaluating',pid=os.getpid(),stage=name,worker=receipt))
                    time.sleep(20)
                if child is not None and child.wait()!=0: raise RuntimeError('Evaluation worker failed; preserve partial outputs')
                if not (OUT / name / 'completed.json').exists(): raise RuntimeError('Evaluation stopped without completion; do not restart')
                verify_stage(name)
            selected_runs(ROOT)
            dump(OUT / 'completed.json',dict(at_utc=now(),stages={n:dict(protocol_sha256=sha(OUT/n/'protocol.json'),completion_sha256=sha(OUT/n/'completed.json')) for n in STAGES},
                selected_runs_sha256=sha(OUT/'selected_runs.json'),protocol_sha256=sha(OUT/'protocol.json'),
                coverage_audits_sha256={n:sha(OUT/(n+'_coverage_audit.json')) for n in STAGES},
                interpretation=protocol['interpretation'],remaining_physical_scope=protocol['remaining_physical_scope']))
            dump(OUT / 'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))
        except Exception as exc:
            dump(OUT / 'status.json',dict(at_utc=now(),phase='needs_diagnosis',pid=os.getpid(),error=repr(exc)));raise


def main():
    parser=argparse.ArgumentParser(); group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--resume',action='store_true');group.add_argument('--stage',choices=STAGES)
    args=parser.parse_args();os.chdir(ROOT)
    if args.register:register()
    elif args.resume:run()
    else:stage(args.stage)


if __name__=='__main__':main()
