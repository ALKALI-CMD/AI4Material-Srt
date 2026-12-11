"""A separately registered, validation-only auxiliary-weight follow-up.

Calls the immutable original trainers. Never scores a test or external set.
The original primary study remains intact and is not retroactively relabelled.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/auxiliary_weight_study_20261117'
CONFIG = ROOT / 'configs/training/auxiliary_weight_20261117'
PRIMARY = ROOT / 'results/bounded_training_20261116'
VARIANTS = ('magnetic', 'fusion', 'chgnet_efsm')
WEIGHTS = (0., .001, .01, .1, 1.)
LRS = (1e-5, 1e-4)
REPLICATION_SEEDS = (29, 43)
TIE_BAND = 1e-6


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def name(variant, weight, lr, seed):
    return f'{variant}_m{weight:g}_lr{lr:.0e}_seed{seed}'


def make_config(template, variant, weight, lr, seed):
    if variant not in VARIANTS or weight not in WEIGHTS or lr not in LRS:
        raise ValueError('Unregistered grid point')
    if seed not in (17, *REPLICATION_SEEDS):
        raise ValueError('Unregistered seed')
    return dict(template, variant=variant, seed=seed, epochs=20,
                learning_rate=lr, gradient_clip=10.,
                energy_reference='mp2020_corrected' if variant == 'chgnet_efsm' else 'raw_vasp',
                weights=dict(energy=1., forces=1., stress=.1, magnetic=weight),
                evaluate_test=False,
                purpose='Separately registered auxiliary-weight follow-up; validation only; original test already observed')


def numerical_config(config):
    return {k: v for k, v in config.items() if k != 'purpose'}


def choose(records, variant):
    """Require the complete grid; ignore all non-validation performance fields."""
    rows = [r for r in records if r['variant'] == variant and r['seed'] == 17]
    pairs = [(r['magnetic_weight'], r['learning_rate']) for r in rows]
    expected = {(w, lr) for w in WEIGHTS for lr in LRS}
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError('Selection requires every registered candidate exactly once')
    if any(not math.isfinite(r['validation_efs_score']) for r in rows):
        raise ValueError('Nonfinite validation score')
    minimum = min(r['validation_efs_score'] for r in rows)
    equivalent = [r for r in rows if r['validation_efs_score'] <= minimum + TIE_BAND]
    return min(equivalent, key=lambda r: (r['magnetic_weight'], r['learning_rate']))


def historical_path(config):
    if config['weights']['magnetic'] != .1:
        return None
    p = PRIMARY / f"{config['variant']}_lr{config['learning_rate']:.0e}_seed{config['seed']}"
    return p if (p / 'completed.json').exists() else None


def verify_inputs(protocol):
    for field in ['source_sha256', 'split_sha256', 'primary_provenance_sha256']:
        for relative, digest in protocol[field].items():
            if sha(ROOT / relative) != digest:
                raise ValueError(f'Locked input changed: {relative}')


def verify_run(folder, config, protocol):
    """Check actual budget, selected checkpoint, initialization and provenance."""
    import torch
    manifest = read(folder / 'manifest.json')
    if numerical_config(manifest['config']) != numerical_config(config):
        raise ValueError('Existing run has a different numerical configuration')
    if manifest['config'].get('evaluate_test') is not False:
        raise ValueError('Test-enabled configuration is ineligible')
    expected_splits = {Path(k).stem: v for k, v in protocol['split_sha256'].items()}
    if manifest['split_sha256'] != expected_splits:
        raise ValueError('Run used different data')
    reference = protocol['reference_manifest'][config['variant']]
    for key in ['initialization_state_dict_sha256', 'scales', 'trainable_parameters']:
        if manifest[key] != reference[key]:
            raise ValueError(f'Run changed {key}')
    source_files = sorted((ROOT / 'src/atomlens').rglob('*.py'))
    if config['variant'] == 'chgnet_efsm':
        for relative, digest in manifest['source_sha256'].items():
            if sha(ROOT / relative) != digest:
                raise ValueError('CHGNet training source mismatch')
    else:
        digest = hashlib.sha256(b''.join(p.read_bytes() for p in source_files)).hexdigest()
        if manifest['source_sha256'] != digest:
            raise ValueError('MACE model source mismatch')
        if manifest['training_script_sha256'] != sha(ROOT / 'experimental/training/train_magnetic_mace.py'):
            raise ValueError('MACE trainer mismatch')
    history = [json.loads(line) for line in (folder / 'history.jsonl').read_text().splitlines()]
    if [r['epoch'] for r in history] != list(range(1, 21)):
        raise ValueError('Incomplete 20-epoch budget')
    initial = read(folder / 'initial_validation.json')
    scores = [initial['selection_efs_score']] + [r['validation']['selection_efs_score'] for r in history]
    if not all(math.isfinite(v) for v in scores):
        raise ValueError('Nonfinite history')
    best = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    last = torch.load(folder / 'last.pt', map_location='cpu', weights_only=False)
    for checkpoint in [best, last]:
        if numerical_config(checkpoint['config']) != numerical_config(config):
            raise ValueError('Checkpoint configuration mismatch')
        if checkpoint['scales'] != reference['scales']:
            raise ValueError('Checkpoint scale mismatch')
    if best['epoch'] != min(range(len(scores)), key=lambda i: scores[i]) or last['epoch'] != 20:
        raise ValueError('Checkpoint is not the earliest validation minimum or full-budget endpoint')
    score = best['validation']['selection_efs_score']
    if abs(score - scores[best['epoch']]) > 1e-12:
        raise ValueError('Checkpoint and history validation differ')
    steps = [int(v['step']) for v in last['optimizer']['state'].values() if 'step' in v]
    if not steps or max(steps) != protocol['optimizer_steps_per_run']:
        raise ValueError('Optimizer did not perform the registered update budget')
    completed = read(folder / 'completed.json')
    if not completed['test_status'].startswith('not evaluated') or 'test' in completed:
        raise ValueError('Test-scored run is ineligible')
    if completed['best_epoch'] != best['epoch']:
        raise ValueError('Completion and checkpoint disagree')
    gap = abs(completed['best_validation']['selection_efs_score'] - score)
    if gap > (1e-5 if config['variant'] == 'chgnet_efsm' else 1e-12):
        raise ValueError('Stored validation score and completion disagree')
    return dict(variant=config['variant'], magnetic_weight=config['weights']['magnetic'],
                learning_rate=config['learning_rate'], seed=config['seed'],
                output=str(folder.relative_to(ROOT)), validation_efs_score=score,
                completed_score_difference=gap, best_epoch=best['epoch'],
                retained_initialization=best['epoch'] == 0,
                seconds=history[-1]['seconds'], max_cuda_peak_bytes=max(r['cuda_peak_bytes'] for r in history),
                optimizer_steps=max(steps), test_predictions_made=False,
                artifact_sha256={n: sha(folder / n) for n in ['manifest.json', 'history.jsonl', 'initial_validation.json',
                                                             'completed.json', 'best.pt', 'last.pt']})


def register():
    if OUT.exists() or CONFIG.exists():
        raise FileExistsError('Study already exists; inspect it and use --resume')
    template = read(ROOT / 'configs/training/pilot_efs_seed17.json')
    prior = ROOT / 'configs/training/bounded_20261116/preregistration.json'
    old_protocol = read(prior)
    for relative, digest in old_protocol['source_sha256'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Primary study source has changed')
    sources = sorted((ROOT / 'src/atomlens').rglob('*.py')) + [ROOT / 'experimental/training/train_magnetic_mace.py',
        ROOT / 'experimental/training/train_chgnet_pilot.py', Path(__file__).resolve()]
    primary_files = [prior, ROOT / 'configs/training/bounded_20261116/selected.json', PRIMARY / 'completed.json']
    protocol = dict(registered_at_utc=now(), study='auxiliary_weight_study_20261117',
        variants=list(VARIANTS), magnetic_weights=list(WEIGHTS), learning_rates=list(LRS),
        search_seed=17, replication_seeds=list(REPLICATION_SEEDS), epochs=20,
        training_records=260, validation_records=51, optimizer_steps_per_run=5200,
        max_concurrent_new_trainers=2, cuda_visible_devices='0', minimum_free_GPU_MiB_before_launch=8192,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
        split_sha256={f'data/mptrj/prepared/{n}.jsonl': sha(ROOT / f'data/mptrj/prepared/{n}.jsonl') for n in ['train', 'validation', 'test']},
        primary_provenance_sha256={str(p.relative_to(ROOT)): sha(p) for p in primary_files},
        reference_manifest={v: {k: read(PRIMARY / f'{v}_lr1e-04_seed17/manifest.json')[k]
                                 for k in ['initialization_state_dict_sha256', 'scales', 'trainable_parameters']} for v in VARIANTS},
        grid_candidates=30, previously_completed_grid_candidates=6, maximum_new_grid_runs=24,
        replication_configurations=6, maximum_new_runs_including_replications=30,
        selection='Lowest stored checkpoint validation E/F/S over epochs 0..20; complete weight/LR grid required. Scores within 1e-6 of the minimum tie: prefer smaller magnetic weight, then smaller learning rate.',
        tie_absolute_band=TIE_BAND,
        test_policy='No new test or external predictions. Original trainer reads all split files for identity/disjointness checking but forwards only training/validation with evaluate_test=False.',
        primary_test_already_observed=True,
        interpretation='Post-primary-test sensitivity follow-up. Per-run budgets match; this expanded tuning grid has a larger total search budget and does not replace the primary equal-budget comparison.',
        zero_weight_policy='Keep the identical architecture. MagneticMACE auxiliary head without supervision is not a calibrated magnetic predictor. A selected zero weight is not evidence for magnetic auxiliary benefit.',
        reuse_policy='Only exact numerical configurations and verified full-budget completed runs may be reused; original files never modified.',
        stopping='Exactly the fixed grid and two replication seeds. No additional candidates based on results. Failed/partial runs retained and require inspection; no automatic retries.',
        jobs=[])
    if protocol['split_sha256'] != {f'data/mptrj/prepared/{k}.jsonl': v for k, v in old_protocol['data_sha256'].items()}:
        raise ValueError('Primary data split changed')
    for n, count in [('train', 260), ('validation', 51)]:
        if len([l for l in (ROOT / f'data/mptrj/prepared/{n}.jsonl').read_text().splitlines() if l.strip()]) != count:
            raise ValueError('Unexpected budget dataset size')
    candidates = []
    for weight in WEIGHTS:
        for lr in LRS:
            for variant in VARIANTS:
                config = make_config(template, variant, weight, lr, 17)
                key = name(variant, weight, lr, 17)
                old = historical_path(config)
                if old:
                    record = verify_run(old, config, protocol)
                    candidates.append((key, record))
                protocol['jobs'].append(dict(key=key, config=config,
                    reuse_output=str(old.relative_to(ROOT)) if old else None))
    OUT.mkdir(parents=True); CONFIG.mkdir(parents=True)
    for job in protocol['jobs']:
        dump(CONFIG / (job['key'] + '.json'), job['config'])
    dump(OUT / 'protocol.json', protocol)
    for key, record in candidates:
        dump(OUT / 'verified' / (key + '.json'), dict(record, reused_primary=True, protocol_sha256=sha(OUT / 'protocol.json')))
    dump(OUT / 'status.json', dict(phase='registered', at_utc=now(), verified_primary_candidates=len(candidates)))
    print(json.dumps(dict(registered=True, candidates=30, reused_verified=len(candidates),
                         protocol_sha256=sha(OUT / 'protocol.json'))), flush=True)


def live_child(receipt):
    if not receipt or 'pid' not in receipt:
        return False
    p = Path('/proc') / str(receipt['pid'])
    try:
        command = (p / 'cmdline').read_bytes().split(b'\0')
        state = (p / 'stat').read_text().split(') ', 1)[1].split()[0]
        return state != 'Z' and os.fsencode(receipt['output']) in command
    except FileNotFoundError:
        return False


def wait_for_memory(key, required):
    while True:
        result = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                check=True, capture_output=True, text=True)
        free = int(result.stdout.strip())
        if free >= required:
            return
        dump(OUT / 'jobs' / (key + '.resource.json'), dict(at_utc=now(), phase='waiting_for_GPU_memory',
             required_MiB=required, free_MiB=free))
        time.sleep(15)


def run_one(job, protocol):
    verify_inputs(protocol)
    key = job['key']; config = job['config']
    proof = OUT / 'verified' / (key + '.json')
    if proof.exists():
        previous = read(proof)
        if previous['protocol_sha256'] != sha(OUT / 'protocol.json'):
            raise ValueError('Verified result belongs to another protocol')
        for filename, digest in previous['artifact_sha256'].items():
            if sha(ROOT / previous['output'] / filename) != digest:
                raise ValueError('Previously verified result changed')
        return previous
    config_path = CONFIG / (key + '.json')
    if config_path.exists() and read(config_path) != config:
        raise ValueError('Registered configuration changed')
    if not config_path.exists():
        dump(config_path, config)
    prior = historical_path(config)
    output = prior or (OUT / 'runs' / key)
    receipt_path = OUT / 'jobs' / (key + '.json')
    if not prior and not (output / 'completed.json').exists():
        receipt = read(receipt_path) if receipt_path.exists() else None
        if live_child(receipt):
            while live_child(receipt):
                time.sleep(5)
            if not (output / 'completed.json').exists():
                raise RuntimeError('Observed child exited without completion; retained for inspection')
        elif output.exists():
            raise RuntimeError(f'Partial or failed run preserved, no automatic restart: {output}')
        else:
            wait_for_memory(key, protocol['minimum_free_GPU_MiB_before_launch'])
            verify_inputs(protocol)
            script = 'train_chgnet_pilot.py' if config['variant'] == 'chgnet_efsm' else 'train_magnetic_mace.py'
            command = [sys.executable, str(ROOT / 'experimental/.original' / script), '--config', str(config_path), '--output', str(output)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
            log_path = OUT / 'logs' / (key + '.log'); log_path.parent.mkdir(exist_ok=True)
            with log_path.open('xb') as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                receipt = dict(at_utc=now(), key=key, pid=child.pid, output=str(output), command=command, phase='running')
                dump(receipt_path, receipt)
                code = child.wait()
            dump(receipt_path, dict(receipt, finished_at_utc=now(), exit_code=code, phase='completed' if code == 0 else 'failed'))
            if code:
                raise RuntimeError(f'{key}: trainer exit {code}; original output retained')
    verify_inputs(protocol)
    record = dict(verify_run(output, config, protocol), reused_primary=bool(prior), protocol_sha256=sha(OUT / 'protocol.json'))
    dump(proof, record)
    print(json.dumps({k: record[k] for k in ['variant', 'magnetic_weight', 'learning_rate', 'seed', 'validation_efs_score', 'best_epoch', 'reused_primary']}), flush=True)
    return record


def batch(jobs, protocol, stage):
    results, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=protocol['max_concurrent_new_trainers']) as pool:
        futures = {pool.submit(run_one, job, protocol): job['key'] for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append(dict(job=futures[future], error=repr(exc)))
    dump(OUT / (stage + '_outcomes.json'), dict(results=results, failures=failures))
    if failures:
        raise RuntimeError('Full candidate grid is incomplete; selection not advanced')
    return results


def resume():
    import fcntl
    protocol = read(OUT / 'protocol.json')
    with (OUT / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_inputs(protocol)
        if (OUT / 'completed.json').exists():
            print('Study complete; no restart or new predictions'); return
        try:
            dump(OUT / 'status.json', dict(phase='search', pid=os.getpid(), at_utc=now()))
            results = batch(protocol['jobs'], protocol, 'search')
            selected = {v: choose(results, v) for v in VARIANTS}
            selection_file = OUT / 'selected.json'
            selection = dict(selected=selected, protocol_sha256=sha(OUT / 'protocol.json'),
                             test_predictions_made=False, primary_test_already_observed=True)
            if selection_file.exists() and read(selection_file) != selection:
                raise ValueError('Locked selection changed')
            if not selection_file.exists():
                dump(selection_file, selection)
            dump(OUT / 'status.json', dict(phase='replication', pid=os.getpid(), at_utc=now()))
            template = read(ROOT / 'configs/training/pilot_efs_seed17.json')
            jobs = []
            for variant, row in selected.items():
                for seed in REPLICATION_SEEDS:
                    config = make_config(template, variant, row['magnetic_weight'], row['learning_rate'], seed)
                    jobs.append(dict(key=name(variant, row['magnetic_weight'], row['learning_rate'], seed), config=config))
            replicas = batch(jobs, protocol, 'replication')
            verify_inputs(protocol)
            dump(OUT / 'completed.json', dict(completed_at_utc=now(), selected=selected, replications=replicas,
                search_candidates=len(results), reused_primary_runs=sum(r['reused_primary'] for r in results + replicas),
                new_training_runs=sum(not r['reused_primary'] for r in results + replicas),
                protocol_sha256=sha(OUT / 'protocol.json'), test_status='No new test or external predictions; follow-up configuration selection locked'))
            dump(OUT / 'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now()))
        except Exception as exc:
            dump(OUT / 'status.json', dict(phase='failed', pid=os.getpid(), at_utc=now(), error=repr(exc)))
            raise


def main():
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register', action='store_true'); group.add_argument('--resume', action='store_true')
    args = parser.parse_args(); os.chdir(ROOT)
    if args.register:
        register()
    else:
        resume()


if __name__ == '__main__':
    main()
