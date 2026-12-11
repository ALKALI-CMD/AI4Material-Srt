"""Audit real optimizer state when the runner expects an absent history field.

Do not restart successful training. Preserve the original runner's error record.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import json
import os
from pathlib import Path
import time

from evaluate_bounded_test import ROOT, dump, read, sha
from run_learning_curve import CONFIGS, OUTPUT, verify_registration


def verify_completed(run, registration):
    import torch
    output = ROOT/run['output']
    manifest, complete = read(output/'manifest.json'), read(output/'completed.json')
    config = read(ROOT/run['config'])
    if manifest['config'] != config or manifest['split_sha256'] != registration['subsets'][run['subset']]['split_sha256']:
        raise ValueError('Run configuration or splits changed')
    if manifest['training_script_sha256'] != sha(ROOT/'experimental/training/train_magnetic_mace.py'):
        raise ValueError('Training source changed')
    history = [json.loads(line) for line in (output/'history.jsonl').read_text().splitlines()]
    if [row['epoch'] for row in history] != list(range(1,21)):
        raise ValueError('Incomplete epochs')
    last = torch.load(output/'last.pt',map_location='cpu',weights_only=False)
    if last['epoch'] != 20 or last['config'] != config:
        raise ValueError('Last checkpoint does not match the completed budget')
    steps = [int(value['step'].item() if hasattr(value['step'],'item') else value['step'])
             for value in last['optimizer']['state'].values() if 'step' in value]
    if not steps or max(steps) != run['optimizer_updates']:
        raise ValueError('Optimizer checkpoint update count disagrees with the registered budget')
    choices = [(0,read(output/'initial_validation.json'))]+[(row['epoch'],row['validation']) for row in history]
    epoch, metrics = min(choices,key=lambda item:item[1]['selection_efs_score'])
    if complete['best_epoch'] != epoch or complete['best_validation'] != metrics:
        raise ValueError('Checkpoint selection disagrees with validation history')
    best = torch.load(output/'best.pt',map_location='cpu',weights_only=False)
    if best['epoch'] != epoch or best['validation'] != metrics or best['config'] != config:
        raise ValueError('Selected checkpoint identity changed')
    if not complete['test_status'].startswith('not evaluated'):
        raise ValueError('Training used the test split')
    return dict(**run,best_epoch=epoch,best_validation=metrics,retained_initialization=epoch==0,
        checkpoint_sha256=sha(output/'best.pt'),last_checkpoint_sha256=sha(output/'last.pt'),
        observed_optimizer_steps=dict(minimum=min(steps),maximum=max(steps),state_entries=len(steps)),
        seconds=history[-1]['seconds'],cuda_peak_bytes=history[-1]['cuda_peak_bytes'])


def runner_alive(pid):
    try:
        return b'run_learning_curve.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-completed',action='store_true')
    parser.add_argument('--follow',action='store_true')
    args = parser.parse_args()
    registration = verify_registration()
    results = {}
    while True:
        for run in registration['planned_runs']:
            if run['name'] in results or not (ROOT/run['output']/'completed.json').exists():
                continue
            value = verify_completed(run,registration)
            results[run['name']] = value
            if not args.check_completed:
                dump(OUTPUT/(run['name']+'.reverified.json'),value)
            print(json.dumps(dict(name=run['name'],verified=True,optimizer_steps=value['observed_optimizer_steps'])),flush=True)
        if args.check_completed:
            print(json.dumps(dict(verified_completed_runs=len(results),planned=18)));return
        original = read(OUTPUT/'status.json')
        alive = runner_alive(original['pid'])
        dump(OUTPUT/'finalizer_status.json',dict(phase='following',pid=os.getpid(),verified=len(results),runner_alive=alive))
        if not alive:
            break
        if not args.follow:
            raise RuntimeError('Original runner is active; use --follow without restarting training')
        time.sleep(10)
    if len(results) != 18:
        raise RuntimeError('Not all registered training runs completed successfully')
    verify_registration()
    original = read(OUTPUT/'status.json'); outcomes = read(OUTPUT/'outcomes.json')
    if any(f['exit_code'] != 0 or f['error'] != "KeyError('optimizer_steps')" for f in outcomes['failures']):
        raise ValueError('Original runner has failures beyond the diagnosed verification field mismatch')
    dump(OUTPUT/'original_runner_status.json',original)
    dump(OUTPUT/'completed.json',dict(registration_sha256=sha(CONFIGS/'preregistration.json'),
        subset_runs=[results[r['name']] for r in registration['planned_runs']],
        full_data_runs=registration['full_data_runs'],test_predictions_made=False,
        verification_recovery=dict(reason='MACE history omits optimizer_steps; actual last-checkpoint Adam counters verify the registered updates',
            original_outcomes_sha256=sha(OUTPUT/'outcomes.json'),finalizer_sha256=sha(Path(__file__)),training_restarted=False)))
    dump(OUTPUT/'status.json',dict(phase='complete',pid=os.getpid(),completed=18,verification_recovered=True))
    dump(OUTPUT/'finalizer_status.json',dict(phase='complete',pid=os.getpid(),verified=18))


if __name__ == '__main__':
    main()
