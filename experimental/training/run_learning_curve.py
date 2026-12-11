"""Execute the preregistered material-group learning curves without test tuning."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from evaluate_bounded_test import ROOT, dump, locked_runs, read, sha

CONFIGS = ROOT/'configs/training/learning_curve_20261116'
OUTPUT = ROOT/'results/learning_curve_20261116'


def verify_registration():
    _, bounded = locked_runs(ROOT)
    registration = read(CONFIGS/'preregistration.json')
    if registration['training_registration'] != bounded or registration['initial_test_outputs_exist']:
        raise ValueError('Learning-curve registration not fixed before the original test evaluation')
    expected = {(subset, variant, seed) for subset in ['group25','group50']
                for variant in ['efs','auxiliary','fusion'] for seed in [17,29,43]}
    if len(registration['planned_runs']) != 18 or {
            (r['subset'],r['variant'],r['seed']) for r in registration['planned_runs']} != expected:
        raise ValueError('Unexpected planned curve coverage')
    for subset in registration['subsets'].values():
        for split, digest in subset['split_sha256'].items():
            if sha(ROOT/subset['path']/(split+'.jsonl')) != digest:
                raise ValueError('Learning-curve split changed')
            if split != 'train' and digest != bounded['data_sha256'][split]:
                raise ValueError('Learning curves must keep the original validation/test splits')
    for run in registration['planned_runs']:
        if sha(ROOT/run['config']) != run['config_sha256']:
            raise ValueError('Registered curve configuration changed')
        config = read(ROOT/run['config'])
        original = next(r for r in registration['full_data_runs'] if
                        r['variant'] == run['variant'] and r['seed'] == run['seed'])
        expected_config = dict(read(ROOT/original['output']/'manifest.json')['config'])
        expected_config.update(data_dir=registration['subsets'][run['subset']]['path'], evaluate_test=False)
        if config != expected_config or config['epochs'] != 20:
            raise ValueError('Curve hyperparameters differ from preregistered full-data choices')
    return registration


def verify_run(run, registration):
    output = ROOT/run['output']
    manifest, complete = read(output/'manifest.json'), read(output/'completed.json')
    if manifest['config'] != read(ROOT/run['config']):
        raise ValueError('Completed curve used a different configuration')
    subset = registration['subsets'][run['subset']]
    if manifest['split_sha256'] != subset['split_sha256']:
        raise ValueError('Completed curve used different splits')
    if manifest['training_script_sha256'] != sha(ROOT/'experimental/training/train_magnetic_mace.py'):
        raise ValueError('Curve trainer source differs')
    history = [json.loads(line) for line in (output/'history.jsonl').read_text().splitlines()]
    if [row['epoch'] for row in history] != list(range(1,21)) or history[-1]['optimizer_steps'] != run['optimizer_updates']:
        raise ValueError('Curve training budget incomplete')
    if not complete['test_status'].startswith('not evaluated'):
        raise ValueError('Curve trainer evaluated the test set')
    return dict(**run, best_epoch=complete['best_epoch'], best_validation=complete['best_validation'],
                retained_initialization=complete['best_epoch']==0,
                checkpoint_sha256=sha(output/'best.pt'), seconds=history[-1]['seconds'],
                cuda_peak_bytes=history[-1]['cuda_peak_bytes'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    registration = verify_registration()
    if args.check_only:
        print(json.dumps(dict(ready=True, runs=len(registration['planned_runs']),
                             subsets={k:v['structures'] for k,v in registration['subsets'].items()})))
        return
    if OUTPUT.exists():
        raise FileExistsError('Existing curve study must be inspected before continuation')
    OUTPUT.mkdir()
    dump(OUTPUT/'execution_protocol.json', dict(registration_sha256=sha(CONFIGS/'preregistration.json'),
        runner_sha256=sha(Path(__file__)), max_parallel_jobs=2, CUDA_VISIBLE_DEVICES='0',
        evaluation_concurrency_note='External evaluations may run on the same GPU; wall time is not an isolated speed benchmark'))
    pending = list(registration['planned_runs']); active = []; results = []; failures = []
    env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    while pending or active:
        while pending and len(active)<2:
            run = pending.pop(0)
            if (ROOT/run['output']).exists():
                raise FileExistsError('Unexpected prior curve output: '+run['name'])
            log = OUTPUT/(run['name']+'.log')
            with log.open('xb') as stream:
                process = subprocess.Popen([str(ROOT/'.venv-gpu/bin/python'),'experimental/training/train_magnetic_mace.py',
                    '--config',str(ROOT/run['config']),'--output',str(ROOT/run['output'])],cwd=ROOT,env=env,
                    stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            dump(OUTPUT/(run['name']+'.job.json'), dict(run=run,pid=process.pid,started_unix=time.time()))
            active.append((run,process))
        for run,process in list(active):
            code = process.poll()
            if code is None:
                continue
            active.remove((run,process))
            try:
                if code:
                    raise RuntimeError(f'Training exit code {code}; see {run["name"]}.log')
                verify_registration()
                result = verify_run(run,registration)
                dump(OUTPUT/(run['name']+'.verified.json'), result); results.append(result)
                print(json.dumps(dict(name=run['name'],completed=True,best_epoch=result['best_epoch'])),flush=True)
            except Exception as exc:
                failures.append(dict(name=run['name'],exit_code=code,error=repr(exc)))
                print(json.dumps(failures[-1]),flush=True)
        dump(OUTPUT/'status.json',dict(phase='running',pid=os.getpid(),completed=len(results),failed=len(failures),
            pending=len(pending),active=[dict(name=r['name'],pid=p.pid) for r,p in active]))
        if active:
            time.sleep(2)
    verify_registration()
    dump(OUTPUT/'outcomes.json',dict(records=results,failures=failures))
    if failures or len(results)!=18:
        dump(OUTPUT/'status.json',dict(phase='failed',pid=os.getpid(),completed=len(results),failures=failures))
        raise RuntimeError('Learning-curve study has incomplete runs; inspect recorded failures')
    dump(OUTPUT/'completed.json',dict(registration_sha256=sha(CONFIGS/'preregistration.json'),
        subset_runs=results,full_data_runs=registration['full_data_runs'],test_predictions_made=False))
    dump(OUTPUT/'status.json',dict(phase='complete',pid=os.getpid(),completed=len(results)))


if __name__ == '__main__':
    main()
