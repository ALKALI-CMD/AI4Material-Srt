"""Finite preregistered validation search, then replicate chosen configurations.

No test predictions are made here. Existing pilot outputs remain intact.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/bounded_training_20261116'
CONFIG = ROOT/'configs/training/bounded_20261116'
VARIANTS = ['efs','magnetic','auxiliary','fusion','capacity','chgnet_efsm']
LEARNING_RATES = [1e-5,1e-4]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def select_config(candidates):
    """Choose by validation only; tie-break deterministically toward smaller LR."""
    if not candidates or any(not __import__('math').isfinite(r['score']) for r in candidates):
        raise ValueError('All bounded candidates require finite validation scores')
    return min(candidates,key=lambda r:(r['score'],r['learning_rate']))


def main():
    os.chdir(ROOT)
    if OUT.exists() or CONFIG.exists():
        raise FileExistsError('Study already exists; inspect its live handle before any resumption')
    OUT.mkdir(parents=True);CONFIG.mkdir(parents=True)
    sources = sorted((ROOT/'src/atomlens').rglob('*.py')) + [
        ROOT/'experimental/training/train_magnetic_mace.py',ROOT/'experimental/training/train_chgnet_pilot.py',Path(__file__).resolve()]
    source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    data_hashes = {name:sha(ROOT/f'data/mptrj/prepared/{name}.jsonl') for name in ['train','validation','test']}
    template = json.loads((ROOT/'configs/training/pilot_efs_seed17.json').read_text())
    preregistration = dict(variants=VARIANTS,learning_rates=LEARNING_RATES,epochs=20,
        search_seed=17,replication_seeds=[29,43],search_runs=12,replication_runs=12,
        optimizer='Adam',optimizer_steps_per_run=5200,gradient_clip=10.,
        loss_weights=dict(energy=1.,forces=1.,stress=.1,magnetic=.1),
        magnetic_disabled_for=['efs','auxiliary','capacity'],
        data_sha256=data_hashes,source_sha256=source_hashes,
        selection='Minimum validation normalized E/F/S score over epochs 0..20, then LR; smaller LR resolves exact tie',
        test_policy='No predictions or test metrics; assess after this selection is locked',
        max_concurrent_jobs=2,cuda_visible_devices='0',
        limitations='Single-seed hyperparameter selection; replications quantify optimizer variability on one fixed split; MPtrj overlaps pretraining',
        stopping='Exactly the registered candidates; no expanded search based on results')
    dump(CONFIG/'preregistration.json',preregistration)
    dump(OUT/'status.json',dict(phase='search',pid=os.getpid(),started_unix=time.time()))
    def verify_inputs():
        for name,digest in source_hashes.items():
            if sha(ROOT/name)!=digest:raise RuntimeError(f'Source changed during study: {name}')
        for name,digest in data_hashes.items():
            if sha(ROOT/f'data/mptrj/prepared/{name}.jsonl')!=digest:
                raise RuntimeError(f'Split changed during study: {name}')
    def run(variant,lr,seed,stage):
        verify_inputs()
        name = f'{variant}_lr{lr:.0e}_seed{seed}'
        config_path = CONFIG/f'{name}.json'
        output = OUT/name
        config = dict(template,variant=variant,seed=seed,epochs=20,learning_rate=lr,
            energy_reference='mp2020_corrected' if variant=='chgnet_efsm' else 'raw_vasp',
            evaluate_test=False,purpose=f'Bounded study {stage}; validation selection only')
        config['weights'] = dict(energy=1.,forces=1.,stress=.1,
                                magnetic=.1 if variant in ['magnetic','fusion','chgnet_efsm'] else 0.)
        dump(config_path,config)
        script = 'experimental/training/train_chgnet_pilot.py' if variant=='chgnet_efsm' else 'experimental/training/train_magnetic_mace.py'
        env = dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        with (OUT/f'{name}.log').open('w') as log:
            process = subprocess.Popen([sys.executable,script,'--config',str(config_path),
                '--output',str(output)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            dump(OUT/f'{name}.job.json',dict(name=name,stage=stage,pid=process.pid,status='running'))
            code = process.wait()
        dump(OUT/f'{name}.job.json',dict(name=name,stage=stage,pid=process.pid,status='completed' if code==0 else 'failed',exit_code=code))
        if code:raise RuntimeError(f'{name} failed with exit {code}; see log')
        verify_inputs()
        final = json.loads((output/'completed.json').read_text())
        history = [json.loads(line) for line in (output/'history.jsonl').read_text().splitlines()]
        assert len(history)==20 and [r['epoch'] for r in history]==list(range(1,21))
        assert final['test_status'].startswith('not evaluated')
        record = dict(variant=variant,seed=seed,learning_rate=lr,output=str(output.relative_to(ROOT)),
            best_epoch=final['best_epoch'],retained_initialization=final['retained_initialization'],
            score=final['best_validation']['selection_efs_score'],
            best_checkpoint_sha256=sha(output/'best.pt'))
        dump(OUT/f'{name}.verified.json',record)
        print(json.dumps(record),flush=True)
        return record
    def batch(jobs,stage):
        records,failures = [],[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(run,*job,stage):job for job in jobs}
            for future in concurrent.futures.as_completed(futures):
                try:records.append(future.result())
                except Exception as exc:failures.append(dict(job=futures[future],error=repr(exc)))
        dump(OUT/f'{stage}_outcomes.json',dict(records=records,failures=failures))
        if failures:raise RuntimeError(f'{len(failures)} {stage} jobs failed; selection not advanced')
        return records
    try:
        searches = batch([(variant,lr,17) for variant in VARIANTS for lr in LEARNING_RATES],'search')
        selected = {variant:select_config([r for r in searches if r['variant']==variant]) for variant in VARIANTS}
        dump(CONFIG/'selected.json',dict(selected=selected,preregistration_sha256=sha(CONFIG/'preregistration.json'),
                                       test_predictions_made=False))
        dump(OUT/'status.json',dict(phase='replication',pid=os.getpid()))
        replicas = batch([(variant,selected[variant]['learning_rate'],seed) for variant in VARIANTS for seed in [29,43]],'replication')
        dump(OUT/'completed.json',dict(selected=selected,replications=replicas,total_training_runs=24,
                                      test_status='not evaluated; configuration selection now locked'))
        dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),finished_unix=time.time()))
    except Exception as exc:
        dump(OUT/'status.json',dict(phase='failed',pid=os.getpid(),error=repr(exc)))
        raise


if __name__=='__main__':main()
