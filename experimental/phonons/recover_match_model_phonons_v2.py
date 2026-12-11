"""Second versioned dependency recovery; preserve both stopped empty panels."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
from pathlib import Path
import os
import subprocess
import sys
import evaluate_matched_model_phonons as base

ROOT=Path(__file__).resolve().parents[2]
PRIORS=[ROOT/'results/model_matched_phonons_20261117',ROOT/'results/model_matched_phonons_recovery_20261117']
base.OUT=ROOT/'results/model_matched_phonons_recovery_v2_20261118'
base.DISPATCH=ROOT/'results/qe_matched_phonon_dispatch_v4_20261118'
base.SOURCES=base.SOURCES+['recover_matched_model_phonons_v2.py','test_matched_model_recovery_v2.py']


def assert_empty_stopped(path):
    receipt=base.dft.read(path/'launch.json')
    if base.process_state(receipt)['live']:raise RuntimeError('Prior panel worker is still live')
    if any(path.glob('*/forces_completed.json')) or any(path.glob('*/*/progress.json')) or (path/'completed.json').exists():
        raise ValueError('Prior physical calculations cannot be silently migrated')
    if base.dft.read(path/'status.json')['phase']!='needs_diagnosis':raise ValueError('Prior dependency failure not established')


def validate_recovery():
    record=base.dft.read(base.OUT/'recovery.json')
    if base.dft.sha(base.OUT/'protocol.json')!=record['new_protocol_sha256']:raise ValueError('Recovery protocol changed')
    new=base.dft.read(base.OUT/'protocol.json')
    ignore={'at_utc','source_sha256','DFT_dispatch_dependency'}
    for path in PRIORS:
        assert_empty_stopped(path)
        old=base.dft.read(path/'protocol.json')
        evidence=record['prior_sha256'][str(path.relative_to(ROOT))]
        for name,digest in evidence.items():
            if base.dft.sha(path/name)!=digest:raise ValueError('Prior evidence changed')
        if {k:v for k,v in old.items() if k not in ignore}!={k:v for k,v in new.items() if k not in ignore}:
            raise ValueError('Recovery changes experiment scope, models or numerical settings')


def register():
    for path in PRIORS:assert_empty_stopped(path)
    base.register()
    base.dft.dump(base.OUT/'recovery.json',dict(at_utc=base.dft.now(),
        new_protocol_sha256=base.dft.sha(base.OUT/'protocol.json'),
        prior_sha256={str(p.relative_to(ROOT)):{n:base.dft.sha(p/n) for n in ['protocol.json','status.json','launch.json']} for p in PRIORS},
        reason='Both earlier panels stopped on failed I/O dispatch before physical computations. Route to independently replayed v4 I/O gate; preserve all 648 model cases and all reference/resource/numerical gates.',
        prior_physical_cases=0))
    validate_recovery()


def launch():
    validate_recovery()
    if (base.OUT/'launch.json').exists():raise FileExistsError('Already launched')
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (base.OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=base.dft.now(),protocol_sha256=base.dft.sha(base.OUT/'protocol.json'))
    base.dft.dump(base.OUT/'launch.json',receipt);print(__import__('json').dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--run',action='store_true');group.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:validate_recovery();base.run()
