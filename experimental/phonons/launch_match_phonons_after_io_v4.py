"""Recover dispatch only after full read-only replay of the new I/O gate."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time
import qe_matched_phonons as worker
import qe_distortion_grid as grid
import qe_io_v4_replay as replay

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_matched_phonon_dispatch_v4_20261118'
OLD=ROOT/'results/qe_matched_phonon_dispatch_v3_20261117'
IO=ROOT/'results/qe_phonon_io_preflight_v4_20261118'


def verify(protocol):
    for name,digest in protocol['source_sha256'].items():
        if worker.sha(ROOT/name)!=digest:raise ValueError('Queued source/evidence changed: '+name)


def register():
    if OUT.exists() or worker.OUT.exists():raise FileExistsError('Inspect existing queue/panel first')
    prior=worker.read(OLD/'launch.json')
    if grid.live_receipt(prior):raise RuntimeError('Prior dispatcher is live')
    if worker.read(OLD/'status.json')['phase']!='needs_diagnosis':raise ValueError('Prior stopped failure not recorded')
    proof=worker.read(ROOT/'results'/worker.PREFLIGHT)
    if not proof['passed']:raise ValueError('Original physical preflight failed')
    names=[]
    for name,digest in proof['scripts_sha256'].items():
        path=ROOT/'experimental/.original'/name
        if worker.sha(path)!=digest:raise ValueError('Physical preflight source changed')
        names.append(path)
    names += [Path(__file__),ROOT/'experimental/dft/qe_io_v4_replay.py',ROOT/'experimental/dft/test_qe_io_v4_dispatch.py',
              ROOT/'experimental/phonons/validate_qe_phonon_io_v4.py',ROOT/'results'/worker.PREFLIGHT,
              IO/'protocol.json',IO/'launch.json',worker.DEPENDENCY/'protocol.json',
              OLD/'launch.json',OLD/'status.json',OLD/'protocol.json']
    protocol=dict(at_utc=worker.now(),dependency=worker.read(IO/'launch.json'),
                  source_sha256={str(p.relative_to(ROOT)):worker.sha(p) for p in names},
                  recovery='Preserve stopped v3 dispatch and absent physical panel. Only the I/O gate dependency changes; physical phonon source, all cases, Hamiltonians and thresholds remain unchanged.',
                  action='Wait for actual v4 worker exit, independently replay all nine SCFs and six parity comparisons, then register the unchanged three-material DFT panel. Each material still requires its independent relaxed reference.',
                  failure_policy='Missing/failed/tampered I/O evidence halts dispatch. No automatic retry or threshold change.')
    OUT.mkdir();worker.dump(OUT/'protocol.json',protocol)
    print(__import__('json').dumps(dict(registered=True,protocol_sha256=worker.sha(OUT/'protocol.json'))))


def run():
    import fcntl
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=worker.read(OUT/'protocol.json');verify(protocol)
        try:
            while grid.live_receipt(protocol['dependency']):
                worker.dump(OUT/'status.json',dict(phase='waiting_for_actual_IO_worker',pid=os.getpid(),dependency_pid=protocol['dependency']['pid'],at_utc=worker.now()))
                time.sleep(20)
            validation=replay.replay();verify(protocol)
            worker.dump(OUT/'independent_io_replay.json',validation)
            if worker.OUT.exists():raise FileExistsError('Physical panel already exists')
            worker.register();registered=worker.read(worker.OUT/'protocol.json');worker.verify(registered)
            receipts={}
            for system in registered['profiles']:
                command=[str(ROOT/'.venv-gpu/bin/python'),'experimental/phonons/qe_match_phonons.py','--system',system]
                environment=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
                with (worker.OUT/system/'worker.log').open('xb') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                receipts[system]=dict(pid=child.pid,command=command,at_utc=worker.now())
                worker.dump(worker.OUT/system/'launch.json',receipts[system])
            worker.dump(worker.OUT/'launch.json',dict(at_utc=worker.now(),workers=receipts,
                IO_preflight_sha256=worker.sha(IO/'completed.json'),dispatch_protocol_sha256=worker.sha(OUT/'protocol.json')))
            time.sleep(2)
            if not all(grid.live_receipt(r) for r in receipts.values()):raise RuntimeError('A new physical worker exited; inspect logs')
            worker.dump(OUT/'completed.json',dict(passed=True,at_utc=worker.now(),workers=receipts,
                independent_io_replay_sha256=worker.sha(OUT/'independent_io_replay.json'),
                phonon_protocol_sha256=worker.sha(worker.OUT/'protocol.json')))
            worker.dump(OUT/'status.json',dict(phase='dispatched',pid=os.getpid(),at_utc=worker.now()))
        except Exception as exc:
            worker.dump(OUT/'status.json',dict(phase='needs_diagnosis',pid=os.getpid(),error=repr(exc),at_utc=worker.now()))
            raise


def launch():
    protocol=worker.read(OUT/'protocol.json');verify(protocol)
    if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=worker.now(),protocol_sha256=worker.sha(OUT/'protocol.json'))
    worker.dump(OUT/'launch.json',receipt);print(__import__('json').dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
