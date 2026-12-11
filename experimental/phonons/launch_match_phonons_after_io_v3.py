"""Register/start the full DFT panel only after actual output parity succeeds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import os
from pathlib import Path
import subprocess
import time
import qe_matched_phonons as worker
import qe_distortion_grid as grid

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_matched_phonon_dispatch_v3_20261117'
IO=ROOT/'results/qe_phonon_io_preflight_v3_20261117'


def verify(protocol):
    for name,digest in protocol['source_sha256'].items():
        if worker.sha(ROOT/name)!=digest:raise ValueError('Queued source changed: '+name)


def register():
    if OUT.exists() or worker.OUT.exists():raise FileExistsError('Existing phonon queue/panel must be inspected')
    proof=worker.read(ROOT/'results'/worker.PREFLIGHT)
    if not proof['passed']:raise ValueError('Input/analytic preflight failed')
    names=[ROOT/'experimental/.original'/n for n in proof['scripts_sha256']]
    for n,digest in proof['scripts_sha256'].items():
        if worker.sha(ROOT/'experimental/.original'/n)!=digest:raise ValueError('Preflight source changed')
    names += [Path(__file__),ROOT/'experimental/phonons/validate_qe_phonon_io_v3.py',ROOT/'results'/worker.PREFLIGHT,
        IO/'launch.json',worker.DEPENDENCY/'protocol.json']
    protocol=dict(at_utc=worker.now(),dependency=worker.read(IO/'launch.json'),
        source_sha256={str(p.relative_to(ROOT)):worker.sha(p) for p in names},
        action='Wait for exact live I/O preflight handle to exit; require three passed single-thread low/low-repeat/minimal triples; replay all nine raw SCFs without recomputing; then register and launch three independently gated DFT phonon workers.',
        failure_policy='Missing/incomplete/failed evidence halts dispatch. Never restart missing I/O or DFT workers automatically.')
    OUT.mkdir();worker.dump(OUT/'protocol.json',protocol);print(protocol)


def run():
    import fcntl
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=worker.read(OUT/'protocol.json');verify(protocol)
        try:
            while grid.live_receipt(protocol['dependency']):
                worker.dump(OUT/'status.json',dict(phase='waiting_for_actual_IO_worker',pid=os.getpid(),dependency_pid=protocol['dependency']['pid'],at_utc=worker.now()));time.sleep(20)
            end=worker.read(IO/'completed.json')
            if end.get('openmp_threads')!=1 or end.get('unchanged_absolute_comparison_limit')!=1e-7:raise ValueError('Single-thread control protocol changed')
            if not end['passed'] or len(end['comparisons'])!=3 or {x['system'] for x in end['comparisons']}!={'SrMnO3','LaMnO3','CsPbI3_black'}:
                raise ValueError('All three actual I/O comparisons required')
            if end['source_sha256']!=worker.sha(ROOT/'experimental/phonons/validate_qe_phonon_io_v3.py') or end['waveform_writer_sha256']!=worker.sha(ROOT/'experimental/phonons/qe_match_phonons.py'):
                raise ValueError('I/O parity tested different code')
            for comparison in end['comparisons']:
                if not comparison['passed'] or set(comparison['case_receipts'])!={'low','low_repeat','minimal'}:raise ValueError('Incomplete I/O pair')
                for value in comparison['case_receipts'].values():
                    path=ROOT/value['path']
                    if worker.sha(path)!=value['sha256']:raise ValueError('I/O receipt changed')
                    receipt=worker.read(path)
                    if not receipt['passed']:raise ValueError('I/O case failed')
                    for name,digest in receipt['artifacts_sha256'].items():
                        if worker.sha(path.parent/name)!=digest:raise ValueError('I/O output changed')
            # Reparse all nine complete outputs and repeat E/F/S/M comparisons.
            # Existing completion receipts guarantee this starts no new SCF.
            import validate_qe_phonon_io_v3 as validate_qe_phonon_io
            validate_qe_phonon_io.main();verify(protocol)
            if worker.OUT.exists():raise FileExistsError('Phonon panel already exists; inspect rather than launch twice')
            worker.register();registered=worker.read(worker.OUT/'protocol.json');worker.verify(registered)
            receipts={}
            for system in registered['profiles']:
                cmd=[str(ROOT/'.venv-gpu/bin/python'),'experimental/phonons/qe_match_phonons.py','--system',system]
                env=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
                with (worker.OUT/system/'worker.log').open('xb') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                receipts[system]=dict(pid=child.pid,command=cmd,at_utc=worker.now())
                worker.dump(worker.OUT/system/'launch.json',receipts[system])
            launch=dict(at_utc=worker.now(),workers=receipts,IO_preflight_sha256=worker.sha(IO/'completed.json'),
                dispatch_protocol_sha256=worker.sha(OUT/'protocol.json'))
            worker.dump(worker.OUT/'launch.json',launch)
            time.sleep(2)
            if not all(grid.live_receipt(r) for r in receipts.values()):raise RuntimeError('A newly launched phonon worker exited; inspect logs')
            worker.dump(OUT/'completed.json',dict(passed=True,at_utc=worker.now(),launch=launch,
                phonon_protocol_sha256=worker.sha(worker.OUT/'protocol.json')))
            worker.dump(OUT/'status.json',dict(phase='dispatched',pid=os.getpid(),at_utc=worker.now()))
        except Exception as exc:
            worker.dump(OUT/'status.json',dict(phase='needs_diagnosis',pid=os.getpid(),error=repr(exc),at_utc=worker.now()));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.register:register()
    elif args.run:run()
    else:parser.error('Choose --register or --run')
