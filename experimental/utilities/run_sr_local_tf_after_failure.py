"""Execute prepared solver control only after the exact prior diagnostic exits."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json,os,hashlib,subprocess,time,datetime
R=Path('/GenSIvePFS/users/yzhding/srt')
OLD=R/'results/sr_scf_solver_diagnostic_20261117'
OUT=R/'results/sr_scf_local_tf_preparation_20261117'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,d):
    p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
def live(pid,expected):
    p=Path('/proc')/str(pid)/'cmdline'
    if not p.exists():return False
    args=[x.decode() for x in p.read_bytes().split(b'\0') if x]
    if args!=expected:raise RuntimeError('PID command identity changed')
    return True
protocol=json.loads((OUT/'protocol.json').read_text())
assert sha(OUT/'input.in')==protocol['prepared_input_sha256']
previous=json.loads((OLD/'process.json').read_text())
worker=json.loads((OLD/'launch.json').read_text())
while live(previous['pid'],previous['command']) or live(worker['pid'],worker['command']):
    write('dispatch_status.json',dict(phase='waiting_for_previous_actual_exit',pid=os.getpid(),at_utc=now()))
    time.sleep(20)
outcome=json.loads((OLD/'solver_outcome.json').read_text())
assert outcome['output_sha256']==sha(OLD/'pw.out')
if outcome['electronic_convergence_reported']:
    write('dispatch_status.json',dict(phase='not_needed_prior_solver_converged',pid=os.getpid(),at_utc=now()))
else:
    assert not (OUT/'pw.out').exists()
    (OUT/'scratch').mkdir(exist_ok=False)
    cmd=[str(R/'.physics-packages/qe-7.5/bin/pw.x'),'-in',str(OUT/'input.in')]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (OUT/'pw.out').open('xb') as log:
        p=subprocess.Popen(cmd,cwd=OUT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write('process.json',dict(pid=p.pid,command=cmd,worker_pid=os.getpid(),source_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/'protocol.json'),parent_outcome_sha256=sha(OLD/'solver_outcome.json'),at_utc=now()))
        code=p.wait()
    text=(OUT/'pw.out').read_text(errors='replace')
    write('solver_outcome.json',dict(exit_code=code,electronic_convergence_reported='convergence has been achieved' in text and 'convergence NOT achieved' not in text,output_sha256=sha(OUT/'pw.out'),at_utc=now(),scope='Solver control only; magnetic and E/F/S decode and repeat/output-mode parity required before physical use.'))
    write('dispatch_status.json',dict(phase='solver_finished_requires_validation',pid=os.getpid(),at_utc=now()))
