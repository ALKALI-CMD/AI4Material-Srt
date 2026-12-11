"""Separate solver diagnostic; never substitutes for registered physical results."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys
R=Path('/GenSIvePFS/users/yzhding/srt')
O=R/'results/sr_scf_solver_diagnostic_20261117'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
if '--run' in sys.argv:
    protocol=json.loads((O/'protocol.json').read_text())
    assert sha(Path(__file__))==protocol['source_sha256']
    assert sha(O/'input.in')==protocol['input_sha256']
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    command=[str(R/'.physics-packages/qe-7.5/bin/pw.x'),'-in',str(O/'input.in')]
    with (O/'pw.out').open('xb') as log:
        child=subprocess.Popen(command,cwd=O,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(O/'process.json',dict(pid=child.pid,worker_pid=os.getpid(),command=command,at_utc=now()))
        code=child.wait()
    text=(O/'pw.out').read_text(errors='replace')
    converged='convergence has been achieved' in text and 'convergence NOT achieved' not in text
    write(O/'solver_outcome.json',dict(exit_code=code,electronic_convergence_reported=converged,
        output_sha256=sha(O/'pw.out'),at_utc=now(),scope='Raw solver diagnostic only; independent magnetic and E/F/S decode plus low/repeat/minimal parity still required.'))
else:
    O.mkdir(exist_ok=False);(O/'scratch').mkdir()
    previous=R/'results/qe_phonon_io_preflight_v3_20261117/SrMnO3/low/input.in'
    old=previous.read_text();text=old.replace('electron_maxstep = 200','electron_maxstep = 600').replace('mixing_beta      = 0.2','mixing_beta      = 0.05')
    olddir=str(previous.parent/'scratch');text=text.replace(olddir,str(O/'scratch'))
    assert text!=old and 'conv_thr         = 1e-10' in text
    assert text.replace('electron_maxstep = 600','electron_maxstep = 200').replace('mixing_beta      = 0.05','mixing_beta      = 0.2').replace(str(O/'scratch'),olddir)==old
    (O/'input.in').write_text(text)
    write(O/'protocol.json',dict(at_utc=now(),source_sha256=sha(Path(__file__)),parent_input_sha256=sha(previous),input_sha256=sha(O/'input.in'),
        changes=dict(electron_maxstep=[200,600],mixing_beta=[.2,.05],outdir=str(O/'scratch')),
        invariant='All Hamiltonian, magnetic initialization, geometry, smearing, cutoff, kmesh and convergence threshold bytes unchanged.',
        scope='Exploratory solver diagnostic; no automatic production dispatch.'))
    with (O/'worker.log').open('xb') as log:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--run']
        p=subprocess.Popen(cmd,cwd=R,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=p.pid,command=cmd,at_utc=now(),protocol_sha256=sha(O/'protocol.json'))
    write(O/'launch.json',receipt);print(json.dumps(receipt))
