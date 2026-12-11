"""Separately registered k-mesh control for the failed reduced I/O fixture.

This changes the fixture's integration mesh, not production inputs. It cannot
qualify a physical reference or pass I/O parity without subsequent checks.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
PARENT = ROOT / 'results/sr_scf_solver_diagnostic_20261117'
LOCAL_TF = ROOT / 'results/sr_scf_local_tf_preparation_20261117'
OUT = ROOT / 'results/sr_io_kmesh_diagnostic_20261118'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)


def require_exit(base):
    receipt = json.loads((base/'process.json').read_text())
    proc = Path('/proc') / str(receipt['pid'])
    if proc.exists():
        args = (proc/'cmdline').read_bytes()
        state = (proc/'stat').read_text().split(') ', 1)[1].split()[0]
        if args and state != 'Z':
            raise RuntimeError('Prior PID still belongs to a live process; inspect before launching')
    outcome = json.loads((base/'solver_outcome.json').read_text())
    assert not outcome['electronic_convergence_reported']
    assert outcome['output_sha256'] == sha(base/'pw.out')
    return sha(base/'solver_outcome.json')


def transformed(text, old_scratch, new_scratch):
    source = 'K_POINTS automatic\n1 1 1  0 0 0'
    target = 'K_POINTS automatic\n2 2 2  0 0 0'
    assert text.count(source) == 1 and text.count(old_scratch) == 1
    changed = text.replace(source, target).replace(old_scratch, new_scratch)
    assert changed.replace(target, source).replace(new_scratch, old_scratch) == text
    assert 'conv_thr         = 1e-10' in changed
    assert 'electron_maxstep = 600' in changed
    assert 'mixing_beta      = 0.05' in changed and 'mixing_mode' not in changed
    return changed


def run():
    protocol = json.loads((OUT/'protocol.json').read_text())
    assert sha(Path(__file__)) == protocol['source_sha256']
    assert sha(OUT/'input.in') == protocol['input_sha256']
    assert sha(PARENT/'input.in') == protocol['parent_input_sha256']
    for folder, digest in protocol['prior_outcomes_sha256'].items():
        assert require_exit(ROOT/folder) == digest
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    command = [str(ROOT/'.physics-packages/qe-7.5/bin/pw.x'), '-in', str(OUT/'input.in')]
    with (OUT/'pw.out').open('xb') as log:
        child = subprocess.Popen(command, cwd=OUT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
        write(OUT/'process.json', dict(pid=child.pid, command=command, worker_pid=os.getpid(), at_utc=now()))
        code = child.wait()
    text = (OUT/'pw.out').read_text(errors='replace')
    converged = 'convergence has been achieved' in text and 'convergence NOT achieved' not in text
    residuals = re.findall(r'estimated scf accuracy\s*<\s*([-+\d.Ee]+)', text)
    write(OUT/'solver_outcome.json', dict(exit_code=code, electronic_convergence_reported=converged,
          last_reported_residual_Ry=float(residuals[-1]) if residuals else None,
          output_sha256=sha(OUT/'pw.out'), at_utc=now(),
          scope='Changed k-mesh diagnostic only. Independent magnetic and XML/text E/F/S decode and low/repeat/minimal parity remain required. No production dispatch.'))


def register():
    dependencies = {str(p.relative_to(ROOT)):require_exit(p) for p in [PARENT, LOCAL_TF]}
    text = (PARENT/'input.in').read_text()
    new = transformed(text, str(PARENT/'scratch'), str(OUT/'scratch'))
    OUT.mkdir(exist_ok=False)
    (OUT/'scratch').mkdir()
    with (OUT/'input.in').open('x') as stream:
        stream.write(new)
    write(OUT/'protocol.json', dict(at_utc=now(), source_sha256=sha(Path(__file__)),
          parent_input_sha256=sha(PARENT/'input.in'), input_sha256=sha(OUT/'input.in'),
          prior_outcomes_sha256=dependencies,
          changes={'kmesh':[[1,1,1],[2,2,2]], 'outdir':str(OUT/'scratch')},
          invariant='Byte-level inverse transform verifies unchanged geometry, species/spin initialization, functional, Hubbard U, cutoffs, smearing, SCF tolerance and solver relative to the plain-beta0.05 600-step control.',
          rationale='All three Gamma-point reduced-cell attempts failed; none reported unconverged eigenvalues. Test denser reciprocal sampling as a distinct hypothesis before further solver tuning. This is not a causal diagnosis until compared, nor a converged physical k-grid.',
          scope='Exploratory reduced-cell SCF diagnostic. Changing this fixture never overwrites a production reference or weakens its thresholds.',
          resources={'mpi_ranks':1, 'OMP_NUM_THREADS':1},
          documentation='https://www.quantum-espresso.org/Doc/INPUT_PW.html'))
    cmd = [sys.executable, str(Path(__file__).resolve()), '--run']
    with (OUT/'worker.log').open('xb') as log:
        worker = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=worker.pid, command=cmd, at_utc=now(), protocol_sha256=sha(OUT/'protocol.json'))
    write(OUT/'launch.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    if sys.argv[1:] == ['--run']:
        run()
    elif not sys.argv[1:]:
        register()
    else:
        raise SystemExit('Expected no arguments to register, or --run for registered worker')
