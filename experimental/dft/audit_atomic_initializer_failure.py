"""Freeze a converged but failed initializer control; repair stale live status."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib,json,re,zipfile
import numpy as np
import validate_qe_io_atomic_start as atomic

ROOT=atomic.ROOT;BASE=atomic.base.OUT
OUT=ROOT/'results/qe_atomic_initializer_failure_audit_20261118'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())

def require_dead(pid):
 p=Path('/proc')/str(pid)
 if p.exists() and (p/'cmdline').read_bytes() and (p/'stat').read_text().split(') ',1)[1].split()[0]!='Z':
  raise RuntimeError('Actual process remains live: '+str(pid))

atomic.verify_extra()
require_dead(read(BASE/'launch.json')['pid'])
case=BASE/'SrMnO3/low';require_dead(read(case/'process.json')['pid'])
assert not (BASE/'completed.json').exists()
atoms,profile,text,identity,_=atomic.inputs('SrMnO3','low',case)
assert text==(case/'input.in').read_text()
current=atomic.original_decode(case,atoms,profile,identity)
prior=read(atomic.PREVIOUS/'SrMnO3__low_decoded.json')
assert prior['artifacts_sha256']==atomic.base.artifacts(ROOT/prior['base'])
differences={k:float(np.max(abs(np.asarray(current['prediction'][k])-np.asarray(prior['decoded']['prediction'][k]))))
 for k in ['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']}
assert differences['forces_eV_per_A']>1e-5 and differences['stress_tension_positive_GPa']>1e-4
assert 'Atomic initialization reached a different E/F/S branch' in (BASE/'worker.log').read_text()
mag={k:float(np.max(abs(np.asarray(current['magnetic_audit'][k])-np.asarray(prior['decoded']['magnetic_audit'][k]))))
 for k in ['hubbard_3d_moment_muB','total_magnetization_muB']}
OUT.mkdir(exist_ok=False)
proof=dict(at_utc=atomic.base.workflow.now(),electronic_convergence_and_identity_passed=True,
 initializer_comparison_passed=False,differences=differences,magnetic_differences=mag,
 atomic_decoded=current,prior_decoded_sha256=sha(atomic.PREVIOUS/'SrMnO3__low_decoded.json'),
 process_exit_verified=True,attribution='Failure of a prescribed numerical agreement condition; this does not establish a distinct physical electronic state.',
 scope='The nine-case atomic-initializer I/O panel stopped at its first new Sr SCF. No full parity outcome or production dispatch. Earlier failed v4 evidence is unchanged.')
for name,b in [('atomic',case),('random',ROOT/prior['base'])]:
 raw=(b/'pw.out').read_text()
 proof[name+'_solver_lines']={label:re.findall(pattern,raw)[-2:] for label,pattern in {
  'convergence':r'.*convergence has been achieved.*',
  'accuracy_Ry':r'.*estimated scf accuracy.*',
  'total_force_and_scf_correction_Ry_per_bohr':r'.*Total force.*',
  'initial_wavefunctions':r'.*Starting wfcs.*'}.items()}
(OUT/'audit.json').write_text(json.dumps(proof,indent=2))
(OUT/'previous_status.json').write_bytes((BASE/'status.json').read_bytes())
atomic.base.workflow.dump(BASE/'status.json',dict(phase='needs_diagnosis',at_utc=atomic.base.workflow.now(),
 failed_case='SrMnO3/low',reason='SCF converged, but initializer E/F/S comparison failed; actual worker and child exited.',
 failure_audit=str((OUT/'audit.json').relative_to(ROOT)),failure_audit_sha256=sha(OUT/'audit.json')))
files=[OUT/'audit.json',OUT/'previous_status.json',BASE/'protocol.json',BASE/'launch.json',BASE/'status.json',BASE/'worker.log',
       atomic.PREVIOUS/'SrMnO3__low_decoded.json']
for b in [case,ROOT/prior['base']]:files += [b/n for n in ['input.in','pw.out','process.json','scratch/reference.save/data-file-schema.xml']]
with zipfile.ZipFile(OUT/'failure_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,str(p.relative_to(ROOT)))
 z.writestr('manifest.json',json.dumps({str(p.relative_to(ROOT)):sha(p) for p in files},indent=2))
print(json.dumps(dict(differences=differences,magnetic_differences=mag,archive_sha256=sha(OUT/'failure_evidence.zip'))))
