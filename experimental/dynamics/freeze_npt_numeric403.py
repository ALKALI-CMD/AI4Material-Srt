"""Archive one completed numeric audit without claiming sampling convergence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections,hashlib,json,zipfile
ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/npt_heating_cooling_20261117'
OUT=ROOT/'results/npt_numeric_audit403_20261118'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
audit=read(BASE/'independent_trajectory_dtype_audit.json');protocol=read(BASE/'protocol.json')
assert audit['stages_audited']==audit['passed']==403 and not audit['failures']
assert audit['protocol_sha256']==sha(BASE/'protocol.json')
assert audit['script_sha256']==sha(ROOT/'experimental/dynamics/audit_npt_dtype_aware.py')
assert audit['stress_arithmetic_sha256']==sha(ROOT/'experimental/dynamics/npt_stress_arithmetic.py')
jobs={j['key']:j for j in protocol['jobs']};files=[];identities=[]
for row in audit['results']:
 job=jobs[row['job']];stage=next(s for s in job['stages'] if s['index']==row['stage'])
 b=BASE/job['key']/f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
 assert sha(b/'completed.json')==row['source_completion_sha256']
 done=read(b/'completed.json');assert done['manifest_sha256']==sha(b/'manifest.json')
 assert row['numerical_energy_check_passed']==done['numerical_energy_check_passed']
 identities.append((job['key'],stage['index']));files.extend([b/'completed.json',b/'manifest.json'])
assert len(set(identities))==403
OUT.mkdir(exist_ok=False)
summary=dict(source_checked_at_utc=audit['checked_at_utc'],source_audit_sha256=sha(BASE/'independent_trajectory_dtype_audit.json'),
 stages=403,numerical_record_checks_passed=403,numerical_energy_checks_passed=sum(r['numerical_energy_check_passed'] for r in audit['results']),
 by_material=dict(collections.Counter(r['job'].split('__')[1] for r in audit['results'])),
 by_stored_stress_dtype=dict(collections.Counter(','.join(r['stress_formats']) for r in audit['results'])),
 scope='Completed snapshot only. Numeric formulas, trajectory coverage, checkpoint energy, continuity and stored-precision consistency were independently audited by the source auditor. This archive revalidates completion/manifest identities and does not duplicate raw trajectory chunks. Sampling convergence and physical correctness remain separate.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
files.extend([OUT/'summary.json',BASE/'protocol.json',BASE/'independent_trajectory_dtype_audit.json',
 ROOT/'experimental/dynamics/audit_npt_dtype_aware.py',ROOT/'experimental/dynamics/npt_stress_arithmetic.py'])
with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,str(p.relative_to(ROOT)))
 z.writestr('manifest.json',json.dumps({str(p.relative_to(ROOT)):sha(p) for p in files},indent=2))
print(json.dumps(dict(summary=summary,archive_sha256=sha(OUT/'audit_evidence.zip'))))
