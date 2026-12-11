"""Independent partial audit: only the completed retained-initialization seed 29 extension."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import refine_lamno3_chgnet_double as run
ROOT=run.ROOT;BASE=run.OUT;PARENT=run.PARENT
OUT=ROOT/'results/lamno3_chgnet_seed29_refinement_audit_20261118'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(BASE/'protocol.json');run.verify(p)
name='LaMnO3__chgnet_efsm_seed29';folder=BASE/name;done=read(folder/'completed.json')
assert done['job']==next(j for j in p['jobs'] if j['name']=='chgnet_efsm_seed29')
assert done['passed'] and done['original_failure_retained']
assert done['job']['run']['best_epoch']==0 and done['job']['run']['retained_initialization']
old=read(PARENT/name/'completed.json');assert not old['passed']
spectra={};baseline={};qpoints={};force_count=0
files=[BASE/'protocol.json',BASE/'launch.json',folder/'completed.json',PARENT/name/'completed.json',PARENT/'protocol.json']
proof=[]
for key,case in done['cases'].items():
 b=folder/key
 assert read(b/'completed.json')==case
 assert sha(b/'phonons.npz')==case['arrays_sha256']
 assert sha(b/'progress.json')==case['progress_sha256']
 progress=read(b/'progress.json');assert len(progress['force_files'])==241
 for field,digest in progress['force_files'].items():
  f=b/(field+'.npy');assert sha(f)==digest
  data=np.load(f,allow_pickle=False);assert data.shape==(case['supercell_atoms'],3) and np.isfinite(data).all();force_count+=1
 with np.load(b/'phonons.npz') as data:
  spectra[key]=data['frequencies_THz'].copy();qpoints[key]=data['qpoints'].copy();baseline[key]=data['undisplaced_forces'].copy()
  assert spectra[key].shape==(64,120) and np.isfinite(spectra[key]).all()
  np.testing.assert_allclose(spectra[key].min(),case['minimum_frequency_THz'],rtol=0,atol=1e-12)
 proof.append(dict(case=key,minimum_frequency_THz=case['minimum_frequency_THz'],force_arrays=241,
                   phonons_sha256=sha(b/'phonons.npz')))
 files.extend([b/'completed.json',b/'progress.json',b/'phonons.npz'])
for size in [4,5]:
 key=f'sc{size}_d00015625';b=PARENT/name/key
 assert sha(b/'phonons.npz')==old['cases'][key]['arrays_sha256']
 with np.load(b/'phonons.npz') as data:
  spectra['parent_'+key]=data['frequencies_THz'].copy();qpoints['parent_'+key]=data['qpoints'].copy()
  np.testing.assert_allclose(data['undisplaced_forces'],baseline[f'sc{size}_d000078125'],atol=1e-10,rtol=0)
 files.append(b/'phonons.npz')
checks=[]
for check in done['comparisons']:
 left,right=check['left'],check['right'];np.testing.assert_array_equal(qpoints[left],qpoints[right])
 d=spectra[left]-spectra[right];maximum=float(abs(d).max());rms=float(np.sqrt(np.mean(d*d)))
 np.testing.assert_allclose([maximum,rms],[check['max_THz'],check['RMS_THz']],atol=1e-12,rtol=0)
 kind=check['kind'];passed=maximum<=p['thresholds'][kind+'_max_THz'] and rms<=p['thresholds'][kind+'_RMS_THz']
 assert check['passed']==passed;checks.append(dict(check,independently_recomputed=True))
assert done['passed']==all(checks[i]['passed'] for i in [1,2])
assert force_count==482 and sha(folder/'final_path.npz')==done['final_path_sha256']
previous=next(c for c in old['comparisons'] if c['kind']=='displacement' and c['left'].startswith('sc5') and c['right'].startswith('sc5'))
OUT.mkdir(exist_ok=False)
audit=dict(job=name,passed=True,force_arrays_verified=force_count,cases=proof,comparisons=checks,
 previous_5cubed_displacement=previous,RMS_after_before_ratio=checks[1]['RMS_THz']/previous['RMS_THz'],
 source_completion_sha256=sha(folder/'completed.json'),protocol_sha256=sha(BASE/'protocol.json'),
 scope='This receipt audits only La CHGNet seed 29, which retained initialization. The frozen and seed 17 jobs were independently audited earlier; seed 43 remains unclaimed here. Both original displacement/size max and RMS thresholds are unchanged. Numerical convergence is not dynamical stability, a training improvement, or DFT agreement.')
(OUT/'audit.json').write_text(json.dumps(audit,indent=2));files.append(OUT/'audit.json')
with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,str(f.relative_to(ROOT)))
 z.writestr('manifest.json',json.dumps({str(f.relative_to(ROOT)):sha(f) for f in files},indent=2))
print(json.dumps(dict(passed=True,force_arrays_verified=482,comparisons=checks,RMS_after_before_ratio=audit['RMS_after_before_ratio'],archive_sha256=sha(OUT/'audit_evidence.zip'))))
