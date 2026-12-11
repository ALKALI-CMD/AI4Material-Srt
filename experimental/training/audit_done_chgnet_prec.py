"""Independent full 40-case precision-panel evidence replay."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime, hashlib, json, zipfile
import numpy as np
ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/chgnet_large_cell_float64_20261117'
OUT=ROOT/'results/chgnet_large_precision_final_audit_20261118'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protocol=read(BASE/'protocol.json');end=read(BASE/'completed.json')
assert end['cases']==40 and len(end['results'])==8
assert end['protocol_sha256']==sha(BASE/'protocol.json')
assert end['dependency_completion_sha256']==sha(BASE/'dependency_completion.json')
assert set(end['results'])=={j['system']+'__'+j['name'] for j in protocol['jobs']}
rows=[];files=[BASE/'protocol.json',BASE/'completed.json',BASE/'dependency_completion.json']
for name,receipt in end['results'].items():
    path=ROOT/receipt['path'];assert sha(path)==receipt['sha256']
    job=read(path);folder=path.parent;spectra={};proof=[];files.append(path)
    assert set(job['cases'])=={c['name'] for c in protocol['cases']}
    for key,case in job['cases'].items():
        base=folder/key;assert read(base/'completed.json')==case
        assert sha(base/'phonons.npz')==case['arrays_sha256'] and sha(base/'progress.json')==case['progress_sha256']
        progress=read(base/'progress.json');assert len(progress['force_files'])==241 and 'baseline' in progress['force_files']
        for field,digest in progress['force_files'].items():
            force=base/(field+'.npy');assert sha(force)==digest
            data=np.load(force,allow_pickle=False)
            assert data.shape==(case['supercell_atoms'],3) and np.isfinite(data).all()
        with np.load(base/'phonons.npz') as data:
            f=data['frequencies_THz'].copy();q=data['qpoints'].copy()
            assert f.shape==(64,120) and np.isfinite(f).all()
            np.testing.assert_allclose(f.min(),case['minimum_frequency_THz'],atol=1e-12,rtol=0)
            assert int((f<-.1).sum())==case['modes_below_minus_0p1_THz']
            spectra[key]=(q,f)
        proof.append(dict(case=key,force_arrays=241,minimum_frequency_THz=float(f.min()),
                          completion_sha256=sha(base/'completed.json'),arrays_sha256=sha(base/'phonons.npz')))
        files += [base/'completed.json',base/'progress.json']
    comparisons=[]
    for old in job['comparisons']:
        l,r=spectra[old['left']],spectra[old['right']];np.testing.assert_array_equal(l[0],r[0])
        delta=l[1]-r[1];maximum=float(abs(delta).max());rms=float(np.sqrt(np.mean(delta**2)))
        np.testing.assert_allclose([maximum,rms],[old['max_THz'],old['RMS_THz']],rtol=0,atol=1e-12)
        kind=old['kind'];passed=maximum<=protocol['thresholds'][kind+'_max_THz'] and rms<=protocol['thresholds'][kind+'_RMS_THz']
        assert passed==old['passed'];comparisons.append(dict(old,independently_recomputed=True))
    passed=all(comparisons[i]['passed'] for i in protocol['accept_comparisons']);assert passed==job['passed']
    assert sha(folder/'final_path.npz')==job['final_path_sha256']
    rows.append(dict(job=name,passed=passed,cases=proof,comparisons=comparisons,
                     retained_initialization=job['job'].get('run',{}).get('retained_initialization'),
                     final_path_sha256=job['final_path_sha256']))
OUT.mkdir(exist_ok=False)
audit=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completion_sha256=sha(BASE/'completed.json'),
           protocol_sha256=sha(BASE/'protocol.json'),jobs=rows,cases=40,force_arrays_verified=9640,
           passing_jobs=sum(r['passed'] for r in rows),
           scope='All raw force hashes/shapes/finiteness verified and all frequency convergence comparisons recomputed. No fresh force inference or matched DFT claim. Retained initializations are not independent trained models.')
(OUT/'audit.json').write_text(json.dumps(audit,indent=2));files.append(OUT/'audit.json')
with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
    for path in files:z.write(path,str(path.relative_to(ROOT)))
    z.writestr('manifest.json',json.dumps({str(p.relative_to(ROOT)):sha(p) for p in files},indent=2))
print(json.dumps(dict(passing_jobs=audit['passing_jobs'],force_arrays_verified=9640,
    jobs=[dict(job=r['job'],passed=r['passed'],failed_comparisons=[c for c in r['comparisons'] if not c['passed']]) for r in rows],
    archive_sha256=sha(OUT/'audit_evidence.zip'))))
