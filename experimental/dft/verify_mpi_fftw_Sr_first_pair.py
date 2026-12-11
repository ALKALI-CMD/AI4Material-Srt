"""Replay all available raw cases while retaining the entire original MPI plan."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import hashlib
import json
import zipfile
import audit_qe_mpi_fftw_panel_20261119 as audit

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'releases/mpi_fftw_Sr_first_pair_20261119'


def main():
    archive=OUT/'evidence.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='d40e48448ead011a61dac91e946b31e0d2fcc7471ac467dc50625a6d34c30f13'
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('manifest.json'));assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(manifest)|{'manifest.json'}
        files={n:z.read(n) for n in manifest}
        for n,digest in manifest.items():assert hashlib.sha256(files[n]).hexdigest()==digest
    key='results/qe_mpi_fftw_audit_20261119/sr_first_parallel_pair_0610/completed.json'
    remote=json.loads(files[key]);local=audit.audit(files,terminal=False)
    def scientific(value):
        value=copy.deepcopy(value)
        for k in ['at_utc','worker_observations']:value.pop(k,None)
        for row in value['cases'].values():row.pop('projected_archive_sha256',None)
        return value
    assert scientific(local)==scientific(remote)
    pairs=[r for r in local['comparisons'] if r['system']=='SrMnO3' and r['available']]
    assert len(pairs)==1 and pairs[0]['passed'] is True
    assert local['independently_replayed_cases']==10 and len(local['comparisons'])==84
    with (OUT/'local_verified.json').open('x') as f:json.dump(local,f,indent=2)
    with (OUT/'cross_environment_verified.json').open('x') as f:json.dump(dict(passed=True,all_scientific_fields_identical=True,
        independently_replayed_cases=10,full_registered_cases=24,full_registered_pairs=84,Sr_first_pair=pairs[0],
        complete_panel_passed=False,scope='First Sr small-fixture parallel pair only; repeated runs and other layouts remain pending.'),f,indent=2)
    print(json.dumps(pairs[0]))


if __name__=='__main__':main()
