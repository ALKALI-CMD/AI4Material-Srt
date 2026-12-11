"""Replay registration evidence without relying on ASE's magnetic-species map.

ASE is used for positions/cell. Initial moments are independently mapped from
QE species labels, preserving Mn and Mn1 even though both are manganese.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import inspect
import io
import json
import re
import zipfile
import ase
from ase.io import read as ase_read
from ase.io.espresso import read_espresso_in
import numpy as np
import extend_sr_kmesh_20261119 as extension

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'releases/Sr_kmesh_extension_20261119'
DIGEST='bd8af388c648a28ed64d405f4b3f20fb9a83ad1cf819a20e04563c6ffd740a63'
sha=lambda data:hashlib.sha256(data).hexdigest()


def labelled_moments(text):
    ntyp=int(re.search(r'(?m)^\s*ntyp\s*=\s*(\d+)',text)[1])
    nat=int(re.search(r'(?m)^\s*nat\s*=\s*(\d+)',text)[1])
    species=[line.split()[0] for line in text.split('ATOMIC_SPECIES\n')[1].splitlines()[:ntyp]]
    if len(species)!=ntyp or len(set(species))!=ntyp:
        raise ValueError('Each QE species label must be unique')
    entries=re.findall(r'(?m)^\s*starting_magnetization\((\d+)\)\s*=\s*([-+0-9.eEdD]+)',text)
    if len({int(i) for i,_ in entries})!=len(entries):
        raise ValueError('Ambiguous initial magnetic species value')
    initial={int(i):float(v.replace('D','E').replace('d','e')) for i,v in entries}
    if set(initial)!=set(range(1,ntyp+1)):
        raise ValueError('This registered input requires all species values')
    mapping={label:initial[i+1] for i,label in enumerate(species)}
    labels=[line.split()[0] for line in text.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:nat]]
    if len(labels)!=nat or any(label not in mapping for label in labels):
        raise ValueError('Unknown or missing atomic species label')
    return [mapping[label] for label in labels],mapping


def load_archive(path):
    if sha(path.read_bytes())!=DIGEST:raise ValueError('Registration archive changed')
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist()))==18 and z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'manifest.json'}
        raw={n:z.read(n) for n in manifest}
        assert all(sha(raw[n])==h for n,h in manifest.items())
    nested=raw['results/qe_Sr_final_kmesh_partial_audit_20261119.zip']
    assert sha(nested)==extension.PARTIAL_SHA
    with zipfile.ZipFile(io.BytesIO(nested)) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist()))==13 and z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'manifest.json'}
        assert all(sha(z.read(n))==h for n,h in manifest.items())
    return raw


def verify(archive,magnetic_check,output):
    raw=load_archive(archive);base='results/qe_Sr_kmesh_extension_20261119'
    pf='results/qe_Sr_kmesh_extension_preflight_20261119'
    protocol=json.loads(raw[base+'/protocol.json']);extension.contract(protocol)
    for name in extension.SOURCES:
        assert sha((ROOT/'experimental/.original'/name).read_bytes())==protocol['sources_sha256'][name]
    proof=json.loads(raw[pf+'/completed.json'])
    assert proof['passed'] and proof['tests_returncode']==0 and 'Ran 17 tests' in raw[pf+'/test_log.txt'].decode()
    parent=json.loads(raw[pf+'/actual_nine_parent_outputs.json'])
    assert parent['completed_outputs_replayed']==9 and parent['pending_cases']==['cut2_k4__coupled6']
    inputs=[]
    for job in protocol['jobs']:
        data=raw[base+'/SrMnO3/'+job['key']+'/input.in'];assert sha(data)==job['input_sha256']
        text=data.decode();atoms=ase_read(io.StringIO(text),format='espresso-in');assert len(atoms)==40
        np.testing.assert_allclose(atoms.positions,job['structure']['positions_A'],rtol=0,atol=1e-9)
        np.testing.assert_allclose(atoms.cell.array,job['structure']['cell_A'],rtol=0,atol=1e-9)
        direct,mapping=labelled_moments(text)
        np.testing.assert_array_equal(direct,job['initial_magnetic_moments_muB'])
        assert mapping=={'Sr':0.,'Mn':3.,'O':0.,'Mn1':-3.}
        assert 'K_POINTS automatic\n5 5 5  0 0 0' in text
        # Explicit countercheck: a damaged magnetic sign must not match the job.
        damaged=re.sub(r'(starting_magnetization\(2\)\s*=\s*)3\.0',r'\g<1>-3.0',text)
        assert damaged!=text and labelled_moments(damaged)[0]!=direct
        ase_values=atoms.get_initial_magnetic_moments().tolist()
        inputs.append(dict(case=job['key'],input_sha256=sha(data),species_initial_values=mapping,
            labelled_moments_match_registration=True,
            ASE_initial_moments_match_registration=ase_values==direct,
            ASE_mismatched_sites=int(np.count_nonzero(np.asarray(ase_values)!=direct)),
            initial_values_by_atom=direct,ASE_initial_values_by_atom=ase_values))
    magnetic=json.loads(magnetic_check.read_text())
    assert magnetic['input_sha256']==inputs[0]['input_sha256']
    excerpt=magnetic['QE_starting_magnetic_structure_excerpt']
    m=float(re.search(r'(?m)^\s*Mn\s+([-+0-9.]+)\s*$',excerpt)[1])
    m1=float(re.search(r'(?m)^\s*Mn1\s+([-+0-9.]+)\s*$',excerpt)[1])
    assert m>0 and m1<0
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        archive_sha256=DIGEST,archive_members=18,nested_failure_evidence_members=13,
        all_source_hashes_match=True,inputs=inputs,remote_unit_tests=17,
        parent_outputs_replayed_on_server=9,capture=json.loads(raw['capture.json']),
        initial_QE_species_values={'Mn':m,'Mn1':m1},magnetic_check_sha256=sha(magnetic_check.read_bytes()),
        local_ASE_version=ase.__version__,local_ASE_reader_source_sha256=sha(inspect.getsource(read_espresso_in).encode()),
        verifier_sha256=sha(Path(__file__).read_bytes()),
        reader_limitation='The inspected ASE reader merges magnetic species labels through the chemical element. Its magnetic-moment roundtrip is not used as proof of the requested AFM pattern. Direct QE label mapping matches all forty registered initial moments; QE startup shows opposite Mn/Mn1 signs. This is not a final converged-magnetism claim.',
        full_extension_complete=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(inputs=2,labelled_moments_match=True,ASE_version=ase.__version__,
        ASE_mismatched_sites=[r['ASE_mismatched_sites'] for r in inputs],
        QE_starting_species_values=result['initial_QE_species_values'],full_extension_complete=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,default=ROOT/'artifacts/physical-study-20261117/qe_Sr_kmesh_extension_registration_20261119.zip')
    parser.add_argument('--magnetic-check',type=Path,default=OUT/'initial_magnetic_species_check.json')
    parser.add_argument('--output',type=Path,default=OUT/'verified_registration.json')
    args=parser.parse_args();verify(args.archive,args.magnetic_check,args.output)
