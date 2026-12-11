"""Failure-path checks: incomplete evidence must never reach SCF execution."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import sys

import pytest
import run_qe_matched_phonons_fftw_20261119 as m


def routes(root):
    return {s:{stage:str(root/s/stage) for stage in ['reference','grid','convergence']} for s in m.SYSTEMS}


def test_all_three_explicit_routes_required(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    value=routes(tmp_path);value.pop('LaMnO3')
    with pytest.raises(ValueError,match='All three'):m.exact_routes(value)


def test_escape_and_stage_alias_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    value=routes(tmp_path);value['SrMnO3']['reference']=str(tmp_path.parent/'escape')
    with pytest.raises(ValueError,match='below project'):m.exact_routes(value)
    value=routes(tmp_path);value['SrMnO3']['reference']=value['SrMnO3']['grid']
    with pytest.raises(ValueError,match='distinct'):m.exact_routes(value)


def test_explicit_routes_normalize_without_creating_them(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    actual=m.exact_routes(routes(tmp_path))
    assert set(actual)==set(m.SYSTEMS) and not list(tmp_path.iterdir())
    assert Path(actual['CsPbI3_black']['reference'])==Path('CsPbI3_black/reference')


def receipt(folder):
    hashes={}
    for name in m.ARTIFACTS:
        p=folder/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(name.encode());hashes[name]=m.sha(p)
    return dict(exit_code=0,passed=True,protocol_sha256='registered',artifacts_sha256=hashes)


def test_complete_receipt_accepted(tmp_path):
    m.validate_receipt(tmp_path,receipt(tmp_path),'registered')


@pytest.mark.parametrize('name',['plans.jsonl','scratch/reference.save/data-file-schema.xml','input_manifest.json'])
def test_missing_artifact_cannot_be_reused(tmp_path,name):
    r=receipt(tmp_path);del r['artifacts_sha256'][name]
    with pytest.raises(ValueError,match='five-artifact'):m.validate_receipt(tmp_path,r,'registered')


def test_planner_trace_tampering_is_rejected(tmp_path):
    r=receipt(tmp_path);(tmp_path/'plans.jsonl').write_text('changed')
    with pytest.raises(ValueError,match='artifact changed'):m.validate_receipt(tmp_path,r,'registered')


@pytest.mark.parametrize('field,value',[('passed',False),('protocol_sha256','foreign'),('exit_code',1)])
def test_failed_or_foreign_receipt_rejected(tmp_path,field,value):
    r=receipt(tmp_path);r[field]=value
    with pytest.raises(ValueError):m.validate_receipt(tmp_path,r,'registered')


def fake_imports(monkeypatch):
    monkeypatch.setitem(sys.modules,'qe_distortion_convergence',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(flock=lambda *a:pytest.fail('The failed precondition must stop before locking')))
    monkeypatch.setattr(m,'source_modules',lambda:(SimpleNamespace(),None,None,None))


def test_failed_dependency_stops_before_case_creation(tmp_path,monkeypatch):
    fake_imports(monkeypatch);monkeypatch.setattr(m,'OUT',tmp_path/'formal')
    def reject(*args):raise ValueError('reference evidence failed')
    monkeypatch.setattr(m,'verify',reject)
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('SCF must not launch'))
    with pytest.raises(ValueError,match='reference evidence'):m.run_force('SrMnO3','case',None,None,{},False)
    assert not m.OUT.exists()


@pytest.mark.parametrize('partial_file',['pw.out','plans.jsonl'])
def test_partial_output_preserved_before_input_preparation(tmp_path,monkeypatch,partial_file):
    fake_imports(monkeypatch);monkeypatch.setattr(m,'OUT',tmp_path/'formal');monkeypatch.setattr(m,'verify',lambda *a:None)
    folder=m.OUT/'CsPbI3_black/scfs/case';folder.mkdir(parents=True);(folder/partial_file).write_text('original partial output')
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('SCF must not relaunch'))
    with pytest.raises(FileExistsError,match='Partial SCF'):m.run_force('CsPbI3_black','case',None,None,{},False)
    assert (folder/partial_file).read_text()=='original partial output' and sorted(p.name for p in folder.iterdir())==[partial_file]


def test_failed_numeric_gate_prevents_registration(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'OUT',tmp_path/'formal')
    monkeypatch.setitem(sys.modules,'phonopy',SimpleNamespace(__version__='unused'))
    path=tmp_path/'routes.json';path.write_text(json.dumps(routes(tmp_path)))
    def reject():raise ValueError('full numerical gate failed')
    monkeypatch.setattr(m,'verify_numeric_gate',reject)
    with pytest.raises(ValueError,match='full numerical'):m.register(path)
    assert not m.OUT.exists()


def test_failed_physical_reference_prevents_registration(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'OUT',tmp_path/'formal')
    monkeypatch.setitem(sys.modules,'phonopy',SimpleNamespace(__version__='unused'))
    monkeypatch.setattr(m,'verify_numeric_gate',lambda:{})
    monkeypatch.setattr(m,'verify_legacy_preflight',lambda:({},{}))
    path=tmp_path/'routes.json';path.write_text(json.dumps(routes(tmp_path)))
    preflight=tmp_path/'preflight';preflight.mkdir();monkeypatch.setattr(m,'INPUT_PREFLIGHT',preflight)
    proof=dict(passed=True,inputs_checked=4329,SCFs_launched=0,source_sha256={})
    for name,key in [('protocol.json','protocol_sha256'),('input_records.json','input_records_sha256'),('fixtures.json','fixtures_sha256')]:
        (preflight/name).write_text('{}');proof[key]=m.sha(preflight/name)
    (preflight/'completed.json').write_text(json.dumps(proof))
    def reject(*args):raise ValueError('actual reference incomplete')
    monkeypatch.setattr(m,'verify_reference',reject)
    with pytest.raises(ValueError,match='reference incomplete'):m.register(path)
    assert not m.OUT.exists()


@pytest.mark.parametrize('field,value',[
    ('cases',[]),('pairs',[]),('required_pairs',[2]),('expected_SCFs',240),
    ('qpoints',[[0,0,0]]),('convergence',{}),('runtime',dict(m.RUNTIME,OMP_threads=8)),
])
def test_physical_matrix_and_runtime_cannot_shrink(field,value,monkeypatch):
    import numpy as np
    old=SimpleNamespace(CASES=[{'name':'full'}],PAIRS=[('a','b','supercell')],REQUIRED_PAIRS=[2,3,4],
        registered_counts=lambda n:dict(n_atoms=n,SCFs_per_material=1443),
        harmonic=SimpleNamespace(QPOINTS=np.array([[0,0,0],[.5,0,0]]),LIMITS={'absolute':.1}))
    monkeypatch.setattr(m,'source_modules',lambda:(old,None,None,None))
    p=dict(cases=copy.deepcopy(old.CASES),pairs=old.PAIRS,required_pairs=old.REQUIRED_PAIRS,
        counts=old.registered_counts(40),expected_SCFs=4329,qpoints=old.harmonic.QPOINTS.tolist(),
        convergence=old.harmonic.LIMITS,runtime=copy.deepcopy(m.RUNTIME))
    m.enforce_matrix(p);p[field]=value
    with pytest.raises(ValueError):m.enforce_matrix(p)
