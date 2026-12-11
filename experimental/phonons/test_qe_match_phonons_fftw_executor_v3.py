"""Failure-path checks: incomplete evidence must never reach SCF execution."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from types import SimpleNamespace, ModuleType
import copy
import json
import sys

import pytest
import run_qe_matched_phonons_fftw_v3_20261119 as m


def routes(root):
    result={s:{stage:str(root/s/stage) for stage in ['reference','grid','convergence']} for s in m.SYSTEMS}
    result['SrMnO3']={stage:str(root/path) for stage,path in m.SR_ROUTE.items()}
    return result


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
    ('qpoints',[[0,0,0]]),('convergence',{}),('runtime',dict(m.RUNTIME,OMP_threads=8)),('memory_policy',{}),
    ('executor_entrypoint','run_qe_matched_phonons_fftw_20261119.py'),
])
def test_physical_matrix_and_runtime_cannot_shrink(field,value,monkeypatch):
    import numpy as np
    old=SimpleNamespace(CASES=[{'name':'full'}],PAIRS=[('a','b','supercell')],REQUIRED_PAIRS=[2,3,4],
        registered_counts=lambda n:dict(n_atoms=n,SCFs_per_material=1443),
        harmonic=SimpleNamespace(QPOINTS=np.array([[0,0,0],[.5,0,0]]),LIMITS={'absolute':.1}))
    monkeypatch.setattr(m,'source_modules',lambda:(old,None,None,None))
    p=dict(executor_entrypoint=Path(m.__file__).name,reference_routes=routes(m.ROOT),
        cases=copy.deepcopy(old.CASES),pairs=old.PAIRS,required_pairs=old.REQUIRED_PAIRS,
        counts=old.registered_counts(40),expected_SCFs=4329,qpoints=old.harmonic.QPOINTS.tolist(),
        convergence=old.harmonic.LIMITS,runtime=copy.deepcopy(m.RUNTIME),memory_policy=copy.deepcopy(m.memory_screen.POLICY))
    m.enforce_matrix(p);p[field]=value
    with pytest.raises(ValueError):m.enforce_matrix(p)


def binding_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    old=ModuleType('fake_old_phonons');grid=ModuleType('fake_grid');relaxed=ModuleType('fake_reference')
    calls=[]
    def native(system,protocol):calls.append(('native',system,protocol));return 'native-proof'
    def extended(system,protocol):
        if system!='SrMnO3' or protocol.get('dependency_protocol_sha256')!='extension':
            raise ValueError('Full Sr protocol required')
        calls.append(('extended',system,protocol));return 'twelve-case-proof'
    grid.audit_dependency=native
    sr=ModuleType('continue_sr_k5_grid_reference_20261119')
    sr.DEPENDENCY=tmp_path/m.SR_ROUTE['convergence'];sr.GRID=tmp_path/m.SR_ROUTE['grid'];sr.REFERENCE=tmp_path/m.SR_ROUTE['reference']
    sr.extension_dependency=extended
    monkeypatch.setitem(sys.modules,sr.__name__,sr)
    monkeypatch.setattr(m,'source_modules',lambda:(old,grid,relaxed,None))
    return old,grid,relaxed,sr,calls,native


def test_sr_cs_la_switches_restore_native_audit(tmp_path,monkeypatch):
    old,grid,relaxed,sr,calls,native=binding_fixture(tmp_path,monkeypatch)
    rs=routes(tmp_path)
    for system in ['SrMnO3','CsPbI3_black','LaMnO3','SrMnO3']:
        m.bind_route(rs[system])
        protocol={'dependency_protocol_sha256':'extension' if system=='SrMnO3' else 'original'}
        result=grid.audit_dependency(system,protocol)
        assert result==('twelve-case-proof' if system=='SrMnO3' else 'native-proof')
        assert grid.DEPENDENCY==Path(rs[system]['convergence'])
        assert old.DEPENDENCY==relaxed.OUT==Path(rs[system]['reference'])
    assert [row[0] for row in calls]==['extended','native','native','extended']


def test_failed_sr_audit_does_not_leak_to_next_material(tmp_path,monkeypatch):
    _,grid,_,_,calls,native=binding_fixture(tmp_path,monkeypatch);rs=routes(tmp_path)
    m.bind_route(rs['SrMnO3'])
    with pytest.raises(ValueError):grid.audit_dependency('SrMnO3',{'dependency_protocol_sha256':'incomplete'})
    m.bind_route(rs['LaMnO3']);assert grid.audit_dependency is native
    assert grid.audit_dependency('LaMnO3',{})=='native-proof'


def test_mixed_sr_stages_rejected_and_callback_reset(tmp_path,monkeypatch):
    _,grid,_,_,_,native=binding_fixture(tmp_path,monkeypatch);rs=routes(tmp_path)
    m.bind_route(rs['SrMnO3'])
    broken=dict(rs['SrMnO3'],reference=str(tmp_path/'old_sr_reference'))
    with pytest.raises(ValueError,match='Mixed'):m.bind_route(broken)
    assert grid.audit_dependency is native


def test_sr_extension_module_path_disagreement_rejected(tmp_path,monkeypatch):
    _,_,_,sr,_,_=binding_fixture(tmp_path,monkeypatch)
    sr.GRID=tmp_path/'another_grid'
    with pytest.raises(ValueError,match='module paths'):m.bind_route(routes(tmp_path)['SrMnO3'])


def test_old_sr_route_or_wrong_material_assignment_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);rs=routes(tmp_path)
    rs['SrMnO3']={k:str(tmp_path/'old'/k) for k in m.SR_ROUTE}
    with pytest.raises(ValueError,match='explicitly extended'):m.exact_routes(rs)
    for system,route in [('LaMnO3',m.SR_ROUTE),('SrMnO3',rs['LaMnO3'])]:
        with pytest.raises(ValueError,match='assigned'):m.verify_reference(system,route)


def test_live_reference_blocks_before_scientific_replay(tmp_path,monkeypatch):
    _,_,reference,_,_,_=binding_fixture(tmp_path,monkeypatch)
    folder=tmp_path/m.SR_ROUTE['reference'];folder.mkdir(parents=True)
    (folder/'protocol.json').write_text('{}')
    (folder/'launch.json').write_text(json.dumps({'workers':{'SrMnO3':{'pid':123}}}))
    reference.verify=lambda p:pytest.fail('Live producer must block replay')
    monkeypatch.setattr(m,'actual',lambda h:True)
    with pytest.raises(ValueError,match='still running'):m.verify_reference('SrMnO3',m.SR_ROUTE)
