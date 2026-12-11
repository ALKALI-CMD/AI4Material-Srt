"""Full cohort preservation and no-write/no-SCF DFT replay boundaries."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import sys
import pytest
import evaluate_matched_models_fftw_v3_20261119 as m
import run_qe_matched_phonons_fftw_v2_20261119 as runtime_entry


def jobs_fixture():
    cohorts={
        'primary':[dict(variant=v,seed=s) for v in ['efs','magnetic','auxiliary','fusion','capacity','chgnet_efsm'] for s in [17,29,43]]+
            [dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)],
        'auxiliary_selection':[dict(variant=v,seed=s) for v in ['magnetic','fusion','chgnet_efsm'] for s in [17,29,43]]}
    return [dict(name=f'{cohort}__{run["variant"]}__{run["seed"]}__{precision}',cohort=cohort,run=run,precision=precision)
        for cohort,runs in cohorts.items() for run in runs
        for precision in (['native32','promoted64'] if 'chgnet' in run['variant'] else ['native64'])]


def test_complete_model_matrix():
    jobs=jobs_fixture();m.check_models(jobs)
    assert len(jobs)==36 and len(jobs)*3*6==648


def test_model_uses_the_sr_aware_executor(monkeypatch):
    monkeypatch.setitem(sys.modules,'evaluate_matched_model_phonons',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'evaluate_auxiliary_selection',SimpleNamespace())
    _,executor,_=m.libraries()
    assert executor is runtime_entry
    assert executor.SR_ROUTE['convergence']=='results/qe_Sr_kmesh_extension_20261119'
    assert executor.OUT==m.DFT


def test_matched_dft_and_model_scope():
    model=dict(cases=[{'distance_A':.00125}],pairs=[['a','b','size']],required_pairs=[0],qpoints=[[0,0,0]],systems=list(m.SYSTEMS))
    dft={k:copy.deepcopy(v) for k,v in model.items() if k!='systems'}
    dft['profiles']={s:{} for s in m.SYSTEMS}
    m.match_dft_scope(dft,model)


@pytest.mark.parametrize('field',['cases','pairs','required_pairs','qpoints','profiles'])
def test_dft_model_setting_mismatch_rejected(field):
    model=dict(cases=[{'distance_A':.00125}],pairs=[['a','b','size']],required_pairs=[0],qpoints=[[0,0,0]],systems=list(m.SYSTEMS))
    dft={k:copy.deepcopy(v) for k,v in model.items() if k!='systems'};dft['profiles']={s:{} for s in m.SYSTEMS}
    dft[field]={} if field=='profiles' else []
    with pytest.raises(ValueError):m.match_dft_scope(dft,model)


@pytest.mark.parametrize('change',['missing','duplicate','merged_precision','changed_cohort','replace_seed'])
def test_missing_model_or_precision_is_rejected(change):
    jobs=jobs_fixture()
    if change=='missing':jobs.pop()
    elif change=='duplicate':jobs[-1]=jobs[0]
    elif change=='merged_precision':next(j for j in jobs if j['precision']=='promoted64')['precision']='native32'
    elif change=='changed_cohort':jobs[0]['cohort']='auxiliary_selection'
    else:jobs[0]['run']=copy.deepcopy(jobs[1]['run'])
    with pytest.raises(ValueError):m.check_models(jobs)


def contract_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'DFT',tmp_path/'dft');monkeypatch.setattr(m,'MD',tmp_path/'md')
    template={k:[] for k in m.SCIENTIFIC_KEYS}
    template.update(systems=list(m.SYSTEMS),cases=list(range(6)),qpoints=list(range(64)),
                    minimum_free_GPU_MiB=65536,cuda_visible_devices='0',workers=1)
    protocol=copy.deepcopy(template);protocol.update(DFT_route='dft',MD_route='md')
    return protocol,template,jobs_fixture()


def test_full_original_contract(tmp_path,monkeypatch):
    m.assert_contract(*contract_fixture(tmp_path,monkeypatch))


@pytest.mark.parametrize('key',['systems','cases','qpoints','required_pairs','minimum_free_GPU_MiB','workers','cuda_visible_devices','model_selection','limits'])
def test_scientific_or_resource_contract_cannot_be_relaxed(tmp_path,monkeypatch,key):
    p,t,j=contract_fixture(tmp_path,monkeypatch);p[key]='changed'
    with pytest.raises(ValueError):m.assert_contract(p,t,j)


def test_foreign_dft_route_is_rejected(tmp_path,monkeypatch):
    p,t,j=contract_fixture(tmp_path,monkeypatch);p['DFT_route']='old_failed_dispatch'
    with pytest.raises(ValueError,match='route'):m.assert_contract(p,t,j)


def test_absent_dft_cannot_create_model_output(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'OUT',tmp_path/'model')
    def reject():raise FileNotFoundError('Actual DFT registration absent')
    monkeypatch.setattr(m,'dft_references',reject)
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('No process may start'))
    with pytest.raises(FileNotFoundError):m.register()
    assert not m.OUT.exists()


def test_live_md_cannot_launch_gpu_worker(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'OUT',tmp_path/'model');m.OUT.mkdir();(m.OUT/'protocol.json').write_text('{}')
    monkeypatch.setattr(m,'verify',lambda p:None)
    def reject():raise ValueError('Current MD dispatcher or worker is still live')
    monkeypatch.setattr(m,'md_gate',reject)
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('No GPU process may start'))
    with pytest.raises(ValueError,match='still live'):m.launch()
    assert {p.name for p in m.OUT.iterdir()}=={'protocol.json'}


def synthetic_force(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'DFT',tmp_path/'dft')
    m.DFT.mkdir();(m.DFT/'protocol.json').write_text('{}')
    p=dict(reference_routes={'CsPbI3_black':{}},profiles={'CsPbI3_black':dict(functional='PBE',order='nonspin')})
    pseudo=tmp_path/'pseudo';pseudo.mkdir();(pseudo/'SSSP_1.3.0_PBE_efficiency.json').write_text('{}')
    monkeypatch.setitem(sys.modules,'qe_distortion_convergence',SimpleNamespace(PSEUDO=pseudo))
    identity={'labels':['H']};structure={'numbers':[1]};data={'control':{'calculation':'scf'}};text='synthetic input\n'
    old=SimpleNamespace(make_force_input=lambda *a:(text,identity,data),
        ref=SimpleNamespace(record=lambda a:structure,stationary=lambda p:{'passed':True}))
    decoded=dict(prediction={'forces_eV_per_A':[[0.,0.,0.]]})
    relaxed=SimpleNamespace(decode_reference=lambda *a:decoded)
    observed=[]
    runtime=SimpleNamespace(adapt_input=lambda text,data,magnetic:(text,data),
                            validate_runtime_output=lambda *a:observed.append(a))
    fftw=SimpleNamespace(bind_route=lambda route:(old,None,relaxed,runtime),
                         validate_receipt=runtime_entry.validate_receipt)
    monkeypatch.setattr(m,'libraries',lambda:(None,fftw,None))
    folder=m.DFT/'CsPbI3_black/scfs/example';folder.mkdir(parents=True)
    for name in runtime_entry.ARTIFACTS:
        path=folder/name;path.parent.mkdir(exist_ok=True,parents=True);path.write_text('synthetic\n')
    (folder/'input.in').write_text(text)
    m.dump(folder/'input_manifest.json',dict(structure=structure,identity=identity,input_data=data,
        input_sha256=__import__('hashlib').sha256(text.encode()).hexdigest(),protocol_sha256=m.sha(m.DFT/'protocol.json')))
    receipt=dict(passed=True,exit_code=0,protocol_sha256=m.sha(m.DFT/'protocol.json'),
                 artifacts_sha256={name:m.sha(folder/name) for name in runtime_entry.ARTIFACTS})
    m.dump(folder/'completed.json',receipt)
    return p,folder,observed


def tree(root):return {str(p.relative_to(root)):m.sha(p) for p in root.rglob('*') if p.is_file()}


def test_read_only_force_accepts_complete_synthetic_fixture_without_writes(tmp_path,monkeypatch):
    p,folder,observed=synthetic_force(tmp_path,monkeypatch);before=tree(tmp_path)
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('Read-only force must never launch QE'))
    result,proof=m.read_only_force('CsPbI3_black','example',None,{},p,True)
    assert result.tolist()==[[0.,0.,0.]] and proof['sha256']==m.sha(folder/'completed.json')
    assert len(observed)==1 and tree(tmp_path)==before


@pytest.mark.parametrize('change',['missing_receipt','missing_trace','tampered_trace','nonzero_exit','failed','foreign_protocol','wrong_geometry'])
def test_read_only_force_rejects_incomplete_or_changed_evidence_without_writes(tmp_path,monkeypatch,change):
    p,folder,_=synthetic_force(tmp_path,monkeypatch)
    if change=='missing_receipt':(folder/'completed.json').unlink()
    elif change=='missing_trace':(folder/'plans.jsonl').unlink()
    elif change=='tampered_trace':(folder/'plans.jsonl').write_text('changed')
    else:
        receipt=m.read(folder/'completed.json')
        if change=='nonzero_exit':receipt['exit_code']=1
        elif change=='failed':receipt['passed']=False
        elif change=='foreign_protocol':receipt['protocol_sha256']='other'
        else:
            manifest=m.read(folder/'input_manifest.json');manifest['structure']['numbers']=[2]
            m.dump(folder/'input_manifest.json',manifest)
            receipt['artifacts_sha256']['input_manifest.json']=m.sha(folder/'input_manifest.json')
        m.dump(folder/'completed.json',receipt)
    before=tree(tmp_path)
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('No SCF repair allowed'))
    with pytest.raises((ValueError,FileNotFoundError)):m.read_only_force('CsPbI3_black','example',None,{},p,False)
    assert tree(tmp_path)==before


def test_missing_force_directory_is_never_created(tmp_path,monkeypatch):
    p,folder,_=synthetic_force(tmp_path,monkeypatch);before=tree(tmp_path)
    with pytest.raises(FileNotFoundError):m.read_only_force('CsPbI3_black','absent',None,{},p,False)
    assert not (folder.parent/'absent').exists() and tree(tmp_path)==before


def test_complete_reconstruction_requires_all_artifacts_and_own_protocol(tmp_path):
    row=dict(passed=True,protocol_sha256='registered')
    for name,field in [('phonons.npz','arrays_sha256'),('geometry.json','geometry_sha256'),('progress.json','progress_sha256')]:
        (tmp_path/name).write_bytes(name.encode());row[field]=m.sha(tmp_path/name)
    m.dump(tmp_path/'completed.json',row)
    assert m.complete_case(tmp_path,'registered')==row
    with pytest.raises(ValueError):m.complete_case(tmp_path,'foreign')
    (tmp_path/'phonons.npz').write_bytes(b'changed')
    with pytest.raises(ValueError):m.complete_case(tmp_path,'registered')
