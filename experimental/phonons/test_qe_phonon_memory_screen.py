"""Capacity regression and failure boundaries, with zero actual SCF launches."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import sys
import numpy as np
from ase import Atoms
import pytest
import qe_phonon_memory_screen_20261119 as m
import run_qe_matched_phonons_fftw_v3_20261119 as executor


@pytest.fixture(scope='module')
def evidence():
    return m.load_evidence(local_release=(m.ROOT/'releases/qe_capacity_20261119/completed.json').exists())


def input_fixture(evidence,system='CsPbI3_black',repeats=1):
    record=evidence['fixtures'][system]['record']
    atoms=Atoms(numbers=record['numbers'],positions=record['positions_A'],cell=record['cell_A'],pbc=True)
    atoms.set_initial_magnetic_moments(record['initial_magnetic_moments_muB'])
    atoms=atoms.repeat((repeats,)*3)
    level=copy.deepcopy(evidence['parent']['levels'][system]['base']);level['kmesh']=[6//repeats]*3
    profile=copy.deepcopy(evidence['parent']['profiles'][system]);magnetic=profile['order']!='nonspin'
    data=dict(control=dict(disk_io='minimal'),system=dict(nosym=True,noinv=True,nspin=2 if magnetic else 1,
        occupations='smearing' if magnetic else 'fixed',ecutwfc=level['ecutwfc_Ry']))
    text='K_POINTS automatic\n'+' '.join(map(str,level['kmesh']+[0,0,0]))+'\n'
    return [system,atoms,level,data,profile,text,evidence]


@pytest.mark.parametrize('system',executor.SYSTEMS)
@pytest.mark.parametrize('repeats',[1,2,3])
def test_real_three_material_components_reproduce_frozen_capacity(evidence,system,repeats):
    estimate=m.estimate_input(*input_fixture(evidence,system,repeats))
    previous=next(r for r in evidence['report']['rows'] if r['system']==system and r['atoms']==40*repeats**3)
    for key in ['bands','kspin_points','single_wfc_bytes','buffered_wfc_bytes','estimated_plane_waves']:
        assert estimate[key]==previous[key]


def test_actual_relaxed_volume_used_instead_of_cubic_fixture(evidence):
    args=input_fixture(evidence);before=m.estimate_input(*args)
    args[1].set_cell(args[1].cell*1.1,scale_atoms=True)
    after=m.estimate_input(*args)
    assert after['volume_bohr3']==pytest.approx(before['volume_bohr3']*1.1**3)
    assert after['buffered_wfc_bytes']>before['buffered_wfc_bytes']*1.33
    assert after['geometry_sha256']!=before['geometry_sha256']


@pytest.mark.parametrize('change',['soc','symmetry','band','charge','moment_constraint','io','nspin','occupations','cutoff','kmesh','kshift','composition','size','profile','nonfinite','net_moment'])
def test_changed_assumptions_rejected(evidence,change):
    args=input_fixture(evidence,'SrMnO3');ss=args[3]['system']
    if change=='soc':ss['lspinorb']=True
    elif change=='symmetry':ss['nosym']=False
    elif change=='band':ss['nbnd']=999
    elif change=='charge':ss['tot_charge']=1
    elif change=='moment_constraint':ss['tot_magnetization']=0
    elif change=='io':args[3]['control']['disk_io']='low'
    elif change=='nspin':ss['nspin']=1
    elif change=='occupations':ss['occupations']='fixed'
    elif change=='cutoff':ss['ecutwfc']+=1
    elif change=='kmesh':args[2]['kmesh']=[5,5,5]
    elif change=='kshift':args[5]='K_POINTS automatic\n6 6 6 1 1 1\n'
    elif change=='composition':args[1].numbers[0]=1
    elif change=='size':args[1]=args[1][:5]
    elif change=='profile':args[4]['functional']='other'
    elif change=='nonfinite':args[1].positions[0,0]=np.nan
    elif change=='net_moment':args[1].set_initial_magnetic_moments(np.ones(40))
    with pytest.raises(ValueError):m.estimate_input(*args)


def test_available_memory_and_reserve_control_rejection(evidence):
    estimate=m.estimate_input(*input_fixture(evidence))
    total=227*1024**3
    good=m.screen(estimate,dict(MemTotal=total,MemAvailable=total));m.require_pass(good)
    assert good['policy']['complete_peak_memory_validated'] is False
    assert good['policy']['container_allocation_validated'] is False
    low=m.screen(estimate,dict(MemTotal=total,MemAvailable=120*1024**3))
    with pytest.raises(MemoryError):m.require_pass(low)


@pytest.mark.parametrize('text',['MemTotal: 100 kB\n','MemTotal: 100 kB\nMemAvailable: 101 kB\n',
    'MemTotal: 100 MB\nMemAvailable: 90 kB\n','MemTotal: 100 kB\nMemAvailable: 0 kB\n',
    'MemTotal: 100 kB\nMemAvailable: 90 kB\nMemAvailable: 90 kB\n'])
def test_unreliable_memory_readings_rejected(tmp_path,text):
    path=tmp_path/'meminfo';path.write_text(text)
    with pytest.raises(ValueError):m.visible_memory(path)


def test_realistic_memory_units(tmp_path):
    path=tmp_path/'meminfo';path.write_text('MemTotal: 238157824 kB\nMemAvailable: 180000000 kB\nCached: 1 kB\n')
    assert m.visible_memory(path)==dict(MemTotal=238157824*1024,MemAvailable=180000000*1024)


def fake_force(tmp_path,monkeypatch,evidence,complete=False):
    args=input_fixture(evidence);system,atoms,level,data,profile,text,_=args
    out=tmp_path/'formal';out.mkdir();(out/'protocol.json').write_text('{}')
    monkeypatch.setattr(executor,'OUT',out);monkeypatch.setattr(executor,'ROOT',tmp_path)
    monkeypatch.setattr(executor,'verify',lambda *a:None)
    pseudo=tmp_path/'pseudo';pseudo.mkdir();(pseudo/'SSSP_1.3.0_PBE_efficiency.json').write_text('{}')
    monkeypatch.setitem(sys.modules,'qe_distortion_convergence',SimpleNamespace(PSEUDO=pseudo))
    locks=[]
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(LOCK_EX=1,flock=lambda *a:locks.append(a)))
    old=SimpleNamespace(make_force_input=lambda *a:(text,{},data),ref=SimpleNamespace(record=lambda a:{},stationary=lambda p:{'passed':True}))
    decoded={'prediction':{'forces_eV_per_A':np.zeros((40,3)).tolist()}}
    relaxed=SimpleNamespace(decode_reference=lambda *a:decoded)
    runtime=SimpleNamespace(adapt_input=lambda t,d,mag:(t,d),validate_runtime_output=lambda *a:{'passed':True})
    monkeypatch.setattr(executor,'source_modules',lambda:(old,None,relaxed,runtime))
    monkeypatch.setattr(executor.subprocess,'Popen',lambda *a,**k:pytest.fail('No SCF may launch'))
    folder=out/system/'scfs/example'
    if complete:
        folder.mkdir(parents=True)
        for name in executor.ARTIFACTS:
            path=folder/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('fixture')
        (folder/'input.in').write_text(text)
        executor.dump(folder/'input_manifest.json',dict(structure={},identity={},input_data=data,
            input_sha256=__import__('hashlib').sha256(text.encode()).hexdigest(),protocol_sha256=executor.sha(out/'protocol.json')))
        executor.dump(folder/'completed.json',dict(exit_code=0,passed=True,protocol_sha256=executor.sha(out/'protocol.json'),
            artifacts_sha256={n:executor.sha(folder/n) for n in executor.ARTIFACTS}))
    return (system,'example',atoms,level,dict(profiles={system:profile}),False),folder,locks,args


def test_low_memory_blocks_inside_cpu_lock_without_starting_qe(tmp_path,monkeypatch,evidence):
    args,folder,locks,inp=fake_force(tmp_path,monkeypatch,evidence)
    receipt=m.screen(m.estimate_input(*inp),dict(MemTotal=227*1024**3,MemAvailable=40*1024**3))
    def screen(*a):
        assert len(locks)==1
        return receipt
    monkeypatch.setattr(executor,'screen_new_input',screen)
    with pytest.raises(MemoryError):executor.run_force(*args)
    assert executor.read(folder/'memory_screen.json')==receipt
    assert not (folder/'pw.out').exists() and not (folder/'process.json').exists()


def test_completed_force_replay_does_not_require_free_memory(tmp_path,monkeypatch,evidence):
    args,folder,locks,_=fake_force(tmp_path,monkeypatch,evidence,complete=True)
    before={p:executor.sha(p) for p in tmp_path.rglob('*') if p.is_file()}
    monkeypatch.setattr(executor,'screen_new_input',lambda *a:pytest.fail('No memory screen for completed-output replay'))
    forces,_=executor.run_force(*args)
    assert forces.shape==(40,3) and not locks
    assert before=={p:executor.sha(p) for p in tmp_path.rglob('*') if p.is_file()}


def test_all_18_actual_inputs_checked_before_capacity_rejection(tmp_path,monkeypatch,evidence):
    pseudo=tmp_path/'pseudo';pseudo.mkdir()
    for functional in ['PBE','PBEsol']:(pseudo/f'SSSP_1.3.0_{functional}_efficiency.json').write_text('{}')
    monkeypatch.setitem(sys.modules,'qe_distortion_convergence',SimpleNamespace(PSEUDO=pseudo))
    monkeypatch.setattr(executor,'OUT',tmp_path/'must_not_exist')
    monkeypatch.setattr(m,'load_evidence',lambda *a:evidence)
    monkeypatch.setattr(m,'visible_memory',lambda:dict(MemTotal=227*1024**3,MemAvailable=170*1024**3))
    calls=[];cases=[dict(name=f'panel{i}',repeats=[n]*3,kmesh=[6//n]*3) for i,n in enumerate([1,1,2,3,3,3])]
    def writer(atoms,profile,level,*rest):
        system=next(s for s,p in evidence['parent']['profiles'].items() if p==profile)
        args=input_fixture(evidence,system,round((len(atoms)/40)**(1/3)))
        calls.append((system,len(atoms)));return args[5],{},args[3]
    old=SimpleNamespace(CASES=cases,ref=SimpleNamespace(from_record=lambda r:r),
        settings_for=lambda base,c:dict(base,kmesh=c['kmesh']),make_force_input=writer)
    monkeypatch.setattr(executor,'source_modules',lambda:(old,None,None,SimpleNamespace(adapt_input=lambda t,d,m:(t,d))))
    refs={s:dict(structure=input_fixture(evidence,s)[1]) for s in executor.SYSTEMS}
    levels={s:evidence['parent']['levels'][s]['base'] for s in executor.SYSTEMS}
    with pytest.raises(MemoryError):executor.screen_full_matrix(refs,levels,evidence['parent']['profiles'])
    assert len(calls)==18 and all(sum(s==v for v,n in calls)==6 for s in executor.SYSTEMS)
    assert not executor.OUT.exists()
