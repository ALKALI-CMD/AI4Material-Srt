"""Protect complete Cs continuation, failed-input preservation and start gates."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import copy
import json
import os
import pytest
import continue_cs_grid_reference_20261119 as m


def test_input_relocation_changes_only_one_scratch_path():
    source, dest = PurePosixPath('/project/old/case'), PurePosixPath('/project/new/case')
    text = "&CONTROL\n outdir = '/project/old/case/scratch'\n restart_mode = 'from_scratch'\n max_seconds = 86400\n/\n&SYSTEM\n ecutwfc = 80\n/\n"
    new = m.relocate_input(text, source, dest)
    assert new.replace('/project/new/case/scratch', '/project/old/case/scratch') == text
    assert "restart_mode = 'from_scratch'" in new


@pytest.mark.parametrize('text', [
    "outdir = '/foreign/scratch'\n", "&CONTROL\n/\n",
    "outdir = '/project/old/scratch'\noutdir = '/project/old/scratch'\n",
    "outdir = '/project/old/scratch'\n! /project/old/scratch\n"])
def test_ambiguous_or_foreign_path_rejected(text):
    with pytest.raises(ValueError):
        m.relocate_input(text, PurePosixPath('/project/old'), PurePosixPath('/project/new'))


def convergence_fixture():
    return {'jobs': {m.SYSTEM: [{'key': l+'__'+s} for l in
        ['cut0_k2','cut1_k2','cut2_k2','cut2_k3','cut2_k4'] for s in ['cubic','coupled6']]}}


def test_full_convergence_coverage():
    m.check_coverage(convergence_fixture())


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'substitute', 'foreign_material'])
def test_partial_convergence_coverage_rejected(change):
    p = convergence_fixture(); rows = p['jobs'][m.SYSTEM]
    if change == 'missing': rows.pop()
    elif change == 'duplicate': rows[-1] = rows[0]
    elif change == 'substitute': rows[-1] = {'key':'cut2_k4__only_easy_case'}
    else: p['jobs']['SrMnO3'] = rows
    with pytest.raises(ValueError, match='ten'): m.check_coverage(p)


def test_flat_launch_bridge_changes_only_exact_launch_path(tmp_path, monkeypatch):
    monkeypatch.setattr(m,'DEPENDENCY',tmp_path)
    handle = dict(pid=12, start_ticks=123, command=['python','recovery.py'])
    other = {'scientific':'unaltered'}
    bridge = m.flat_launch_bridge(lambda p: handle if Path(p)==tmp_path/'launch.json' else other)
    assert bridge(tmp_path/'launch.json') == {m.SYSTEM:handle}
    assert bridge(tmp_path/'protocol.json') is other
    assert bridge(tmp_path/'nested/launch.json') is other


def test_unidentified_process_receipt_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(m,'DEPENDENCY',tmp_path)
    with pytest.raises(ValueError,match='actual flat'):
        m.flat_launch_bridge(lambda p:dict(pid=1,command=['wrong']))(tmp_path/'launch.json')


def contract_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    monkeypatch.setattr(m,'OLD_GRID',tmp_path/'old_grid')
    monkeypatch.setattr(m,'OLD_REFERENCE',tmp_path/'old_reference')
    for folder in [m.OLD_GRID,m.OLD_REFERENCE]:
        folder.mkdir(); (folder/'protocol.json').write_text('{}')
    (tmp_path/'experimental/.original').mkdir()
    for name in m.EXTRA_SOURCES: (tmp_path/'experimental/.original'/name).write_text(name)
    jobs = [dict(key=str(i), aliases=[dict(amplitude=0)]*(4 if i==0 else 1),
        input_sha256='old', input_data={'control':{'outdir':'old','max_seconds':86400}},
        structure={'numbers':[55]*40}, level={'ecutwfc_Ry':80}) for i in range(17)]
    oldg = dict(profiles={m.SYSTEM:{'functional':'PBE'}}, jobs={m.SYSTEM:jobs},
        grid={'signed':True}, convergence_thresholds={'stress':.05},
        openmp_threads_per_worker=8, scripts_sha256={'old.py':'fixed'}, source_sha256={})
    oldr = dict(profiles={m.SYSTEM:{'functional':'PBE'}},levels={m.SYSTEM:{'base':80,'higher_cutoff':96,'denser_kmesh':[5]*3}},
        branches=['grid_minimum','cubic_rattle'],acceptance={'force':.002,'stress':.02},
        rattle_seed=74291,rattle_sigma_A=.01,optimization={'maximum_electronic_steps':200},
        scripts_sha256={'old.py':'fixed'})
    gp,rp = copy.deepcopy(oldg),copy.deepcopy(oldr)
    for p in [gp,rp]: p['scripts_sha256'].update({n:m.sha(tmp_path/'experimental/.original'/n) for n in m.EXTRA_SOURCES})
    gp['source_sha256']={str(p.relative_to(tmp_path)):m.sha(p) for p in [m.OLD_GRID/'protocol.json',m.OLD_REFERENCE/'protocol.json']}
    return gp,rp,oldg,oldr


def test_unchanged_complete_scientific_contract(tmp_path,monkeypatch):
    m.assert_contract(*contract_fixture(tmp_path,monkeypatch))


@pytest.mark.parametrize('change',['missing_geometry','lost_sign','smaller_cutoff','weaker_stress',
    'drop_branch','weaker_stationarity','different_rattle','drop_probe','changed_threads','missing_source','missing_provenance'])
def test_scope_threshold_or_provenance_changes_rejected(tmp_path,monkeypatch,change):
    gp,rp,oldg,oldr=contract_fixture(tmp_path,monkeypatch)
    if change=='missing_geometry': gp['jobs'][m.SYSTEM].pop()
    elif change=='lost_sign': gp['jobs'][m.SYSTEM][1]['aliases'][0]['amplitude']=6
    elif change=='smaller_cutoff': gp['jobs'][m.SYSTEM][0]['level']['ecutwfc_Ry']=60
    elif change=='weaker_stress': gp['convergence_thresholds']['stress']=.1
    elif change=='drop_branch': rp['branches'].pop()
    elif change=='weaker_stationarity': rp['acceptance']['force']=.01
    elif change=='different_rattle': rp['rattle_seed']=0
    elif change=='drop_probe': rp['levels'][m.SYSTEM].pop('higher_cutoff')
    elif change=='changed_threads': gp['openmp_threads_per_worker']=1
    elif change=='missing_source': del rp['scripts_sha256'][m.EXTRA_SOURCES[0]]
    elif change=='missing_provenance': gp['source_sha256']={}
    with pytest.raises(ValueError): m.assert_contract(gp,rp,oldg,oldr)


def test_live_or_failed_parent_cannot_create_outputs_or_launch(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'GRID',tmp_path/'grid');monkeypatch.setattr(m,'REFERENCE',tmp_path/'ref')
    def reject(): raise ValueError('Actual convergence worker or SCF is still live')
    monkeypatch.setattr(m,'parent_gate',reject)
    monkeypatch.setattr(m.subprocess,'Popen',lambda *a,**k:pytest.fail('No process may start'))
    for action in [m.register,m.launch]:
        with pytest.raises(ValueError,match='still live'): action()
    assert not m.GRID.exists() and not m.REFERENCE.exists()


def test_existing_partial_directory_is_preserved(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'GRID',tmp_path/'grid');monkeypatch.setattr(m,'REFERENCE',tmp_path/'ref')
    m.GRID.mkdir();file=m.GRID/'partial';file.write_text('original')
    monkeypatch.setattr(m,'parent_gate',lambda:pytest.fail('Do not revisit a partial registration'))
    with pytest.raises(FileExistsError):m.register()
    assert file.read_text()=='original'


def test_worker_restores_module_bindings_after_failure(monkeypatch):
    original_load=lambda p:{'value':'original'};original_live=lambda p:False
    def fail(system):raise ValueError('Retain failed SCF')
    grid=SimpleNamespace(core=SimpleNamespace(load=original_load),live_receipt=original_live,worker=fail)
    monkeypatch.setattr(m,'bind',lambda:(grid,None,None))
    monkeypatch.setattr(m,'parent_gate',lambda:None);monkeypatch.setattr(m,'verify_registered',lambda:None)
    with pytest.raises(ValueError,match='Retain'):m.worker('grid')
    assert grid.core.load is original_load and grid.live_receipt is original_live


@pytest.mark.skipif(not Path('/proc/self/stat').exists(),reason='Actual process identity requires Linux')
def test_live_process_requires_command_and_start_identity():
    p=Path('/proc/self');state=(p/'stat').read_text().rsplit(')',1)[1].split()
    handle=dict(pid=os.getpid(),start_ticks=int(state[19]),command=(p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0'))
    assert m.actual(handle)
    assert not m.actual(dict(handle,start_ticks=handle['start_ticks']+1))
    assert not m.actual(dict(handle,command=handle['command']+['foreign']))
