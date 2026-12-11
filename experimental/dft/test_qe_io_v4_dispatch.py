import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
import qe_io_v4_replay as replay
import launch_matched_phonons_after_io_v4 as queue


def controls():
    values={}
    for system in replay.SYSTEMS:
        row=dict(prediction=dict(energy_total_eV=-10.,forces_eV_per_A=np.zeros((5,3)).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist()),
                 magnetic_audit=dict(applicable=system!='CsPbI3_black',passed=True,hubbard_3d_moment_muB=[3.,-3.],total_magnetization_muB=0.))
        values[system]={mode:copy.deepcopy(row) for mode in ['low','low_repeat','minimal']}
    return values


def test_controls_cover_all_six_pairs_and_reject_force_drift():
    values=controls();assert len(replay.compare_controls(values))==6
    assert all(r['passed'] for r in replay.compare_controls(values))
    values['SrMnO3']['minimal']['prediction']['forces_eV_per_A'][0][0]=2e-7
    failures=[r for r in replay.compare_controls(values) if not r['passed']]
    assert len(failures)==1 and failures[0]['system']=='SrMnO3' and failures[0]['right']=='minimal'


@pytest.mark.parametrize('fault',['missing_mode','nonfinite','magnetic_identity'])
def test_incomplete_or_invalid_controls_do_not_pass(fault):
    values=controls()
    if fault=='missing_mode':del values['LaMnO3']['low_repeat']
    elif fault=='nonfinite':values['LaMnO3']['minimal']['prediction']['energy_total_eV']=float('nan')
    else:values['LaMnO3']['minimal']['magnetic_audit']['passed']=False
    with pytest.raises(ValueError):replay.compare_controls(values)


def test_failed_raw_replay_never_registers_physical_jobs(tmp_path,monkeypatch):
    pytest.importorskip('fcntl')
    out=tmp_path/'dispatch';out.mkdir();monkeypatch.setattr(queue,'OUT',out)
    queue.worker.dump(out/'protocol.json',dict(source_sha256={},dependency={}))
    monkeypatch.setattr(queue.grid,'live_receipt',lambda _:False)
    def fail():raise ValueError('Changed raw SCF hash')
    def forbidden():raise AssertionError('Physical registration must not occur')
    monkeypatch.setattr(queue.replay,'replay',fail);monkeypatch.setattr(queue.worker,'register',forbidden)
    with pytest.raises(ValueError,match='Changed raw'):queue.run()
    assert queue.worker.read(out/'status.json')['phase']=='needs_diagnosis'
    assert not (out/'completed.json').exists()
