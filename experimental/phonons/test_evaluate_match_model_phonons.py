"""Full cohort coverage, precision separation and convergence gates."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
import evaluate_matched_model_phonons as panel


def fixture_runs():
    primary=[dict(variant=v,seed=s) for v in ['efs','magnetic','auxiliary','fusion','capacity','chgnet_efsm'] for s in [17,29,43]]
    primary += [dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)]
    selected=[dict(variant=v,seed=s) for v in ['magnetic','fusion','chgnet_efsm'] for s in [17,29,43]]
    return primary,selected


def test_all_models_and_seeds_preserved_with_separate_chgnet_precision_paths():
    primary,selected=fixture_runs()
    a=panel.model_jobs(primary,'primary');b=panel.model_jobs(selected,'auxiliary_selection')
    assert len(a)==24 and len(b)==12
    assert len({j['name'] for j in a+b})==36
    assert len(a+b)*len(panel.SYSTEMS)*len(panel.dft.CASES)==648
    for runs,jobs in [(primary,a),(selected,b)]:
        for run in runs:
            expected={'native32','promoted64'} if 'chgnet' in run['variant'] else {'native64'}
            assert {j['precision'] for j in jobs if j['run']==run}==expected
    with pytest.raises(ValueError):panel.model_jobs(primary+[primary[0]],'primary')


def test_convergence_requires_both_finest_displacements_and_largest_size():
    arrays={c['name']:dict(frequencies_THz=np.zeros((64,120))) for c in panel.dft.CASES}
    assert panel.numerical_gate(arrays)['passed']
    for name in ['sc2_d005','sc3_d005','sc3_d0025','sc3_d00125']:
        changed=copy.deepcopy(arrays);changed[name]['frequencies_THz']+=.1
        assert not panel.numerical_gate(changed)['passed']
    # Coarse-cell diagnostics are retained without overriding the registered gates.
    changed=copy.deepcopy(arrays);changed['sc1_d010']['frequencies_THz']+=1.
    result=panel.numerical_gate(changed)
    assert result['passed'] and not result['comparisons'][0]['passed']


def test_exact_live_dependency_is_polled_before_any_progress(tmp_path,monkeypatch):
    monkeypatch.setattr(panel,'OUT',tmp_path)
    states=iter([dict(live=True),dict(live=False)]);sleeps=[]
    monkeypatch.setattr(panel,'process_state',lambda _:next(states))
    monkeypatch.setattr(panel.time,'sleep',lambda seconds:sleeps.append(seconds))
    panel.wait_processes([dict(pid=12)],'fixture_wait')
    assert sleeps==[30]
    assert panel.dft.read(tmp_path/'status.json')['live_dependencies']==[12]
