import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import pytest
import recover_matched_model_phonons_v2 as recovery


def fixture(path):
    path.mkdir();recovery.base.dft.dump(path/'launch.json',dict(pid=123,command=['fake']))
    recovery.base.dft.dump(path/'status.json',dict(phase='needs_diagnosis'))


def test_recovery_never_duplicates_a_live_worker(tmp_path,monkeypatch):
    folder=tmp_path/'prior';fixture(folder)
    monkeypatch.setattr(recovery.base,'process_state',lambda _:dict(live=True))
    with pytest.raises(RuntimeError,match='live'):recovery.assert_empty_stopped(folder)


def test_recovery_preserves_partial_physical_work(tmp_path,monkeypatch):
    folder=tmp_path/'prior';fixture(folder)
    monkeypatch.setattr(recovery.base,'process_state',lambda _:dict(live=False))
    recovery.assert_empty_stopped(folder)
    case=folder/'model'/'case';case.mkdir(parents=True)
    recovery.base.dft.dump(case/'progress.json',dict(forces=['existing']))
    with pytest.raises(ValueError,match='physical'):recovery.assert_empty_stopped(folder)
