import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import pytest
import recover_matched_model_phonons as recovery


def test_recovery_refuses_live_or_computed_original_panel(tmp_path,monkeypatch):
    recovery.base.dft.dump(tmp_path/'launch.json',dict(pid=5,command=['fixture']))
    recovery.base.dft.dump(tmp_path/'status.json',dict(phase='needs_diagnosis'))
    monkeypatch.setattr(recovery.base,'process_state',lambda _:dict(live=True))
    with pytest.raises(RuntimeError):recovery.assert_original_not_running_or_computed(tmp_path)
    monkeypatch.setattr(recovery.base,'process_state',lambda _:dict(live=False))
    recovery.assert_original_not_running_or_computed(tmp_path)
    folder=tmp_path/'one-model'/'one-case';folder.mkdir(parents=True)
    recovery.base.dft.dump(folder/'progress.json',dict(samples=1))
    with pytest.raises(ValueError):recovery.assert_original_not_running_or_computed(tmp_path)


def test_triple_control_dispatch_stops_on_incomplete_io_proof(tmp_path,monkeypatch):
    pytest.importorskip('fcntl')
    import launch_matched_phonons_after_io_v3 as queue
    out=tmp_path/'dispatch';io=tmp_path/'io';out.mkdir();io.mkdir()
    monkeypatch.setattr(queue,'ROOT',tmp_path);monkeypatch.setattr(queue,'OUT',out);monkeypatch.setattr(queue,'IO',io)
    queue.worker.dump(out/'protocol.json',dict(source_sha256={},dependency=dict(pid=123,command=['fixture'])))
    queue.worker.dump(io/'completed.json',dict(passed=True,openmp_threads=2,unchanged_absolute_comparison_limit=1e-7,comparisons=[]))
    monkeypatch.setattr(queue.grid,'live_receipt',lambda _:False)
    with pytest.raises(ValueError,match='Single-thread'):queue.run()
    assert queue.worker.read(out/'status.json')['phase']=='needs_diagnosis'
