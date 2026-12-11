"""Do not launch any material calculation after incomplete/failed I/O proof."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import pytest
import launch_matched_phonons_after_io as queue


@pytest.mark.parametrize('state',['missing','failed','missing_material'])
def test_dispatch_stops_before_registration_when_io_evidence_incomplete(tmp_path,monkeypatch,state):
    pytest.importorskip('fcntl')
    out=tmp_path/'queue';io=tmp_path/'io';out.mkdir();io.mkdir()
    monkeypatch.setattr(queue,'ROOT',tmp_path);monkeypatch.setattr(queue,'OUT',out);monkeypatch.setattr(queue,'IO',io)
    queue.worker.dump(out/'protocol.json',dict(source_sha256={},dependency=dict(pid=123,command=['not-a-real-worker'])))
    monkeypatch.setattr(queue.grid,'live_receipt',lambda _:False)
    def forbidden():raise AssertionError('Registration attempted without successful real I/O coverage')
    monkeypatch.setattr(queue.worker,'register',forbidden)
    if state!='missing':
        queue.worker.dump(io/'completed.json',dict(passed=state!='failed',comparisons=[]))
    with pytest.raises((FileNotFoundError,ValueError)):queue.run()
    assert queue.worker.read(out/'status.json')['phase']=='needs_diagnosis'
    assert not (out/'completed.json').exists()
