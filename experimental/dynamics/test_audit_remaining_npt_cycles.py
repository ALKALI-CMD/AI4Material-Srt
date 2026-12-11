"""Protect complete-cycle coverage and provenance before unattended analysis."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import pytest
import audit_remaining_npt_cycles_20261119 as audit


def job(key):
    return dict(key=key,stages=[dict(index=i,direction='heating',temperature_K=300+300*i) for i in range(2)])


def row(j,index):
    return dict(case=dict(relative_folder=j['key']+'/'+audit.identity.stage_name(j['stages'][index])))


def test_full_cycles_only_and_other_cycles_remain_pending():
    a,b=job('a'),job('b');rows={}
    audit.merge(rows,[row(a,0)])
    with pytest.raises(ValueError,match='complete cycles'):audit.remaining_jobs([a,b],rows)
    audit.merge(rows,[row(a,1)])
    assert audit.remaining_jobs([a,b],rows)==[b]


def test_duplicate_and_out_of_population_rejected():
    a=job('a');rows={};audit.merge(rows,[row(a,0)])
    with pytest.raises(ValueError,match='Duplicate'):audit.merge(rows,[row(a,0)])
    with pytest.raises(ValueError,match='outside'):audit.remaining_jobs([job('b')],rows)


def test_cycle_receipts_require_complete_untampered_scope(tmp_path,monkeypatch):
    md=tmp_path/'results/md';md.mkdir(parents=True)
    monkeypatch.setattr(audit,'ROOT',tmp_path);monkeypatch.setattr(audit,'MD',md)
    (md/'protocol.json').write_text('{}')
    a=job('a');base=md/'a';base.mkdir();receipts=[]
    for stage in a['stages']:
        p=base/audit.identity.stage_name(stage)/'completed.json';p.parent.mkdir();p.write_text('{}')
        receipts.append(dict(path=str(p.relative_to(tmp_path)),sha256=audit.sha(p)))
    end=dict(job_key='a',protocol_sha256=audit.sha(md/'protocol.json'),stages=receipts)
    (base/'completed.json').write_text(json.dumps(end));audit.complete_cycle(a)
    end['stages']=receipts[:1];(base/'completed.json').write_text(json.dumps(end))
    with pytest.raises(AssertionError):audit.complete_cycle(a)
    end['stages']=receipts;(base/'completed.json').write_text(json.dumps(end))
    (tmp_path/receipts[0]['path']).write_text('{"changed":true}')
    with pytest.raises(AssertionError):audit.complete_cycle(a)


def test_failed_md_cycle_is_recorded_without_fabricated_coverage(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,'OUT',tmp_path)
    a,b=job('a'),job('b');failures={'a':dict(sha256='failure-proof')}
    result=audit.coverage([a,b],{},failures)
    assert result['expected_stages']==4 and result['audited_stages']==0 and result['audited_cycles']==0
    assert result['pending_cycles']==['b'] and result['terminal_MD_failures']==failures
    assert result['spatial_observables']==result['temporal_series']==result['neighbour_sampled_frames']==0
