"""Archive every currently complete comparison and its audited-row provenance.

No trajectory or ongoing result is changed. The archive is explicitly a partial
snapshot of the unchanged 63-group plan, not completion of that plan.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
PANEL=ROOT/'results/npt_sensitivity_comparisons_20261119'
AUDIT=ROOT/'results/npt_full_plan_audit_20261119'
MD=ROOT/'results/npt_heating_cooling_20261117'
STAMP='20261119T0024'
OUT=ROOT/('results/npt_comparison_snapshot_'+STAMP)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())


def main():
    if OUT.exists():raise FileExistsError('Snapshot already exists')
    captured={}
    def capture(path):
        raw=path.read_bytes();key=str(path.relative_to(ROOT))
        if key in captured and captured[key]!=raw:raise ValueError('Source changed while collecting')
        captured[key]=raw
        return json.loads(raw)
    protocol=capture(PANEL/'protocol.json');coverage=capture(PANEL/'coverage.json')
    assert protocol['expected_groups']==coverage['expected_groups']==63
    assert 'velocity_replicates__SrMnO3__frozen_chgnet' in coverage['groups']
    assert coverage['unavailable_groups']==0  # Preserve any future failure via a new snapshot, not omission.
    groups={g['key']:g for g in protocol['groups']}
    assert len(groups)==63
    assert set(coverage['groups'])|set(coverage['pending_groups'])==set(groups)
    assert not set(coverage['groups'])&set(coverage['pending_groups'])
    md=capture(MD/'protocol.json');jobs={j['key']:j for j in md['jobs']}
    audit=capture(AUDIT/'protocol.json');carried=capture(AUDIT/'carried_rows.json')
    assert sha(AUDIT/'carried_rows.json')==audit['carried_rows_sha256']
    source_rows={row['case']['relative_folder']:row for row in carried}
    cycles=[]
    for folder in (AUDIT/'cycles').iterdir():
        if (folder/'archive_receipt.json').exists():cycles.append((read(folder/'completed.json')['at_utc'],folder))
    for _,folder in sorted(cycles):
        if len(source_rows)>=coverage['source_audited_stages_loaded']:break
        end=capture(folder/'completed.json');receipt=capture(folder/'archive_receipt.json')
        assert end['parent_protocol_sha256']==sha(AUDIT/'protocol.json')
        # Verify the already produced archive; the large trajectory archive is
        # referenced by hash instead of duplicated in this derived-statistics snapshot.
        with (folder/'evidence.zip').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        assert digest==receipt['sha256']
        assert len(end['rows'])==7
        for row in end['rows']:
            key=row['case']['relative_folder'];assert key not in source_rows;source_rows[key]=row
    assert len(source_rows)==coverage['source_audited_stages_loaded']
    unique={};completed={}
    for key,item in coverage['groups'].items():
        path=ROOT/item['path'];assert sha(path)==item['sha256']
        value=capture(path);assert value['group']==groups[key]
        assert value['protocol_sha256']==sha(PANEL/'protocol.json')
        assert len(value['rows'])==7*len(groups[key]['jobs'])
        for row in value['rows']:
            rel=row['case']['relative_folder'];assert row==source_rows[rel]
            j=jobs[row['case']['job']]
            assert row['case']['stage']==j['stages'][row['case']['stage']['index']]
            for p,h in [(MD/rel/'completed.json',row['case']['source_completion_sha256']),
                (MD/rel/'manifest.json',row['case']['source_manifest_sha256']),
                (ROOT/row['geometry_folder']/'completed.json',row['geometry_completion_sha256'])]:
                assert sha(p)==h
            unique[rel]=row
        completed[key]=item
    # Include immutable implementation sources for interpreting the original flags.
    for name in ['analyze_npt_sensitivity_plan_20261119.py','audit_remaining_npt_cycles_20261119.py']:
        capture_path=ROOT/'experimental/.original'/name;captured[str(capture_path.relative_to(ROOT))]=capture_path.read_bytes()
    captured['scripts/'+Path(__file__).name]=Path(__file__).read_bytes()
    summary=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        expected_groups=63,completed_groups=len(completed),pending_groups=coverage['pending_groups'],
        completed_by_kind=coverage['completed_by_kind'],source_audited_stages=len(source_rows),
        unique_compared_stages=len(unique),comparison_rows=sum(len(groups[k]['jobs'])*7 for k in completed),
        comparison_protocol_sha256=sha(PANEL/'protocol.json'),SCFs_launched=0,MD_launched=0,
        scope='All currently complete groups, with every remaining group explicitly pending. Derived comparison statistics and audited rows only; raw trajectories remain in the existing per-cycle evidence archives. No equilibrium, transition-temperature, duration/size convergence or independent DFT accuracy claim.')
    OUT.mkdir();(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    captured[str((OUT/'summary.json').relative_to(ROOT))]=(OUT/'summary.json').read_bytes()
    destination=OUT.with_suffix('.zip')
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in captured.items():z.writestr(name,data)
        manifest={name:hashlib.sha256(data).hexdigest() for name,data in captured.items()}
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(path=str(destination.relative_to(ROOT)),sha256=sha(destination),bytes=destination.stat().st_size,
                 files=len(captured)+1,summary=summary)
    (OUT/'archive_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
