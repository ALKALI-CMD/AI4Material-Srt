"""Read-only full-matrix audit, preserving pending and failed SCF cases."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import hashlib
import io
import json
import re
import zipfile
import diagnose_qe_mpi_scf_sensitivity_20261119 as panel
import verify_mpi_scf_raw_case_20261119 as reader

ROOT=Path(__file__).resolve().parents[2]
PREFIX='results/qe_mpi_scf_sensitivity_20261119/'
PROTOCOL_SHA='db875dcb6c30c5283c8b5beca7baef0c6c9b8038d04ffc56e22a2b91c835eacb'
READER_SHA='8cd6fea61667c12ce4237c1f07a5a364876ff3bb80e1fa785f628ac72904956a'
sha=lambda b:hashlib.sha256(b).hexdigest()


class MemoryArchive(io.BytesIO):
    def read_bytes(self):return self.getvalue()


def packed(files):
    b=MemoryArchive()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for name,value in files.items():z.writestr(name,value)
        z.writestr('manifest.json',json.dumps({n:sha(v) for n,v in files.items()},indent=2))
    b.seek(0);return b


def comparisons(p,states,terminal):
    panel.enforce(p);expected={c['name'] for c in p['cases']}
    assert set(states)<=expected
    result=[]
    for pair in p['comparisons']:
        a,b=states.get(pair['left']),states.get(pair['right'])
        if a is None or b is None:
            value=dict(available=False,state='missing_after_worker_terminal' if terminal else 'pending',passed=False if terminal else None)
        elif a['state']!='independently_replayed' or b['state']!='independently_replayed':
            value=dict(available=False,state='unavailable_failed_case',passed=False)
        else:
            import numpy as np
            av,bv=a['value']['prediction'],b['value']['prediction']
            shapes={'energy_total_eV':(),'forces_eV_per_A':(5,3),'stress_tension_positive_GPa':(3,3)}
            assert set(av)==set(bv)==set(shapes)
            ds={}
            for key,shape in shapes.items():
                x,y=np.asarray(av[key]),np.asarray(bv[key])
                assert x.shape==y.shape==shape and np.isfinite(x).all() and np.isfinite(y).all()
                ds[key]=float(max(abs(float(i)-float(j)) for i,j in zip(x.flat,y.flat)))
            value=dict(available=True,state='compared',differences=ds,passed=all(v<=1e-7 for v in ds.values()))
        result.append(dict(pair,**value))
    counts={}
    for level,_ in panel.LEVELS:
        for same_layout in [True,False]:
            selected=[r for r in result if r['same_threshold'] and r['left'].startswith(level+'__') and r['same_layout']==same_layout]
            assert len(selected)==(4 if same_layout else 24)
            counts[level+('__same_layout_repeat' if same_layout else '__cross_layout')]=dict(
                expected=len(selected),available=sum(r['available'] for r in selected),
                passed=sum(r['passed'] is True for r in selected),failed=sum(r['passed'] is False for r in selected),
                pending=sum(r['passed'] is None for r in selected))
    return dict(comparisons=result,within_threshold_counts=counts,
                cross_threshold_counts=dict(collections.Counter(r['state'] for r in result if not r['same_threshold'])),
                registered_cases=24,registered_comparisons=276,present_case_receipts=len(states),
                independently_replayed_cases=sum(v['state']=='independently_replayed' for v in states.values()),
                all_case_receipts_present=len(states)==24,all_pairs_available=all(r['available'] for r in result),
                source_worker_terminal=terminal)


def audit(files,terminal):
    assert sha(files[PREFIX+'protocol.json'])==PROTOCOL_SHA
    assert sha(Path(reader.__file__).read_bytes())==READER_SHA
    p=json.loads(files[PREFIX+'protocol.json']);panel.enforce(p)
    for module in [panel,panel.base]:
        path=Path(module.__file__)
        assert sha(path.read_bytes())==p['sources_sha256'][path.name]
    states={};successful=dict(files)
    for c in p['cases']:
        folder=c['folder']+'/'
        assert sha(files[folder+'input.in'])==c['input_sha256']
        receipt=folder+'completed.json'
        if receipt not in files:continue
        row=json.loads(files[receipt])
        for name,digest in row['artifacts_sha256'].items():assert sha(files[folder+name])==digest
        if row['exit_code']!=0 or not row['passed_decode']:
            states[c['name']]=dict(state='driver_failed_not_independently_decoded',receipt_sha256=sha(files[receipt]),
                                   exit_code=row['exit_code'],error=row.get('error'))
            del successful[receipt]
    # Preserve failures in the primary archive. The reader projection omits
    # only those completion receipts; its numeric output contains successes.
    projection=packed(successful);decoded=reader.verify(projection)
    for value in decoded['cases']:
        name=value['case'];assert name not in states
        states[name]=dict(state='independently_replayed',value=value)
    result=comparisons(p,states,terminal)
    result.update(at_utc=panel.now(),cases=states,protocol_sha256=PROTOCOL_SHA,
                  raw_reader_sha256=READER_SHA,projection_archive_sha256=decoded['archive_sha256'],
                  scope='All 24 cases and 276 pairs remain represented. Raw XML/text/geometry/runtime of successes '
                        'are replayed; failures remain unavailable. Projection excludes failed completion receipts '
                        'only, retaining them in the original archive. No physical accuracy, unique cause or production claim.')
    return result


def from_archive(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        m=json.loads(z.read('manifest.json'));assert len(z.namelist())==len(m)+1 and set(z.namelist())==set(m)|{'manifest.json'}
        files={n:z.read(n) for n in m}
        assert all(sha(v)==m[n] for n,v in files.items())
    observations=json.loads(files['capture.json'])
    return audit(files,observations['worker_terminal'])


def snapshot(label):
    assert re.fullmatch('[a-z0-9_]+',label)
    out=ROOT/'results/qe_mpi_scf_audit_20261119'/label
    assert not out.exists()
    source=ROOT/PREFIX;p=panel.read(source/'protocol.json');panel.verify(p)
    launch=panel.read(source/'launch.json');worker=panel.process_state(launch)
    observations={'at_utc':panel.now(),'worker':worker,'rank_observations':[]}
    if (source/'status.json').exists():
        status=panel.read(source/'status.json');observations['source_status']=status
        if status.get('case'):
            for f in (source/status['case']).glob('rank_*.json'):
                r=panel.read(f)
                observations['rank_observations'].append(panel.process_state(dict(pid=r['pid'],start_ticks=r['start_ticks'],command=r['qe_command'])))
    observations['worker_terminal']=not worker['live'] and not any(x['live'] for x in observations['rank_observations'])
    files={PREFIX+'protocol.json':(source/'protocol.json').read_bytes(),
           'capture.json':json.dumps(observations,indent=2).encode()}
    for c in p['cases']:
        folder=ROOT/c['folder'];paths=[folder/'input.in']
        if (folder/'completed.json').exists():
            paths += [folder/n for n in ['completed.json','pw.out','scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()]
            paths += list(folder.glob('rank_*.json'))+list(folder.glob('plans_rank*.jsonl'))
        for f in paths:files[f.relative_to(ROOT).as_posix()]=f.read_bytes()
    for f in [Path(__file__),Path(reader.__file__),source/'tests.txt',source/'launch.json']:
        files[f.relative_to(ROOT).as_posix()]=f.read_bytes()
    result=audit(files,observations['worker_terminal'])
    out.mkdir(parents=True)
    data=packed(files).read_bytes()
    with (out/'evidence.zip').open('xb') as f:f.write(data)
    panel.dump(out/'completed.json',result)
    panel.dump(out/'archive_receipt.json',dict(at_utc=panel.now(),sha256=sha(data),members=len(files)+1))
    print(json.dumps(dict(snapshot=str(out),archive_sha256=sha(data),present=result['present_case_receipts'],replayed=result['independently_replayed_cases'],counts=result['within_threshold_counts'])))


if __name__=='__main__':
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--snapshot');g.add_argument('--archive',type=Path);ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.snapshot:snapshot(args.snapshot)
    else:
        assert args.output is not None
        r=from_archive(args.archive)
        with args.output.open('x') as f:json.dump(r,f,indent=2)
        print(json.dumps(dict(replayed=r['independently_replayed_cases'],comparisons=len(r['comparisons']))))
