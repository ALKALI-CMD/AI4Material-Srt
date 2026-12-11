"""Audit only the 11 new trajectories in the completed 414-stage snapshot.

Carry forward the frozen 403-stage numerical audit with explicit provenance;
do not overwrite it or claim that later MD stages are covered.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import zipfile

import audit_npt_dtype_aware as original

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
MD=ROOT/'results/npt_heating_cooling_20261117'
OBS=ROOT/'results/npt_observables_20261117'
FROZEN=ROOT/'results/npt_numeric_audit403_20261118/audit_evidence.zip'
OUT=ROOT/'results/npt_snapshot414_numeric_extension_20261118'
read=lambda p:json.loads(p.read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def dump(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def frozen():
    with zipfile.ZipFile(FROZEN) as archive:
        name='results/npt_heating_cooling_20261117/independent_trajectory_dtype_audit.json'
        data=archive.read(name);manifest=json.loads(archive.read('manifest.json'))
        assert hashlib.sha256(data).hexdigest()==manifest[name]
        return json.loads(data)


def register():
    old=frozen();assert old['stages_audited']==old['passed']==403 and not old['failures']
    snapshot=read(OBS/'snapshot.json');state=read(OBS/'status.json')
    assert state['phase']=='snapshot_complete' and state['stages']==len(snapshot['analyzed_stages'])==414
    handle=Path('/proc')/str(state['pid'])
    assert not handle.exists() or not (handle/'cmdline').read_bytes(), 'Analyzer still active'
    md=read(MD/'protocol.json');assert sha(MD/'protocol.json')==old['protocol_sha256']
    assert sha(ROOT/'experimental/dynamics/audit_npt_dtype_aware.py')==old['script_sha256']
    assert sha(ROOT/'experimental/dynamics/npt_stress_arithmetic.py')==old['stress_arithmetic_sha256']
    carried={(r['job'],r['stage']):r for r in old['results']};jobs={j['key']:j for j in md['jobs']}
    cases=[];seen=set()
    for entry in snapshot['analyzed_stages']:
        key=(entry['job'],entry['stage']);assert key not in seen;seen.add(key)
        job=jobs[key[0]];stage=next(s for s in job['stages'] if s['index']==key[1])
        name=f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
        source=MD/key[0]/name;geometry=OBS/key[0]/name
        digest=sha(source/'completed.json');done=read(geometry/'completed.json')
        assert done['source_completion_sha256']==digest and done['source_manifest_sha256']==sha(source/'manifest.json')
        if key in carried:assert carried[key]['source_completion_sha256']==digest
        cases.append(dict(job=key[0],stage=stage,relative_folder=str(source.relative_to(MD)),
            source_completion_sha256=digest,source_manifest_sha256=sha(source/'manifest.json'),
            geometry_completion_sha256=sha(geometry/'completed.json'),reuse_numeric_audit=key in carried))
    assert set(carried).issubset(seen) and sum(not c['reuse_numeric_audit'] for c in cases)==11
    OUT.mkdir(exist_ok=False)
    (OUT/'analysis_snapshot.json').write_bytes((OBS/'snapshot.json').read_bytes())
    sources=[Path(__file__).name,'audit_npt_dtype_aware.py','npt_stress_arithmetic.py']
    p=dict(at_utc=now(),cases=cases,source_sha256={n:sha(ROOT/'experimental/.original'/n) for n in sources},
        frozen_numeric_archive_sha256=sha(FROZEN),MD_protocol_sha256=sha(MD/'protocol.json'),
        analysis_snapshot_sha256=sha(OUT/'analysis_snapshot.json'),
        reused_numeric_cases=403,new_numeric_cases=11,total_selected_cases=414,
        scope='The completed 414-stage geometry snapshot only. Reuse 403 frozen numerical audits after identity/manifest verification; apply the unchanged numerical auditor to 11 new stages, including temperature-boundary continuity. No overwrite of the original numeric audit. Later trajectories, equilibrium and physical accuracy are outside this result.')
    dump(OUT/'protocol.json',p);print(json.dumps(dict(registered=True,new_stages=11,total=414,protocol_sha256=sha(OUT/'protocol.json'))))


def verify(p):
    assert sha(FROZEN)==p['frozen_numeric_archive_sha256']
    assert sha(MD/'protocol.json')==p['MD_protocol_sha256']
    assert sha(OUT/'analysis_snapshot.json')==p['analysis_snapshot_sha256']
    for name,digest in p['source_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    for case in p['cases']:
        folder=MD/case['relative_folder']
        assert sha(folder/'completed.json')==case['source_completion_sha256']
        assert sha(folder/'manifest.json')==case['source_manifest_sha256']
        assert sha(OBS/case['relative_folder']/'completed.json')==case['geometry_completion_sha256']


def run():
    p=read(OUT/'protocol.json');verify(p);old=frozen();jobs={j['key']:j for j in read(MD/'protocol.json')['jobs']}
    results={(r['job'],r['stage']):r for r in old['results']};fresh=[];failures=[]
    for case in p['cases']:
        if case['reuse_numeric_audit']:continue
        dump(OUT/'status.json',dict(phase='audit',pid=os.getpid(),at_utc=now(),done=len(fresh)+len(failures),total=11,case=case['relative_folder']))
        job=jobs[case['job']];stage=case['stage'];previous=None
        if stage['index']>0:
            prior=next(s for s in job['stages'] if s['index']==stage['index']-1)
            previous=MD/job['key']/f"stage_{prior['index']:02d}_{prior['direction']}_{prior['temperature_K']}K"
        try:
            result=original.audit_stage(MD/case['relative_folder'],job,stage,read(MD/'protocol.json')['settings'],previous)
            assert result['passed'];results[(case['job'],stage['index'])]=result;fresh.append(result)
        except Exception as exc:failures.append(dict(job=case['job'],stage=stage['index'],error=repr(exc)))
    verify(p)
    combined=dict(checked_at_utc=now(),stages_audited=len(results),passed=len(results),newly_audited=len(fresh),
        carried_forward=403,carried_forward_checked_at_utc=old['checked_at_utc'],failures=failures,
        all_selected_stages_passed=len(results)==414 and not failures,results=list(results.values()),
        new_results=fresh,protocol_sha256=p['MD_protocol_sha256'],extension_protocol_sha256=sha(OUT/'protocol.json'),
        script_sha256=sha(Path(__file__)),stress_arithmetic_sha256=old['stress_arithmetic_sha256'],
        scope=p['scope'])
    dump(OUT/'completed.json',combined)
    dump(OUT/'status.json',dict(phase='complete',at_utc=now(),passed=combined['all_selected_stages_passed']))
    files=[OUT/'protocol.json',OUT/'analysis_snapshot.json',OUT/'launch.json',OUT/'completed.json',FROZEN]
    files+=[ROOT/'experimental/.original'/n for n in p['source_sha256']]
    for c in p['cases']:
        if not c['reuse_numeric_audit']:files += [MD/c['relative_folder']/n for n in ['completed.json','manifest.json']]
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as archive:
        manifest={}
        for f in files:
            name=str(f.relative_to(ROOT));archive.write(f,name);manifest[name]=sha(f)
        archive.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'audit_evidence.zip'),files=len(manifest)))
    if failures:raise RuntimeError('Preserved new numerical failures; no automatic rerun')


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']:group.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
