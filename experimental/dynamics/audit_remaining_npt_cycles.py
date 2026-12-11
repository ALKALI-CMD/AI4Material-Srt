"""Audit the full frozen NPT plan as complete cycles become available.

One CPU worker, unchanged existing numerical/geometry/statistical auditors.
Carry the verified 455-stage population plus the seven new Sr seed73 stages.
Never advance, retry, or change a trajectory. Partial audit outputs are retained.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
import numpy as np
import analyze_npt_heating_cooling as geometry
import audit_npt_geometry403_20261118 as statistics
import audit_npt_dtype_aware as numeric
import audit_npt_spatial440_20261118 as spatial
import audit_periodic_neighbours_20261118 as neighbours
import analyze_npt_first_velocity_pair_20261118 as identity

ROOT,MD=identity.ROOT,identity.MD
OUT=ROOT/'results/npt_full_plan_audit_20261119'
INITIAL=ROOT/'results/npt_initial_batch455_audit_20261118'
INITIAL_SUMMARY=ROOT/'results/npt_initial_batch455_summary_20261118'
EXTENSION=ROOT/'results/npt_initial455_spatial_neighbour_extension_20261118'
PAIR=ROOT/'results/npt_first_velocity_geometry_20261118'
OLD_SPATIAL=spatial.OUT
OLD_NEIGHBOURS=neighbours.OUT
OLD_GEOMETRY=geometry.OUT
DISPATCH=ROOT/'results/npt_parallel_dispatch_20261118'
PREFLIGHT=ROOT/'results/npt_full_plan_audit_preflight_v2_20261119.json'
read,dump,sha,now=identity.read,identity.dump,identity.sha,identity.now
native_spatial_dump=spatial.dump
ARCHIVES={
    OLD_SPATIAL/'audit_evidence.zip':'3e294d3365e6fb49ef04abd9dc3f318626c8dd033b39372bf1b1b09bd9e4501d',
    OLD_NEIGHBOURS/'audit_evidence.zip':'4b8187e5321592b1746d5ec03ebae70346cf95baf4145359a6244f320481cb90',
    EXTENSION/'incremental_evidence.zip':'a3b575112abfcd0d47f18b95e46ef73cc3ae61ee1298eecc8493f66e0242e837',
    identity.OUT/'evidence.zip':'11586b1659782f81939d6b11202724a83713cb6db55daa1ca8c0747ec912381c',
    PAIR/'evidence.zip':'cb1176ccca7b9d124a8a8aef84c5f534f65c4ec4d65bcc3e5c6f443f33fa2664',
}


def keyset(job):return {job['key']+'/'+identity.stage_name(s) for s in job['stages']}


def remaining_jobs(jobs,rows):
    expected=set().union(*(keyset(j) for j in jobs));actual=set(rows)
    if not actual<=expected:raise ValueError('Audited stage outside frozen MD population')
    remaining=[]
    for job in jobs:
        overlap=keyset(job)&actual
        if overlap and overlap!=keyset(job):raise ValueError('Only complete cycles may enter the coverage ledger')
        if not overlap:remaining.append(job)
    return remaining


def merge(rows,addition):
    for row in addition:
        key=row['case']['relative_folder']
        if key in rows:raise ValueError('Duplicate stage in coverage ledger: '+key)
        rows[key]=row


def audit_rows(folder):
    result={}
    for f in sorted((folder/'cases').glob('*/audit.json')):
        row=read(f);key=row['case']['relative_folder'];assert key not in result;result[key]=row
    return result


def canonical(case,temporal,space,neighbour,job,geometry_folder,origin):
    folder=MD/case['relative_folder'];g=geometry_folder/case['relative_folder'];saved=read(g/'completed.json')
    assert sha(folder/'completed.json')==case['source_completion_sha256']==saved['source_completion_sha256']
    assert sha(folder/'manifest.json')==case['source_manifest_sha256']==saved['source_manifest_sha256']
    for name,h in saved['artifact_sha256'].items():assert sha(g/name)==h
    for row in [space,neighbour]:
        assert row['passed']
        for field in ['job','system','stage','relative_folder','source_completion_sha256','source_manifest_sha256']:
            assert row['case'][field]==case[field]
        assert row['case']['geometry_completion_sha256']==sha(g/'completed.json')
    gh=temporal.get('geometry_completion_sha256',temporal.get('source_geometry_completion_sha256'))
    assert gh==sha(g/'completed.json')
    assert temporal['preliminary_passed']==saved['preliminary_sampling_checks_passed']
    assert temporal['checks']==saved['checks'] and set(temporal['statistics'])==set(saved['series'])
    for key,value in temporal['statistics'].items():statistics.verify_statistics(value,saved['series'][key])
    assert temporal['all_six_mode_checks']==all(saved['series'][key].get('adequate_effective_samples',False) for key in statistics.MODES)
    assert len(neighbour['frames'])==3 and all(f['passed'] for f in neighbour['frames'])
    assert len(space['spatial'])==4 and all(v['passed'] for v in space['spatial'].values())
    return dict(case={k:case[k] for k in ['job','system','stage','relative_folder','source_completion_sha256','source_manifest_sha256']},
        tier=job['tier'],model=job['name'],velocity_seed=job['velocity_seed'],repeat=job['repeat'],n_atoms=job['n_atoms'],
        geometry_completion_sha256=sha(g/'completed.json'),geometry_folder=str(g.relative_to(ROOT)),
        numerical_audit_passed=True,preliminary_passed=temporal['preliminary_passed'],
        all_six_mode_checks=temporal['all_six_mode_checks'],
        both_passed=bool(temporal['preliminary_passed'] and temporal['all_six_mode_checks']),
        production_frames=temporal['production_frames'],fully_valid_production_frames=temporal['fully_valid_production_frames'],
        statistics=temporal['statistics'],checks=temporal['checks'],
        spatial={k:v['recomputed'] for k,v in space['spatial'].items()},
        neighbour_sampled_frames=len(neighbour['frames']),neighbour_passed_frames=sum(f['passed'] for f in neighbour['frames']),
        origin=origin)


def load_carried(jobs):
    jobmap={j['key']:j for j in jobs};rows={}
    assert read(INITIAL/'completed.json')['all_selected_numerical_checks_passed']
    cases=read(INITIAL/'protocol.json')['cases'];assert len(cases)==455
    time_rows={r['relative_folder']:r for r in read(INITIAL_SUMMARY/'summary.json')['cases']}
    ss=audit_rows(OLD_SPATIAL);nn=audit_rows(OLD_NEIGHBOURS)
    ss.update(audit_rows(EXTENSION/'spatial'));nn.update(audit_rows(EXTENSION/'neighbours'))
    assert len(ss)==len(nn)==len(time_rows)==455
    for c in cases:
        k=c['relative_folder'];merge(rows,[canonical(c,time_rows[k],ss[k],nn[k],jobmap[c['job']],OLD_GEOMETRY,'initial455')])
    ps=audit_rows(PAIR/'spatial');pn=audit_rows(PAIR/'neighbours')
    numeric_rows=read(identity.OUT/'completed.json')['rows']
    assert len(numeric_rows)==14 and all(r['numeric_audit']['passed'] for r in numeric_rows)
    new=0
    for t in read(PAIR/'statistics/completed.json')['rows']:
        c=t['case'];k=c['relative_folder']
        if k in rows:
            assert rows[k]['case']['source_completion_sha256']==c['source_completion_sha256']
            continue
        assert jobmap[c['job']]['velocity_seed']==73 and jobmap[c['job']]['system']=='SrMnO3'
        merge(rows,[canonical(c,t,ps[k],pn[k],jobmap[c['job']],PAIR/'geometry','Sr_first_velocity_pair')]);new+=1
    assert new==7 and len(rows)==462
    remaining_jobs(jobs,rows)
    return rows


def verify(p):
    for name,h in p['dependencies_sha256'].items():assert sha(ROOT/name)==h, name
    assert sha(OUT/'carried_rows.json')==p['carried_rows_sha256']


def register():
    assert not OUT.exists()
    preflight=read(PREFLIGHT);assert preflight['exit_code']==0 and '4 passed' in preflight['stdout']
    for name,h in preflight['source_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==h
    md=read(MD/'protocol.json');jobs=md['jobs']
    assert len(jobs)==156 and sum(len(j['stages']) for j in jobs)==1092
    assert set(j['system'] for j in jobs)=={'SrMnO3','LaMnO3','CsPbI3_black'}
    handle=read(DISPATCH/'launch.json');assert identity.live(handle)
    for name,h in md['scripts_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==h
    for name,h in md['source_sha256'].items():assert sha(ROOT/name)==h
    for module,base in [(spatial,OLD_SPATIAL),(neighbours,OLD_NEIGHBOURS)]:module.verify(read(base/'protocol.json'))
    # The fixed summary is itself already tied to the audited initial population.
    deps=[MD/'protocol.json',DISPATCH/'protocol.json',DISPATCH/'launch.json',
        INITIAL/'protocol.json',INITIAL/'completed.json',INITIAL_SUMMARY/'summary.json',
        OLD_GEOMETRY/'protocol.json',OLD_SPATIAL/'protocol.json',OLD_NEIGHBOURS/'protocol.json',
        EXTENSION/'protocol.json',EXTENSION/'completed.json',PAIR/'protocol.json',PAIR/'completed.json',
        PAIR/'statistics/completed.json',identity.OUT/'protocol.json',identity.OUT/'completed.json',
        Path(__file__),ROOT/'experimental/dynamics/test_audit_remaining_npt_cycles.py',PREFLIGHT]
    deps += [Path(m.__file__) for m in [geometry,statistics,numeric,spatial,neighbours,identity,neighbours.geometry]]
    deps += [ROOT/'experimental/dynamics/npt_stress_arithmetic.py',ROOT/'experimental/dynamics/npt_thermal_cycle.py']
    for archive,h in ARCHIVES.items():
        assert sha(archive)==h;deps.append(archive)
    carried=load_carried(jobs);pending=remaining_jobs(jobs,carried);assert len(pending)==90
    OUT.mkdir();(OUT/'cycles').mkdir();dump(OUT/'carried_rows.json',list(carried.values()))
    result=dict(at_utc=now(),expected_cycles=156,expected_stages=1092,carried_cycles=66,carried_stages=462,
        pending_cycles=90,pending_stages=630,MD_dispatch_handle=handle,
        dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(deps)},
        carried_rows_sha256=sha(OUT/'carried_rows.json'),
        resources=dict(CPU_workers=1,OMP_NUM_THREADS=1,GPUs=0),
        policy='Process complete MD cycles only, in frozen job order among ready cycles. Numerically validate all committed raw chunks, calculate geometry using the unchanged method, independently check 13 time series and 4 spatial fields per stage, and sample first/middle/last production frames with the independent neighbour auditor. No trajectory launch, retry, overwrite, model change or threshold adjustment.',
        failure_policy='MD failed cycles remain terminal failures with hashes and retained outputs; no fabricated stage coverage. A partially written or failed audit stops for diagnosis. A missing actual MD dispatcher with unfinished cycles stops; observation latency is not treated as job termination.',
        scope='Full original 156-cycle, three-material NPT plan including all registered models, velocity seeds, dwell and size checks. Audit pass means numerical/method consistency, not equilibrium, physical phase or convergence. Stage and frame counts are not independent-sample counts. Orientation/Q2 use the same geometry library; independent neighbours cover three selected production frames per stage.')
    dump(OUT/'protocol.json',result);verify(result)
    print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'),carried_stages=462,pending_stages=630)))


def complete_cycle(job):
    base=MD/job['key'];end=read(base/'completed.json')
    assert end['job_key']==job['key'] and end['protocol_sha256']==sha(MD/'protocol.json')
    expected={str((base/identity.stage_name(s)/'completed.json').relative_to(ROOT)) for s in job['stages']}
    assert {r['path'] for r in end['stages']}==expected and len(end['stages'])==len(expected)
    for r in end['stages']:assert sha(ROOT/r['path'])==r['sha256']


def process_cycle(job,md,p):
    verify(p);complete_cycle(job)
    base=OUT/'cycles'/job['key'];assert not base.exists(), 'Partial audit retained: '+str(base)
    base.mkdir()
    for name in ['geometry','statistics','spatial','neighbours','numeric']:(base/name).mkdir()
    for name in ['statistics','spatial','neighbours']:(base/name/'cases').mkdir()
    cases=[]
    for stage in job['stages']:
        rel=job['key']+'/'+identity.stage_name(stage);source=MD/rel
        cases.append(dict(job=job['key'],system=job['system'],stage=stage,relative_folder=rel,
            source_completion_sha256=sha(source/'completed.json'),source_manifest_sha256=sha(source/'manifest.json')))
    dump(base/'protocol.json',dict(at_utc=now(),cases=cases,parent_protocol_sha256=sha(OUT/'protocol.json'),job=job))
    geometry.OUT=base/'geometry';statistics.OUT=base/'statistics';statistics.OBS=geometry.OUT
    previous=None;stats_rows=[]
    for index,c in enumerate(cases):
        source=MD/c['relative_folder']
        dump(OUT/'status.json',dict(at_utc=now(),phase='cycle_audit',pid=os.getpid(),job=job['key'],stage=index,total_stages=len(cases)))
        numeric_row=numeric.audit_stage(source,job,c['stage'],md['settings'],previous);assert numeric_row['passed']
        dump(base/'numeric'/f'{index:03d}.json',numeric_row)
        assert geometry.analyze_stage(job,c['stage']) is not None
        c['geometry_completion_sha256']=sha(geometry.OUT/c['relative_folder']/'completed.json')
        stats_rows.append(statistics.audit_stage(c,job,index));previous=source
    for module,label,old in [(spatial,'spatial',OLD_SPATIAL),(neighbours,'neighbours',OLD_NEIGHBOURS)]:
        selected=cases
        if label=='neighbours':
            selected=[]
            for c in cases:
                with np.load(geometry.OUT/c['relative_folder']/'geometry_arrays.npz',allow_pickle=False) as z:times=z['time_ps'].copy()
                production=np.flatnonzero(times>c['stage']['equilibration_ps'])
                indices=production[np.linspace(0,len(production)-1,3).round().astype(int)];assert len(set(indices))==3
                selected.append(dict(c,frame_indices=indices.tolist(),frame_times_ps=times[indices].tolist()))
        cp=dict(read(old/'protocol.json'),cases=selected,at_utc=now(),scope=p['scope'])
        cp['dependencies_sha256']=dict(cp['dependencies_sha256'],**{str(OUT.relative_to(ROOT)/'protocol.json'):sha(OUT/'protocol.json'),str((base/'protocol.json').relative_to(ROOT)):sha(base/'protocol.json')})
        if label=='neighbours':cp.update(stages=len(cases),frames=3*len(cases))
        module.OUT=base/label;module.OBS=geometry.OUT
        dump(module.OUT/'protocol.json',cp);dump(module.OUT/'launch.json',read(OUT/'launch.json'))
        if label=='spatial':
            def progress(path,value):
                if value.get('phase')=='spatial_audit':value=dict(value,total=len(cases))
                native_spatial_dump(path,value)
            spatial.dump=progress
        module.run()
    ss=audit_rows(base/'spatial');nn=audit_rows(base/'neighbours')
    rows=[canonical(c,t,ss[c['relative_folder']],nn[c['relative_folder']],job,geometry.OUT,str(base.relative_to(ROOT))) for c,t in zip(cases,stats_rows)]
    verify(p);complete_cycle(job)
    result=dict(at_utc=now(),job_key=job['key'],stages=len(rows),rows=rows,parent_protocol_sha256=sha(OUT/'protocol.json'),cycle_completion_sha256=sha(MD/job['key']/'completed.json'))
    dump(base/'completed.json',result)
    files=[f for f in base.rglob('*') if f.is_file() and f.name not in ['status.json','worker.log']]
    files+=[MD/job['key']/'completed.json']+[MD/c['relative_folder']/n for c in cases for n in ['completed.json','manifest.json']]
    with zipfile.ZipFile(base/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):name=str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(base/'archive_receipt.json',dict(sha256=sha(base/'evidence.zip'),files=len(manifest)))
    return rows


def coverage(jobs,rows,failures):
    pending=remaining_jobs(jobs,rows);groups={}
    for r in rows.values():
        key=r['case']['system']+' / '+r['tier'];group=groups.setdefault(key,dict(stages=0,preliminary_passed=0,all_six_mode_checks=0,both_passed=0,production_frames=0,fully_valid_production_frames=0))
        group['stages']+=1
        for field in ['preliminary_passed','all_six_mode_checks','both_passed','production_frames','fully_valid_production_frames']:group[field]+=r[field]
    value=dict(at_utc=now(),expected_stages=sum(len(j['stages']) for j in jobs),audited_stages=len(rows),audited_cycles=len(jobs)-len(pending),
        pending_cycles=[j['key'] for j in pending if j['key'] not in failures],terminal_MD_failures=failures,groups=groups,
        spatial_observables=4*len(rows),temporal_series=13*len(rows),neighbour_sampled_frames=sum(r['neighbour_sampled_frames'] for r in rows.values()))
    dump(OUT/'coverage.json',value);return value


def run():
    import fcntl
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(OUT/'protocol.json');verify(p);md=read(MD/'protocol.json');jobs=md['jobs']
        rows={};merge(rows,read(OUT/'carried_rows.json'));failures={}
        assert not any((OUT/'cycles').iterdir()), 'Existing audit cycles require explicit receipt-based recovery'
        while True:
            progress=False
            for job in remaining_jobs(jobs,rows):
                if job['key'] in failures:continue
                base=MD/job['key'];failed=base/'failed.json';done=base/'completed.json'
                if failed.exists():
                    assert not done.exists();failures[job['key']]=dict(path=str(failed.relative_to(ROOT)),sha256=sha(failed),record=read(failed));progress=True;continue
                if not done.exists():continue
                merge(rows,process_cycle(job,md,p));coverage(jobs,rows,failures);progress=True
            state=coverage(jobs,rows,failures)
            if not state['pending_cycles']:break
            if not identity.live(p['MD_dispatch_handle']):
                # Recheck the source completion files after observing dispatcher exit.
                if any((MD/key/'completed.json').exists() or (MD/key/'failed.json').exists() for key in state['pending_cycles']):continue
                raise RuntimeError('Actual MD dispatcher stopped with pending unaudited cycles')
            dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_complete_MD_cycles',pid=os.getpid(),audited_stages=len(rows),pending_cycles=len(state['pending_cycles']),actual_MD_dispatch=p['MD_dispatch_handle']))
            if not progress:time.sleep(30)
        verify(p);dump(OUT/'all_rows.json',list(rows.values()))
        dump(OUT/'completed.json',dict(at_utc=now(),**{k:v for k,v in state.items() if k!='at_utc'},all_rows_sha256=sha(OUT/'all_rows.json'),protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope']))
        dump(OUT/'status.json',dict(at_utc=now(),phase='complete_with_MD_failures' if failures else 'complete',pid=os.getpid(),audited_stages=len(rows)))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with (OUT/'worker.log').open('xb') as f:child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(at_utc=now(),pid=child.pid,command=command);dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']:g.add_argument('--'+name,action='store_true')
    a=parser.parse_args()
    if a.register:register()
    elif a.launch:launch()
    else:
        try:run()
        except Exception as error:dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)));raise
