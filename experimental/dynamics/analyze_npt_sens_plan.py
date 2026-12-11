"""Descriptive comparisons for every sensitivity group in the frozen NPT plan.

Consume complete, already-audited cycles; preserve original sampling flags and
failed jobs. This is a posthoc analysis, not a new convergence acceptance test.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
import numpy as np

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
MD=ROOT/'results/npt_heating_cooling_20261117'
AUDIT=ROOT/'results/npt_full_plan_audit_20261119'
OUT=ROOT/'results/npt_sensitivity_comparisons_20261119'
PREFLIGHT=ROOT/'results/npt_sensitivity_comparison_preflight_20261119.json'
FIELDS=['mean_JT_amplitude_A','mean_rotation_magnitude_degrees','mean_BXB_angle_degrees',
        'mean_Q2_A','mean_Q2_staggered_xy_A','temperature_K_dof3N','volume_A3_per_atom']+[f'{k}_{i}_degrees' for k in ['R','M'] for i in range(3)]
read=lambda p:json.loads(p.read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def actual(receipt):
    p=Path('/proc')/str(receipt['pid'])
    try:
        cmd=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
        s=(p/'stat').read_text().split(') ',1)[1].split()
    except FileNotFoundError:return dict(live=False,reason='missing_handle')
    return dict(live=s[0]!='Z' and cmd==receipt['command'] and int(s[19])==receipt['start_ticks'],
                state=s[0],command=cmd,start_ticks=int(s[19]))


def make_groups(jobs):
    if len({j['key'] for j in jobs})!=len(jobs):raise ValueError('Duplicate planned job')
    base={(j['system'],j['name']):j for j in jobs if j['tier']=='pilot'}
    groups=[]
    for kind in ['velocity_replicates','dwell_check','size_check']:
        selected={}
        for j in jobs:
            if j['tier']==kind:selected.setdefault((j['system'],j['name']),[]).append(j)
        for identity,variants in sorted(selected.items()):
            pilot=base[identity];variants=sorted(variants,key=lambda j:j['velocity_seed']);members=[pilot]+variants
            ignore={'key','tier'}
            if kind=='velocity_replicates':
                ignore.add('velocity_seed')
                if [j['velocity_seed'] for j in members]!=[37,73,109]:raise ValueError('Need all three registered velocity seeds')
            elif kind=='dwell_check':
                if len(variants)!=1:raise ValueError('Exactly one dwell counterpart required')
                ignore.add('stages')
                for a,b in zip(pilot['stages'],variants[0]['stages']):
                    assert {k:v for k,v in a.items() if k not in ['duration_ps','equilibration_ps']}=={k:v for k,v in b.items() if k not in ['duration_ps','equilibration_ps']}
                    assert (a['duration_ps'],a['equilibration_ps'],b['duration_ps'],b['equilibration_ps'])==(5.,2.,10.,4.)
            else:
                if len(variants)!=1:raise ValueError('Exactly one size counterpart required')
                ignore|={'repeat','n_atoms','initial_volume_A3','geometry_reference'}
                v=variants[0];assert v['repeat']==[2*x for x in pilot['repeat']] and v['n_atoms']==8*pilot['n_atoms']
                np.testing.assert_allclose(v['initial_volume_A3'],8*pilot['initial_volume_A3'],rtol=1e-12,atol=1e-9)
                for key in ['b_basis_A']:np.testing.assert_allclose(v['geometry_reference'][key],pilot['geometry_reference'][key],rtol=0,atol=1e-10)
                for key in ['definitions','R_compatible','M_compatible','regular_B_grid','b_symbol','x_symbol']:
                    assert v['geometry_reference'][key]==pilot['geometry_reference'][key]
            assert all(len(j['stages'])==7 for j in members)
            for v in variants:
                if {k:x for k,x in v.items() if k not in ignore}!={k:x for k,x in pilot.items() if k not in ignore}:
                    raise ValueError('Uncontrolled change in sensitivity comparison')
            groups.append(dict(key=kind+'__'+'__'.join(identity),kind=kind,system=identity[0],model=identity[1],jobs=[j['key'] for j in members]))
    return groups


def complete_rows(job,rows):
    selected=[r for r in rows.values() if r['case']['job']==job['key']]
    if not selected:return None
    selected=sorted(selected,key=lambda r:r['case']['stage']['index'])
    if len(selected)!=7 or [r['case']['stage'] for r in selected]!=job['stages']:
        raise ValueError('Partial or duplicate cycle in audited source')
    return selected


def available_mean(v):
    return v.get('available',False) and 'mean' in v and np.isfinite(v['mean'])


def summarize(group,jobs,rows):
    selected={key:complete_rows(jobs[key],rows) for key in group['jobs']}
    if any(v is None for v in selected.values()):raise ValueError('All comparison cycles must be complete')
    counts={key:{k:sum(r[k] for r in values) for k in ['preliminary_passed','all_six_mode_checks','both_passed','production_frames','fully_valid_production_frames']} for key,values in selected.items()}
    stages=[]
    for i in range(7):
        ordered=[selected[k][i] for k in group['jobs']];fields={}
        for field in FIELDS:
            series=[r['statistics'][field] for r in ordered]
            value=dict(all_means_available=all(available_mean(s) for s in series),
                time_condition_by_job={key:bool(v.get('adequate_effective_samples',False)) for key,v in zip(group['jobs'],series)})
            if value['all_means_available']:
                means=np.array([s['mean'] for s in series]);value['means_by_job']=dict(zip(group['jobs'],means.tolist()))
                if group['kind']=='velocity_replicates':
                    value.update(mean_of_three_means=float(means.mean()),sample_SD_of_three_means=float(means.std(ddof=1)),
                        maximum_pairwise_absolute_difference=float(np.ptp(means)))
                else:value.update(variant_minus_pilot=float(means[1]-means[0]))
                if field=='volume_A3_per_atom':
                    assert means[0]>0
                    value['range_percent_of_pilot_mean']=float(100*np.ptp(means)/means[0])
            fields[field]=value
        stages.append(dict(index=i,direction=ordered[0]['case']['stage']['direction'],temperature_K=ordered[0]['case']['stage']['temperature_K'],
            stages_by_job={key:r['case']['stage'] for key,r in zip(group['jobs'],ordered)},fields=fields,
            all_members_both_passed=all(r['both_passed'] for r in ordered)))
    heating_cooling=[]
    for key,values in selected.items():
        temps={r['case']['stage']['temperature_K'] for r in values if r['case']['stage']['direction']=='heating'}&{r['case']['stage']['temperature_K'] for r in values if r['case']['stage']['direction']=='cooling'}
        for t in sorted(temps):
            a,b=[next(r for r in values if r['case']['stage']['temperature_K']==t and r['case']['stage']['direction']==d) for d in ['heating','cooling']]
            diff={f:(b['statistics'][f]['mean']-a['statistics'][f]['mean'] if all(available_mean(r['statistics'][f]) for r in [a,b]) else None) for f in FIELDS}
            heating_cooling.append(dict(job=key,temperature_K=t,cooling_minus_heating=diff))
    return dict(group=group,rows=[r for values in selected.values() for r in values],sampling_counts_by_job=counts,
        stage_comparisons=stages,within_cycle_heating_cooling=heating_cooling,
        scope='Descriptive posthoc comparison using existing audited statistics and original sampling flags. No new pass threshold or p-value. Velocity SD is across three trajectory means, not a confidence interval or training-seed uncertainty. Signed R/M components can cancel between symmetry-related domains. Duration comparisons also change cumulative history and heating/cooling rate; they do not isolate a causal dwell-time effect. Size/seed/time convergence, equilibrium and transition temperature are not established by these summaries.')


def verify(p):
    for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n


def register():
    assert not OUT.exists()
    pre=read(PREFLIGHT);assert pre['exit_code']==0 and 'passed' in pre['stdout']
    for n,h in pre['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h
    audit=read(AUDIT/'protocol.json');assert sha(AUDIT/'carried_rows.json')==audit['carried_rows_sha256']
    groups=make_groups(read(MD/'protocol.json')['jobs'])
    assert collections.Counter(g['kind'] for g in groups)=={'velocity_replicates':33,'dwell_check':15,'size_check':15}
    h=read(AUDIT/'launch.json');proc=Path('/proc')/str(h['pid']);s=(proc/'stat').read_text().split(') ',1)[1].split();h['start_ticks']=int(s[19]);assert actual(h)['live']
    deps=[AUDIT/'protocol.json',AUDIT/'launch.json',AUDIT/'carried_rows.json',MD/'protocol.json',Path(__file__),
          ROOT/'experimental/dynamics/audit_remaining_npt_cycles.py',ROOT/'experimental/dynamics/test_npt_sens_plan.py',PREFLIGHT]
    p=dict(at_utc=now(),groups=groups,expected_groups=63,upstream_auditor=h,
        dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in deps},resources=dict(CPU_workers=1,CPU_threads=1,GPUs=0),
        scope='All sensitivity comparisons explicitly present in the frozen 156-cycle plan: 33 three-velocity groups, 15 duration pairs and 15 size pairs, each across seven registered temperatures/directions and thirteen observables. Do not extrapolate comparison coverage to pilot models with no registered counterpart. Consume complete audited cycles only. No trajectory launch, modification, retry, altered sampling criterion or physical convergence claim.')
    OUT.mkdir();(OUT/'groups').mkdir();dump(OUT/'protocol.json',p);verify(p)
    print(json.dumps(dict(registered=True,groups=len(groups),protocol_sha256=sha(OUT/'protocol.json'))))


def check_rows(rows,jobs):
    for key in {r['case']['job'] for r in rows.values()}:
        for r in complete_rows(jobs[key],rows):
            source=MD/r['case']['relative_folder'];g=ROOT/r['geometry_folder']
            assert sha(source/'completed.json')==r['case']['source_completion_sha256']
            assert sha(source/'manifest.json')==r['case']['source_manifest_sha256']
            assert sha(g/'completed.json')==r['geometry_completion_sha256']
            assert r['numerical_audit_passed'] and r['neighbour_sampled_frames']==r['neighbour_passed_frames']==3
            assert set(r['statistics'])==set(FIELDS)
            assert r['both_passed']==bool(r['preliminary_passed'] and r['all_six_mode_checks'])


def run():
    import fcntl
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(OUT/'protocol.json');verify(p);jobs={j['key']:j for j in read(MD/'protocol.json')['jobs']}
        carried=read(AUDIT/'carried_rows.json');rows={r['case']['relative_folder']:r for r in carried};assert len(rows)==len(carried)
        check_rows(rows,jobs);loaded=set();results={};unavailable={}
        assert not list((OUT/'groups').iterdir()),'Existing comparison results require explicit recovery'
        source_hashes={str((AUDIT/'carried_rows.json').relative_to(ROOT)):sha(AUDIT/'carried_rows.json')}
        while True:
            for folder in sorted((AUDIT/'cycles').iterdir()):
                if folder.name in loaded or not (folder/'archive_receipt.json').exists():continue
                end=read(folder/'completed.json');assert end['parent_protocol_sha256']==sha(AUDIT/'protocol.json')
                receipt=read(folder/'archive_receipt.json');assert sha(folder/'evidence.zip')==receipt['sha256']
                with zipfile.ZipFile(folder/'evidence.zip') as z:
                    m=json.loads(z.read('manifest.json'));name=str((folder/'completed.json').relative_to(ROOT))
                    assert hashlib.sha256(z.read(name)).hexdigest()==m[name]==sha(folder/'completed.json')
                new={r['case']['relative_folder']:r for r in end['rows']};assert len(new)==len(end['rows'])==7 and not set(new)&set(rows)
                check_rows(new,jobs);rows.update(new);loaded.add(folder.name);source_hashes[name]=sha(folder/'completed.json')
            coverage=read(AUDIT/'coverage.json');failed=coverage['terminal_MD_failures']
            for g in p['groups']:
                key=g['key']
                if key in results or key in unavailable:continue
                blocked={j:failed[j] for j in g['jobs'] if j in failed}
                if blocked:
                    for record in blocked.values():assert sha(ROOT/record['path'])==record['sha256']
                    unavailable[key]=dict(group=g,failed_MD_jobs=blocked);dump(OUT/'groups'/(key+'_unavailable.json'),unavailable[key]);continue
                if any(complete_rows(jobs[j],rows) is None for j in g['jobs']):continue
                value=dict(at_utc=now(),**summarize(g,jobs,rows),protocol_sha256=sha(OUT/'protocol.json'))
                path=OUT/'groups'/(key+'.json');dump(path,value);results[key]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path))
            pending=[g['key'] for g in p['groups'] if g['key'] not in results and g['key'] not in unavailable]
            state=dict(at_utc=now(),expected_groups=63,completed_groups=len(results),unavailable_groups=len(unavailable),pending_groups=pending,
                completed_by_kind=dict(collections.Counter(g['kind'] for g in p['groups'] if g['key'] in results)),
                source_audited_stages_loaded=len(rows),groups=results,failures=unavailable)
            dump(OUT/'coverage.json',state)
            if not pending:break
            upstream=actual(p['upstream_auditor'])
            if not upstream['live']:
                # One final ingest after observing an exit handles publication races.
                if any(f.name not in loaded and (f/'archive_receipt.json').exists() for f in (AUDIT/'cycles').iterdir()):continue
                raise RuntimeError('Upstream auditor stopped with pending comparisons')
            dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_complete_comparison_groups',pid=os.getpid(),completed_groups=len(results),pending_groups=len(pending),actual_upstream=upstream))
            time.sleep(30)
        verify(p);dump(OUT/'completed.json',dict(**state,source_hashes=source_hashes,protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope']))
        dump(OUT/'status.json',dict(at_utc=now(),phase='complete_with_unavailable_groups' if unavailable else 'complete',pid=os.getpid()))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run'];env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with (OUT/'worker.log').open('xb') as log:child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    proc=Path('/proc')/str(child.pid);s=(proc/'stat').read_text().split(') ',1)[1].split()
    r=dict(at_utc=now(),pid=child.pid,command=command,start_ticks=int(s[19]));assert actual(r)['live'];dump(OUT/'launch.json',r);print(json.dumps(r))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for key in ['register','launch','run']:g.add_argument('--'+key,action='store_true')
    a=parser.parse_args()
    try:
        if a.register:register()
        elif a.launch:launch()
        else:run()
    except Exception as e:
        if OUT.exists():dump(OUT/'failure.json',dict(at_utc=now(),error=repr(e)))
        raise
