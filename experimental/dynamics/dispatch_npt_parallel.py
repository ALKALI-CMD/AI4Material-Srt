"""Versioned scheduling-only handoff; two small workers, exclusive large cells."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import dispatch_npt_remaining as base

ROOT=base.ROOT
OUT=ROOT/'results/npt_parallel_dispatch_20261118'
OLD=ROOT/base.OUT_REL
MD=ROOT/base.MD_REL
read,dump,sha,now=base.read,base.dump,base.sha,base.now
CHILDREN={}


def state(receipt,proc_root=Path('/proc')):
    result=base.process_state(receipt,proc_root)
    if result['live'] and 'start_ticks' in receipt:
        try:
            ticks=int((proc_root/str(receipt['pid'])/'stat').read_text().rsplit(') ',1)[1].split()[19])
            result['start_ticks']=ticks
            result['live']=ticks==receipt['start_ticks']
        except FileNotFoundError:
            result.update(live=False,reason='handle_missing')
    return result


def identify(receipt):
    assert base.process_state(receipt)['live']
    stat=(Path('/proc')/str(receipt['pid'])/'stat').read_text().rsplit(') ',1)[1].split()
    return dict(receipt,start_ticks=int(stat[19]))


def admission(pending,active,free_mib):
    """Do not skip the queue; a large-cell group is an exclusive barrier."""
    if not pending or len(active)>=2:
        return None
    candidate=pending[0]
    if candidate['tier']=='size_check':
        return candidate if not active and free_mib>=68000 else None
    if any(g['tier']=='size_check' for g in active):
        return None
    threshold=50000 if active else 18000
    return candidate if free_mib>=threshold else None


def verify(p):
    for name,digest in p['source_sha256'].items():
        assert sha(ROOT/name)==digest,name
    base.verify_sources(read(OLD/'protocol.json'))


def register():
    assert not OUT.exists()
    original=read(OLD/'protocol.json');base.verify_sources(original)
    status=read(OLD/'status.json')
    assert status['phase']=='running_registered_tier'
    dispatcher=identify(dict(pid=status['pid'],command=[str(ROOT/'.venv-gpu/bin/python'),'experimental/dynamics/dispatch_npt_remaining.py','--resume']))
    prior={}
    for path in (OLD/'workers').glob('*.json'):
        receipt=read(path);key=receipt['tier']+'__'+receipt['system']
        prior[key]=identify(receipt) if base.process_state(receipt)['live'] else receipt
    assert set(prior)=={'velocity_replicates__SrMnO3'}
    assert state(prior['velocity_replicates__SrMnO3'])['live']
    assert len(original['groups'])==8 and sum(len(g['job_keys']) for g in original['groups'])==91
    md=read(MD/'protocol.json');jobs={j['key']:j for j in md['jobs']}
    for group in original['groups']:
        expected=(1280 if group['system']=='CsPbI3_black' else 2560) if group['tier']=='size_check' else (160 if group['system']=='CsPbI3_black' else 320)
        assert all(jobs[k]['n_atoms']==expected for k in group['job_keys'])
        if group['key'] not in prior:
            assert not any((MD/k).exists() for k in group['job_keys'])
    deps=[base.dependency_state(d) for d in original['dependencies']]
    assert all(not d['live'] and d['completed'] for d in deps)
    test=subprocess.run([sys.executable,str(Path(__file__).with_name('test_dispatch_npt_parallel_20261118.py'))],cwd=ROOT,capture_output=True,text=True)
    test.check_returncode()
    OUT.mkdir();(OUT/'workers').mkdir()
    dump(OUT/'tests.json',dict(at_utc=now(),returncode=test.returncode,stdout=test.stdout,stderr=test.stderr))
    files=[Path(__file__),Path(__file__).with_name('test_dispatch_npt_parallel_20261118.py'),
           Path(__file__).with_name('dispatch_npt_remaining.py'),OLD/'protocol.json',MD/'protocol.json',OUT/'tests.json']
    p=dict(at_utc=now(),groups=original['groups'],old_dispatcher=dispatcher,adopted_workers=prior,
        dependency_observations=deps,source_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        resources=dict(GPU_id=0,GPUs_per_worker=1,maximum_small_workers=2,threads_per_worker=2,
            second_small_worker_minimum_free_MiB=50000,first_small_worker_minimum_free_MiB=18000,
            exclusive_large_worker_minimum_free_MiB=68000),
        scope='Scheduling-only replacement for the eight registered remaining groups (91 cycles, 637 stages). Adopt the current Sr worker without interrupting it. Two small groups (320 atoms for Sr/La, 160 for Cs) may run concurrently on GPU 0; each large group (2560 for Sr/La, 1280 for Cs) runs alone. The second-worker memory gate is conservative admission control, not a proof of all future peak allocations. No new scientific cases, changed weights, seeds, durations, sizes, arithmetic, validation limits or automatic retries. All original cycle failures remain terminal evidence.',
        handoff='Verify exact PID, command and start tick of the old dispatcher, send SIGTERM only to that parent, prove adopted child still live, then start this coordinator. Original dispatcher code and protocol remain frozen. Do not restart the superseded dispatcher while this coordinator owns the remaining groups.')
    dump(OUT/'protocol.json',p);verify(p)
    print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'),adopted_workers=prior)))


def handoff():
    p=read(OUT/'protocol.json');verify(p)
    assert not (OUT/'handoff.json').exists() and not (OUT/'launch.json').exists()
    assert state(p['old_dispatcher'])['live']
    assert all(state(r)['live'] for r in p['adopted_workers'].values())
    dump(OUT/'handoff_intent.json',dict(at_utc=now(),target=p['old_dispatcher'],signal='SIGTERM',children_preserved=list(p['adopted_workers'])))
    os.kill(p['old_dispatcher']['pid'],signal.SIGTERM)
    deadline=time.monotonic()+10
    while state(p['old_dispatcher'])['live'] and time.monotonic()<deadline:
        time.sleep(.1)
    assert not state(p['old_dispatcher'])['live']
    children={key:state(r) for key,r in p['adopted_workers'].items()}
    assert all(s['live'] for s in children.values())
    dump(OUT/'handoff.json',dict(at_utc=now(),old_dispatcher=state(p['old_dispatcher']),adopted_workers=children,protocol_sha256=sha(OUT/'protocol.json')))
    print(json.dumps(dict(handoff_complete=True,adopted_workers=children)))


def launch():
    p=read(OUT/'protocol.json');verify(p)
    assert (OUT/'handoff.json').exists() and not state(p['old_dispatcher'])['live']
    assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as stream:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=identify(dict(pid=child.pid,command=command,at_utc=now()))
    dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


def launch_group(group,p):
    assert not any((MD/key).exists() for key in group['job_keys'])
    command=[str(ROOT/'.venv-gpu/bin/python'),'experimental/dynamics/npt_thermal_cycle.py','--resume','--tier',group['tier'],'--system',group['system']]
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit() and base.process_state(dict(pid=int(proc.name),command=command))['live']:
            raise RuntimeError('Untracked worker already live: '+group['key'])
    verify(p)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
    with (OUT/'workers'/(group['key']+'.log')).open('xb') as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=identify(dict(pid=child.pid,command=command,tier=group['tier'],system=group['system'],at_utc=now(),cuda_visible_devices='0'))
    CHILDREN[group['key']]=child
    dump(OUT/'workers'/(group['key']+'.json'),receipt)
    dump(MD/('parallel_dispatch_launch__'+group['key']+'.json'),dict(workers=[receipt],protocol_sha256=sha(MD/'protocol.json'),dispatch_protocol_sha256=sha(OUT/'protocol.json')))
    return receipt


def run():
    p=read(OUT/'protocol.json');verify(p)
    assert (OUT/'handoff.json').exists() and not state(p['old_dispatcher'])['live']
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipts=dict(p['adopted_workers'])
        for file in (OUT/'workers').glob('*.json'):
            if file.name.endswith('_exit.json'):continue
            r=read(file);key=r['tier']+'__'+r['system'];assert key not in receipts;receipts[key]=r
        completed={}
        while len(completed)<len(p['groups']):
            verify(p)
            assert not state(p['old_dispatcher'])['live']
            active=[];observed={}
            for group in p['groups']:
                key=group['key']
                if key not in receipts or key in completed:continue
                observed[key]=state(receipts[key])
                if observed[key]['live']:active.append(group)
                else:
                    if key in CHILDREN:
                        code=CHILDREN[key].wait()
                        dump(OUT/'workers'/(key+'_exit.json'),dict(at_utc=now(),pid=receipts[key]['pid'],exit_code=code))
                        if code!=0:raise RuntimeError('Worker exited nonzero; preserve outputs: '+key)
                    finish=MD/(key+'_completed.json')
                    if not finish.exists():raise RuntimeError('Worker ended without tier completion; no restart: '+key)
                    completed[key]=base.verify_tier(ROOT,group['tier'],group['system'])
            pending=[g for g in p['groups'] if g['key'] not in receipts]
            free=float(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            candidate=admission(pending,active,free)
            if candidate is not None:
                receipts[candidate['key']]=launch_group(candidate,p)
                observed[candidate['key']]=state(receipts[candidate['key']]);active.append(candidate)
            dump(OUT/'status.json',dict(at_utc=now(),phase='running',pid=os.getpid(),active=[g['key'] for g in active],
                 actual=observed,completed=list(completed),not_started=[g['key'] for g in p['groups'] if g['key'] not in receipts],free_GPU_MiB_before_admission=free))
            dump(OUT/'terminal_tiers.json',dict(at_utc=now(),results=completed))
            if len(completed)<len(p['groups']):time.sleep(20)
        verify(p)
        dump(OUT/'completed.json',dict(at_utc=now(),cycles=sum(v['cycles'] for v in completed.values()),
             failed_cycles=sum(len(v['failed_cycles']) for v in completed.values()),results=completed,protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope']))
        dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','handoff','launch','run']:g.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.handoff:handoff()
    elif args.launch:launch()
    else:
        try:run()
        except Exception as error:dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)));raise
