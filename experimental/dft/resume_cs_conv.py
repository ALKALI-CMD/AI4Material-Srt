"""Continue the verified 86400-second Cs stop in a new, fully copied directory.

The original ten-case Cs matrix is retained: nine completed results are
replayed, and only the stopped electronic calculation is resumed. All parent
failures remain untouched. No grid, relaxation, or phonon job is launched.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
PARENT=ROOT/'results/qe_distortion_convergence_continuation_20261117'
OUT=ROOT/'results/qe_Cs_convergence_restart_20261119'
SYSTEM='CsPbI3_black'
KEY='cut2_k4__coupled6'
OLD_HANDLES={4117771:3591895698,4064299:3584680718,4080282:3585749095,4084917:3586328023}
READ=lambda p:json.loads(p.read_text())
NOW=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def dump(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def live(pid,start):
    try:
        p=Path(f'/proc/{pid}');s=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(live=int(s[19])==start and s[0]!='Z',start_ticks=int(s[19]),state=s[0],
                    command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())
    except FileNotFoundError:return dict(live=False,reason='missing_handle')


def clean_stop(receipt,raw,any_live,restart_scf,restart_k):
    if any_live:raise ValueError('An original calculation or dependent worker is still live')
    if receipt['exit_code']!=0 or receipt['passed']:
        raise ValueError('Expected a clean, incomplete original attempt')
    if 'Maximum CPU time exceeded' not in raw or 'JOB DONE.' not in raw:
        raise ValueError('Not a documented clean time-limit stop')
    if not restart_scf or not restart_k:
        raise ValueError('Full SCF and k-point restart markers are required')


def normalized_input(text):
    return [line for line in text.splitlines() if not re.match(r'\s*(outdir|restart_mode)\s*=',line)]


def resumed_input(text,source,dest):
    outdir=re.search(r"(?m)^\s*outdir\s*=\s*'([^']+)'",text)
    if outdir is None or outdir.group(1)!=str(source/'scratch'):
        raise ValueError('Unexpected checkpoint directory in input')
    if len(re.findall(r'(?m)^\s*outdir\s*=',text))!=1 or text.count(str(source/'scratch'))!=1:
        raise ValueError('Ambiguous checkpoint directory')
    new=text.replace(str(source/'scratch'),str(dest/'scratch'))
    new,count=re.subn(r"(?m)^(\s*restart_mode\s*=\s*)'(?:from_scratch|restart)'",r"\1'restart'",new)
    if count!=1 or normalized_input(new)!=normalized_input(text):
        raise ValueError('Unexpected physical input change')
    if not re.search(r'(?m)^\s*max_seconds\s*=\s*86400\s*$',new):
        raise ValueError('Keep the original per-attempt time budget')
    return new


def libraries():
    sys.path.insert(0,str(ROOT/'experimental/.imports'))
    import qe_distortion_convergence as core
    import continue_qe_distortion_convergence as old
    return core,old


def verify_parent(p):
    core,_=libraries()
    for name,h in p['scripts_sha256'].items():
        if digest(ROOT/'experimental/.original'/name)!=h:raise ValueError('Registered source changed: '+name)
    if digest(core.QE/'bin/pw.x')!=p['qe_binary_sha256']:raise ValueError('QE binary changed')
    if digest(core.PSEUDO/'prepared_manifest.json')!=p['source_hashes']['pseudopotentials']:
        raise ValueError('Pseudopotential manifest changed')
    for name,filename in [('path_protocol','protocol.json'),('path_structures','structures.json')]:
        if digest(core.PATHS/filename)!=p['source_hashes'][name]:
            raise ValueError('Original distortion paths changed: '+name)
    for row in READ(core.PSEUDO/'prepared_manifest.json')['selected']['PBE'].values():
        if digest(ROOT/row['path'])!=row['sha256']:raise ValueError('Pseudopotential changed')


def copy_checkpoint(source,dest):
    files=sorted(p for p in source.rglob('*') if p.is_file())
    if any(p.is_symlink() for p in source.rglob('*')):raise ValueError('Unexpected checkpoint symlink')
    required=['reference.wfc1','reference.restart_scf','reference.restart_k','reference.save/data-file-schema.xml','reference.save/charge-density.hdf5']
    if not all((source/name).is_file() for name in required):raise ValueError('Incomplete electronic state')
    size=sum(p.stat().st_size for p in files)
    if shutil.disk_usage(OUT).free < size+10*1024**3:raise ValueError('Insufficient space for an independent checkpoint copy')
    records={}
    for original in files:
        name=str(original.relative_to(source));target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
        before=original.stat();h=hashlib.sha256();written=0;last=0
        with original.open('rb') as src,target.open('xb') as dst:
            for chunk in iter(lambda:src.read(4*1024*1024),b''):
                dst.write(chunk);h.update(chunk);written+=len(chunk)
                if time.monotonic()-last>10:
                    dump(OUT/'status.json',dict(phase='copying_checkpoint',pid=os.getpid(),at_utc=NOW(),file=name,bytes_written=written,bytes_total=before.st_size))
                    last=time.monotonic()
        after=original.stat()
        if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
            raise ValueError('Source checkpoint changed during copy')
        if written!=before.st_size or digest(target)!=h.hexdigest():raise ValueError('Checkpoint copy differs')
        records[name]=dict(bytes=written,sha256=h.hexdigest())
    return records


def register():
    parent=READ(PARENT/'protocol.json');verify_parent(parent)
    original=PARENT/SYSTEM/KEY;receipt=READ(original/'completed.json');raw=(original/'pw.out').read_text()
    states={str(pid):live(pid,start) for pid,start in OLD_HANDLES.items()}
    clean_stop(receipt,raw,any(s['live'] for s in states.values()),
               (original/'scratch/reference.restart_scf').exists(),(original/'scratch/reference.restart_k').exists())
    if digest(original/'pw.out')!=receipt['output_sha256']:raise ValueError('Original output changed')
    job=next(j for j in parent['jobs'][SYSTEM] if j['key']==KEY)
    if digest(original/'input.in')!=job['input_sha256'] or receipt['input_sha256']!=job['input_sha256']:
        raise ValueError('Original input changed')
    OUT.mkdir(exist_ok=False)
    dump(OUT/'preparation_process.json',dict(pid=os.getpid(),start_ticks=int(Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]),at_utc=NOW()))
    dump(OUT/'original_stop.json',dict(at_utc=NOW(),states=states,completion=receipt,
        completion_sha256=digest(original/'completed.json'),output_sha256=digest(original/'pw.out'),
        original_status_sha256=digest(PARENT/SYSTEM/'status.json'),
        stop_in_kpoint=int(re.search(r'Calculation stopped in k-point loop, point #\s*(\d+)',raw).group(1)),
        completed_iteration=int(re.search(r'Calculation stopped in scf loop at iteration #\s*(\d+)',raw).group(1))))
    core,old=libraries();p=copy.deepcopy(parent);p['jobs']={SYSTEM:copy.deepcopy(parent['jobs'][SYSTEM])}
    p['scripts_sha256'][Path(__file__).name]=digest(__file__)
    p['recovery']=dict(registered_at_utc=NOW(),parent_protocol_sha256=digest(PARENT/'protocol.json'),
        material=SYSTEM,case=KEY,original_stop_sha256=digest(OUT/'original_stop.json'),
        action='One clean time-limit continuation; all ten Cs cases retained. Sr and La continue in the original project directories.',
        physical_inputs_and_thresholds_unchanged=True,parallelization_unchanged=True,
        resources=dict(MPI_ranks=1,OMP_threads=8,GPUs=0),maximum_seconds_per_attempt=86400,
        downstream='Original Cs grid and relaxation workers stopped. Their continuation needs a separately recorded dependency update after this full convergence matrix is accepted.')
    for j in p['jobs'][SYSTEM]:
        source=PARENT/SYSTEM/j['key'];target=OUT/SYSTEM/j['key'];target.mkdir(parents=True)
        if digest(source/'input.in')!=j['input_sha256']:raise ValueError('Registered input changed')
        original_result=READ(source/'completed.json')
        if j['key']==KEY:
            (target/'input.in').write_text(resumed_input((source/'input.in').read_text(),source,target))
            records=copy_checkpoint(source/'scratch',target/'scratch')
            dump(target/'restart_copy.json',dict(source=str((source/'scratch').relative_to(ROOT)),files=records,
                                                bytes=sum(r['bytes'] for r in records.values()),original_output_sha256=receipt['output_sha256']))
            j.update(input_sha256=digest(target/'input.in'),restart_copy_sha256=digest(target/'restart_copy.json'),action='continue_clean_time_limit_stop')
            j['input_data']['control'].update(outdir=str(target/'scratch'),restart_mode='restart')
        else:
            if not original_result['passed'] or digest(ROOT/original_result['output_path'])!=original_result['output_sha256']:
                raise ValueError('Previously converged result failed or changed')
            replay=old.decode(ROOT/original_result['output_path'],j,SYSTEM)
            if not replay['magnetic_audit']['passed']:raise ValueError('Original spin audit failed')
            (target/'input.in').write_bytes((source/'input.in').read_bytes())
            result=dict(original_result,**replay);result.update(reused=True,parent_completion_sha256=digest(source/'completed.json'))
            dump(target/'completed.json',result);j['action']='reuse_independently_replayed_result'
    verify_parent(p)
    dump(OUT/'protocol.json',p)
    dump(OUT/'status.json',dict(phase='registered',at_utc=NOW(),reused_cases=9,restarted_cases=1,protocol_sha256=digest(OUT/'protocol.json')))
    print(json.dumps(dict(registered=True,protocol_sha256=digest(OUT/'protocol.json'),cases=10,reused=9)),flush=True)


def run():
    import fcntl
    import resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=READ(OUT/'protocol.json');verify_parent(p)
        if digest(PARENT/'protocol.json')!=p['recovery']['parent_protocol_sha256']:raise ValueError('Parent registration changed')
        if any(live(pid,start)['live'] for pid,start in OLD_HANDLES.items()):raise ValueError('An original handle returned')
        core,old=libraries();j=next(j for j in p['jobs'][SYSTEM] if j['key']==KEY);folder=OUT/SYSTEM/KEY
        if digest(folder/'input.in')!=j['input_sha256'] or digest(folder/'restart_copy.json')!=j['restart_copy_sha256']:
            raise ValueError('Continuation input or copy manifest changed')
        for name,item in READ(folder/'restart_copy.json')['files'].items():
            if digest(folder/'scratch'/name)!=item['sha256']:raise ValueError('Copied checkpoint changed before launch')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'))
        for name in ['tmp','cache']:(folder/name).mkdir(exist_ok=True)
        start=time.monotonic();argv=[str(core.QE/'bin/pw.x'),'-in',str(folder/'input.in')]
        with (folder/'pw.out').open('xb') as log:
            proc=subprocess.Popen(argv,cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            stat=Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()
            dump(folder/'process.json',dict(pid=proc.pid,start_ticks=int(stat[19]),command=argv,worker_pid=os.getpid(),at_utc=NOW()))
            dump(OUT/'status.json',dict(phase='SCF',pid=os.getpid(),child_pid=proc.pid,case=KEY,at_utc=NOW()))
            code=proc.wait()
        result=dict(exit_code=code,seconds=time.monotonic()-start,output_path=str((folder/'pw.out').relative_to(ROOT)),
                    output_sha256=digest(folder/'pw.out'),input_sha256=j['input_sha256'],reused=False)
        try:
            if code!=0:raise ValueError(f'QE returned {code}')
            result.update(old.decode(folder/'pw.out',j,SYSTEM));result['passed']=True
        except Exception as error:result.update(passed=False,error=repr(error))
        dump(folder/'completed.json',result)
        if not result['passed'] or not result['magnetic_audit']['passed']:
            dump(OUT/'status.json',dict(phase='needs_diagnosis',case=KEY,at_utc=NOW()));return
        results={j['key']:READ(OUT/SYSTEM/j['key']/'completed.json') for j in p['jobs'][SYSTEM]}
        verify_parent(p)
        for row in results.values():
            if digest(ROOT/row['output_path'])!=row['output_sha256'] or not row['passed']:raise ValueError('Completed matrix changed')
        core.OUT=OUT
        summary=core.summarize(SYSTEM,p,results)
        dump(OUT/SYSTEM/'completed.json',summary)
        dump(OUT/'completed.json',dict(at_utc=NOW(),material=SYSTEM,cases=10,
             protocol_sha256=digest(OUT/'protocol.json'),material_summary_sha256=digest(OUT/SYSTEM/'completed.json'),
             numerically_converged=summary['numerically_converged'],production_authorized=False))
        dump(OUT/'status.json',dict(phase='complete',at_utc=NOW(),numerically_converged=summary['numerically_converged']))


def launch():
    if (OUT/'launch.json').exists():raise FileExistsError('Continuation already launched; inspect the actual process')
    p=READ(OUT/'protocol.json');verify_parent(p)
    argv=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        proc=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    stat=Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()
    receipt=dict(pid=proc.pid,start_ticks=int(stat[19]),command=argv,at_utc=NOW(),protocol_sha256=digest(OUT/'protocol.json'))
    dump(OUT/'launch.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']:group.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    try:
        if args.register:register()
        elif args.launch:launch()
        else:run()
    except Exception as exc:
        if OUT.exists():dump(OUT/('preparation_failure.json' if args.register else 'failure.json'),dict(at_utc=NOW(),error=repr(exc)))
        raise
