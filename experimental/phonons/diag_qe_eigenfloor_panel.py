"""Twelve bounded Sr SCFs: three diagonalization floors, two devices, two repeats.

Uses isolated diagnostic builds only. Retains all failures and original absolute
comparison limits. No automatic production adoption or physical accuracy claim.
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
import re
import subprocess
import sys
import time
import zipfile
import numpy as np
import audit_qe_force_column_panel_20261119 as independent

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BUILD=ROOT/'.physics-packages/qe_eigenfloor_diagnostic_20261119'
OUT=ROOT/'results/qe_eigenfloor_panel_20261119'
REF=ROOT/'results/qe_tight18_20261118'
PREFLIGHT=ROOT/'results/qe_eigenfloor_panel_preflight_20261119.json'
FLOORS=['1e-13','1e-14','1e-15'];DEVICES=['CPU','GPU']
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
actual=independent.actual
dump=independent.dump


def case_specs():
    return [dict(name=f'{device}_{floor}_r{rep}',device=device,floor_Ry=float(floor),floor_option=None if floor=='1e-13' and rep==0 else floor,repeat=rep)
            for device in DEVICES for floor in FLOORS for rep in [0,1]]


def make_input(template,folder):
    updated,n=re.subn(r"(?m)^(\s*outdir\s*=\s*)'[^']+'",lambda m:m.group(1)+"'"+str(folder/'scratch')+"'",template)
    if n!=1:raise ValueError('Exactly one scratch directory required')
    return updated


def normalized(text):
    return re.sub(r"(?m)^\s*outdir\s*=.*$",'',text)


def comparison_specs():
    rows=[]
    for device in DEVICES:
        for floor in FLOORS:rows.append(('repeat',f'{device}_{floor}_r0',f'{device}_{floor}_r1'))
    for floor in FLOORS:
        for rep in [0,1]:rows.append(('cross_device',f'CPU_{floor}_r{rep}',f'GPU_{floor}_r{rep}'))
    for device in DEVICES:
        for left,right in zip(FLOORS[:-1],FLOORS[1:]):
            for rep in [0,1]:rows.append(('adjacent_floor',f'{device}_{left}_r{rep}',f'{device}_{right}_r{rep}'))
        for rep in [0,1]:rows.append(('legacy_default',f'legacy_{device}',f'{device}_1e-13_r{rep}'))
    return rows


def reductions(values):
    allowed={c['name'] for c in case_specs()}|{'legacy_CPU','legacy_GPU'}
    if not set(values)<=allowed:raise ValueError('Unexpected result')
    fields={'energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa','hubbard_3d_moment_muB','total_magnetization_muB'}
    for v in values.values():
        if set(v)!=fields or np.asarray(v['forces_eV_per_A']).shape!=(10,3) or np.asarray(v['stress_tension_positive_GPa']).shape!=(3,3) or np.asarray(v['hubbard_3d_moment_muB']).shape!=(2,):raise ValueError('Incomplete prediction')
        independent.compare(v,v)
    rows=[]
    for kind,left,right in comparison_specs():
        if left not in values or right not in values:rows.append(dict(kind=kind,left=left,right=right,available=False,passed=False,reason='At least one case did not yield a validated prediction'))
        else:rows.append(dict(kind=kind,left=left,right=right,available=True,**independent.compare(values[left],values[right])))
    return rows


def verify(p):
    for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    for b in p['binaries'].values():assert sha(Path(b['path']))==b['sha256']
    for c in p['cases']:assert sha(ROOT/c['folder']/'input.in')==c['input_sha256']


def gpu_info():
    cmd=['nvidia-smi','--query-gpu=index,uuid,driver_version,memory.free','--format=csv,noheader,nounits']
    rows=[v.split(', ') for v in subprocess.check_output(cmd,text=True).strip().splitlines()]
    row=next(v for v in rows if v[0]=='0')
    return dict(index=0,uuid=row[1],driver_version=row[2],free_MiB=float(row[3]))


def register():
    assert not OUT.exists();end=read(BUILD/'completed.json');assert end['compiled'] and not end['numerical_validation']
    assert sha(BUILD/'protocol.json')==end['protocol_sha256']
    assert sha(BUILD/'diagnostic_source_sha256.json')==end['source_manifest_sha256'] and sha(BUILD/'eigenfloor.patch')==end['patch_sha256']
    for n,h in read(BUILD/'diagnostic_source_sha256.json').items():assert sha(BUILD/'source/q-e-qe-7.5'/n)==h,n
    pre=read(PREFLIGHT);assert pre['exit_code']==0 and 'passed' in pre['stdout'] and pre['reference_replay_passed']
    for n,h in pre['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h
    old=read(REF/'protocol.json');assert old['absolute_comparison_limit']==1e-7
    references={};deps=[Path(__file__),ROOT/'experimental/phonons/test_qe_eigenfloor_panel.py',ROOT/'experimental/phonons/audit_qe_force_column_panel.py',PREFLIGHT,REF/'protocol.json',REF/'completed.json']
    deps += [BUILD/n for n in ['protocol.json','completed.json','diagnostic_source_sha256.json','source_symlinks.json','eigenfloor.patch','build_environment.json','CPU_compiled.json','GPU_compiled.json','build_CPU/CMakeCache.txt','build_GPU/CMakeCache.txt']]
    for device in DEVICES:
        f=REF/(device+'_atomic_1e-18');r=read(f/'completed.json');assert r['passed_decode'] and r['exit_code']==0
        for n,h in r['artifacts_sha256'].items():assert sha(f/n)==h;deps.append(f/n)
        deps.append(f/'completed.json');references[device]=str(f.relative_to(ROOT))
    assert normalized((ROOT/references['CPU']/'input.in').read_text())==normalized((ROOT/references['GPU']/'input.in').read_text())
    info=gpu_info();assert info['uuid']=='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b'
    OUT.mkdir();cases=[]
    for c in case_specs():
        f=OUT/c['name'];f.mkdir()
        for n in ['scratch','tmp','cache']:(f/n).mkdir()
        text=make_input((ROOT/references[c['device']]/'input.in').read_text(),f)
        assert normalized(text)==normalized((ROOT/references['CPU']/'input.in').read_text())
        (f/'input.in').write_text(text);cases.append(dict(c,folder=str(f.relative_to(ROOT)),input_sha256=sha(f/'input.in')))
    p=dict(at_utc=now(),cases=cases,references=references,binaries=end['binaries'],dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(deps)},
        comparison_pairs=[dict(kind=k,left=l,right=r) for k,l,r in comparison_specs()],absolute_EFS_and_printed_moment_limit=1e-7,
        resources=dict(CPU_workers=1,GPU_workers=1,GPUs_per_worker=1,OMP_NUM_THREADS_per_SCF=1,minimum_free_GPU_MiB=60000,gpu_uuid=info['uuid'],driver_version=info['driver_version']),
        unchanged='Same Sr10 PBEsol+U3 G-AFM fixture, k2, 65/780 Ry, atomic initial wavefunctions, 1e-18 Ry SCF threshold, mixing0.05, 600 iterations and max_seconds86400. Each case starts from scratch. Only output directory and controlled eigenvalue floor differ within each device build.',
        interpretation='Three floors x two devices x two repeats. Six repeat, six cross-device, eight adjacent-floor and four legacy-default comparisons; unavailable or nonconverged cases cannot pass. CPU legacy-default comparisons also change compiler and FFT implementation, so they are not isolated floor effects. Unset-vs-explicit 1e-13 checks the default selector. Individual 1e-7 decisions are numerical diagnostics, not exact-error bounds or a new aggregate production gate.',
        scope='Twelve bounded diagnostic SCFs, no new training, Hamiltonian changes, relaxed acceptance, automatic retry or production adoption. Tighter diagonalization may fail. GPU cases wait for free memory and never launch while an actual NPT size-check worker is present. Original DFT/MD and FFTW panels continue independently.')
    dump(OUT/'protocol.json',p);verify(p);print(json.dumps(dict(registered=True,cases=12,comparisons=24,protocol_sha256=sha(OUT/'protocol.json'))))


def large_MD_live():
    # Read actual commands: a stale status file is not evidence of a running MD.
    for q in Path('/proc').iterdir():
        if not q.name.isdigit():continue
        try:cmd=[v.decode() for v in (q/'cmdline').read_bytes().split(b'\0') if v]
        except (FileNotFoundError,PermissionError):continue
        if any(v.endswith('/npt_heating_cooling.py') or v=='experimental/dynamics/npt_thermal_cycle.py' for v in cmd) and '--tier' in cmd:
            if cmd[cmd.index('--tier')+1]=='size_check':return int(q.name)
    return None


def run(device):
    import fcntl
    with (OUT/(device+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(OUT/'protocol.json');verify(p)
        env=dict(os.environ,**read(BUILD/'build_environment.json'));env.update(CUDA_VISIBLE_DEVICES='0' if device=='GPU' else '',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        env.pop('LD_PRELOAD',None);env.pop('ATOMLENS_QE_EIGEN_FLOOR',None);receipts={}
        for c in [c for c in p['cases'] if c['device']==device]:
            f=ROOT/c['folder'];assert not (f/'pw.out').exists()
            if device=='GPU':
                while True:
                    info=gpu_info();assert info['uuid']==p['resources']['gpu_uuid'] and info['driver_version']==p['resources']['driver_version']
                    busy=large_MD_live()
                    if info['free_MiB']>=p['resources']['minimum_free_GPU_MiB'] and busy is None:break
                    dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='waiting_for_GPU_memory',pid=os.getpid(),GPU=info,actual_large_MD_pid=busy));time.sleep(30)
            case_env=dict(env,TMPDIR=str(f/'tmp'),XDG_CACHE_HOME=str(f/'cache'),CUDA_CACHE_PATH=str(f/'cache/cuda'))
            if c['floor_option'] is not None:case_env['ATOMLENS_QE_EIGEN_FLOOR']=c['floor_option']
            command=[p['binaries'][device]['path'],'-in',str(f/'input.in')];verify(p);start=time.time()
            dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='SCF',pid=os.getpid(),case=c['name']))
            with (f/'pw.out').open('xb') as log:
                child=subprocess.Popen(command,cwd=f,env=case_env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                h=dict(at_utc=now(),pid=child.pid,worker_pid=os.getpid(),command=command,floor_option=c['floor_option'],CUDA_VISIBLE_DEVICES=case_env['CUDA_VISIBLE_DEVICES']);st=actual(h);h['start_ticks']=st.get('start_ticks');dump(f/'process.json',h);code=child.wait()
            result=dict(at_utc=now(),case=c,exit_code=code,elapsed_seconds=time.time()-start,artifacts_sha256={n:sha(f/n) for n in ['input.in','pw.out','process.json','scratch/reference.save/data-file-schema.xml'] if (f/n).exists()})
            try:
                assert code==0
                raw=(f/'pw.out').read_text();logged=re.findall(r'ATOMLENS EXPERIMENTAL eigenvalue floor:\s*([0-9.Ee+\-]+)\s+Ry',raw)
                assert len(logged)==1 and float(logged[0])==c['floor_Ry']
                result.update(passed_decode=True,decoded=independent.decode(f,device),printed_floor_Ry=float(logged[0]),unconverged_band_warnings=len(re.findall(r'eigenvalues not converged',raw)))
            except Exception as error:result.update(passed_decode=False,error=repr(error))
            dump(f/'completed.json',result);receipts[c['name']]=sha(f/'completed.json')
        verify(p);dump(OUT/(device+'_completed.json'),dict(at_utc=now(),cases=receipts,protocol_sha256=sha(OUT/'protocol.json')))
        dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='complete',pid=os.getpid()))


def collect():
    p=read(OUT/'protocol.json');verify(p);workers=read(OUT/'launch.json')['workers']
    while True:
        states={d:actual(h) for d,h in workers.items()}
        for d,st in states.items():
            if not st['live'] and not (OUT/(d+'_completed.json')).exists():raise RuntimeError(d+' worker stopped without completion')
        if not any(st['live'] for st in states.values()):break
        dump(OUT/'status.json',dict(at_utc=now(),phase='collecting',pid=os.getpid(),actual=states));time.sleep(30)
    values={};failures={};files=[OUT/'protocol.json',OUT/'launch.json',Path(__file__),ROOT/'experimental/phonons/test_qe_eigenfloor_panel.py',ROOT/'experimental/phonons/audit_qe_force_column_panel.py',PREFLIGHT]
    for device in DEVICES:
        f=ROOT/p['references'][device];values['legacy_'+device]=independent.decode(f,device)['prediction'];files += [f/n for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml','completed.json']]
        finish=read(OUT/(device+'_completed.json'));assert finish['protocol_sha256']==sha(OUT/'protocol.json');files.append(OUT/(device+'_completed.json'))
        for c in [c for c in p['cases'] if c['device']==device]:
            f=ROOT/c['folder'];rp=f/'completed.json';assert sha(rp)==finish['cases'][c['name']];r=read(rp);assert r['case']==c;files.append(rp)
            for n,h in r['artifacts_sha256'].items():assert sha(f/n)==h;files.append(f/n)
            if r['passed_decode']:values[c['name']]=r['decoded']['prediction']
            else:failures[c['name']]=dict(exit_code=r['exit_code'],error=r['error'])
    comparisons=reductions(values);verify(p)
    result=dict(at_utc=now(),panel_completed=True,expected_new_cases=12,validated_new_cases=len(values)-2,failures=failures,comparisons=comparisons,protocol_sha256=sha(OUT/'protocol.json'),interpretation=p['interpretation'],scope=p['scope'])
    dump(OUT/'completed.json',result);files.append(OUT/'completed.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest)+1))
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid(),validated_new_cases=len(values)-2))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists();workers={}
    for d in DEVICES:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--run',d]
        with (OUT/(d+'_worker.log')).open('xb') as log:c=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        h=dict(at_utc=now(),pid=c.pid,command=cmd);st=actual(h);assert st['live'];h['start_ticks']=st['start_ticks'];workers[d]=h
    dump(OUT/'launch.json',dict(at_utc=now(),workers=workers))
    cmd=[sys.executable,str(Path(__file__).resolve()),'--collect']
    with (OUT/'collector.log').open('xb') as log:c=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    h=dict(at_utc=now(),pid=c.pid,command=cmd);st=actual(h);assert st['live'];h['start_ticks']=st['start_ticks'];dump(OUT/'collector_launch.json',h);print(json.dumps(dict(workers=workers,collector=h)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--register',action='store_true');g.add_argument('--launch',action='store_true');g.add_argument('--run',choices=DEVICES);g.add_argument('--collect',action='store_true');a=parser.parse_args()
    try:
        if a.register:register()
        elif a.launch:launch()
        elif a.run:run(a.run)
        else:collect()
    except Exception as error:
        if OUT.exists():dump(OUT/((a.run+'_failure.json') if a.run else 'failure.json'),dict(at_utc=now(),error=repr(error)))
        raise
