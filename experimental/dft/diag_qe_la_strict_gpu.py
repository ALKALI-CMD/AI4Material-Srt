"""Two strict La GPU SCFs against three already completed CPU references.

Reuses native-low, native-repeat and fixed-FFTW-low CPU outputs. All ten pair
comparisons retain the original limits, including known native CPU failures.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import itertools
import json
import os
import re
import subprocess
import sys
import time
import zipfile
import numpy as np
import diagnose_qe_eigenfloor_panel_20261119 as common
import validate_qe_io_strict_atomic_20261118 as native
import audit_qe_first_tight_scf as xml_audit
from audit_qe_initializer_pair_20261118 import parse_magnetic_traces

ROOT=common.ROOT
OUT=ROOT/'results/qe_la_strict_gpu_20261119'
BUILD=ROOT/'.physics-packages/qe_gpu_build_20261118_v2'
PREFLIGHT=ROOT/'results/qe_la_strict_gpu_preflight_20261119.json'
KEYS=['CPU_native_low','CPU_native_repeat','CPU_FFTW_low','GPU_0','GPU_1']
read,sha,dump,now,actual=common.read,common.sha,common.dump,common.now,common.actual


def comparisons(values):
    if not set(values)<=set(KEYS):raise ValueError('Unexpected case')
    fields={'energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa','hubbard_3d_moment_muB','total_magnetization_muB'}
    for v in values.values():
        if set(v)!=fields or np.asarray(v['forces_eV_per_A']).shape!=(10,3) or np.asarray(v['stress_tension_positive_GPa']).shape!=(3,3) or np.asarray(v['hubbard_3d_moment_muB']).shape!=(2,):raise ValueError('Invalid prediction')
        common.independent.compare(v,v)
    result=[]
    for left,right in itertools.combinations(KEYS,2):
        if left not in values or right not in values:result.append(dict(left=left,right=right,available=False,passed=False))
        else:result.append(dict(left=left,right=right,available=True,**common.independent.compare(values[left],values[right])))
    return result


def decode(folder,gpu):
    case=dict(system='LaMnO3',mode='low',folder=str(folder.relative_to(ROOT)))
    original=native.decode(case);raw=(folder/'pw.out').read_text()
    assert ('GPU acceleration is ACTIVE.' in raw)==gpu
    assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw)==[('114','atomic wfcs')]
    prediction,solver=xml_audit.decode_xml(folder/'scratch/reference.save/data-file-schema.xml')
    magnetic=parse_magnetic_traces(raw)
    assert solver['scf_error_Ry']<=1e-18
    for k,v in prediction.items():np.testing.assert_array_equal(v,original['prediction'][k])
    for k,v in magnetic.items():np.testing.assert_array_equal(v,original['magnetic_audit'][k])
    return dict(prediction=dict(prediction,**magnetic),solver=solver,
        geometry_and_XML_text_ASE_check=original['independent_XML_text_ASE_EFS_agreement'],
        eigenvalue_warning_messages=len(re.findall(r'eigenvalues not converged',raw)))


def verify(p):
    for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    assert sha(Path(p['binary']['path']))==p['binary']['sha256']
    for c in p['cases']:assert sha(ROOT/c['folder']/'input.in')==c['input_sha256']


def register():
    assert not OUT.exists();pre=read(PREFLIGHT)
    assert pre['exit_code']==0 and 'passed' in pre['stdout'] and len(pre['reference_replay'])==3
    for n,h in pre['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h
    old=read(native.OUT/'protocol.json');native.verify(old)
    build=read(BUILD/'completed.json');assert build['compiled'] and sha(Path(build['executable']))==build['executable_sha256']
    assert sha(BUILD/'runtime_environment.json')==build['runtime_environment_sha256']
    references={};deps=[Path(__file__),PREFLIGHT,ROOT/'experimental/dft/test_qe_la_strict_gpu.py',native.OUT/'protocol.json',BUILD/'completed.json',BUILD/'runtime_environment.json']
    deps += [ROOT/'experimental/.original'/n for n in set(old['sources_sha256'])|set(pre['sources_sha256'])]
    for row in pre['reference_replay']:
        rp=ROOT/row['receipt'];assert sha(rp)==row['receipt_sha256'];e=read(rp)
        assert e['exit_code']==0 and e['passed_decode'];f=ROOT/e['case']['folder']
        for n,h in e['artifacts_sha256'].items():assert sha(f/n)==h;deps.append(f/n)
        deps.append(rp);references[row['name']]=dict(folder=str(f.relative_to(ROOT)),receipt=str(rp.relative_to(ROOT)))
    assert set(references)==set(KEYS[:3])
    templates=[(ROOT/v['folder']/'input.in').read_text() for v in references.values()]
    assert len({common.normalized(v) for v in templates})==1
    info=common.gpu_info();assert info['uuid']=='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b'
    OUT.mkdir();cases=[]
    for rep in [0,1]:
        f=OUT/('GPU_'+str(rep));f.mkdir()
        for n in ['scratch','tmp','cache']:(f/n).mkdir()
        text=common.make_input(templates[0],f)
        assert native.make_input('LaMnO3','low',f)[2]==text
        (f/'input.in').write_text(text);cases.append(dict(name=f.name,folder=str(f.relative_to(ROOT)),input_sha256=sha(f/'input.in')))
    p=dict(at_utc=now(),cases=cases,references=references,
        dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(deps)},
        binary=dict(path=build['executable'],sha256=build['executable_sha256']),absolute_limit=1e-7,
        comparisons=[dict(left=l,right=r) for l,r in itertools.combinations(KEYS,2)],
        resources=dict(GPU=0,GPUs_per_SCF=1,simultaneous_SCFs=1,OMP_NUM_THREADS=1,minimum_free_GPU_MiB=60000,gpu_uuid=info['uuid'],driver_version=info['driver_version']),
        controls='Two fresh GPU repeats; reuse three CPU outputs with identical physical and numerical input except outdir. La10 PBE+U3.5 A-AFM, 65/780 Ry, k2, atomic wavefunctions, SCF 1e-18 Ry, mixing0.05 and 600 steps. Original unpatched GPU binary retains eigenvalue floor1e-13. No additional CPU SCF.',
        scope='Strict La device/runtime diagnosis. The three CPU references include known native-repeat failures and a fixed-FFTW run; compiler/device/FFT differences remain explicit. All ten pair comparisons use the original 1e-7 limit. No aggregate production approval, changed Hamiltonian, threshold relaxation or automatic retry. Other DFT and NPT jobs continue.')
    dump(OUT/'protocol.json',p);verify(p);print(json.dumps(dict(registered=True,new_GPU_SCFs=2,new_CPU_SCFs=0,comparisons=10,protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    import fcntl
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(OUT/'protocol.json');verify(p);values={};failures={};files=[OUT/'protocol.json',OUT/'launch.json',Path(__file__),PREFLIGHT]
        for k,v in p['references'].items():
            f=ROOT/v['folder'];values[k]=decode(f,False)['prediction'];files.append(ROOT/v['receipt'])
            files += [f/n for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml']]
        env=dict(os.environ,**read(BUILD/'runtime_environment.json'))
        env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        env.pop('LD_PRELOAD',None);env.pop('ATOMLENS_QE_EIGEN_FLOOR',None)
        for c in p['cases']:
            f=ROOT/c['folder'];assert not (f/'pw.out').exists()
            while True:
                info=common.gpu_info();assert info['uuid']==p['resources']['gpu_uuid'] and info['driver_version']==p['resources']['driver_version']
                big=common.large_MD_live()
                if info['free_MiB']>=60000 and big is None:break
                dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_GPU_memory',pid=os.getpid(),GPU=info,large_MD_pid=big));time.sleep(30)
            verify(p);env.update(TMPDIR=str(f/'tmp'),XDG_CACHE_HOME=str(f/'cache'),CUDA_CACHE_PATH=str(f/'cache/cuda'))
            cmd=[p['binary']['path'],'-in',str(f/'input.in')];start=time.time()
            dump(OUT/'status.json',dict(at_utc=now(),phase='SCF',pid=os.getpid(),case=c['name']))
            with (f/'pw.out').open('xb') as log:
                child=subprocess.Popen(cmd,cwd=f,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                h=dict(at_utc=now(),pid=child.pid,command=cmd,worker_pid=os.getpid());h['start_ticks']=actual(h).get('start_ticks');dump(f/'process.json',h);code=child.wait()
            e=dict(at_utc=now(),case=c,exit_code=code,elapsed_seconds=time.time()-start,artifacts_sha256={n:sha(f/n) for n in ['input.in','pw.out','process.json','scratch/reference.save/data-file-schema.xml'] if (f/n).exists()})
            try:
                assert code==0;d=decode(f,True);e.update(passed_decode=True,decoded=d);values[c['name']]=d['prediction']
            except Exception as error:e.update(passed_decode=False,error=repr(error));failures[c['name']]=dict(exit_code=code,error=repr(error))
            dump(f/'completed.json',e);files.append(f/'completed.json');files += [f/n for n in e['artifacts_sha256']]
        verify(p);result=dict(at_utc=now(),panel_completed=True,validated_new_GPU_cases=len(values)-3,failures=failures,comparisons=comparisons(values),protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
        dump(OUT/'completed.json',result);files.append(OUT/'completed.json')
        with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
            manifest={}
            for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));manifest[n]=sha(f);z.write(f,n)
            z.writestr('manifest.json',json.dumps(manifest,indent=2))
        dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest)+1))
        dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    cmd=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:c=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    h=dict(at_utc=now(),pid=c.pid,command=cmd);s=actual(h);assert s['live'];h['start_ticks']=s['start_ticks'];dump(OUT/'launch.json',h);print(json.dumps(h))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for n in ['register','launch','run']:g.add_argument('--'+n,action='store_true')
    a=parser.parse_args()
    try:
        if a.register:register()
        elif a.launch:launch()
        else:run()
    except Exception as error:
        if OUT.exists():dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)))
        raise
