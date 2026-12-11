"""Queued Cs5 CPU/GPU strict-SCF repeats, with no extra simultaneous SCF slot.

CPU waits for the existing force-column CPU worker; GPU waits for the La GPU
worker. Four new SCFs retain all six pair comparisons and all failures.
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
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import diagnose_qe_eigenfloor_panel_20261119 as common

ROOT=common.ROOT
OUT=ROOT/'results/qe_cs_strict_pair_20261119_v2'
BUILD=ROOT/'.physics-packages/qe_gpu_build_20261118_v2'
PREFLIGHT=ROOT/'results/qe_cs_strict_pair_preflight_20261119_v2.json'
KEYS=['CPU_0','CPU_1','GPU_0','GPU_1']
read,sha,dump,now,actual=common.read,common.sha,common.dump,common.now,common.actual


def invariant_input(text):
    return re.sub(r'(?m)^[ \t]*(?:outdir|startingwfc|conv_thr|electron_maxstep)[ \t]*=.*(?:\n|$)', '',text)


def pseudopotentials(text,root):
    matches=re.findall(r"(?m)^[ \t]*pseudo_dir[ \t]*=[ \t]*'([^']+)'",text)
    if len(matches)!=1:raise ValueError('Expected exactly one pseudopotential directory')
    base=Path(matches[0]).resolve();base.relative_to(root.resolve())
    paths=[]
    for line in text.split('ATOMIC_SPECIES\n')[1].split('\n\n',1)[0].splitlines():
        path=(base/line.split()[2]).resolve();path.relative_to(root.resolve())
        if not path.is_file():raise FileNotFoundError(path)
        paths.append(path)
    if len(paths)!=3:raise ValueError('Expected three Cs/Pb/I pseudopotentials')
    return paths


def make_input(text,folder):
    if text.count('&ELECTRONS\n')!=1 or 'startingwfc' in text:raise ValueError('Unexpected initializer')
    updated=common.make_input(text,folder)
    for key,old,new in [('conv_thr','1e-10','1e-18'),('electron_maxstep','200','600')]:
        updated,n=re.subn(r'(?m)^([ \t]*'+key+r'[ \t]*=[ \t]*)'+old+r'[ \t]*$',lambda m:m.group(1)+new,updated)
        if n!=1:raise ValueError('Unexpected '+key)
    updated=updated.replace('&ELECTRONS\n',"&ELECTRONS\n   startingwfc      = 'atomic'\n")
    if invariant_input(updated)!=invariant_input(text):raise ValueError('Unexpected physical input change')
    return updated


def comparisons(values):
    if not set(values)<=set(KEYS):raise ValueError('Unexpected case')
    for v in values.values():
        if set(v)!={'energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa'} or np.asarray(v['forces_eV_per_A']).shape!=(5,3) or np.asarray(v['stress_tension_positive_GPa']).shape!=(3,3):raise ValueError('Invalid full prediction')
        common.independent.compare(v,v)
    rows=[]
    for left,right in itertools.combinations(KEYS,2):
        if left not in values or right not in values:rows.append(dict(left=left,right=right,available=False,passed=False))
        else:rows.append(dict(left=left,right=right,available=True,**common.independent.compare(values[left],values[right])))
    return rows


def decode(folder,device):
    import validate_qe_phonon_io_v4 as io
    atoms,profile,original,identity,_=io.inputs('CsPbI3_black','low',folder)
    assert make_input(original,folder)==(folder/'input.in').read_text()
    v=io.decode(folder,atoms,profile,identity);assert not v['magnetic_audit']['applicable']
    raw=(folder/'pw.out').read_text();assert ('GPU acceleration is ACTIVE.' in raw)==(device=='GPU')
    assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw)==[('34','atomic wfcs')]
    assert re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',raw)==['22']
    root=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot();assert root.attrib['Units']=='Hartree atomic units'
    out=root.find('output');conv=out.find('convergence_info/scf_conv');assert conv.find('convergence_achieved').text.strip()=='true'
    residual=2*float(conv.find('scf_error').text);assert np.isfinite(residual) and 0<=residual<=1e-18
    u=common.independent.U
    pred=dict(energy_total_eV=float(out.find('total_energy/etot').text)*u.Hartree,
        forces_eV_per_A=(np.fromstring(out.find('forces').text,sep=' ').reshape(5,3)*u.Hartree/u.Bohr).tolist(),
        stress_tension_positive_GPa=(-np.fromstring(out.find('stress').text,sep=' ').reshape(3,3)*u.Hartree/u.Bohr**3/u.GPa).tolist())
    for k,x in pred.items():np.testing.assert_array_equal(x,v['prediction'][k])
    comparisons({device+'_0':pred})
    result=dict(prediction=pred,scf_error_Ry=residual,iterations=int(conv.find('n_scf_steps').text),
        geometry_and_XML_text_ASE_check=v['independent_XML_text_ASE_EFS_agreement'],eigenvalue_warning_messages=len(re.findall(r'eigenvalues not converged',raw)))
    if device=='CPU':
        plans=[json.loads(line) for line in (folder/'plans.jsonl').read_text().splitlines()]
        assert plans and all(v['original_flags']==0 and v['used_flags']==64 for v in plans)
        result['FFTW']=dict(mode='ESTIMATE',outer_plans=len(plans),trace_sha256=sha(folder/'plans.jsonl'))
    return result


def verify(p):
    for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    for b in p['binaries'].values():assert sha(Path(b['path']))==b['sha256']
    for c in p['cases']:assert sha(ROOT/c['folder']/'input.in')==c['input_sha256']


def dependency_ready(dependency):
    state=actual(dependency['handle'])
    if state['live']:return False,state
    f=ROOT/dependency['completion']
    if not f.exists():raise RuntimeError('Predecessor exited without completion: '+dependency['completion'])
    assert read(f)['protocol_sha256']==dependency['protocol_sha256']
    return True,state


def register():
    import validate_qe_phonon_io_v4 as io
    import validate_qe_io_fftw_estimate_20261118 as fixed
    assert not OUT.exists();pre=read(PREFLIGHT)
    assert pre['exit_code']==0 and 'passed' in pre['stdout'] and pre['prepared_cases']==4 and pre['legacy_replay_passed']
    for n,h in pre['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h
    fixed_protocol=read(fixed.OUT/'protocol.json');fixed.verify(fixed_protocol)
    build=read(BUILD/'completed.json');assert build['compiled'] and sha(BUILD/'runtime_environment.json')==build['runtime_environment_sha256']
    old=read(ROOT/'results/qe_gpu_parity_20261118_v2/protocol.json');ref=ROOT/old['CPU_references']['CsPbI3_black']['base']
    assert sha(ref/'input.in')==pre['legacy_input_sha256']
    deps=[Path(__file__),PREFLIGHT,ROOT/'experimental/dft/test_qe_cs_strict_pair_v2.py',BUILD/'completed.json',BUILD/'runtime_environment.json',
        fixed.OUT/'protocol.json',Path(fixed_protocol['fftw_interposer']),io.GRID,io.original.PSEUDO/'SSSP_1.3.0_PBE_efficiency.json',ref/'input.in']
    deps += [ROOT/'experimental/.original'/n for n in set(fixed_protocol['sources_sha256'])|set(pre['sources_sha256'])]
    deps += [ROOT/n for n in pre['legacy_evidence_sha256']]
    for n,h in pre['legacy_evidence_sha256'].items():assert sha(ROOT/n)==h
    for n in ['libfftw3.so.3','libfftw3_omp.so.3']:deps.append(ROOT/'.physics-packages/qe-7.5/lib'/n)
    template=(ref/'input.in').read_text()
    deps += pseudopotentials(template,io.original.PSEUDO)
    failed=ROOT/'results/qe_cs_strict_pair_20261119'
    assert (failed/'registration_failure.json').exists() and not (failed/'launch.json').exists() and not list(failed.rglob('pw.out'))
    recovery=read(failed/'registration_failure.json');assert recovery['new_SCFs_started']==0
    assert sha(ROOT/'experimental/dft/diag_qe_cs_strict_pair.py')==recovery['source_sha256']
    assert sha(ROOT/'results/qe_cs_strict_pair_preflight_20261119.json')==recovery['preflight_sha256']
    for n,h in recovery['inputs_sha256'].items():assert sha(ROOT/n)==h;deps.append(ROOT/n)
    deps += [failed/'registration_failure.json',ROOT/'experimental/dft/diag_qe_cs_strict_pair.py',ROOT/'results/qe_cs_strict_pair_preflight_20261119.json']
    waits={}
    for device,base_name,launch_name,completion in [('CPU','qe_force_column_diagnostic_20261118','launch.json','CPU_completed.json'),('GPU','qe_la_strict_gpu_20261119','launch.json','completed.json')]:
        base=ROOT/'results'/base_name;h=read(base/launch_name);h=h['workers']['CPU'] if device=='CPU' else h
        state=actual(h)
        if state['live']:h['start_ticks']=state['start_ticks']
        elif not (base/completion).exists():raise RuntimeError('Predecessor missing')
        waits[device]=dict(handle=h,completion=str((base/completion).relative_to(ROOT)),protocol_sha256=sha(base/'protocol.json'))
        deps += [base/'protocol.json',base/launch_name]
    info=common.gpu_info();assert info['uuid']=='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b'
    dependency_hashes={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(deps)}
    OUT.mkdir();cases=[]
    for name in KEYS:
        f=OUT/name;f.mkdir()
        for n in ['scratch','tmp','cache']:(f/n).mkdir()
        text=make_input(template,f);assert make_input(io.inputs('CsPbI3_black','low',f)[2],f)==text
        assert common.normalized(text)==common.normalized((failed/name/'input.in').read_text())
        (f/'input.in').write_text(text);cases.append(dict(name=name,device=name.split('_')[0],folder=str(f.relative_to(ROOT)),input_sha256=sha(f/'input.in')))
    binaries={'CPU':dict(path=fixed_protocol['executable'],sha256=fixed_protocol['executable_sha256']),
        'GPU':dict(path=build['executable'],sha256=build['executable_sha256'])}
    p=dict(at_utc=now(),cases=cases,binaries=binaries,predecessors=waits,fftw_interposer=fixed_protocol['fftw_interposer'],
        dependencies_sha256=dependency_hashes,absolute_limit=1e-7,
        comparisons=[dict(left=l,right=r) for l,r in itertools.combinations(KEYS,2)],
        resources=dict(CPU_workers=1,GPU_workers=1,GPUs_per_SCF=1,threads_per_SCF=1,minimum_free_GPU_MiB=60000,gpu_uuid=info['uuid'],driver_version=info['driver_version']),
        controls='Four fresh Cs5 SCFs: CPU/GPU x two repeats. Same nonmagnetic PBE fixture, pseudopotentials, 40/320 Ry, Gamma mesh, mixing0.2 and low I/O. Set SCF residual1e-18 Ry, explicit atomic initialization and 600-step budget; historical coarse inputs used1e-10, randomized atomic initialization and200 steps. CPU uses fixed FFTW ESTIMATE; GPU uses the original unpatched executable with default internal floor1e-13. Each device waits for its registered predecessor to finish.',
        scope='Complete matched strict-precision Cs device/runtime diagnosis. All six E/F/S pairs retain original1e-7 limits and failures. Historical coarse-to-new changes include both precision and initializer, so no isolated cause is inferred. No new Hamiltonian, geometry/cutoff/kmesh convergence claim, full production approval, automatic retry or threshold relaxation.',
        registration_recovery='The prior registration failed before any SCF because its dependency listing omitted the PBE subdirectory. Preserve its source, preflight and four unlaunched inputs. Resolve the directory specified by pseudo_dir, validate every dependency before creating this output directory, and keep all four intended numerical cases unchanged apart from outdir.')
    dump(OUT/'protocol.json',p);verify(p);print(json.dumps(dict(registered=True,cases=4,comparisons=6,protocol_sha256=sha(OUT/'protocol.json'))))


def run(device):
    import fcntl
    with (OUT/(device+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);p=read(OUT/'protocol.json');verify(p)
        while True:
            ready,state=dependency_ready(p['predecessors'][device])
            if ready:break
            dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='waiting_for_actual_predecessor',pid=os.getpid(),actual_predecessor=state));time.sleep(30)
        receipts={};env=dict(os.environ)
        if device=='GPU':env.update(read(BUILD/'runtime_environment.json'))
        env.update(CUDA_VISIBLE_DEVICES='0' if device=='GPU' else '',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        for k in ['LD_PRELOAD','ATOMLENS_QE_EIGEN_FLOOR','ATOMLENS_FFTW_MODE','ATOMLENS_FFTW_LOG']:env.pop(k,None)
        for c in [c for c in p['cases'] if c['device']==device]:
            f=ROOT/c['folder'];assert not (f/'pw.out').exists()
            if device=='GPU':
                while True:
                    info=common.gpu_info();assert info['uuid']==p['resources']['gpu_uuid'] and info['driver_version']==p['resources']['driver_version']
                    big=common.large_MD_live()
                    if info['free_MiB']>=60000 and big is None:break
                    dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='waiting_for_GPU_memory',pid=os.getpid(),GPU=info,large_MD_pid=big));time.sleep(30)
            verify(p);case_env=dict(env,TMPDIR=str(f/'tmp'),XDG_CACHE_HOME=str(f/'cache'),CUDA_CACHE_PATH=str(f/'cache/cuda'))
            if device=='CPU':case_env.update(LD_PRELOAD=p['fftw_interposer'],ATOMLENS_FFTW_MODE='estimate',ATOMLENS_FFTW_LOG=str(f/'plans.jsonl'))
            cmd=[p['binaries'][device]['path'],'-in',str(f/'input.in')];start=time.time()
            dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='SCF',pid=os.getpid(),case=c['name']))
            with (f/'pw.out').open('xb') as log:
                child=subprocess.Popen(cmd,cwd=f,env=case_env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                h=dict(at_utc=now(),pid=child.pid,command=cmd,worker_pid=os.getpid());h['start_ticks']=actual(h).get('start_ticks');dump(f/'process.json',h);code=child.wait()
            e=dict(at_utc=now(),case=c,exit_code=code,elapsed_seconds=time.time()-start,artifacts_sha256={n:sha(f/n) for n in ['input.in','pw.out','process.json','plans.jsonl','scratch/reference.save/data-file-schema.xml'] if (f/n).exists()})
            try:
                assert code==0;e.update(passed_decode=True,decoded=decode(f,device))
            except Exception as error:e.update(passed_decode=False,error=repr(error))
            dump(f/'completed.json',e);receipts[c['name']]=sha(f/'completed.json')
        verify(p);dump(OUT/(device+'_completed.json'),dict(at_utc=now(),cases=receipts,protocol_sha256=sha(OUT/'protocol.json')))
        dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='complete',pid=os.getpid()))


def collect():
    p=read(OUT/'protocol.json');verify(p);handles=read(OUT/'launch.json')['workers']
    while True:
        states={d:actual(h) for d,h in handles.items()}
        for d,s in states.items():
            if not s['live'] and not (OUT/(d+'_completed.json')).exists():raise RuntimeError(d+' ended without completion')
        if not any(v['live'] for v in states.values()):break
        dump(OUT/'status.json',dict(at_utc=now(),phase='collecting',pid=os.getpid(),actual=states));time.sleep(30)
    values={};failures={};files=[OUT/'protocol.json',OUT/'launch.json',Path(__file__),PREFLIGHT]
    for device in ['CPU','GPU']:
        end=read(OUT/(device+'_completed.json'));assert end['protocol_sha256']==sha(OUT/'protocol.json');files.append(OUT/(device+'_completed.json'))
        for c in [c for c in p['cases'] if c['device']==device]:
            f=ROOT/c['folder'];rp=f/'completed.json';assert sha(rp)==end['cases'][c['name']];e=read(rp);files.append(rp)
            for n,h in e['artifacts_sha256'].items():assert sha(f/n)==h;files.append(f/n)
            if e['passed_decode']:
                v=decode(f,device);np.testing.assert_equal(v,e['decoded']);values[c['name']]=v['prediction']
            else:failures[c['name']]=dict(exit_code=e['exit_code'],error=e['error'])
    verify(p);result=dict(at_utc=now(),panel_completed=True,validated_cases=len(values),failures=failures,comparisons=comparisons(values),protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
    dump(OUT/'completed.json',result);files.append(OUT/'completed.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));manifest[n]=sha(f);z.write(f,n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest)+1))
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists();workers={}
    for device in ['CPU','GPU']:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--run',device]
        with (OUT/(device+'_worker.log')).open('xb') as log:c=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        h=dict(at_utc=now(),pid=c.pid,command=cmd);s=actual(h);assert s['live'];h['start_ticks']=s['start_ticks'];workers[device]=h
    dump(OUT/'launch.json',dict(at_utc=now(),workers=workers))
    cmd=[sys.executable,str(Path(__file__).resolve()),'--collect']
    with (OUT/'collector.log').open('xb') as log:c=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    h=dict(at_utc=now(),pid=c.pid,command=cmd);s=actual(h);assert s['live'];h['start_ticks']=s['start_ticks'];dump(OUT/'collector_launch.json',h)
    print(json.dumps(dict(workers=workers,collector=h)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--register',action='store_true');g.add_argument('--launch',action='store_true');g.add_argument('--run',choices=['CPU','GPU']);g.add_argument('--collect',action='store_true');a=parser.parse_args()
    try:
        if a.register:register()
        elif a.launch:launch()
        elif a.run:run(a.run)
        else:collect()
    except Exception as error:
        if OUT.exists():dump(OUT/((a.run+'_failure.json') if a.run else 'failure.json'),dict(at_utc=now(),error=repr(error)))
        raise
