"""Full strict I/O panel with fixed FFTW planning; all native failures retained."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import diagnose_qe_tight18_20261118 as strict

ROOT,io,core = strict.ROOT,strict.io,strict.core
OUT=ROOT/'results/qe_io_fftw_estimate_20261118'
PROBE=ROOT/'results/qe_fftw_plan_diagnostic_20261118_v2'
AUDIT=ROOT/'results/qe_strict_solver_audit_20261118/audit.json'
read,dump,sha,now=strict.read,strict.dump,strict.sha,strict.now
SYSTEMS=['CsPbI3_black','SrMnO3','LaMnO3']


def make_input(system,mode,folder):
    native_mode='low' if mode=='random_control' else mode
    atoms,profile,text,identity,level=io.inputs(system,native_mode,folder)
    if system!='CsPbI3_black':
        text=strict.make_input(text,'atomic+random' if mode=='random_control' else 'atomic','1e-18')
    return atoms,profile,text,identity,level


def verify(p):
    for path,digest in p['dependencies_sha256'].items():assert sha(ROOT/path)==digest
    for name,digest in p['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    assert sha(Path(p['executable']))==p['executable_sha256']
    for case in p['cases']:
        folder=ROOT/case['folder'];assert sha(folder/'input.in')==case['input_sha256']
        if case['reused']:
            for name,digest in case['artifacts_sha256'].items():assert sha(folder/name)==digest


def register():
    assert not OUT.exists()
    probe=read(PROBE/'completed.json')
    assert probe['summary']['trace']['runs']==3
    assert probe['summary']['trace']['distinct_plan_sequences']>1
    assert probe['summary']['estimate']['distinct_plan_sequences']==1
    assert probe['summary']['estimate']['distinct_XML_energies']==1
    for name,digest in read(PROBE/'protocol.json')['source_sha256'].items():assert sha(ROOT/name)==digest
    assert sha(PROBE/'protocol.json')==probe['protocol_sha256']
    assert all(not r['converged'] for r in probe['rows'])
    dependencies=[PROBE/'protocol.json',PROBE/'completed.json',PROBE/'probe_tests.json',PROBE/'trace.so',
                  strict.OUT/'protocol.json',strict.OUT/'completed.json',io.OUT/'protocol.json',io.OUT/'completed.json',
                  ROOT/'results/qe_io_strict_atomic_20261118/protocol.json']
    cases=[]
    for system in SYSTEMS:
        for mode in ['low','low_repeat','minimal']+(['random_control'] if system!='CsPbI3_black' else []):
            folder=OUT/system/mode
            atoms,profile,text,identity,level=make_input(system,mode,folder)
            cases.append(dict(system=system,mode=mode,folder=str(folder.relative_to(ROOT)),reused=False,
                artifacts_sha256=None,input_sha256=None,prepared_input=text,atoms=len(atoms),level=level))
    assert len(cases)==11
    OUT.mkdir()
    for case in cases:
        folder=ROOT/case['folder'];folder.mkdir(parents=True)
        for name in ['scratch','tmp','cache']:(folder/name).mkdir()
        (folder/'input.in').write_text(case.pop('prepared_input'));case['input_sha256']=sha(folder/'input.in')
    sources=list(read(strict.OUT/'protocol.json')['source_sha256'])+[Path(__file__).name,
        'validate_qe_io_strict_atomic_20261118.py','qe_fftw_plan_trace_20261118_v2.c',
        'qe_fftw_probe_20261118.c','diagnose_qe_fftw_plans_20261118_v2.py']
    binary=ROOT/'.physics-packages/qe-7.5/bin/pw.x'
    for name in ['libfftw3.so.3','libfftw3_omp.so.3']:
        dependencies.append(ROOT/'.physics-packages/qe-7.5/lib'/name)
    p=dict(at_utc=now(),cases=cases,executable=str(binary),executable_sha256=sha(binary),
        dependencies_sha256={str(path.relative_to(ROOT)):sha(path) for path in dependencies},
        sources_sha256={name:sha(ROOT/'experimental/.original'/name) for name in dict.fromkeys(sources)},
        fftw_interposer=str(PROBE/'trace.so'),absolute_IO_parity_limit=1e-7,
        initializer_branch_limits=dict(energy_eV_per_atom=1e-6,forces_eV_per_A=1e-5,stress_GPa=1e-4),
        resources=dict(CPU_workers=3,OMP_NUM_THREADS_per_SCF=1,MPI_ranks=1,GPUs=0),
        rationale='Native one-iteration probes used three distinct FFTW plan sequences; ESTIMATE probes used one identical sequence and identical first-iteration XML energy. This motivates a full matched I/O repeat test, not a claim that converged stress differences are explained. The C interposer passed direct complex-DFT checks for both intercepted planner interfaces; no FFT execution or data are modified.',
        scope='Eleven fresh SCFs: all three materials low/repeat/minimal I/O and two magnetic atomic+random controls. Same binaries, fixture structures, pseudopotentials, functional/U, k meshes, cutoff, mixing, 600-step magnetic budget, 1e-18 Ry magnetic SCF tolerance, 1e-7 E/F/S/moment I/O limits and original branch limits. Only per-process FFTW planning is fixed to ESTIMATE with every outer plan logged. Native failures remain recorded. This evaluates repeatability of the new runtime setting, not equality to native historical outputs, physical convergence, cross-hardware reproducibility or independent phonon accuracy. No automatic production dispatch.')
    dump(OUT/'protocol.json',p);verify(p)
    print(json.dumps(dict(registered=True,new_SCFs=11,protocol_sha256=sha(OUT/'protocol.json'))))


def decode(case):
    folder=ROOT/case['folder'];system,mode=case['system'],case['mode']
    atoms,profile,text,identity,_=make_input(system,mode,folder)
    assert text==(folder/'input.in').read_text()
    value=io.decode(folder,atoms,profile,identity)
    raw=(folder/'pw.out').read_text()
    if system!='CsPbI3_black':
        initial=re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$',raw,re.M)
        bands=int(re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',raw)[0])
        assert len(initial)==1 and ('random' in initial[0][1])==(mode=='random_control')
        assert int(initial[0][0])>=bands
        conv=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot().find('output/convergence_info/scf_conv')
        assert conv.find('convergence_achieved').text.strip()=='true'
        residual=2*float(conv.find('scf_error').text)
        assert residual<=1e-18
        value['strict_initializer_audit']=dict(initializer=initial,bands=bands,residual_Ry=residual)
    if mode=='minimal':assert not list((folder/'scratch').rglob('wfc*'))
    plans=[json.loads(line) for line in (folder/'plans.jsonl').read_text().splitlines()]
    assert plans and all(v['original_flags']==0 and v['used_flags']==64 for v in plans)
    value['FFTW_audit']=dict(outer_plans=len(plans),trace_sha256=sha(folder/'plans.jsonl'),mode='ESTIMATE')
    return value


def run(system):
    p=read(OUT/'protocol.json');verify(p)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    receipts={}
    for case in [c for c in p['cases'] if c['system']==system]:
        folder=ROOT/case['folder'];mode=case['mode'];code=0
        if not case['reused']:
            assert not (folder/'pw.out').exists()
            command=[p['executable'],'-in',str(folder/'input.in')]
            env.update(TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),LD_PRELOAD=p['fftw_interposer'],ATOMLENS_FFTW_MODE='estimate',ATOMLENS_FFTW_LOG=str(folder/'plans.jsonl'))
            dump(OUT/(system+'_status.json'),dict(phase='SCF',pid=os.getpid(),at_utc=now(),mode=mode))
            with (folder/'pw.out').open('xb') as stream:
                child=subprocess.Popen(command,cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
                dump(folder/'process.json',dict(pid=child.pid,worker_pid=os.getpid(),command=command,at_utc=now()))
                code=child.wait()
        result=dict(at_utc=now(),case=case,exit_code=code,
                    artifacts_sha256={n:sha(folder/n) for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()})
        try:
            assert code==0
            result.update(passed_decode=True,decoded=decode(case))
        except Exception as error:result.update(passed_decode=False,error=repr(error))
        target=OUT/(system+'__'+mode+'_decoded.json');dump(target,result);receipts[target.name]=sha(target)
    verify(p)
    dump(OUT/(system+'_completed.json'),dict(at_utc=now(),case_receipts_sha256=receipts,protocol_sha256=sha(OUT/'protocol.json')))
    dump(OUT/(system+'_status.json'),dict(phase='complete',pid=os.getpid(),at_utc=now()))


def collect():
    p=read(OUT/'protocol.json');verify(p)
    workers=read(OUT/'launch.json')['workers']
    while True:
        states={s:core.process_state(r) for s,r in workers.items()}
        for s,state in states.items():
            if not state['live'] and not (OUT/(s+'_completed.json')).exists():
                raise RuntimeError('Worker terminated without completion: '+s)
        if not any(s['live'] for s in states.values()):break
        dump(OUT/'status.json',dict(phase='collecting',pid=os.getpid(),at_utc=now(),actual=states));time.sleep(30)
    values={};files=[OUT/'protocol.json',OUT/'launch.json',Path(__file__)]
    files += [ROOT/path for path in p['dependencies_sha256']] + [ROOT/'experimental/.original'/name for name in p['sources_sha256']]
    for system in SYSTEMS:
        end=read(OUT/(system+'_completed.json'));files.append(OUT/(system+'_completed.json'))
        assert end['protocol_sha256']==sha(OUT/'protocol.json')
        for name,digest in end['case_receipts_sha256'].items():
            path=OUT/name;assert sha(path)==digest;r=read(path)
            values[(system,r['case']['mode'])]=r;files.append(path)
    comparisons=[];branches=[]
    for system in SYSTEMS:
        for mode in ['low_repeat','minimal']:
            a,b=values[(system,'low')],values[(system,mode)]
            if not a['passed_decode'] or not b['passed_decode']:
                comparisons.append(dict(system=system,right=mode,available=False,passed=False));continue
            compare=core.compare(a['decoded'],b['decoded'],p['absolute_IO_parity_limit'])
            comparisons.append(dict(system=system,left='low',right=mode,available=True,**compare))
        if system!='CsPbI3_black':
            a,b=values[(system,'low')],values[(system,'random_control')]
            if not a['passed_decode'] or not b['passed_decode']:
                branches.append(dict(system=system,available=False,passed=False));continue
            delta=core.compare(a['decoded'],b['decoded'],p['absolute_IO_parity_limit'])['differences']
            n=a['case']['atoms'];limits=p['initializer_branch_limits']
            passed=(delta['energy_total_eV']/n<=limits['energy_eV_per_atom'] and delta['forces_eV_per_A']<=limits['forces_eV_per_A']
                    and delta['stress_tension_positive_GPa']<=limits['stress_GPa'])
            branches.append(dict(system=system,available=True,differences=delta,energy_per_atom_eV=delta['energy_total_eV']/n,passed=passed))
    verify(p)
    outcome=dict(at_utc=now(),cases=11,decoded_cases=sum(v['passed_decode'] for v in values.values()),
                 comparisons=comparisons,initializer_branch_checks=branches,
                 passed=all(v['passed_decode'] for v in values.values()) and all(c['passed'] for c in comparisons+branches),
                 protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
    dump(OUT/'completed.json',outcome);files.append(OUT/'completed.json')
    for c in p['cases']:
        folder=ROOT/c['folder'];files += [folder/n for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml','process.json','plans.jsonl'] if (folder/n).exists()]
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for path in dict.fromkeys(files):name=str(path.relative_to(ROOT));z.write(path,name);manifest[name]=sha(path)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest)))
    dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),at_utc=now(),passed=outcome['passed']))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    workers={}
    for system in SYSTEMS:
        command=[sys.executable,str(Path(__file__).resolve()),'--run','--system',system]
        with (OUT/(system+'_worker.log')).open('xb') as stream:
            child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        workers[system]=dict(pid=child.pid,command=command,at_utc=now())
    dump(OUT/'launch.json',dict(workers=workers,at_utc=now()))
    command=[sys.executable,str(Path(__file__).resolve()),'--collect']
    with (OUT/'collector.log').open('xb') as stream:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    collector=dict(pid=child.pid,command=command,at_utc=now());dump(OUT/'collector_launch.json',collector)
    print(json.dumps(dict(workers=workers,collector=collector)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for key in ['register','launch','run','collect']:g.add_argument('--'+key,action='store_true')
    parser.add_argument('--system',choices=SYSTEMS);a=parser.parse_args()
    if a.register:register()
    elif a.launch:launch()
    elif a.run:
        assert a.system;run(a.system)
    else:
        try:collect()
        except Exception as error:dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)));raise
