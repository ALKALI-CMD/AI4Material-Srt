"""Matched strict-precision CPU I/O panel, preserving all previous failures.

Nine low/repeat/minimal I/O cases plus two magnetic initializer controls.
Reuse four immutable cases; execute seven new SCFs on two single-CPU workers.
"""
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
OUT=ROOT/'results/qe_io_strict_atomic_20261118'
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
    strict.verify(read(strict.OUT/'protocol.json'))
    audit=read(AUDIT)
    assert audit['converged_new_cases']==6 and audit['nonconverged_new_cases']==2
    improvement=next(c for c in audit['comparisons'] if c['left']=='CPU_atomic_1e-16' and c['right']=='CPU_atomic_1e-18')
    assert improvement['passed']
    for receipt in [read(strict.OUT/'launch.json')['workers']['CPU'],read(strict.OUT/'collector_launch.json')]:
        assert not core.process_state(receipt)['live']
    dependencies=[AUDIT,strict.OUT/'protocol.json',strict.OUT/'completed.json',io.OUT/'protocol.json',io.OUT/'completed.json',
                  ROOT/'results/qe_atomic_initializer_failure_audit_20261118/audit.json']
    cases=[]
    for system in SYSTEMS:
        for mode in ['low','low_repeat','minimal']+(['random_control'] if system!='CsPbI3_black' else []):
            reused=system=='CsPbI3_black' or (system=='SrMnO3' and mode=='low')
            if system=='CsPbI3_black':
                reference=io.OUT/(system+'__'+mode+'_decoded.json')
                old=read(reference);folder=ROOT/old['base'];artifacts=old['artifacts_sha256']
                assert old['passed'];dependencies.append(reference)
            elif reused:
                folder=strict.OUT/'CPU_atomic_1e-18';reference=folder/'completed.json';old=read(reference)
                assert old['passed_decode'];artifacts=old['artifacts_sha256'];dependencies.append(reference)
            else:
                folder=OUT/system/mode;artifacts=None
            atoms,profile,text,identity,level=make_input(system,mode,folder)
            if reused:
                assert (folder/'input.in').read_text()==text
                for name,digest in artifacts.items():assert sha(folder/name)==digest
                io.decode(folder,atoms,profile,identity)
            cases.append(dict(system=system,mode=mode,folder=str(folder.relative_to(ROOT)),reused=reused,
                              artifacts_sha256=artifacts,input_sha256=sha(folder/'input.in') if reused else None,
                              prepared_input=text,atoms=len(atoms),level=level))
    assert len(cases)==11 and sum(not c['reused'] for c in cases)==7
    OUT.mkdir()
    for case in cases:
        folder=ROOT/case['folder']
        if not case['reused']:
            folder.mkdir(parents=True)
            for name in ['scratch','tmp','cache']:(folder/name).mkdir()
            (folder/'input.in').write_text(case['prepared_input']);case['input_sha256']=sha(folder/'input.in')
        del case['prepared_input']
    sources=list(read(strict.OUT/'protocol.json')['source_sha256'])+[Path(__file__).name]
    binary=ROOT/'.physics-packages/qe-7.5/bin/pw.x'
    p=dict(at_utc=now(),cases=cases,executable=str(binary),executable_sha256=sha(binary),
           dependencies_sha256={str(path.relative_to(ROOT)):sha(path) for path in dependencies},
           sources_sha256={name:sha(ROOT/'experimental/.original'/name) for name in dict.fromkeys(sources)},
           absolute_IO_parity_limit=1e-7,initializer_branch_limits=dict(energy_eV_per_atom=1e-6,forces_eV_per_A=1e-5,stress_GPa=1e-4),
           resources=dict(CPU_workers=2,OMP_NUM_THREADS_per_SCF=1,MPI_ranks=1,GPUs=0),
           rationale='Completed CPU Sr atomic controls at 1e-16 and 1e-18 agree within all original '
                     '1e-7 limits. Test same-initializer low/repeat/minimal serialization at 1e-18 '
                     'for both magnetic fixtures; compare atomic/random branches at matched precision '
                     'using the previously registered branch limits. Prior coarse atomic/random '
                     'failures remain recorded and are not reclassified. Cs controls already passed '
                     'and are reused unchanged. GPU results have not passed the full strict comparison.',
           scope='Nine I/O cases plus two matched-precision branch controls. Four reused and seven new SCFs. '
                 'No changed Hamiltonian, pseudopotentials, fixture geometry, k mesh, mixing, 600-step magnetic '
                 'budget, original I/O limit or branch limits. Each new case starts from scratch. '
                 'No automatic restart or production dispatch. Passing would validate this serialization '
                 'configuration, not physical convergence or independent phonon accuracy.')
    dump(OUT/'protocol.json',p);verify(p)
    print(json.dumps(dict(registered=True,IO_cases=9,branch_controls=2,new_SCFs=7,protocol_sha256=sha(OUT/'protocol.json'))))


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
            env.update(TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'))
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
        folder=ROOT/c['folder'];files += [folder/n for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml','process.json'] if (folder/n).exists()]
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for path in dict.fromkeys(files):name=str(path.relative_to(ROOT));z.write(path,name);manifest[name]=sha(path)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest)))
    dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),at_utc=now(),passed=outcome['passed']))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    run('CsPbI3_black')
    workers={}
    for system in ['SrMnO3','LaMnO3']:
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
