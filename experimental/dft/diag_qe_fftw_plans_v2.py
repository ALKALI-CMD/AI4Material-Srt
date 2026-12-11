"""Bounded one-iteration FFTW planner probe. These are NOT converged SCFs."""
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
import xml.etree.ElementTree as ET

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
OUT=ROOT/'results/qe_fftw_plan_diagnostic_20261118_v2'
PKG=ROOT/'.physics-packages/qe-7.5'
BASE=ROOT/'results/qe_tight18_20261118/CPU_atomic_1e-18/input.in'
SOURCE=Path(__file__).with_name('qe_fftw_plan_trace_20261118_v2.c')
PROBE=Path(__file__).with_name('qe_fftw_probe_20261118.c')
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())

def dump(p,v):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)

def register():
    assert not OUT.exists()
    assert sha(PKG/'bin/pw.x')=='1d66c7856f5d6b3cd9c66b8578e01512b16bbe907b4360e54234890712ccd6a1'
    OUT.mkdir()
    command=['gcc','-shared','-fPIC','-O2','-Wall','-Wextra','-Werror','-I'+str(PKG/'include'),str(SOURCE),'-ldl','-o',str(OUT/'trace.so')]
    build=subprocess.run(command,capture_output=True,text=True)
    dump(OUT/'build.json',dict(command=command,returncode=build.returncode,stdout=build.stdout,stderr=build.stderr))
    build.check_returncode()
    command=['gcc','-O2','-Wall','-Wextra','-Werror','-I'+str(PKG/'include'),str(PROBE),
             '-L'+str(PKG/'lib'),'-Wl,-rpath,'+str(PKG/'lib'),'-lfftw3','-lm','-o',str(OUT/'probe')]
    build=subprocess.run(command,capture_output=True,text=True)
    dump(OUT/'probe_build.json',dict(command=command,returncode=build.returncode,stdout=build.stdout,stderr=build.stderr))
    build.check_returncode()
    tests=[]
    for mode in ['native','trace','estimate']:
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if mode!='native':
            env.update(LD_PRELOAD=str(OUT/'trace.so'),ATOMLENS_FFTW_MODE=mode,ATOMLENS_FFTW_LOG=str(OUT/f'probe_{mode}.jsonl'))
        result=subprocess.run([str(OUT/'probe')],env=env,cwd=OUT,capture_output=True,text=True)
        result.check_returncode()
        data=json.loads(result.stdout);assert data['maximum_component_error']<1e-11
        if mode!='native':
            records=[json.loads(line) for line in (OUT/f'probe_{mode}.jsonl').read_text().splitlines()]
            assert {x['kind'] for x in records}=={'many','3d'} and len(records)==2
            assert all(x['used_flags']==(64 if mode=='estimate' else 0) for x in records)
        tests.append(dict(mode=mode,result=data))
    dump(OUT/'probe_tests.json',tests)
    original=BASE.read_text();cases=[]
    for mode in ['trace','estimate']:
        for repeat in range(3):
            folder=OUT/f'{mode}_{repeat}';folder.mkdir()
            text,count=re.subn(r'(?im)^(\s*electron_maxstep\s*=\s*)\d+',r'\g<1>1',original)
            assert count==1
            text,count=re.subn(r"(?im)^\s*outdir\s*=.*$",f" outdir = '{folder / 'scratch'}'",text)
            assert count==1
            (folder/'input.in').write_text(text)
            cases.append(dict(mode=mode,repeat=repeat,folder=str(folder.relative_to(ROOT)),input_sha256=sha(folder/'input.in')))
    dependencies=[BASE,SOURCE,PROBE,Path(__file__),OUT/'trace.so',OUT/'probe',OUT/'probe_tests.json',PKG/'bin/pw.x',PKG/'lib/libfftw3.so.3',PKG/'lib/libfftw3_omp.so.3']
    p=dict(at_utc=now(),cases=cases,source_sha256={str(f.relative_to(ROOT)):sha(f) for f in dependencies},
           controls='Same CPU binary, 1 MPI rank and 1 thread; original Sr ten-atom input and physical parameters except electron_maxstep=1. All runs are intentionally nonconverged. Native trace changes no flags; estimate changes only observed FFTW_MEASURE=0 to FFTW_ESTIMATE=64 through a per-process LD_PRELOAD library. No existing binary/source/threshold modified. No production solver adoption.',
           references=['https://www.fftw.org/faq/section3.html','https://www.fftw.org/fftw3_doc/Planner-Flags.html'],
           hypothesis='Runtime FFTW_MEASURE plan choices may vary across otherwise identical processes; compare actual logged plans and first-iteration XML energy. This does not establish the cause of converged stress differences or convergence/physical accuracy.')
    dump(OUT/'protocol.json',p);print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'))))

def verify(p):
    for name,digest in p['source_sha256'].items():assert sha(ROOT/name)==digest
    for case in p['cases']:assert sha(ROOT/case['folder']/'input.in')==case['input_sha256']

def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as f:
        c=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=c.pid,command=command,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))

def run():
    p=read(OUT/'protocol.json');verify(p);rows=[]
    for case in p['cases']:
        folder=ROOT/case['folder'];assert not (folder/'pw.out').exists()
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 LD_PRELOAD=str(OUT/'trace.so'),ATOMLENS_FFTW_MODE=case['mode'],ATOMLENS_FFTW_LOG=str(folder/'plans.jsonl'))
        start=time.monotonic()
        with (folder/'pw.out').open('xb') as stream:
            child=subprocess.Popen([str(PKG/'bin/pw.x'),'-in',str(folder/'input.in')],cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            dump(OUT/'status.json',dict(at_utc=now(),phase='one_iteration_probe',case=case['folder'],pid=os.getpid(),child_pid=child.pid))
            code=child.wait()
        output=(folder/'pw.out').read_text(errors='replace')
        plans=[json.loads(line) for line in (folder/'plans.jsonl').read_text().splitlines()]
        assert plans and all(x['original_flags']==0 for x in plans)
        assert all(x['used_flags']==(64 if case['mode']=='estimate' else 0) for x in plans)
        assert 'convergence NOT achieved' in output and len(re.findall(r'iteration #\s*\d+',output))==1
        xml=folder/'scratch/reference.save/data-file-schema.xml'
        root=ET.parse(xml).getroot()
        energy=root.find('./output/total_energy/etot')
        assert energy is not None
        normalized=[{k:v for k,v in row.items() if k not in ['in_alignment_mod64','out_alignment_mod64']} for row in plans]
        row=dict(case=case,exit_code=code,elapsed_seconds=time.monotonic()-start,plans=len(plans),
            plan_sequence_sha256=hashlib.sha256(json.dumps(normalized,sort_keys=True).encode()).hexdigest(),
            energy_Ha=energy.text.strip(),converged=False,
            artifact_sha256={str(f.relative_to(folder)):sha(f) for f in [folder/'input.in',folder/'pw.out',folder/'plans.jsonl',xml]})
        dump(folder/'completed_probe.json',row);rows.append(row)
    verify(p)
    summary={mode:dict(runs=3,distinct_plan_sequences=len({r['plan_sequence_sha256'] for r in rows if r['case']['mode']==mode}),
                      distinct_XML_energies=len({r['energy_Ha'] for r in rows if r['case']['mode']==mode})) for mode in ['trace','estimate']}
    dump(OUT/'completed.json',dict(at_utc=now(),rows=rows,summary=summary,protocol_sha256=sha(OUT/'protocol.json'),scope=p['controls']))
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid(),summary=summary))

if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for x in ['register','launch','run']:g.add_argument('--'+x,action='store_true')
    a=parser.parse_args()
    if a.register:register()
    elif a.launch:launch()
    else:
        try:run()
        except Exception as e:dump(OUT/'failure.json',dict(at_utc=now(),error=repr(e)));raise
