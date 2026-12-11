"""Resume verified clean QE time-limit stops and retain original attempts.

Same physical inputs and one-rank/eight-thread layout. Existing converged
outputs are re-audited without recomputation; interrupted electronic state is
copied to a new directory. Only wall-time budget and parser convention change.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import time
import numpy as np
from ase import units
from ase.io import read as ase_read
import qe_distortion_convergence as core
from qe_hubbard_audit import audit_hubbard_spin
from qe_reference_io import parse_total_output

ROOT=core.ROOT
PARENT=core.OUT
OUT=ROOT/'results/qe_distortion_convergence_continuation_20261117'
MAX_SECONDS=86400


def streamsha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def assert_stopped(receipt):
    for record in receipt.values():
        p=Path('/proc')/str(record['pid'])/'cmdline'
        if p.exists() and b'qe_distortion_convergence.py' in p.read_bytes():raise RuntimeError('Parent worker is still running')


def decode(path,job,system):
    text=path.read_text();atoms=core.atoms_from_record(job['structure']);pred=parse_total_output(text,len(atoms))
    independent=ase_read(path,format='espresso-out')
    np.testing.assert_allclose(pred['energy_total_eV'],independent.get_potential_energy(),atol=1e-6,rtol=0)
    np.testing.assert_allclose(pred['forces_eV_per_A'],independent.get_forces(),atol=1e-7,rtol=0)
    np.testing.assert_allclose(pred['stress_tension_positive_GPa'],independent.get_stress(voigt=False)/units.GPa,atol=1e-5,rtol=0)
    mag=audit_hubbard_spin(text,atoms,core.PROFILES[system])
    return dict(prediction=pred,magnetic_audit=mag,independent_ASE_EFS_agreement=True)


def register():
    if OUT.exists():raise FileExistsError('Continuation already registered; inspect it')
    assert_stopped(core.load(PARENT/'launch.json'))
    old=core.load(PARENT/'protocol.json')
    for name,h in old['scripts_sha256'].items():
        if core.sha(Path(__file__).with_name(name))!=h:raise ValueError('Parent code changed')
    protocol=copy.deepcopy(old);protocol['scripts_sha256'].update({n:core.sha(Path(__file__).with_name(n)) for n in ['continue_qe_distortion_convergence.py','qe_hubbard_audit.py']})
    protocol['followup']=dict(parent_protocol_sha256=core.sha(PARENT/'protocol.json'),parent_folder=str(PARENT.relative_to(ROOT)),
        maximum_seconds=MAX_SECONDS,reason='La cubic and high-cutoff Cs coupled mode cleanly stopped at max_seconds=14400. Continue their saved electronic states; preserve every original file. Audit final Mn 3d moments using actual occupation traces.',
        physical_settings_unchanged=True,parallelization_unchanged=True,documentation='https://www.quantum-espresso.org/Doc/INPUT_PW.html')
    OUT.mkdir();reused=0;restarts=0
    for system,jobs in protocol['jobs'].items():
        for job in jobs:
            source=PARENT/system/job['key'];dest=OUT/system/job['key'];dest.mkdir(parents=True)
            original=(source/'input.in').read_text()
            if core.sha(source/'input.in')!=job['input_sha256']:raise ValueError('Original input changed')
            completed=core.load(source/'completed.json') if (source/'completed.json').exists() else None
            if completed and core.sha(source/'pw.out')!=completed['output_sha256']:raise ValueError('Original QE output changed')
            job['parent_input_sha256']=job['input_sha256']
            if completed and completed['passed']:
                result=decode(source/'pw.out',job,system)
                if not result['magnetic_audit']['passed']:raise ValueError('Prior converged output has wrong magnetic order')
                (dest/'input.in').write_text(original)
                core.dump(dest/'completed.json',dict(**result,passed=True,reused=True,exit_code=completed['exit_code'],seconds=completed['seconds'],
                    output_path=str((source/'pw.out').relative_to(ROOT)),output_sha256=completed['output_sha256'],
                    parent_completion_sha256=core.sha(source/'completed.json'),input_sha256=job['input_sha256']))
                job['action']='reuse_audited_converged_output';reused+=1;continue
            text=original.replace(str(source/'scratch'),str(dest/'scratch'))
            text,n=re.subn(r'(max_seconds\s*=\s*)14400\b',lambda m:m[1]+str(MAX_SECONDS),text)
            if n!=1:raise ValueError('Unexpected time-limit input')
            if completed:
                output=(source/'pw.out').read_text()
                process=core.load(source/'process.json');pid=Path('/proc')/str(process['pid'])/'cmdline'
                if pid.exists() and b'pw.x' in pid.read_bytes():raise RuntimeError('Interrupted QE still live')
                if completed['exit_code']!=0 or 'Maximum CPU time exceeded' not in output or not (source/'scratch/reference.restart_scf').exists():
                    raise ValueError('Not a verified clean time-limit stop')
                text,n=re.subn(r"(restart_mode\s*=\s*)'from_scratch'",lambda m:m[1]+"'restart'",text)
                if n!=1:raise ValueError('Could not set restart_mode')
                copied={}
                for f in (source/'scratch').rglob('*'):
                    if f.is_symlink():raise ValueError('Unexpected symlink in restart data')
                    if f.is_file():
                        target=dest/'scratch'/f.relative_to(source/'scratch');target.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(f,target);digest=streamsha(f)
                        if streamsha(target)!=digest:raise ValueError('Restart copy differs')
                        copied[str(f.relative_to(source/'scratch'))]=dict(sha256=digest,bytes=f.stat().st_size)
                core.dump(dest/'restart_copy.json',dict(source=str((source/'scratch').relative_to(ROOT)),files=copied,parent_output_sha256=completed['output_sha256']))
                job['action']='continue_clean_time_limit_stop';job['restart_copy_sha256']=core.sha(dest/'restart_copy.json');restarts+=1
            else:
                if (source/'pw.out').exists():raise ValueError('Unfinished original case has no outcome; inspect it')
                (dest/'scratch').mkdir();job['action']='new_registered_case'
            unchanged=lambda s:[line for line in s.splitlines() if not re.match(r'\s*(outdir|max_seconds|restart_mode)\s*=',line)]
            if unchanged(original)!=unchanged(text):raise ValueError('Unexpected physical input edit')
            (dest/'input.in').write_text(text);job['input_sha256']=core.sha(dest/'input.in')
            job['input_data']['control'].update(outdir=str(dest/'scratch'),max_seconds=MAX_SECONDS,restart_mode='restart' if completed else 'from_scratch')
    core.dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(registered=True,reused_converged=reused,resumed_checkpoints=restarts,cases=30)))


def worker(system):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));protocol=core.load(OUT/'protocol.json')
    for name,h in protocol['scripts_sha256'].items():
        if core.sha(Path(__file__).with_name(name))!=h:raise ValueError('Registered code changed')
    if core.sha(core.QE/'bin/pw.x')!=protocol['qe_binary_sha256']:raise ValueError('QE changed')
    for item in core.load(core.PSEUDO/'prepared_manifest.json')['selected'][core.PROFILES[system]['functional']].values():
        if core.sha(ROOT/item['path'])!=item['sha256']:raise ValueError('Pseudopotential changed')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');env['PATH']=str(core.QE/'bin')+os.pathsep+env['PATH']
    results={}
    for job in protocol['jobs'][system]:
        d=OUT/system/job['key'];finish=d/'completed.json'
        if core.sha(d/'input.in')!=job['input_sha256']:raise ValueError('Input changed')
        if finish.exists():
            result=core.load(finish)
            if not result['passed'] or not result['magnetic_audit']['passed'] or core.sha(ROOT/result['output_path'])!=result['output_sha256']:raise ValueError('Prior result failed or changed')
            results[job['key']]=result;continue
        if (d/'pw.out').exists():raise FileExistsError('Partial case requires process inspection, not restart')
        if 'restart_copy_sha256' in job:
            if core.sha(d/'restart_copy.json')!=job['restart_copy_sha256']:raise ValueError('Restart receipt changed')
            for name,item in core.load(d/'restart_copy.json')['files'].items():
                if streamsha(d/'scratch'/name)!=item['sha256']:raise ValueError('Restart electronic state changed before launch')
        core.dump(OUT/system/'status.json',dict(phase='SCF',worker_pid=os.getpid(),case=job['key'],action=job['action'],completed=len(results)))
        start=time.time()
        with (d/'pw.out').open('xb') as log:
            process=subprocess.Popen([str(core.QE/'bin/pw.x'),'-in',str(d/'input.in')],cwd=d,env=env,stdout=log,stderr=subprocess.STDOUT)
            core.dump(d/'process.json',dict(pid=process.pid,worker_pid=os.getpid(),started_epoch=start));code=process.wait()
        result=dict(exit_code=code,seconds=time.time()-start,output_path=str((d/'pw.out').relative_to(ROOT)),output_sha256=core.sha(d/'pw.out'),input_sha256=job['input_sha256'],reused=False)
        try:
            if code!=0:raise RuntimeError(f'QE returned {code}')
            result.update(decode(d/'pw.out',job,system));result['passed']=True
        except Exception as exc:result.update(passed=False,error=repr(exc))
        core.dump(finish,result);results[job['key']]=result
        print(json.dumps(dict(system=system,case=job['key'],passed=result['passed'],seconds=result['seconds'],magnetic=result.get('magnetic_audit'))),flush=True)
        if not result['passed'] or not result['magnetic_audit']['passed']:
            core.dump(OUT/system/'status.json',dict(phase='needs_diagnosis',worker_pid=os.getpid(),case=job['key'],completed=len(results)));return
    core.OUT=OUT;core.dump(OUT/system/'completed.json',core.summarize(system,protocol,results))
    core.dump(OUT/system/'status.json',dict(phase='complete',worker_pid=os.getpid(),SCFs=len(results)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');parser.add_argument('--system',choices=list(core.PROFILES));args=parser.parse_args()
    if args.register:register()
    elif args.system:worker(args.system)
    else:parser.error('Choose --register or --system')
