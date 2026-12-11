"""Actual fixed-weight restoration and force-interface checks on three fixtures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc
from pathlib import Path
import time
import numpy as np
import evaluate_matched_model_phonons as panel

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/matched_model_runtime_preflight_20261117'


def main():
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Exactly one visible GPU required')
    if OUT.exists():raise FileExistsError('Runtime preflight exists; retain and inspect')
    OUT.mkdir();torch.set_num_threads(2)
    runs,_=panel.locked_runs(ROOT)
    chosen=[r for r in runs if r['seed']==17 and r['variant'] in ['efs','magnetic','auxiliary','fusion','capacity','chgnet_efsm']]
    chosen += [dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)]
    jobs=panel.model_jobs(chosen,'primary');assert len(jobs)==10
    foundation=panel.dft.read(ROOT/'results/bounded_test_20261116/protocol.json')['foundation_state_dict_sha256']
    grid=panel.dft.read(ROOT/'results/qe_distortion_grid_20261117/protocol.json');results=[]
    for system in panel.SYSTEMS:
        raw=next(j for j in grid['jobs'][system] if len(j['aliases'])==4)
        atoms=panel.dft.ref.from_record(dict(raw['structure'],initial_magnetic_moments_muB=raw['initial_magnetic_moments_muB']))
        atoms.positions[2,1]+=.005
        for job in jobs:
            while torch.cuda.mem_get_info()[0]/2**20<12000:
                panel.dft.dump(OUT/'status.json',dict(phase='waiting_for_memory',pid=os.getpid(),at_utc=panel.dft.now()));time.sleep(15)
            panel.dft.dump(OUT/'status.json',dict(phase='actual_force_check',pid=os.getpid(),system=system,model=job['name'],at_utc=panel.dft.now()))
            calc,model,identity=panel.restore_exact(job,'CsPbI3' if system=='CsPbI3_black' else system,foundation)
            a=atoms.copy();a.calc=calc;force=a.get_forces()
            if force.shape!=(40,3) or not np.isfinite(force).all():raise ValueError('Model force interface failed')
            parity=None
            if job['precision']=='promoted64':
                _,native=calc.evaluate(a,native_force_graph=True)
                parity=float(abs(force-native).max())
                if parity>1e-10:raise ValueError('Promoted64 force graph mismatch')
            result=dict(system=system,job=job['name'],identity=identity,passed=True,shape=list(force.shape),
                max_force_eV_per_A=float(abs(force).max()),native64_parity_eV_per_A=parity)
            results.append(result);panel.dft.dump(OUT/'progress.json',dict(results=results))
            del a,calc,model;gc.collect();torch.cuda.empty_cache()
    panel.dft.dump(OUT/'completed.json',dict(passed=True,at_utc=panel.dft.now(),checks=len(results),results=results,
        sources_sha256={n:panel.dft.sha(ROOT/'experimental/.original'/n) for n in ['evaluate_matched_model_phonons.py','validate_matched_model_runtime.py','matched_model_phonon_case.py']},
        scope='Thirty actual GPU force evaluations cover all primary architecture families and three fixture materials, including native/promoted CHGNet. These are 40-atom cubic fixtures, not future DFT-relaxed cells or full phonon convergence. Selected follow-up checkpoints will be validated separately at runtime.'))
    panel.dft.dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),at_utc=panel.dft.now()))
    print('Thirty actual model-interface checks passed',flush=True)


if __name__=='__main__':main()
