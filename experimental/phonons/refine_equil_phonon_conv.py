"""Separate finite-displacement/size follow-up for the 11 failed equilibria."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import equilibrium_phonons as core
from equilibrium_phonons_asr_refinement import reconstruct

ROOT=core.ROOT
PARENT=ROOT/'results/equilibrium_phonons_asr_refinement_20261116'
OUT=ROOT/'results/equilibrium_phonon_convergence_followup_20261117'


def register():
    if OUT.exists():raise FileExistsError('Follow-up already exists')
    complete=core.read(PARENT/'completed.json');parent=core.read(PARENT/'protocol.json');jobs=[]
    if core.sha(PARENT/'protocol.json')!=complete['protocol_sha256']:raise ValueError('Parent protocol changed')
    for item in complete['results'].values():
        file=ROOT/item['path']
        if core.sha(file)!=item['sha256']:raise ValueError('Parent summary changed')
        record=core.read(file)
        if record['final_numerical_checks_passed']:continue
        job=record['job'];chg='chgnet' in job['name']
        cases=[dict(name='sc4_d00125',supercell=[4,4,4],distance_A=.00125),
               dict(name='sc4_d000625',supercell=[4,4,4],distance_A=.000625)]
        if chg:
            cases += [dict(name='sc4_d0003125',supercell=[4,4,4],distance_A=.0003125),
                      dict(name='sc3_d000625',supercell=[3,3,3],distance_A=.000625),
                      dict(name='sc3_d0003125',supercell=[3,3,3],distance_A=.0003125)]
            pairs=[['sc4_d00125','sc4_d000625','displacement'],['sc4_d000625','sc4_d0003125','displacement'],
                   ['sc3_d000625','sc4_d000625','supercell'],['sc3_d0003125','sc4_d0003125','supercell']]
            final='sc4_d0003125';accept=[1,3]
        else:
            cases += [dict(name='sc5_d000625',supercell=[5,5,5],distance_A=.000625)]
            pairs=[['sc4_d00125','sc4_d000625','displacement'],['sc4_d000625','sc5_d000625','supercell']]
            final='sc5_d000625';accept=[0,1]
        jobs.append(dict(job=job,cases=cases,pairs=pairs,accept_comparisons=accept,final_case=final,
                         original_comparisons=record['comparisons'],parent_result_sha256=core.sha(file)))
    if len(jobs)!=11:raise ValueError('Expected exactly 11 failed model/material checks')
    protocol=dict(jobs=jobs,parent_protocol_sha256=core.sha(PARENT/'protocol.json'),parent_completion_sha256=core.sha(PARENT/'completed.json'),
        original_failure_count=len(jobs),new_cases=sum(len(j['cases']) for j in jobs),thresholds=core.LIMITS,
        initialization_hashes=parent['initialization_hashes'],qpoints=core.QPOINTS.tolist(),
        scripts_sha256={n:core.sha(Path(__file__).with_name(n)) for n in ['refine_equilibrium_phonon_convergence.py','equilibrium_phonons.py','equilibrium_phonons_asr_refinement.py','evaluate_bounded_test.py']},
        reason='Original 69/80 equilibria passed. Three MACE cases need smaller displacement, with an additional 5^3 size check. Eight CHGNet cases need displacement refinement and repeat 3^3-to-4^3 comparison at the same small step. Preserve all primary failures and report residual failure/roundoff if present.',
        limits='No precision casting, changed weights, geometry adjustment or threshold relaxation. CHGNet 5^3 would exceed the measured 80GB GPU budget (~46.7GB at 4^3 for Sr), so test size convergence at refined steps on registered 3^3 and 4^3 cells. Failure does not establish stability.',
        scope='Model numerical convergence only. No matched DFT or finite-temperature stability claim.')
    OUT.mkdir();core.dump(OUT/'protocol.json',protocol);print(json.dumps(dict(jobs=len(jobs),cases=protocol['new_cases'])))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.register:register();return
    if not args.resume:parser.error('Need prior registration and --resume')
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:raise ValueError('Explicit GPU limit required')
    import torch
    core.locked_runs(ROOT);core.reconstruct=reconstruct;protocol=core.read(OUT/'protocol.json');results={}
    for n,h in protocol['scripts_sha256'].items():
        if core.sha(Path(__file__).with_name(n))!=h:raise ValueError('Code changed')
    if core.sha(PARENT/'completed.json')!=protocol['parent_completion_sha256']:raise ValueError('Parent results changed')
    for plan in protocol['jobs']:
        job=plan['job'];key=job['system']+'__'+job['name'];folder=OUT/key;folder.mkdir(exist_ok=True)
        if core.sha(ROOT/job['structure_path'])!=job['structure_sha256']:raise ValueError('Relaxed geometry changed')
        atoms=core.load_atoms(ROOT/job['structure_path']);calc=model=None;cases={}
        identity={k:job[k] for k in ['system','name','chosen_case','structure_sha256','run']}
        for case in plan['cases']:
            directory=folder/case['name'];finish=directory/'completed.json'
            if finish.exists():
                saved=core.read(finish)
                if saved['identity']!=identity or saved['case']!=case or core.sha(directory/'phonons.npz')!=saved['arrays_sha256']:raise ValueError('Saved follow-up changed')
                cases[case['name']]=saved;continue
            if calc is None:
                calc,model=core.restore(job['run'],ROOT,job['formula'])
                if not job['run'].get('output'):
                    h=hashlib.sha256()
                    for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
                    if h.hexdigest()!=protocol['initialization_hashes']['chgnet' if 'chgnet' in job['name'] else 'mace']:raise ValueError('Foundation changed')
            torch.cuda.reset_peak_memory_stats();value=core.run_case(calc,atoms,case,directory,OUT/'status.json',identity)
            cases[case['name']]=value;print(json.dumps(dict(job=key,case=case['name'],seconds=value['seconds'],minimum_THz=value['minimum_frequency_THz'])),flush=True)
            gc.collect();torch.cuda.empty_cache()
        comparisons=[]
        for left,right,kind in plan['pairs']:
            delta=np.load(folder/left/'phonons.npz')['frequencies_THz']-np.load(folder/right/'phonons.npz')['frequencies_THz']
            maximum=float(abs(delta).max());rms=float(np.sqrt(np.mean(delta**2)))
            comparisons.append(dict(left=left,right=right,kind=kind,max_THz=maximum,RMS_THz=rms,passed=maximum<=core.LIMITS[kind+'_max_THz'] and rms<=core.LIMITS[kind+'_RMS_THz']))
        final=cases[plan['final_case']];ph=core.build(atoms,final['case'])
        ph.force_constants=np.load(folder/plan['final_case']/'phonons.npz')['asr_compact_force_constants']
        nodes,path=core.generic_path();frequencies=ph.run_qpoints(path).frequencies
        np.savez_compressed(folder/'final_path.npz',qpoints=path,path_nodes=nodes,frequencies_THz=frequencies)
        saved=dict(job=job,cases=cases,comparisons=comparisons,final_case=plan['final_case'],passed=all(comparisons[i]['passed'] for i in plan['accept_comparisons']),
            final_path_sha256=core.sha(folder/'final_path.npz'),parent_failure_retained=True)
        core.dump(folder/'completed.json',saved);results[key]=dict(path=str((folder/'completed.json').relative_to(ROOT)),sha256=core.sha(folder/'completed.json'))
        del calc,model,atoms,ph;gc.collect();torch.cuda.empty_cache()
    core.locked_runs(ROOT);core.dump(OUT/'completed.json',dict(jobs=len(results),cases=protocol['new_cases'],results=results,protocol_sha256=core.sha(OUT/'protocol.json')))
    core.dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),jobs=len(results)))


if __name__=='__main__':main()
