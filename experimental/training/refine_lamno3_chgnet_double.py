"""One further displacement halving for all four La CHGNet failures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse,gc,json,os,subprocess,sys
import numpy as np
import chgnet_large_cell_float64 as previous
core=previous.core
ROOT=previous.ROOT
PARENT=previous.OUT
OUT=ROOT/'results/lamno3_chgnet_double_refinement_20261118'
AUDIT=ROOT/'results/chgnet_large_precision_final_audit_20261118/audit.json'


def verify(protocol):
    assert core.sha(PARENT/'protocol.json')==protocol['parent_protocol_sha256']
    assert core.sha(PARENT/'completed.json')==protocol['parent_completion_sha256']
    assert core.sha(AUDIT)==protocol['parent_audit_sha256']
    assert core.sha(Path(__file__))==protocol['source_sha256']
    if previous.actual_dependency(PARENT)['live']:raise RuntimeError('Parent worker is still live')
    previous.verify_sources(core.read(PARENT/'protocol.json'))
    for name,digest in protocol['parent_job_completions_sha256'].items():
        assert core.sha(PARENT/name/'completed.json')==digest


def register():
    if previous.actual_dependency(PARENT)['live']:raise RuntimeError('Parent still live')
    parent=core.read(PARENT/'protocol.json');end=core.read(PARENT/'completed.json');audit=core.read(AUDIT)
    assert end['cases']==40 and audit['completion_sha256']==core.sha(PARENT/'completed.json')
    assert audit['force_arrays_verified']==9640 and len(audit['jobs'])==8
    jobs=[j for j in parent['jobs'] if j['system']=='LaMnO3'];assert len(jobs)==4
    for job in jobs:
        name=job['system']+'__'+job['name'];done=core.read(PARENT/name/'completed.json')
        assert not done['passed'] and next(r for r in audit['jobs'] if r['job']==name)['passed'] is False
    protocol=dict(registered_at_utc=previous.now(),jobs=jobs,
        cases=[dict(name='sc4_d000078125',supercell=[4,4,4],distance_A=.000078125,headroom_MiB=24000),
               dict(name='sc5_d000078125',supercell=[5,5,5],distance_A=.000078125,headroom_MiB=40000)],
        registered_cases=8,thresholds=parent['thresholds'],qpoints=parent['qpoints'],
        parent_protocol_sha256=core.sha(PARENT/'protocol.json'),parent_completion_sha256=core.sha(PARENT/'completed.json'),
        parent_audit_sha256=core.sha(AUDIT),source_sha256=core.sha(Path(__file__)),
        parent_job_completions_sha256={j['system']+'__'+j['name']:core.sha(PARENT/(j['system']+'__'+j['name'])/'completed.json') for j in jobs},
        acceptance='At 5^3, compare old h=0.00015625 to new h=0.000078125 A. Also require new 4^3->5^3 size convergence. Same original max/RMS thresholds. Report 4^3 displacement comparison too. Do not replace earlier failed results.',
        preserved='Same weights, selected model-relaxed geometries, masses, float64 first-derivative force interface, deterministic torch settings, all Cartesian +/- forces, ASR10 and 64 q points.',
        resources='One GPU, serial cases, existing per-case free/cache memory-headroom checks; two torch CPU threads.',
        scope='Numerical convergence extension only. Retained-initialization checkpoints are not training gains. No DFT agreement or phase stability claim.')
    OUT.mkdir(exist_ok=False);core.dump(OUT/'protocol.json',protocol);verify(protocol)
    print(json.dumps(dict(registered=True,cases=8,protocol_sha256=core.sha(OUT/'protocol.json'))))


def run():
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    protocol=core.read(OUT/'protocol.json');verify(protocol)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);core.reconstruct=previous.reconstruct
    parent=core.read(PARENT/'protocol.json');results={}
    for job in protocol['jobs']:
        name=job['system']+'__'+job['name'];folder=OUT/name;folder.mkdir(exist_ok=False)
        atoms=core.load_atoms(ROOT/job['structure_path'])
        calc,model=core.restore(job['run'],ROOT,job['formula'])
        assert previous.canonical_hash(model,torch.float32)==parent['foundation_sha256']
        precise=previous.CHGNetFirstDerivativeCalculator(model,torch.float64)
        identity=dict(system=job['system'],name=job['name'],structure_sha256=job['structure_sha256'],run=job['run'],
                      precision='float64_deterministic_first_derivative',protocol_sha256=core.sha(OUT/'protocol.json'))
        completed={};arrays={};baselines={}
        for spec in protocol['cases']:
            case={k:v for k,v in spec.items() if k!='headroom_MiB'}
            wrapper=previous.HeadroomForces(precise,spec['headroom_MiB']);torch.cuda.reset_peak_memory_stats()
            record=core.run_case(wrapper,atoms,case,folder/case['name'],OUT/'status.json',identity)
            completed[case['name']]=record
            with np.load(folder/case['name']/'phonons.npz') as data:
                arrays[case['name']]=data['frequencies_THz'].copy();baselines[case['name']]=data['undisplaced_forces'].copy()
            del wrapper;gc.collect();torch.cuda.empty_cache()
        old=core.read(PARENT/name/'completed.json');comparisons=[]
        for size in [4,5]:
            oldname=f'sc{size}_d00015625';newname=f'sc{size}_d000078125'
            path=PARENT/name/oldname/'phonons.npz';assert core.sha(path)==old['cases'][oldname]['arrays_sha256']
            with np.load(path) as data:
                np.testing.assert_allclose(data['undisplaced_forces'],baselines[newname],atol=1e-10,rtol=0)
                arrays['parent_'+oldname]=data['frequencies_THz'].copy()
            comparisons.append(dict(left='parent_'+oldname,right=newname,kind='displacement'))
        comparisons.append(dict(left='sc4_d000078125',right='sc5_d000078125',kind='supercell'))
        for check in comparisons:
            delta=arrays[check['left']]-arrays[check['right']]
            maximum=float(abs(delta).max());rms=float(np.sqrt(np.mean(delta**2)));kind=check['kind']
            check.update(max_THz=maximum,RMS_THz=rms,passed=maximum<=protocol['thresholds'][kind+'_max_THz'] and rms<=protocol['thresholds'][kind+'_RMS_THz'])
        ph=core.build(atoms,completed['sc5_d000078125']['case'])
        with np.load(folder/'sc5_d000078125/phonons.npz') as data:ph.force_constants=data['asr_compact_force_constants']
        nodes,path=core.generic_path();freq=ph.run_qpoints(path).frequencies
        np.savez_compressed(folder/'final_path.npz',qpoints=path,path_nodes=nodes,frequencies_THz=freq)
        outcome=dict(job=job,cases=completed,comparisons=comparisons,passed=all(comparisons[i]['passed'] for i in [1,2]),
                     original_failure_retained=True,final_path_sha256=core.sha(folder/'final_path.npz'))
        core.dump(folder/'completed.json',outcome);results[name]=dict(path=str((folder/'completed.json').relative_to(ROOT)),sha256=core.sha(folder/'completed.json'))
        del calc,model,precise,atoms,ph;gc.collect();torch.cuda.empty_cache()
    verify(protocol)
    core.dump(OUT/'completed.json',dict(cases=8,results=results,protocol_sha256=core.sha(OUT/'protocol.json')))
    core.dump(OUT/'status.json',dict(phase='complete',at_utc=previous.now()))


def launch():
    verify(core.read(OUT/'protocol.json'))
    if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    with (OUT/'worker.log').open('xb') as log:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=process.pid,command=command,at_utc=previous.now(),protocol_sha256=core.sha(OUT/'protocol.json'))
    core.dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
