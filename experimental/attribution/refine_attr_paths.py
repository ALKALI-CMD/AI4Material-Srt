"""Complete registered follow-up: 42 geometries x 16 original MACE weights.

Keep the original selected edges. Recompute global and deletion paths on a
shared nested 33/65/129-point grid, retaining signs, nodes and all failures.
This is model-computation diagnosis, not physical bond energy or retraining.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import datetime
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'results/attribution_external_panel_20261117'
OUT=ROOT/'results/attribution_path_refinement_20261119'
PRE=ROOT/'results/attribution_path_refinement_preflight_20261119_v2'
ASSET=ROOT/'.model-assets/attribution_mace_mp0_20231210.model'
ASSET_SHA='2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736'
LEVELS=(33,65,129)
UUID='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(p,value):
    data=json.dumps(value,indent=2,allow_nan=False)+'\n'
    temp=p.with_name(p.name+'.tmp');temp.write_text(data);temp.replace(p)


def selections(row):
    a=np.asarray(row['attribution']);d=np.asarray(row['distances_A']);n=len(a)
    assert n==len(d)==len(row['keys']) and n>=10 and np.isfinite(a).all() and np.isfinite(d).all()
    return {'top':np.argsort(-abs(a),kind='stable')[:10].tolist(),
            'nearest':np.argsort(d,kind='stable')[:10].tolist()}


def prior_record(row):
    sets=selections(row);ten=next(v for v in row['interventions']['rows'] if v['k']==10)
    result=dict(model=row['model_name'],sample=row['sample'],formula=row['formula'],sets=sets)
    for name,ids in sets.items():
        vals=[row['attribution'][i] for i in ids];s=math.fsum(vals);a=math.fsum(abs(v) for v in vals)
        response=ten['delta_top' if name=='top' else 'delta_nearest']
        result[name]=dict(signed_sum_eV=s,sum_absolute_eV=a,response_absolute_eV=response,
                         cancellation_fraction=1-abs(s)/a if a else None,
                         positive=sum(v>0 for v in vals),negative=sum(v<0 for v in vals),
                         magnitude_mismatch_eV=abs(abs(s)-response))
    return result


def sample_paths(evaluate,n_pairs,sets,points=129):
    """evaluate(g) returns a scalar energy and the full gate gradient."""
    assert points>=3 and all((points-1)%(n-1)==0 for n in LEVELS if n<=points)
    basis=np.zeros((n_pairs,3))
    basis[sets['top'],0]=1;basis[sets['nearest'],1]=1;basis[:,2]=1
    answer={}
    for name in ['global','delete_top','delete_nearest']:
        if name=='delete_nearest' and set(sets['top'])==set(sets['nearest']):
            answer[name]=dict(alias='delete_top');continue
        energies=[];projections=[]
        for t in np.linspace(0.,1.,points):
            gate=np.full(n_pairs,t) if name=='global' else np.ones(n_pairs)-t*basis[:,0 if name=='delete_top' else 1]
            energy,gradient=evaluate(gate)
            gradient=np.asarray(gradient)
            assert gradient.shape==(n_pairs,) and np.isfinite(gradient).all() and math.isfinite(energy)
            energies.append(float(energy));projections.append((gradient@basis).tolist())
        answer[name]=dict(energies_eV=energies,projected_derivatives_eV=projections)
    return answer


def resolve(nodes,name):
    row=nodes[name]
    return nodes[row['alias']] if 'alias' in row else row


def reduce_nodes(row,nodes):
    old=prior_record(row);g=resolve(nodes,'global');points=len(g['energies_eV'])
    assert points==129
    for name in nodes:
        v=resolve(nodes,name)
        assert np.asarray(v['projected_derivatives_eV']).shape==(points,3)
        assert len(v['energies_eV'])==points and np.isfinite(v['energies_eV']).all()
        assert np.isfinite(v['projected_derivatives_eV']).all()
    full=g['energies_eV'][-1];closed=g['energies_eV'][0]
    signed={name:full-resolve(nodes,'delete_'+name)['energies_eV'][-1] for name in ['top','nearest']}
    replay={'full_energy_eV':abs(full-row['energy_full']),'closed_energy_eV':abs(closed-row['energy_closed'])}
    for name in ['top','nearest']:
        replay[name+'_path_start_eV']=abs(resolve(nodes,'delete_'+name)['energies_eV'][0]-full)
        replay[name+'_absolute_response_eV']=abs(abs(signed[name])-old[name]['response_absolute_eV'])
    levels=[];trapezoid=getattr(np,'trapezoid',None) or np.trapz
    for n in LEVELS:
        stride=(points-1)//(n-1)
        ints={name:trapezoid(np.asarray(resolve(nodes,name)['projected_derivatives_eV'])[::stride],dx=1/(n-1),axis=0).tolist() for name in nodes}
        rec=dict(points=n,global_projected_integrals_eV=ints['global'],
                 global_closure_relative=abs(ints['global'][2]-(full-closed))/max(abs(full-closed),1e-12))
        for index,name in enumerate(['top','nearest']):
            d=ints['delete_'+name][index];a=ints['global'][index]
            rec[name]=dict(global_attribution_sum_eV=a,deletion_path_integral_eV=d,
                           signed_endpoint_response_eV=signed[name],global_minus_endpoint_eV=a-signed[name],
                           global_minus_deletion_integral_eV=a-d,
                           deletion_closure_relative=abs(d-signed[name])/max(abs(signed[name]),1e-12))
        if n==row['integration_points']:
            for name in ['top','nearest']:
                replay[name+'_original_global_integral_eV']=abs(rec[name]['global_attribution_sum_eV']-old[name]['signed_sum_eV'])
            replay['all_original_global_integrals_eV']=abs(ints['global'][2]-math.fsum(row['attribution']))
        levels.append(rec)
    assert len(replay)==9
    changes=[]
    for low,high in zip(levels,levels[1:]):
        item=dict(points_from=low['points'],points_to=high['points'])
        for name in ['top','nearest']:
            change=abs(high[name]['global_attribution_sum_eV']-low[name]['global_attribution_sum_eV'])
            gap=abs(high[name]['global_minus_endpoint_eV'])
            item[name]=dict(global_selected_sum_change_eV=change,
                            deletion_integral_change_eV=abs(high[name]['deletion_path_integral_eV']-low[name]['deletion_path_integral_eV']),
                            empirical_change_to_gap_ratio=change/gap if gap else None)
        changes.append(item)
    return dict(prior=old,levels=levels,refinement_changes=changes,replay_differences=replay,
                original_replay_passed=all(v<=1e-8 for v in replay.values()),
                finest_path_closures_passed=levels[-1]['global_closure_relative']<=1e-3 and all(levels[-1][name]['deletion_closure_relative']<=1e-3 for name in ['top','nearest']),
                integration_error_bound_established=False,
                interpretation='Nested-grid changes are empirical, not rigorous integration-error bounds. No Hessian tensor is measured and no physical causality is claimed.')


def original():
    import external_attribution_panel as prior
    p=read(OLD/'protocol.json');end=read(OLD/'completed.json');prior.verify(p)
    assert end['cases']==672 and len(p['runs'])==16 and len(p['panel'])==42
    assert sha(OLD/'protocol.json')==end['protocol_sha256'] and sha(OLD/'summary.json')==end['summary_sha256']
    expected={f"{run['variant']}{'_seed'+str(run['seed']) if run['seed'] is not None else ''}_sample{s['index']:02}.json" for run in p['runs'] for s in p['panel']}
    assert expected==set(end['results_sha256'])
    for name,h in end['results_sha256'].items():assert sha(OLD/'cases'/name)==h,name
    return p,end


def wait_gpu(status_path):
    while True:
        fields=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=uuid,driver_version,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
        assert fields[0]==UUID and fields[1]=='535.129.03'
        big=[]
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:cmd=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
            except (FileNotFoundError,PermissionError):continue
            if any(v.endswith('/npt_heating_cooling.py') for v in cmd) and '--tier' in cmd and cmd[cmd.index('--tier')+1]=='size_check':big.append(int(p.name))
        if float(fields[2])>=60000 and not big:return
        dump(status_path,dict(at_utc=now(),phase='waiting_for_GPU_headroom',pid=os.getpid(),free_MiB=float(fields[2]),actual_large_MD_pids=big))
        time.sleep(20)


def evaluate_case(calc,model,sample,old):
    import torch
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from atomlens.gating import EdgeGater,_batch_and_pair_info,canonical_pair_keys,edge_index_shifts
    if hasattr(model,'formula'):model.formula=sample['formula']
    calc.reset();atoms=AseAtomsAdaptor.get_atoms(Structure.from_dict(sample['structure']))
    data,pair_ids=_batch_and_pair_info(calc,atoms)
    keys=canonical_pair_keys(pair_ids,*edge_index_shifts(data))
    assert json.loads(json.dumps(keys))==old['keys']
    dtype=data['positions'].dtype;device=data['positions'].device
    assert dtype==torch.float64 and str(device)=='cuda:0'
    n=int(pair_ids.max())+1;ids=torch.as_tensor(pair_ids,device=device)
    gater=EdgeGater(calc);gater.install();torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    try:
        def evaluate(values):
            gate=torch.tensor(values,dtype=dtype,device=device,requires_grad=True)
            gater.set_edge_gate(gate[ids])
            energy=model(data,training=False,compute_force=False)['energy'].sum()
            grad,=torch.autograd.grad(energy,gate)
            return float(energy.detach().cpu()),grad.detach().cpu().numpy()
        nodes=sample_paths(evaluate,n,selections(old))
    finally:gater.remove()
    result=reduce_nodes(old,nodes)
    result.update(nodes=nodes,model=old['model_name'],run=old['run'],sample=sample['index'],formula=sample['formula'],
                  source_id=sample['source_id'],source_structure_sha256=sample['structure_sha256'],
                  seconds=time.monotonic()-started,peak_GPU_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2)
    return result


def restore(run,p,formula):
    # Same reconstruction as the frozen checkpoint loader; explicit project
    # asset avoids reading/downloading model weights in the old root cache.
    import torch
    from mace.calculators import MACECalculator
    from atomlens.training.checkpoint import InferenceModel
    from atomlens.training.magnetic_mace import MagneticMACE
    assert sha(ASSET)==ASSET_SHA
    calc=MACECalculator(model_paths=str(ASSET),device='cuda',default_dtype='float64')
    model=calc.models[0]
    if run.get('output'):
        path=ROOT/run['output']/'best.pt';assert sha(path)==run['best_checkpoint_sha256']
        state=torch.load(path,map_location='cuda',weights_only=False)
        variant=state['config']['variant'];assert variant==run['variant'] and formula in state['config']['materials']
        auxiliary=variant in ['auxiliary','fusion']
        if variant in ['magnetic','auxiliary','fusion']:model=MagneticMACE(model,aux_dim=2 if auxiliary else 0)
        elif variant=='capacity':
            from atomlens.training.capacity_mace import add_capacity_readout
            model=add_capacity_readout(model)
        else:assert variant=='efs'
        model.load_state_dict(state['model'],strict=True);model.eval()
        model=InferenceModel(model,formula,auxiliary);calc.models=[model];calc.reset()
    else:
        h=hashlib.sha256()
        for key,value in sorted(model.state_dict().items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
        assert h.hexdigest()==p['foundation_state_dict_sha256']
    model.eval()
    return calc,model


def setup_torch():
    import torch
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    torch.set_num_threads(2)
    return torch


def preflight():
    torch=setup_torch();p,end=original();assert not PRE.exists();PRE.mkdir()
    tests=subprocess.run([sys.executable,'-m','pytest','-q',str(Path(__file__).with_name('test_attribution_paths_20261119.py'))],cwd=ROOT,capture_output=True,text=True)
    dump(PRE/'component_tests.json',dict(exit_code=tests.returncode,stdout=tests.stdout,stderr=tests.stderr))
    assert tests.returncode==0
    frozen=p['runs'][0];assert frozen['variant']=='frozen_mace'
    biggest=max(p['panel'],key=lambda s:s['n_atoms'])['index']
    chosen=[(frozen,0),(frozen,12),(frozen,biggest),(next(r for r in p['runs'] if r['variant']=='fusion' and r['seed']==17),12)]
    records=[]
    for run,index in chosen:
        wait_gpu(PRE/'status.json');s=p['panel'][index]
        name=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        row=read(OLD/'cases'/f'{name}_sample{index:02}.json')
        calc,model=restore(run,p,s['formula'])
        result=evaluate_case(calc,model,s,row)
        target=PRE/f'{name}_sample{index:02}.json';dump(target,result)
        records.append(dict(file=target.name,sha256=sha(target),original_replay_passed=result['original_replay_passed'],
                            finest_path_closures_passed=result['finest_path_closures_passed'],seconds=result['seconds'],peak_GPU_allocated_MiB=result['peak_GPU_allocated_MiB']))
        del model,calc;gc.collect();torch.cuda.empty_cache()
        print(json.dumps(records[-1]),flush=True)
    passed=all(r['original_replay_passed'] for r in records)
    dump(PRE/'completed.json',dict(at_utc=now(),passed=passed,cases=records,component_tests_sha256=sha(PRE/'component_tests.json'),
        source_sha256={f.name:sha(f) for f in [Path(__file__),Path(__file__).with_name('test_attribution_paths_20261119.py')]},
        model_asset_sha256=sha(ASSET),model_asset=str(ASSET.relative_to(ROOT)),
        note='Preflight covers three materials, the largest registered structure and a trained fusion model. Explicit project-local initialization has unchanged bytes/state. Closure failures are numerical results, not grounds for selecting a different panel.'))
    assert passed


def register():
    p,end=original();pre=read(PRE/'completed.json');assert pre['passed'] and not OUT.exists()
    for name,h in pre['source_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==h
    for r in pre['cases']:assert sha(PRE/r['file'])==r['sha256']
    assert pre['model_asset_sha256']==sha(ASSET)==ASSET_SHA
    deps=[Path(__file__),Path(__file__).with_name('test_attribution_paths_20261119.py'),OLD/'protocol.json',OLD/'completed.json',OLD/'summary.json',PRE/'completed.json',PRE/'component_tests.json',ASSET,ASSET.parent/'attribution_initialization_copy.json']
    protocol=dict(at_utc=now(),original_protocol_sha256=end['protocol_sha256'],original_completion_sha256=sha(OLD/'completed.json'),
        runs=p['runs'],samples=p['panel'],cases=672,source_sha256={str(f.relative_to(ROOT)):sha(f) for f in deps},
        original_result_hashes=end['results_sha256'],levels=list(LEVELS),paths=['global','delete_top','delete_nearest'],
        projected_columns=['original_top10','original_nearest10','all_edges'],
        selection='Retain all original 672 combinations and both original stable-sort sets. Identical sets reuse the identical deletion path, with an explicit alias. No new ranking or outcome selection.',
        replay_absolute_limit_eV=1e-8,closure_relative_limit=1e-3,
        closure_convention='Uses the existing global-IG relative closure convention for this new path diagnostic. Does not replace any previous intervention outcome, symmetry criterion or physical gate.',
        resources=dict(CUDA_VISIBLE_DEVICES='0',gpu_uuid=UUID,driver_version='535.129.03',minimum_free_GPU_MiB=60000,torch_threads=2,max_workers=1),
        limitations='Post hoc numerical mechanism diagnosis. Nested-grid change is not a rigorous error bound; full Hessian not measured; not real bond energies or physical causality. No retraining.',
        failure_policy='Identity/infrastructure errors stop without automatic retry. Numerical replay and closure failures remain in all-case summaries; no case exclusion or threshold relaxation.')
    OUT.mkdir();(OUT/'cases').mkdir();dump(OUT/'protocol.json',protocol)
    priors=[prior_record(read(OLD/'cases'/n)) for n in sorted(end['results_sha256'])]
    dump(OUT/'prior_gap_records.json',dict(at_utc=now(),source_completion_sha256=sha(OLD/'completed.json'),cases=priors))
    print(json.dumps(dict(registered=True,cases=672,protocol_sha256=sha(OUT/'protocol.json'))))


def verify(p):
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
    original()


def summarize(p):
    rows=[read(f) for f in sorted((OUT/'cases').glob('*.json'))]
    assert len({(r['model'],r['sample']) for r in rows})==len(rows)
    for r in rows:assert r['protocol_sha256']==sha(OUT/'protocol.json')
    result=dict(at_utc=now(),expected_cases=672,completed_cases=len(rows),
                original_replay_passed=sum(r['original_replay_passed'] for r in rows),
                finest_path_closures_passed=sum(r['finest_path_closures_passed'] for r in rows),
                by_material={f:dict(cases=sum(r['formula']==f for r in rows),original_replay_passed=sum(r['formula']==f and r['original_replay_passed'] for r in rows),finest_path_closures_passed=sum(r['formula']==f and r['finest_path_closures_passed'] for r in rows)) for f in ['SrMnO3','LaMnO3','CsPbI3']})
    dump(OUT/'summary.json',result)
    return result


def run():
    import fcntl
    torch=setup_torch();p=read(OUT/'protocol.json');verify(p);oldp,_=original()
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not list((OUT/'cases').glob('*.json')),'No automatic restart; inspect prior outputs'
        try:
            for modelrun in p['runs']:
                verify(p);calc=model=None
                name=modelrun['variant']+(f"_seed{modelrun['seed']}" if modelrun['seed'] is not None else '')
                for sample in p['samples']:
                    wait_gpu(OUT/'status.json')
                    filename=f"{name}_sample{sample['index']:02}.json";source=OLD/'cases'/filename
                    assert sha(source)==p['original_result_hashes'][filename]
                    old=read(source);assert old['run']==modelrun and old['source_id']==sample['source_id']
                    if model is None:calc,model=restore(modelrun,oldp,sample['formula'])
                    dump(OUT/'status.json',dict(at_utc=now(),phase='path_refinement',pid=os.getpid(),model=name,sample=sample['index'],formula=sample['formula']))
                    result=evaluate_case(calc,model,sample,old)
                    result.update(original_result_sha256=sha(source),protocol_sha256=sha(OUT/'protocol.json'))
                    target=OUT/'cases'/filename;assert not target.exists();dump(target,result)
                    print(json.dumps(dict(model=name,sample=sample['index'],seconds=result['seconds'],replay=result['original_replay_passed'],closure=result['finest_path_closures_passed'])),flush=True)
                    torch.cuda.empty_cache()
                del model,calc;gc.collect();torch.cuda.empty_cache();summarize(p)
            verify(p);s=summarize(p);assert s['completed_cases']==672
            dump(OUT/'completed.json',dict(at_utc=now(),cases=672,summary_sha256=sha(OUT/'summary.json'),protocol_sha256=sha(OUT/'protocol.json'),
                 results_sha256={f.name:sha(f) for f in sorted((OUT/'cases').glob('*.json'))},scope=p['limitations']))
            dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))
        except Exception as exc:
            dump(OUT/'status.json',dict(at_utc=now(),phase='needs_diagnosis',pid=os.getpid(),error=repr(exc)));raise


def launch():
    p=read(OUT/'protocol.json');verify(p);assert not (OUT/'launch.json').exists()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    command=[str(ROOT/'.venv-gpu/bin/python'),str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    proc=Path('/proc')/str(child.pid);ticks=int((proc/'stat').read_text().split(')')[1].split()[19])
    receipt=dict(at_utc=now(),pid=child.pid,start_ticks=ticks,command=command,protocol_sha256=sha(OUT/'protocol.json'))
    dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for name in ['preflight','register','launch','run']:group.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.preflight:preflight()
    elif args.register:register()
    elif args.launch:launch()
    else:run()
