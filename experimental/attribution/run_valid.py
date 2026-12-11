"""Resumable, deterministic CPU validation of pretrained force-field attribution."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
import numpy as np
import torch
from ase.io import write

from atomlens.environment import collect_environment
from atomlens.models import calculator_by_name
from atomlens.structures import tilted_cspbi3
from atomlens.gating import (edge_gate_integrated_gradients, _batch_and_pair_info,
                            canonical_pair_keys, edge_index_shifts, pair_distances,
                            EdgeGater, mace_gated_energy)
from atomlens.chgnet_gating import (chgnet_edge_gate_integrated_gradients,
                                   chgnet_bond_info, ChgnetEdgeGater, chgnet_gated_energy)
from atomlens.channel_gating import channel_integrated_gradients
from atomlens.channels import mace_message_channel_norms
from atomlens.metrics import spearman_correlation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/validation'
CONFIG = dict(angles=[0,4,8,12,16], strains=[-.02,0,.02], seeds=[None,17,29,43],
              sigma=.03, n=2, initial_points=33, max_points=129,
              residual_target=1e-3, random_repeats=30, ks=[5,10,20])


def dump(path, value):
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, default=convert, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def samples():
    for angle in CONFIG['angles']:
        for strain in CONFIG['strains']:
            for seed in CONFIG['seeds']:
                perfect=tilted_cspbi3(n=2,tilt_deg=angle,a=6.29*(1+strain))
                if seed is not None:
                    perfect.positions += np.random.default_rng(seed).normal(0,.03,perfect.positions.shape)
                for state in ['perfect','vacancy']:
                    atoms=perfect.copy()
                    if state=='vacancy': del atoms[2]
                    name=f'a{angle:02d}_s{round(strain*100):+03d}_r{seed or 0:02d}_{state}'
                    meta=dict(id=name,angle=angle,strain=strain,seed=seed,state=state,n_atoms=len(atoms))
                    yield meta,atoms


def extract(calc, atoms, model, points):
    if model=='mace-mp':
        result=edge_gate_integrated_gradients(calc,atoms,n_steps=points)
        data,pids=_batch_and_pair_info(calc,atoms)
        keys=canonical_pair_keys(pids,*edge_index_shifts(data))
        _,_,dist=pair_distances(calc,atoms,pids)
    else:
        result=chgnet_edge_gate_integrated_gradients(calc,atoms,n_steps=points)
        info=chgnet_bond_info(calc,atoms)
        keys,dist=info['keys'],info['distances']
    result['keys']=keys;result['distances']=dist
    result['relative_residual']=abs(result['completeness_residual'])/max(abs(result['energy_full']-result['energy_closed']),1e-12)
    return result


def controls(calc,atoms,model,r,seed):
    gater=EdgeGater(calc) if model=='mace-mp' else ChgnetEdgeGater(calc)
    energy=mace_gated_energy if model=='mace-mp' else chgnet_gated_energy
    n=len(r['attribution']);rank=np.argsort(-np.abs(r['attribution']))
    near=np.argsort(r['distances'])
    norms=None
    if model=='mace-mp':
        channels=mace_message_channel_norms(calc,atoms)
        pids=r['pair_ids'];count=np.bincount(pids,minlength=n)
        norms=np.bincount(pids,weights=channels['layers'][0]['edge_overall_norms'],minlength=n)/count
    rng=np.random.default_rng(seed);gater.install();rows=[]
    try:
        base=energy(calc,atoms,gater)
        def intervention(indices):
            gate=np.ones(n);gate[indices]=0
            return abs(energy(calc,atoms,gater,gate)-base)
        for k in CONFIG['ks']:
            random=[intervention(rng.choice(n,k,replace=False)) for _ in range(CONFIG['random_repeats'])]
            row=dict(k=k,top=intervention(rank[:k]),bottom=intervention(rank[-k:]),
                     distance=intervention(near[:k]),random=random)
            if norms is not None: row['norm']=intervention(np.argsort(-norms)[:k])
            rows.append(row)
    finally: gater.remove()
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['mace-mp','chgnet'],required=True)
    args=parser.parse_args();model=args.model
    torch.set_num_threads(2);torch.set_default_dtype(torch.float64 if model=='mace-mp' else torch.float32)
    calc=calculator_by_name(model,device='cpu',float64=model=='mace-mp')
    source=hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT/'src/atomlens').glob('*.py')))).hexdigest()
    weights=hashlib.sha256()
    network=calc.models[0] if model=='mace-mp' else calc.model
    for key,tensor in sorted(network.state_dict().items()):
        weights.update(key.encode());weights.update(tensor.detach().cpu().numpy().tobytes())
    manifest=dict(config=CONFIG,model=model,source_sha256=source,state_dict_sha256=weights.hexdigest(),
                  environment=collect_environment(),dtype=str(next(network.parameters()).dtype),device='cpu')
    manifest_path=OUT/model/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old['source_sha256']!=source or old['config']!=CONFIG:
            raise RuntimeError('Source/config changed: archive old run before restarting')
    dump(manifest_path,manifest)
    all_samples=list(samples());completed=0
    for meta,atoms in all_samples:
        destination=OUT/model/'samples'/f"{meta['id']}.json"
        if destination.exists(): completed+=1;continue
        start=time.time();r=extract(calc,atoms,model,33)
        points=33
        while r['relative_residual']>CONFIG['residual_target'] and points<129:
            points=2*points-1;r=extract(calc,atoms,model,points)
        selected=meta['strain']==0 and meta['angle'] in [0,8,16] and meta['seed'] in [None,17]
        extra={}
        if selected:extra['faithfulness']=controls(calc,atoms,model,r,17)
        if model=='mace-mp' and selected:
            c=channel_integrated_gradients(calc,atoms,n_steps=points)
            extra['channels']=dict(layout=c['layout'],energy_full=c['energy_full'],energy_closed=c['energy_closed'],
                                   completeness=c['completeness'],names=c['channels'],
                                   attribution=c['attribution_per_layer_channel'],
                                   edge_sum_max_error=float(np.max(abs(c['attribution_total']-r['attribution']))))
        destination.parent.mkdir(parents=True,exist_ok=True)
        write(OUT/model/'samples'/f"{meta['id']}.extxyz",atoms)
        dump(destination,dict(meta=meta,points=points,seconds=time.time()-start,result=r,**extra))
        completed+=1;print(f'{model} {completed}/{len(all_samples)} {meta["id"]} residual={r["relative_residual"]:.3g}',flush=True)
    # Direct integral convergence on undisturbed and perturbed cases.
    for meta,atoms in all_samples:
        if meta['strain']!=0 or meta['angle'] not in [0,16] or meta['seed'] is not None or meta['state']!='vacancy':continue
        destination=OUT/model/f"convergence_{meta['id']}.json"
        if destination.exists():continue
        rows=[]
        for points in [9,17,33,65,129]:
            r=extract(calc,atoms,model,points)
            rows.append(dict(points=points,residual=r['completeness_residual'],relative_residual=r['relative_residual'],attribution=r['attribution']))
        dump(destination,dict(meta=meta,rows=rows))
    # Rotation/translation/atom permutation: canonical periodic edge identity.
    for meta,atoms in all_samples:
        if meta['strain']!=0 or meta['angle'] not in [0,16] or meta['seed']!=17:continue
        destination=OUT/model/f"symmetry_{meta['id']}.json"
        if destination.exists():continue
        base=extract(calc,atoms,model,33);base_map=dict(zip(base['keys'],base['attribution']))
        rng=np.random.default_rng(101);q,_=np.linalg.qr(rng.normal(size=(3,3)))
        if np.linalg.det(q)<0:q[:,0]*=-1
        transforms={}
        transformed=atoms.copy();transformed.positions=atoms.positions@q.T;transformed.set_cell(atoms.cell.array@q.T)
        transforms['rotation']=(transformed,np.arange(len(atoms)))
        transformed=atoms.copy();transformed.translate([.321,-.179,.463]);transforms['translation']=(transformed,np.arange(len(atoms)))
        permutation=rng.permutation(len(atoms));transforms['permutation']=(atoms[permutation],permutation)
        rows=[]
        for name,(transformed,mapping) in transforms.items():
            r=extract(calc,transformed,model,33);aligned=[];expected=[]
            for key,value in zip(r['keys'],r['attribution']):
                i,j,shift=int(mapping[key[0]]),int(mapping[key[1]]),tuple(key[2])
                if i>j or (i==j and shift<(0,0,0)):i,j,shift=j,i,tuple(-v for v in shift)
                canonical=(i,j,shift)
                if canonical in base_map:expected.append(base_map[canonical]);aligned.append(value)
            rows.append(dict(transform=name,n_common=len(aligned),n_base=len(base_map),energy_error=abs(r['energy_full']-base['energy_full']),
                             attribution_max_error=float(np.max(np.abs(np.array(aligned)-expected))),spearman=spearman_correlation(aligned,expected)))
        dump(destination,dict(meta=meta,rows=rows))
    dump(OUT/model/'completed.json',dict(samples=completed,expected=len(all_samples),source_sha256=source))
    print(model,'DONE',flush=True)

if __name__=='__main__':main()
