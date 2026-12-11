"""Validation-only, fixed-panel attribution comparison before/after fine-tuning."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from atomlens.models import calculator_by_name
from atomlens.training.checkpoint import load_trained_calculator
from atomlens.gating import (edge_gate_integrated_gradients, _batch_and_pair_info,
    canonical_pair_keys, edge_index_shifts, faithfulness_curve)
from atomlens.channel_gating import channel_integrated_gradients
from evaluate_frozen_baselines import errors


def dump(path,value):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value,default=convert,indent=2,allow_nan=False)+'\n')


root = Path('results/interpretability_posttraining_pilot_20261116')
root.mkdir(exist_ok=False)
dataset = Path('data/mptrj/prepared/validation.jsonl')
rows = [json.loads(line) for line in dataset.read_text().splitlines()]
selected = []
for formula in sorted({r['formula'] for r in rows}):
    materials = sorted({r['material_id'] for r in rows if r['formula']==formula})[:3]
    for material in materials:
        selected.append(min((r for r in rows if r['formula']==formula and r['material_id']==material),
                            key=lambda r:r['frame_id']))
checkpoints = {name:Path(f'results/training_pilot_20261116/{name}_seed17/best.pt') for name in ['efs','fusion']}
dump(root/'manifest.json',dict(selection='First lexical frame of first up to three validation material IDs per formula; no metric-based selection',
    samples=[{k:r[k] for k in ['formula','material_id','frame_id']} for r in selected],
    dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
    checkpoint_sha256={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in checkpoints.items()},
    scope='Single-seed pilot, validation panel; model interventions, not physical bond energies',
    steps=[33,65,129],relative_residual_target=1e-3,random_repeats=30))
all_results = {}
for name in ['pretrained','efs','fusion']:
    for index,record in enumerate(selected):
        formula = record['formula']
        calc = calculator_by_name('mace-mp',device='cuda',float64=True) if name=='pretrained' else load_trained_calculator(checkpoints[name],formula)
        atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(record['structure']))
        atoms.calc = calc
        prediction_error = errors(record,atoms,energy_reference='raw_vasp')
        for points in [33,65,129]:
            attribution = edge_gate_integrated_gradients(calc,atoms,n_steps=points)
            relative = abs(attribution['completeness_residual'])/max(abs(attribution['energy_full']-attribution['energy_closed']),1e-12)
            if relative<=1e-3:break
        data,pids = _batch_and_pair_info(calc,atoms)
        keys = canonical_pair_keys(pids,*edge_index_shifts(data))
        channels = channel_integrated_gradients(calc,atoms,n_steps=points)
        sum_error = float(np.max(abs(channels['attribution_total']-attribution['attribution'])))
        assert sum_error<1e-8
        share = np.abs(channels['attribution_per_layer_channel']).sum(axis=0)
        share = share/share.sum() if share.sum() else share
        fidelity = faithfulness_curve(calc,atoms,attribution['attribution'],ks=[10],n_random=30,seed=17)
        result = dict(sample=index,model=name,formula=formula,material_id=record['material_id'],frame_id=record['frame_id'],
            keys=keys,attribution=attribution['attribution'],points=points,relative_residual=relative,
            integral_pass=relative<=1e-3,channel_sum_max_error=sum_error,
            channel_names=channels['channels'],channel_absolute_share=share,
            energy_full=attribution['energy_full'],energy_closed=attribution['energy_closed'],
            prediction_error=prediction_error,faithfulness=fidelity)
        dump(root/f'{name}_sample{index}.json',result)
        all_results[name,index] = result
        print(name,formula,index,'relative residual',relative,flush=True)
comparisons = []
for name in ['efs','fusion']:
    for index,record in enumerate(selected):
        left,right = all_results['pretrained',index],all_results[name,index]
        assert left['keys']==right['keys']
        a,b = np.abs(left['attribution']),np.abs(right['attribution'])
        k = min(10,len(a))
        strict_a,strict_b = set(np.argsort(-a,kind='stable')[:k]),set(np.argsort(-b,kind='stable')[:k])
        expanded_a = set(np.flatnonzero(a>=np.sort(a)[-k]-1e-8*max(a.max(),1.)))
        expanded_b = set(np.flatnonzero(b>=np.sort(b)[-k]-1e-8*max(b.max(),1.)))
        rho = float(spearmanr(a,b).statistic)
        comparisons.append(dict(model=name,sample=index,formula=record['formula'],
            spearman_absolute=rho if np.isfinite(rho) else None,
            top10_jaccard=len(strict_a&strict_b)/len(strict_a|strict_b),
            boundary_tie_expanded_jaccard=len(expanded_a&expanded_b)/len(expanded_a|expanded_b),
            all_integrals_pass=left['integral_pass'] and right['integral_pass'],
            energy_MAE_change=right['prediction_error']['energy_eV_per_atom']-left['prediction_error']['energy_eV_per_atom']))
dump(root/'completed.json',dict(samples=len(selected),comparisons=comparisons,
    max_relative_residual=max(r['relative_residual'] for r in all_results.values()),
    max_channel_sum_error=max(r['channel_sum_max_error'] for r in all_results.values())))
print('COMPLETED',flush=True)
