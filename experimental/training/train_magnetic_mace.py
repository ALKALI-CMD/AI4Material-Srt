"""Single-GPU MACE fine-tuning with grouped data, validation selection and provenance."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from atomlens.environment import collect_environment
from atomlens.models import calculator_by_name
from atomlens.training.data_loss import record_to_batch, multitask_loss
from atomlens.training.magnetic_mace import MagneticMACE


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_scales(rows):
    formulas = sorted({r['formula'] for r in rows})
    deviations = []
    for formula in formulas:
        values = np.array([r['raw_energy_per_atom_eV'] for r in rows if r['formula']==formula])
        deviations.extend((values-values.mean()).tolist())
    def rms(values, floor):
        return max(float(np.sqrt(np.mean(np.square(values)))),floor) if values else floor
    return dict(energy=rms(deviations,.01),
        forces=rms([v for r in rows for row in r['forces_eV_per_A'] for v in row],.1),
        stress=rms([v for r in rows if r['stress_GPa'] is not None for row in r['stress_GPa'] for v in row],.1),
        magnetic=rms([v for r in rows for v,m in zip(r['magnetic_magnitude_muB'],r['magnetic_mask']) if m],.1))


def verify_splits(splits, expected):
    for name, rows in splits.items():
        if not rows or {r['formula'] for r in rows} != set(expected):
            raise ValueError(f'{name} must contain all requested materials; do not split frames as fallback')
    for field in ['material_id','task_id','geometry_id']:
        owners = {}
        for name,rows in splits.items():
            for row in rows:
                if owners.setdefault(row[field],name) != name:
                    raise ValueError(f'Cross-split {field}')


def evaluate(model,calc,rows,auxiliary,scales,weights):
    model.eval()
    metrics = {}
    score = []
    for row in rows:
        data,target = record_to_batch(row,calc,auxiliary)
        output = model(data,training=False,compute_force=True,compute_stress=True)
        _,parts = multitask_loss(output,target,scales,weights)
        # Shared E/F/S selection criterion; auxiliary targets never select best weights.
        score.append(sum(float(parts[k].detach())/scales[k]**2 for k in ['energy','forces','stress']))
        from ase import units
        entry = dict(energy_eV_per_atom=float((output['energy'][0]/target['n_atoms']-target['energy_per_atom']).abs().detach()),
            forces_eV_per_A=float((output['forces']-target['forces']).abs().mean().detach()),
            stress_GPa=None if target['stress'] is None else float((output['stress'].reshape(3,3)/units.GPa-target['stress']).abs().mean().detach()),
            magnetic_muB=None)
        mask = target['magnetic_mask']
        if weights['magnetic'] and mask.any() and 'magnetic_moment_magnitude' in output:
            entry['magnetic_muB'] = float((output['magnetic_moment_magnitude'][mask]-target['magnetic'][mask]).abs().mean().detach())
        metrics.setdefault(row['formula'],[]).append(entry)
    summary = {}
    for formula, entries in metrics.items():
        summary[formula] = dict(n_structures=len(entries))
        for task in entries[0]:
            values = [entry[task] for entry in entries if entry[task] is not None]
            summary[formula][task] = dict(structure_macro_MAE=float(np.mean(values)) if values else None,
                                          labeled_structures=len(values))
    return dict(selection_efs_score=float(np.mean(score)),by_formula=summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get('energy_reference') != 'raw_vasp':
        raise ValueError('MACE training requires explicit raw_vasp energy convention')
    if config['epochs'] < 1 or config['learning_rate'] <= 0 or config['gradient_clip'] <= 0:
        raise ValueError('Epochs, learning rate and gradient limit must be positive')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len([v for v in visible if v.strip()])>2:
        raise ValueError('At most two GPUs per process')
    if args.output.exists():
        raise FileExistsError('Choose a fresh output directory; existing run will not be overwritten')
    folder = Path(config['data_dir'])
    splits = {name:load(folder/f'{name}.jsonl') for name in ['train','validation','test']}
    verify_splits(splits,config['materials'])
    seed = config['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    calc = calculator_by_name('mace-mp',device='cuda',float64=True)
    initial_weights = hashlib.sha256()
    for name,value in sorted(calc.models[0].state_dict().items()):
        initial_weights.update(name.encode())
        initial_weights.update(value.detach().cpu().numpy().tobytes())
    variant = config['variant']
    if variant not in ['efs','magnetic','auxiliary','fusion','capacity']:
        raise ValueError('Unknown architecture variant')
    auxiliary = variant in ['auxiliary','fusion']
    magnetic = variant in ['magnetic','fusion']
    model = MagneticMACE(calc.models[0],aux_dim=2 if auxiliary else 0) if magnetic else calc.models[0]
    if variant=='capacity':
        from atomlens.training.capacity_mace import add_capacity_readout
        model = add_capacity_readout(model)
    if auxiliary and not magnetic:
        # Use the shared wrapper to safely set/clear per-structure conditions.
        model = MagneticMACE(calc.models[0],aux_dim=2)
        for p in model.magnetic_head.parameters():
            p.requires_grad_(False)
    for name,p in model.named_parameters():
        p.requires_grad_(not (variant=='auxiliary' and name.startswith('magnetic_head.')))
    weights = dict(config['weights'])
    if not magnetic and weights['magnetic'] != 0:
        raise ValueError('Nonmagnetic variants must disable magnetic loss')
    if magnetic and not any(any(r['magnetic_mask']) for r in splits['train']):
        raise ValueError('Magnetic task has no training labels')
    scales = train_scales(splits['train'])
    optimizer = torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    args.output.mkdir(parents=True)
    source = Path(__file__).resolve().parents[2]/'src/atomlens'
    provenance = dict(config=config,scales=scales,environment=collect_environment(),
        initialization_state_dict_sha256=initial_weights.hexdigest(),
        source_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(source.rglob('*.py')))).hexdigest(),
        split_sha256={name:hashlib.sha256((folder/f'{name}.jsonl').read_bytes()).hexdigest() for name in splits},
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        capacity_control=getattr(model,'capacity_control_spec',None),
        training_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        data_scope='MPtrj overlaps foundation pretraining; held-out from this fine-tuning only',
        selection='minimum validation normalized E/F/S score; test never used for selection',
        fixed_input='nominal formal oxidation states and known mask; no DFT magnetic target inputs')
    (args.output/'manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    initial = evaluate(model,calc,splits['validation'],auxiliary,scales,weights)
    (args.output/'initial_validation.json').write_text(json.dumps(initial,indent=2)+'\n')
    best = initial['selection_efs_score']
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=0,
                    validation=initial,config=config,scales=scales),args.output/'best.pt')
    start = time.time()
    for epoch in range(config['epochs']):
        model.train()
        order = list(range(len(splits['train'])))
        random.Random(seed+epoch).shuffle(order)
        losses = []
        for index in order:
            row = splits['train'][index]
            data,target = record_to_batch(row,calc,auxiliary)
            optimizer.zero_grad(set_to_none=True)
            output = model(data,training=True,compute_force=True,compute_stress=True)
            loss,_ = multitask_loss(output,target,scales,weights)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(model,calc,splits['validation'],auxiliary,scales,weights)
        record = dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation=validation,
            seconds=time.time()-start,cuda_peak_bytes=torch.cuda.max_memory_allocated())
        with (args.output/'history.jsonl').open('a') as log:
            log.write(json.dumps(record,allow_nan=False)+'\n')
        state = dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,
                     validation=validation,config=config,scales=scales)
        torch.save(state,args.output/'last.pt.tmp')
        (args.output/'last.pt.tmp').replace(args.output/'last.pt')
        if validation['selection_efs_score']<best:
            best = validation['selection_efs_score']
            torch.save(state,args.output/'best.pt.tmp')
            (args.output/'best.pt.tmp').replace(args.output/'best.pt')
        print(json.dumps(record),flush=True)
    checkpoint = torch.load(args.output/'best.pt',map_location='cuda',weights_only=False)
    model.load_state_dict(checkpoint['model'])
    final = dict(best_epoch=checkpoint['epoch'],best_validation=checkpoint['validation'],
                 retained_initialization=checkpoint['epoch']==0,
                 test_status='not evaluated; hyperparameters must be locked first')
    if config.get('evaluate_test',False):
        final['test'] = evaluate(model,calc,splits['test'],auxiliary,scales,weights)
        final['test_status'] = 'evaluated once with validation-selected checkpoint'
    (args.output/'completed.json').write_text(json.dumps(final,indent=2)+'\n')


if __name__=='__main__':
    main()
