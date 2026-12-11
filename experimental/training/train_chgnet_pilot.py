"""Native CHGNet control: same fixed split, steps, optimizer and E/F/S/M weights."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from ase import units
from atomlens.models import calculator_by_name
from atomlens.environment import collect_environment
from atomlens.training.chgnet_training import record_forward
from atomlens.training.data_loss import multitask_loss
from train_magnetic_mace import load, train_scales, verify_splits


def evaluate(model, rows, scales, weights):
    model.eval()
    entries, scores = {}, []
    for row in rows:
        output, target = record_forward(row, model)
        _, parts = multitask_loss(output, target, scales, weights)
        scores.append(sum(float(parts[k].detach())/scales[k]**2 for k in ['energy','forces','stress']))
        mask = target['magnetic_mask']
        metrics = dict(
            energy_eV_per_atom=float((output['energy'].sum()/target['n_atoms']-target['energy_per_atom']).abs().detach()),
            forces_eV_per_A=float((output['forces']-target['forces']).abs().mean().detach()),
            stress_GPa=None if target['stress'] is None else float((output['stress'].reshape(3,3)/units.GPa-target['stress']).abs().mean().detach()),
            magnetic_muB=float((output['magnetic_moment_magnitude'][mask]-target['magnetic'][mask]).abs().mean().detach()) if mask.any() else None)
        entries.setdefault(row['formula'], []).append(metrics)
    summary = {}
    for formula, records in entries.items():
        summary[formula] = dict(n_structures=len(records))
        for name in records[0]:
            values = [r[name] for r in records if r[name] is not None]
            summary[formula][name] = dict(structure_macro_MAE=float(np.mean(values)) if values else None,
                                         labeled_structures=len(values))
    return dict(selection_efs_score=float(np.mean(scores)), by_formula=summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    assert config['energy_reference']=='mp2020_corrected' and config['variant']=='chgnet_efsm'
    if config.get('evaluate_test', False):
        raise ValueError('Test evaluation is separate from this pilot')
    visible = [x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x.strip()]
    if not visible or len(visible)>2:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to at most two GPUs')
    if args.output.exists():
        raise FileExistsError(args.output)
    if config['epochs']<1 or config['learning_rate']<=0 or config['gradient_clip']<=0:
        raise ValueError('Invalid optimizer budget')
    seed = config['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    folder = Path(config['data_dir'])
    splits = {name:load(folder/f'{name}.jsonl') for name in ['train','validation','test']}
    verify_splits(splits, config['materials'])
    # Use exactly the MACE training-set normalizers for comparable E/F/S scores.
    # CHGNet retains its native MP2020-corrected target; never fit a test offset.
    scales = train_scales(splits['train'])
    weights = config['weights']
    calc = calculator_by_name('chgnet', device='cuda')
    model = calc.model
    # Respect the official fixed composition reference; train the neural backbone.
    frozen = [name for name,p in model.named_parameters() if not p.requires_grad]
    assert all(name.startswith('composition_model.') for name in frozen)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config['learning_rate'])
    checksum = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        checksum.update(name.encode()); checksum.update(value.detach().cpu().numpy().tobytes())
    args.output.mkdir(parents=True)
    project = Path(__file__).resolve().parents[2]
    source_files = sorted((project/'src/atomlens').rglob('*.py'))+[Path(__file__),project/'experimental/training/train_magnetic_mace.py']
    manifest = dict(config=config,scales=scales,environment=collect_environment(),
        initialization_state_dict_sha256=checksum.hexdigest(),
        split_sha256={name:hashlib.sha256((folder/f'{name}.jsonl').read_bytes()).hexdigest() for name in splits},
        source_sha256={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),frozen_parameters=frozen,
        selection='minimum validation normalized E/F/S; magnetic error reported separately',
        scale_reference='Shared raw-VASP within-formula training dispersion and E/F/S/M scales from MACE pilot',
        data_scope='MPtrj overlaps foundation pretraining; held out from fine-tuning only')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    initial = evaluate(model,splits['validation'],scales,weights)
    (args.output/'initial_validation.json').write_text(json.dumps(initial,indent=2)+'\n')
    def save(name, epoch, validation):
        state = dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                     validation=validation,config=config,scales=scales)
        temp = args.output/f'{name}.tmp'
        torch.save(state,temp); temp.replace(args.output/name)
    save('best.pt',0,initial)
    best = initial['selection_efs_score']
    start = time.time()
    for epoch in range(config['epochs']):
        model.train()
        order = list(range(len(splits['train'])))
        random.Random(seed+epoch).shuffle(order)
        losses = []
        for i in order:
            optimizer.zero_grad(set_to_none=True)
            output,target = record_forward(splits['train'][i],model)
            loss,_ = multitask_loss(output,target,scales,weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(model,splits['validation'],scales,weights)
        record = dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation=validation,
                      seconds=time.time()-start,cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                      optimizer_steps=(epoch+1)*len(order))
        with (args.output/'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record,allow_nan=False)+'\n')
        save('last.pt',epoch+1,validation)
        if validation['selection_efs_score']<best:
            best = validation['selection_efs_score']; save('best.pt',epoch+1,validation)
        print(json.dumps(record),flush=True)
    state = torch.load(args.output/'best.pt',map_location='cuda',weights_only=False)
    model.load_state_dict(state['model'],strict=True)
    # A fresh forward verifies the checkpoint can reproduce its stored validation score.
    restored = evaluate(model,splits['validation'],scales,weights)
    gap = abs(restored['selection_efs_score']-state['validation']['selection_efs_score'])
    if gap>1e-5:
        raise ValueError(f'Reloaded validation score differs: {gap}')
    result = dict(best_epoch=state['epoch'],best_validation=restored,retained_initialization=state['epoch']==0,
                  checkpoint_score_error=gap,test_status='not evaluated; hyperparameters must be locked first')
    (args.output/'completed.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
