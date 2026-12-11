"""Check that zero auxiliary weight recovers matching E/F/S-only controls.

This is an implementation diagnostic after training, not a selection score.
Compare the actual epoch-20 energy-backbone tensors, not only epoch-0 winners.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import hashlib
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/auxiliary_weight_study_20261117'
PRIMARY = ROOT / 'results/bounded_training_20261116'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    rows = []
    for finish in sorted((OUT / 'runs').glob('*/completed.json')):
        folder = finish.parent; manifest = read(folder / 'manifest.json'); config = manifest['config']
        if config['weights']['magnetic'] != 0 or config['variant'] not in ['magnetic', 'fusion']:
            continue
        variant = 'efs' if config['variant'] == 'magnetic' else 'auxiliary'
        reference = PRIMARY / f"{variant}_lr{config['learning_rate']:.0e}_seed{config['seed']}"
        if not (reference / 'completed.json').exists():
            continue
        ref_manifest = read(reference / 'manifest.json')
        for key in ['scales', 'initialization_state_dict_sha256', 'split_sha256']:
            if manifest[key] != ref_manifest[key]:raise ValueError('Control provenance mismatch')
        for key in ['seed', 'epochs', 'learning_rate', 'gradient_clip', 'weights', 'energy_reference']:
            if config[key] != ref_manifest['config'][key]:raise ValueError('Control training settings differ')
        history = [json.loads(s) for s in (folder / 'history.jsonl').read_text().splitlines()]
        old = [json.loads(s) for s in (reference / 'history.jsonl').read_text().splitlines()]
        if [r['epoch'] for r in history] != list(range(1, 21)) or [r['epoch'] for r in old] != list(range(1, 21)):
            raise ValueError('Control epoch coverage incomplete')
        states = [torch.load(p / 'last.pt', map_location='cpu', weights_only=False) for p in [folder, reference]]
        if any(s['epoch'] != 20 for s in states):raise ValueError('Must compare trained endpoint')
        new = {k.removeprefix('backbone.'): v for k, v in states[0]['model'].items() if k.startswith('backbone.')}
        previous = states[1]['model'] if variant == 'efs' else {
            k.removeprefix('backbone.'): v for k, v in states[1]['model'].items() if k.startswith('backbone.')}
        if set(new) != set(previous):raise ValueError('Energy-backbone tensor names differ')
        maximum = 0.; tensors = 0; elements = 0
        for key in new:
            a, b = new[key], previous[key]
            if a.shape != b.shape or a.dtype != b.dtype:raise ValueError('Backbone tensor shape/dtype differs')
            if a.is_floating_point():
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite backbone')
                if a.numel():maximum = max(maximum, float((a-b).abs().max()))
            elif not torch.equal(a, b):
                raise ValueError('Integer model buffer differs')
            tensors += 1; elements += a.numel()
        rows.append(dict(new_run=str(folder.relative_to(ROOT)), reference=str(reference.relative_to(ROOT)),
            epochs_compared=20, endpoint_epoch=20, tensors_compared=tensors, tensor_elements_compared=elements,
            maximum_backbone_tensor_difference=maximum,
            maximum_validation_score_difference=max(abs(a['validation']['selection_efs_score']-b['validation']['selection_efs_score']) for a,b in zip(history,old)),
            maximum_training_loss_difference=max(abs(a['train_loss']-b['train_loss']) for a,b in zip(history,old)),
            source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [folder/'last.pt',reference/'last.pt',folder/'history.jsonl',reference/'history.jsonl']}))
    if not rows:raise ValueError('No complete matched zero-weight controls yet')
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), comparisons=rows,
        implementation_diagnostic_only=True, used_for_model_selection=False, script_sha256=sha(Path(__file__)),
        interpretation='Report numerical differences directly. These matched zero-loss controls check the training mechanism; they do not establish positive-weight benefits or generalization.')
    path=OUT/'zero_weight_equivalence_audit.json';temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
    print(json.dumps(dict(comparisons=len(rows),max_backbone_difference=max(r['maximum_backbone_tensor_difference'] for r in rows),
                         max_validation_score_difference=max(r['maximum_validation_score_difference'] for r in rows))))


if __name__ == '__main__':
    main()
