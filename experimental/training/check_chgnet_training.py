"""Real training-record CHGNet gradients; no optimizer update or test evaluation."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import torch

from atomlens.models import calculator_by_name
from atomlens.training.chgnet_training import record_forward
from atomlens.training.data_loss import multitask_loss

torch.set_default_dtype(torch.float32)
calc = calculator_by_name('chgnet',device='cuda')
model = calc.model
model.train()
rows = [json.loads(line) for line in Path('data/mptrj/prepared/train.jsonl').read_text().splitlines()]
results = []
for formula in ['SrMnO3','LaMnO3','CsPbI3']:
    row = next(r for r in rows if r['formula']==formula)
    model.zero_grad(set_to_none=True)
    output,target = record_forward(row,model)
    scale = dict.fromkeys(['energy','forces','stress','magnetic'],1.)
    loss,parts = multitask_loss(output,target,scale,scale)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(float(g.square().sum()) for g in gradients)>0
    if model.composition_model is not None:
        assert all(p.grad is None for p in model.composition_model.parameters())
    results.append(dict(formula=formula,finite_joint_backward=True,
        magnetic_shape=list(output['magnetic_moment_magnitude'].shape),
        task_mse={k:float(v.detach()) for k,v in parts.items()}))
destination = Path('results/chgnet_training_preflight_20261116.json')
destination.write_text(json.dumps(dict(scope='Three real training records, backward only; no accuracy/generalization claim',results=results),indent=2)+'\n')
print(destination.read_text())
