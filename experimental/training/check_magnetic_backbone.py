"""Real-model architecture check; synthetic targets are not accuracy evidence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import json
from pathlib import Path

import torch
from atomlens.models import calculator_by_name
from atomlens.structures import cubic_cspbi3
from atomlens.training.magnetic_mace import MagneticMACE, masked_task_mse

torch.manual_seed(17)
calc = calculator_by_name('mace-mp', device='cuda', float64=True)
atoms = cubic_cspbi3()
atoms.positions[2, 2] += 0.03
baseline = calc.models[0]
reference = baseline(calc._atoms_to_batch(atoms).to_dict(), training=False,
                     compute_force=True)
rows = []
for aux_dim in [0, 2]:
    model = MagneticMACE(copy.deepcopy(baseline), aux_dim=aux_dim)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    before = {name: p.detach().clone() for name, p in model.backbone.named_parameters()}
    data = calc._atoms_to_batch(atoms).to_dict()
    if aux_dim:
        data['node_aux'] = torch.zeros((len(atoms), aux_dim), device='cuda', dtype=torch.float64)
    output = model(data, training=True, compute_force=True, compute_stress=True)
    energy_error = float((output['energy'] - reference['energy']).abs().max().detach())
    force_error = float((output['forces'] - reference['forces']).abs().max().detach())
    assert energy_error < 1e-9 and force_error < 1e-9
    magnetic = output['magnetic_moment_magnitude']
    assert magnetic.shape == (len(atoms),) and torch.isfinite(magnetic).all()
    # Synthetic target tests gradient connectivity only, never material accuracy.
    target = torch.ones_like(magnetic)
    loss = masked_task_mse(magnetic, target, torch.ones_like(magnetic, dtype=torch.bool))
    # Nonzero synthetic residuals exercise E/F/S second derivatives together.
    assert output['stress'] is not None and torch.isfinite(output['stress']).all()
    joint_loss = loss + (output['energy'] - output['energy'].detach() + .01).square().mean()
    joint_loss = joint_loss + (output['forces'] - output['forces'].detach() + .01).square().mean()
    joint_loss = joint_loss + (output['stress'] - output['stress'].detach() + .001).square().mean()
    assert torch.isfinite(joint_loss)
    joint_loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    grad = sum(float(p.grad.detach().square().sum()) for p in model.backbone.parameters()
               if p.grad is not None)
    assert grad > 0
    optimizer.step()
    update = sum(float((p.detach() - before[name]).square().sum())
                 for name, p in model.backbone.named_parameters())
    assert update > 0
    assert aux_dim == 0 or model.backbone.node_embedding.features is None
    # Missing values must not enter the loss or contaminate gradients.
    probe = torch.tensor([1., 2., 3.], device='cuda', requires_grad=True)
    masked_loss = masked_task_mse(probe, torch.tensor([0., float('nan'), 2.], device='cuda'),
                                 torch.tensor([True, False, True], device='cuda'))
    masked_loss.backward()
    assert torch.isfinite(probe.grad).all() and probe.grad[1] == 0
    missing = masked_task_mse(probe, torch.full_like(probe, float('nan')),
                             torch.zeros_like(probe, dtype=torch.bool))
    assert missing == 0
    rows.append(dict(aux_dim=aux_dim, energy_error_eV=energy_error,
                     force_error_eV_per_A=force_error, backbone_gradient_squared=grad,
                     backbone_update_squared=update, masked_labels_check=True,
                     joint_energy_force_stress_magnetic_backward=True,
                     synthetic_gradient_check=True))
destination = Path('results/training_architecture_check_20261116.json')
destination.write_text(json.dumps(dict(device='cuda:0', rows=rows,
    scope='Architecture and gradient connectivity only; no DFT accuracy or training claim'), indent=2)+'\n')
print(destination.read_text())
