"""Real-backbone capacity and gradient check; synthetic loss is not accuracy evidence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import json
from pathlib import Path
import tempfile
import torch
from atomlens.models import calculator_by_name
from atomlens.structures import cubic_cspbi3
from atomlens.training.magnetic_mace import MagneticMACE
from atomlens.training.capacity_mace import add_capacity_readout
from atomlens.training.checkpoint import load_trained_calculator

torch.manual_seed(17)
calc = calculator_by_name('mace-mp',device='cuda',float64=True)
original = calc.models[0]
fusion = MagneticMACE(copy.deepcopy(original),aux_dim=2)
baseline_count = sum(p.numel() for p in original.parameters())
expected_extra = sum(p.numel() for p in fusion.parameters())-baseline_count
model = add_capacity_readout(copy.deepcopy(original))
assert model.capacity_control_spec['fusion_extra_parameters']==expected_extra
for p in model.parameters():p.requires_grad_(True)
atoms = cubic_cspbi3();atoms.positions[2,2]+=.03
def evaluate(network):
    return network(calc._atoms_to_batch(atoms).to_dict(),training=True,compute_force=True,compute_stress=True)
ref,first = evaluate(original),evaluate(model)
for name in ['energy','forces','stress']:
    torch.testing.assert_close(first[name],ref[name],rtol=1e-12,atol=1e-12)
optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
for step in range(2):
    optimizer.zero_grad(set_to_none=True)
    output = evaluate(model)
    loss = (output['energy']-ref['energy'].detach()+.1).square().mean()
    loss += (output['forces']-ref['forces'].detach()+.01).square().mean()
    loss += (output['stress']-ref['stress'].detach()+.001).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if step==1:
        assert model.readouts[-1].extra[0].weight.grad.norm()>0
    optimizer.step()
expected = evaluate(model)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)/'fixture.pt'
    torch.save(dict(model=model.state_dict(),config=dict(variant='capacity',materials=['CsPbI3'])),path)
    restored = load_trained_calculator(path,'CsPbI3')
    atoms.calc = restored
    error = abs(atoms.get_potential_energy()-float(expected['energy'].detach()[0]))
    assert error<1e-9
    from atomlens.gating import edge_gate_integrated_gradients
    gate = edge_gate_integrated_gradients(restored,atoms,n_steps=33)
    residual = abs(gate['completeness_residual'])/abs(gate['energy_full']-gate['energy_closed'])
    assert residual<1e-3
result = dict(scope='Synthetic two-step real-backbone compatibility fixture',
    capacity_control=model.capacity_control_spec,initial_efs_preserved=True,
    second_step_hidden_gradient_nonzero=True,checkpoint_energy_error=error,
    gate_relative_residual=residual)
Path('results/capacity_control_preflight_20261116.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
