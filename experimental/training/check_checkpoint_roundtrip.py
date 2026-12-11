"""Synthetic-update checkpoint/ASE/gating compatibility check, not DFT training."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from atomlens.models import calculator_by_name
from atomlens.structures import cubic_cspbi3
from atomlens.training.checkpoint import load_trained_calculator
from atomlens.training.magnetic_mace import MagneticMACE
from atomlens.gating import EdgeGater, mace_gated_energy, edge_gate_integrated_gradients

torch.manual_seed(17)
rows = []
for variant in ['efs','magnetic','auxiliary','fusion']:
    calc = calculator_by_name('mace-mp',device='cuda',float64=True)
    aux = variant in ['auxiliary','fusion']
    model = calc.models[0] if variant=='efs' else MagneticMACE(calc.models[0],aux_dim=2 if aux else 0)
    for p in model.parameters():
        p.requires_grad_(True)
    atoms = cubic_cspbi3()
    atoms.positions[2,2] += .03
    def forward():
        data = calc._atoms_to_batch(atoms).to_dict()
        if aux:
            data['node_aux'] = data['positions'].new_tensor([[1.,1.],[2.,1.],[-1.,1.],[-1.,1.],[-1.,1.]])
        return model(data,training=True,compute_force=True)
    prediction = forward()
    optimizer = torch.optim.SGD(model.parameters(),lr=1e-6)
    (prediction['energy']-prediction['energy'].detach()+.01).square().mean().backward()
    optimizer.step()
    expected = forward()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory)/'fixture.pt'
        torch.save(dict(model=model.state_dict(),config=dict(variant=variant,materials=['CsPbI3'])),checkpoint)
        restored = load_trained_calculator(checkpoint,'CsPbI3')
        atoms.calc = restored
        energy_error = abs(atoms.get_potential_energy()-float(expected['energy'].detach()[0]))
        force_error = float(np.max(abs(atoms.get_forces()-expected['forces'].detach().cpu().numpy())))
        assert energy_error<1e-9 and force_error<1e-9
        gater = EdgeGater(restored)
        gater.install()
        try:
            gated = mace_gated_energy(restored,atoms,gater)
        finally:
            gater.remove()
        gate_error = abs(gated-atoms.get_potential_energy())
        assert gate_error<1e-9
        rows.append(dict(variant=variant,energy_error_eV=energy_error,
                         force_max_error=force_error,gate_open_error_eV=gate_error))
        if variant=='fusion':
            attribution = edge_gate_integrated_gradients(restored,atoms,n_steps=33)
            residual = abs(attribution['completeness_residual'])
            scale = max(abs(attribution['energy_full']-attribution['energy_closed']),1e-12)
            assert residual/scale < 1e-3
            rows[-1]['attribution_relative_residual'] = residual/scale
path = Path('results/checkpoint_roundtrip_20261116.json')
path.write_text(json.dumps(dict(scope='Synthetic-update compatibility fixture; not DFT accuracy',
                               rows=rows),indent=2)+'\n')
print(path.read_text())
