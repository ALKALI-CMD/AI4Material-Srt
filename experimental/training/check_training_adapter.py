"""Synthetic-label integration check on all three compositions; no accuracy claim."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import json
from pathlib import Path

import torch
from ase import units
from pymatgen.io.ase import AseAtomsAdaptor
from atomlens.models import calculator_by_name
from atomlens.structures import cubic_cspbi3
from atomlens.training.data_loss import record_to_batch, multitask_loss
from atomlens.training.magnetic_mace import MagneticMACE

torch.manual_seed(17)
calc = calculator_by_name('mace-mp',device='cuda',float64=True)
results = []
for formula,symbols in [('SrMnO3',['Sr','Mn','O','O','O']),
                        ('LaMnO3',['La','Mn','O','O','O']),
                        ('CsPbI3',['Cs','Pb','I','I','I'])]:
    atoms = cubic_cspbi3()
    atoms.set_chemical_symbols(symbols)
    atoms.positions[2,2] += .03
    # Reused cell is an interface fixture, not a relaxed oxide structure.
    reference = calc.models[0](calc._atoms_to_batch(atoms).to_dict(),
                               training=False,compute_force=True,compute_stress=True)
    record = dict(formula=formula, structure=AseAtomsAdaptor.get_structure(atoms).as_dict(),
        n_atoms=5, energy_per_atom_eV=float(reference['energy'].detach()[0])/5+.01,
        raw_energy_per_atom_eV=float(reference['energy'].detach()[0])/5+.01,
        forces_eV_per_A=(reference['forces'].detach()+.01).cpu().tolist(),
        stress_GPa=(reference['stress'].detach().reshape(3,3)/units.GPa+.01).cpu().tolist(),
        magnetic_magnitude_muB=[None]*5 if formula=='CsPbI3' else [1.,1.,None,None,None],
        magnetic_mask=[False]*5 if formula=='CsPbI3' else [True,True,False,False,False])
    model = MagneticMACE(copy.deepcopy(calc.models[0]),aux_dim=2)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    data,targets = record_to_batch(record,calc,auxiliary=True)
    assert data['node_aux'][:,0].sum().abs() < 1e-12
    prediction = model(data,training=True,compute_force=True,compute_stress=True)
    scales = dict(energy=1.,forces=1.,stress=1.,magnetic=1.)
    loss,parts = multitask_loss(prediction,targets,scales,scales)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    head_gradient = sum(float(p.grad.square().sum()) for p in model.magnetic_head.parameters()
                        if p.grad is not None)
    if formula=='CsPbI3':
        assert head_gradient == 0
    else:
        assert head_gradient > 0
    optimizer = torch.optim.SGD(model.parameters(),lr=1e-5)
    optimizer.step()
    results.append(dict(formula=formula,loss=float(loss.detach()),
        task_mse={k:float(v.detach()) for k,v in parts.items()},head_gradient_squared=head_gradient,
        finite_joint_backward=True,optimizer_step=True))
path = Path('results/training_adapter_check_20261116.json')
path.write_text(json.dumps(dict(scope='Synthetic-label interface fixture, not DFT training or accuracy',
                               device='cuda:0',results=results),indent=2)+'\n')
print(path.read_text())
