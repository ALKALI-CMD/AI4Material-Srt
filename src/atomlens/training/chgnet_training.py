"""Native CHGNet training forward adapted to the common E/F/S/M objective."""
import torch
from ase import units
from pymatgen.core import Structure


def record_forward(record, model):
    anchor = next(model.parameters())
    structure = Structure.from_dict(record['structure'])
    n = len(structure)
    if n!=record['n_atoms']:
        raise ValueError('Record/structure atom count mismatch')
    graph = model.graph_converter(structure).to(anchor.device)
    prediction = model([graph],task='efsm')
    def tensor(value):
        return anchor.new_tensor(value)
    # Native CHGNet energy is MP2020 corrected, intensive by default.
    output = dict(energy=prediction['e']*(n if model.is_intensive else 1),
                  forces=prediction['f'][0],stress=prediction['s'][0]*units.GPa,
                  magnetic_moment_magnitude=prediction['m'][0])
    target = dict(n_atoms=n,energy_per_atom=tensor(record['energy_per_atom_eV']),
                  forces=tensor(record['forces_eV_per_A']),
                  stress=None if record['stress_GPa'] is None else tensor(record['stress_GPa']),
                  magnetic=tensor([0. if v is None else v for v in record['magnetic_magnitude_muB']]),
                  magnetic_mask=torch.tensor(record['magnetic_mask'],device=anchor.device,dtype=torch.bool))
    return output,target
