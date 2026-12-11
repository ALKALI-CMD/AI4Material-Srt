"""MPtrj prepared-record adapter and explicit normalized multitask loss."""
from __future__ import annotations

import math
import torch
from ase import units
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from atomlens.training.magnetic_mace import masked_task_mse

# Fixed nominal oxidation states, available without DFT magnetic targets.
FORMAL_CHARGES = {
    'SrMnO3': {'Sr': 2., 'Mn': 4., 'O': -2.},
    'LaMnO3': {'La': 3., 'Mn': 3., 'O': -2.},
    'CsPbI3': {'Cs': 1., 'Pb': 2., 'I': -1.},
}


def record_to_batch(record, calculator, auxiliary=False):
    atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(record['structure']))
    if len(atoms) != record['n_atoms']:
        raise ValueError('Record/structure atom count mismatch')
    data = calculator._atoms_to_batch(atoms).to_dict()
    anchor = data['positions']
    if auxiliary:
        charges = FORMAL_CHARGES[record['formula']]
        data['node_aux'] = anchor.new_tensor([[charges[element], 1.] for element in atoms.get_chemical_symbols()])
    def tensor(value):
        return anchor.new_tensor(value)
    # MACE-MP was trained on raw VASP energies, not MP2020-corrected energies.
    targets = dict(n_atoms=len(atoms), energy_per_atom=tensor(record['raw_energy_per_atom_eV']),
                   forces=tensor(record['forces_eV_per_A']),
                   stress=None if record['stress_GPa'] is None else tensor(record['stress_GPa']),
                   magnetic=tensor([0. if v is None else v for v in record['magnetic_magnitude_muB']]),
                   magnetic_mask=torch.tensor(record['magnetic_mask'], device=anchor.device, dtype=torch.bool))
    # Zero above is a tensor placeholder only; missing targets are always masked.
    if targets['forces'].shape != (len(atoms), 3):
        raise ValueError('Invalid force dimensions')
    if targets['stress'] is not None and targets['stress'].shape != (3, 3):
        raise ValueError('Invalid stress dimensions')
    return data, targets


def multitask_loss(prediction, targets, scales, weights):
    names = ('energy', 'forces', 'stress', 'magnetic')
    if set(scales) != set(names) or set(weights) != set(names):
        raise ValueError('All four task scales and weights must be explicit')
    if any(not math.isfinite(scales[k]) or scales[k] <= 0 or
           not math.isfinite(weights[k]) or weights[k] < 0 for k in names):
        raise ValueError('Scales must be positive; weights must be nonnegative and finite')
    if not any(weights.values()):
        raise ValueError('At least one task must have positive weight')
    energy = prediction['energy'].reshape(-1)
    if energy.numel() != 1:
        raise ValueError('This adapter expects one structure per batch')
    zero = energy.sum()*0.
    mse = dict(energy=(energy[0]/targets['n_atoms']-targets['energy_per_atom']).square())
    if prediction['forces'].shape != targets['forces'].shape:
        raise ValueError('Force shape mismatch')
    mse['forces'] = (prediction['forces']-targets['forces']).square().mean()
    mse['stress'] = zero
    if targets['stress'] is not None:
        if prediction.get('stress') is None:
            raise ValueError('Stress target present but model stress was not computed')
        # MACE emits eV/angstrom^3; prepared DFT targets are already GPa.
        stress = prediction['stress'].reshape(3, 3)/units.GPa
        mse['stress'] = (stress-targets['stress']).square().mean()
    mse['magnetic'] = zero
    if 'magnetic_moment_magnitude' in prediction:
        if prediction['magnetic_moment_magnitude'].shape != targets['magnetic'].shape:
            raise ValueError('Magnetic shape mismatch')
        mse['magnetic'] = masked_task_mse(prediction['magnetic_moment_magnitude'],
                                         targets['magnetic'], targets['magnetic_mask'])
    elif weights['magnetic']:
        raise ValueError('Magnetic supervision requested without a magnetic head')
    loss = sum(weights[k]*mse[k]/scales[k]**2 for k in names)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite multitask loss')
    return loss, mse
