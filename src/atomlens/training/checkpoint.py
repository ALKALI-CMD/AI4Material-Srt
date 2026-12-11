"""Restore trained MACE variants for ASE prediction and existing attribution tools."""
import torch
from ase.data import atomic_numbers
from torch import nn

from atomlens.models import calculator_by_name
from atomlens.training.data_loss import FORMAL_CHARGES
from atomlens.training.magnetic_mace import MagneticMACE


class InferenceModel(nn.Module):
    def __init__(self, trained, formula, auxiliary):
        super().__init__()
        self.trained = trained
        self.formula = formula
        self.auxiliary = auxiliary
        if formula not in FORMAL_CHARGES:
            raise ValueError('Explicit supported material formula required')

    @property
    def backbone(self):
        return self.trained.backbone if isinstance(self.trained, MagneticMACE) else self.trained

    @property
    def atomic_energies_fn(self):
        return self.backbone.atomic_energies_fn

    @property
    def interactions(self):
        return self.backbone.interactions

    @property
    def products(self):
        return self.backbone.products

    @property
    def num_interactions(self):
        return self.backbone.num_interactions

    def forward(self, data, **kwargs):
        if self.auxiliary:
            # Infer no features from magnetic labels; use fixed elemental valences.
            data = dict(data)
            attrs = data['node_attrs']
            z = self.backbone.atomic_numbers[attrs.argmax(dim=-1)]
            values = attrs.new_zeros((len(z),2))
            known = torch.zeros_like(z,dtype=torch.bool)
            for symbol,charge in FORMAL_CHARGES[self.formula].items():
                select = z==atomic_numbers[symbol]
                values[select,0] = charge
                values[select,1] = 1.
                known |= select
            if not known.all():
                raise ValueError('Structure contains elements outside selected material')
            data['node_aux'] = values
        return self.trained(data,**kwargs)


def load_trained_calculator(path, formula, device='cuda'):
    """Load a trusted local training checkpoint; keeps model hooks accessible."""
    state = torch.load(path,map_location=device,weights_only=False)
    variant = state['config']['variant']
    if variant not in ['efs','magnetic','auxiliary','fusion','capacity']:
        raise ValueError('Unsupported checkpoint architecture')
    if formula not in state['config']['materials']:
        raise ValueError('Material absent from checkpoint training configuration')
    calc = calculator_by_name('mace-mp',device=device,float64=True)
    auxiliary = variant in ['auxiliary','fusion']
    model = calc.models[0] if variant in ['efs','capacity'] else MagneticMACE(calc.models[0],aux_dim=2 if auxiliary else 0)
    if variant=='capacity':
        from atomlens.training.capacity_mace import add_capacity_readout
        model = add_capacity_readout(model)
    model.load_state_dict(state['model'],strict=True)
    model.eval()
    calc.models = [InferenceModel(model,formula,auxiliary)]
    calc.reset()
    return calc
