"""Parameter-matched nonmagnetic energy-readout control for the fusion pilot."""
import math
import torch
from torch import nn


def scalar_columns(irreps):
    columns = []
    for (_, ir), block in zip(irreps, irreps.slices(), strict=True):
        if ir.l == 0 and ir.p == 1:
            columns.extend(range(block.start, block.stop))
    return columns


class ResidualScalarReadout(nn.Module):
    """Add only an even-scalar energy before MACE computes its derivatives."""
    def __init__(self, original, irreps, width):
        super().__init__()
        self.original = original
        columns = scalar_columns(irreps)
        if not columns or width<1:
            raise ValueError('A nonempty 0e feature block and positive width are required')
        anchor = next(original.parameters())
        self.register_buffer('scalar_columns',torch.tensor(columns,device=anchor.device))
        self.extra = nn.Sequential(nn.Linear(len(columns),width),nn.SiLU(),nn.Linear(width,1)).to(anchor)
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def forward(self,x,heads=None):
        energy = self.original(x,heads)
        if energy.ndim!=2 or energy.shape[1]!=1:
            raise ValueError('Capacity control currently supports a single energy head')
        return energy+self.extra(x[:,self.scalar_columns])


def add_capacity_readout(backbone, head_width=64, aux_dim=2):
    """Match fusion's extra parameters to within 0.5%, without auxiliary data/loss."""
    if isinstance(backbone.readouts[-1],ResidualScalarReadout):
        raise ValueError('Capacity control is already installed')
    total_scalars = sum(len(scalar_columns(p.linear.irreps_out)) for p in backbone.products)
    embedding_irreps = backbone.node_embedding.linear.irreps_out
    target = (total_scalars+2)*head_width+1 + embedding_irreps.dim*aux_dim
    final_irreps = backbone.products[-1].linear.irreps_out
    n_scalars = len(scalar_columns(final_irreps))
    ideal = (target-1)/(n_scalars+2)
    width = min([max(1,math.floor(ideal)),max(1,math.ceil(ideal))],
                key=lambda value:abs((n_scalars+2)*value+1-target))
    wrapper = ResidualScalarReadout(backbone.readouts[-1],final_irreps,width)
    actual = sum(p.numel() for p in wrapper.extra.parameters())
    if abs(actual-target)/target>.005:
        raise ValueError('Cannot closely match fusion parameter count')
    backbone.readouts[-1] = wrapper
    backbone.capacity_control_spec = dict(extra_parameters=actual,fusion_extra_parameters=target,
        relative_count_difference=abs(actual-target)/target,hidden_width=width,
        insertion='last energy readout before force/stress derivatives',inputs='final 0e features only')
    return backbone
