"""Regressions for physically meaningful gates and intensive/extensive units."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from atomlens.channel_gating import ChannelGateWrapper
from atomlens.channels import _irreps_l_blocks
from atomlens.chgnet_gating import chgnet_gated_energy


def test_complete_irreducible_blocks_include_magnetic_components():
    irreps = [(2, SimpleNamespace(l=0, dim=1)), (3, SimpleNamespace(l=1, dim=3)),
              (1, SimpleNamespace(l=2, dim=5))]
    assert _irreps_l_blocks(irreps) == [(0, 0, 2), (1, 2, 9), (2, 11, 5)]


def test_channel_gates_cover_every_column_and_are_layer_specific():
    holder = SimpleNamespace(angular_labels=[0, 1, 2],
                             current_channel_gate=torch.zeros(2, 2, 3, dtype=torch.float64))
    blocks = [(0, 0, 2), (1, 2, 9), (2, 11, 5)]
    x = torch.arange(32, dtype=torch.float64).reshape(2, 16) + 1
    layer0 = ChannelGateWrapper(torch.nn.Identity(), blocks, holder, 0)
    layer1 = ChannelGateWrapper(torch.nn.Identity(), blocks, holder, 1)
    assert torch.count_nonzero(layer0(x)) == 0
    holder.current_channel_gate[:, 1, :] = 1
    torch.testing.assert_close(layer1(x), x)
    assert torch.count_nonzero(layer0(x)) == 0
    holder.current_channel_gate[:, 0, 1] = 0.4
    out = layer0(x)
    torch.testing.assert_close(out[:, 2:11], 0.4 * x[:, 2:11])
    assert torch.count_nonzero(out[:, :2]) == 0
    assert torch.count_nonzero(out[:, 11:]) == 0
    with pytest.raises(ValueError, match='layout'):
        layer0(x[:, :-1])


def test_scalar_channel_gate_commutes_with_vector_rotation():
    holder = SimpleNamespace(angular_labels=[0, 1],
                             current_channel_gate=torch.tensor([[[0.3, 0.7]]], dtype=torch.float64))
    wrapper = ChannelGateWrapper(torch.nn.Identity(), [(0, 0, 1), (1, 1, 3)], holder)
    # A scalar plus a complete three-component vector, rotated about z.
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=torch.float64)
    x = torch.tensor([[2., 3., 4., 5.]], dtype=torch.float64)
    rotated = torch.cat((x[:, :1], x[:, 1:] @ rotation.T), dim=1)
    expected = torch.cat((wrapper(x)[:, :1], wrapper(x)[:, 1:] @ rotation.T), dim=1)
    torch.testing.assert_close(wrapper(rotated), expected)


@pytest.mark.parametrize('intensive', [True, False])
def test_chgnet_energy_units_use_each_structures_atom_count(monkeypatch, intensive):
    class Model:
        is_intensive = intensive
        def __call__(self, graphs, task):
            n = graphs[0]
            return {'e': torch.tensor(-3.0 if self.is_intensive else -3.0 * n)}
    monkeypatch.setattr('atomlens.chgnet_gating._build_graph', lambda calc, atoms: len(atoms))
    calc = SimpleNamespace(model=Model(), device='cpu')
    gater = SimpleNamespace(set_bond_gate=lambda gate: None)
    perfect = chgnet_gated_energy(calc, Atoms('H40'), gater)
    vacancy = chgnet_gated_energy(calc, Atoms('H39'), gater)
    assert perfect == -120.0
    assert vacancy == -117.0
    assert vacancy - perfect == 3.0
