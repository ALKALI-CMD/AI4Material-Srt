from __future__ import annotations

import numpy as np
import torch
from ase import Atoms

from atomlens.channels import _irreps_l_blocks


class ChannelGateWrapper(torch.nn.Module):
    """Gate complete irreducible blocks; every magnetic component shares a scalar."""

    def __init__(self, inner, blocks, holder, layer_index=0):
        super().__init__()
        self.inner = inner
        self.blocks = blocks
        self.holder = holder
        self.layer_index = layer_index

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        gate = self.holder.current_channel_gate
        if gate is None:
            return out
        if out.ndim != 2 or out.shape[1] != sum(width for _, _, width in self.blocks):
            raise ValueError("conv_tp output does not match the flat irreps layout")
        chunks = []
        for l, start, width in self.blocks:
            column = self.holder.angular_labels.index(l)
            chunks.append(out[:, start:start + width] * gate[:, self.layer_index, column:column + 1])
        return torch.cat(chunks, dim=1)


class ChannelGater:
    """Independent gates for each edge pair, interaction layer, and angular label."""

    def __init__(self, calc):
        self.model = calc.models[0]
        self.current_channel_gate = None
        self._wrapped = []
        self.blocks = [_irreps_l_blocks(i.conv_tp.irreps_out) for i in self.model.interactions]
        self.angular_labels = sorted({l for blocks in self.blocks for l, _, _ in blocks})
        self.channel_names = [f"l{l}" for l in self.angular_labels]

    def install(self):
        for layer, (interaction, blocks) in enumerate(zip(self.model.interactions, self.blocks, strict=True)):
            original = interaction.conv_tp
            interaction.conv_tp = ChannelGateWrapper(original, blocks, self, layer)
            self._wrapped.append((interaction, original))

    def remove(self):
        for interaction, original in self._wrapped:
            interaction.conv_tp = original
        self._wrapped = []

    def set_channel_gate(self, gate):
        self.current_channel_gate = gate


def channel_integrated_gradients(calc, atoms: Atoms, n_steps: int = 33) -> dict:
    """Integrate independent layer/channel derivatives along the shared 0→1 path.

    Summing over all layers and channels reproduces edge IG with the same nodes.
    Channels absent from a particular layer have zero attribution in that layer.
    """
    from atomlens.gating import _batch_and_pair_info, pair_distances

    if n_steps < 2:
        raise ValueError("at least two integration points are required")
    data, pair_ids = _batch_and_pair_info(calc, atoms)
    n_pairs = int(pair_ids.max()) + 1
    n_edges = len(pair_ids)
    model = calc.models[0]
    dtype, device = data["positions"].dtype, data["positions"].device
    pair_ids_t = torch.as_tensor(pair_ids, device=device)
    gater = ChannelGater(calc)
    shape = (n_pairs, len(gater.blocks), len(gater.channel_names))
    gater.install()
    try:
        def endpoint(value):
            gater.set_channel_gate(torch.full((n_edges, *shape[1:]), value, dtype=dtype, device=device))
            return float(model(data, training=False, compute_force=False)["energy"].sum().item())
        energy_full, energy_closed = endpoint(1.0), endpoint(0.0)
        alphas = np.linspace(0.0, 1.0, n_steps)
        grads = np.zeros((n_steps, *shape))
        for step, alpha in enumerate(alphas):
            gate = torch.full(shape, float(alpha), dtype=dtype, device=device, requires_grad=True)
            gater.set_channel_gate(gate[pair_ids_t])
            energy = model(data, training=False, compute_force=False)["energy"].sum()
            gradient, = torch.autograd.grad(energy, gate)
            grads[step] = gradient.detach().cpu().numpy()
        trapezoid = getattr(np, "trapezoid", None) or np.trapz
        by_layer = trapezoid(grads, x=alphas, axis=0)
    finally:
        gater.remove()
    idx_i, idx_j, distances = pair_distances(calc, atoms, pair_ids)
    total = by_layer.sum(axis=(1, 2))
    return {
        "channels": gater.channel_names,
        "attribution_per_layer_channel": by_layer,
        "attribution_per_channel": {name: by_layer[:, :, c].sum(axis=1)
                                    for c, name in enumerate(gater.channel_names)},
        "attribution_total": total,
        "energy_full": energy_full,
        "energy_closed": energy_closed,
        "completeness": float(total.sum() - (energy_full - energy_closed)),
        "n_pairs": n_pairs, "idx_i": idx_i, "idx_j": idx_j,
        "distances": distances, "pair_ids": pair_ids,
        "layout": [[{"l": l, "start": start, "width": width} for l, start, width in blocks]
                   for blocks in gater.blocks],
    }
