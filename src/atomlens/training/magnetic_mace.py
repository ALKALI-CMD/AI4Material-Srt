from __future__ import annotations

import torch
from torch import nn


class ConditionedScalarEmbedding(nn.Module):
    """Inference-available scalar conditions added only to an even-scalar embedding."""

    def __init__(self, original, aux_dim: int):
        super().__init__()
        self.original = original
        irreps = original.linear.irreps_out
        if any(ir.l != 0 or ir.p != 1 for _, ir in irreps):
            raise ValueError('Auxiliary input must enter a pure 0e embedding')
        anchor = next(original.parameters())
        self.projection = nn.Linear(aux_dim, irreps.dim, bias=False).to(anchor)
        # Preserve the initialized backbone energy before auxiliary learning.
        nn.init.zeros_(self.projection.weight)
        self.features = None

    def forward(self, attrs):
        embedded = self.original(attrs)
        if self.features is None:
            raise ValueError('Formal-charge/spin features and known masks are required')
        if self.features.shape != (attrs.shape[0], self.projection.in_features):
            raise ValueError('One auxiliary feature row is required per atom')
        return embedded + self.projection(self.features.to(embedded))


class MagneticMACE(nn.Module):
    """Shared MACE energy backbone, scalar magnetic head, and optional scalar input.

    Auxiliary features must be independently available at inference, never DFT
    target magnetic moments. Forces/stresses come from the backbone energy;
    the magnetic task updates shared features through the training loss.
    """

    def __init__(self, backbone, aux_dim=0, head_width=64):
        super().__init__()
        self.backbone = backbone
        self.aux_dim = aux_dim
        scalar_indices = []
        offset = 0
        for product in backbone.products:
            irreps = product.linear.irreps_out
            for (mul, ir), block in zip(irreps, irreps.slices(), strict=True):
                if ir.l == 0 and ir.p == 1:
                    scalar_indices.extend(range(offset + block.start, offset + block.stop))
            offset += irreps.dim
        if not scalar_indices:
            raise ValueError('No even-scalar shared features available for magnetic head')
        anchor = next(backbone.parameters())
        self.register_buffer('scalar_indices', torch.tensor(scalar_indices, device=anchor.device))
        self.feature_width = offset
        self.magnetic_head = nn.Sequential(nn.Linear(len(scalar_indices), head_width),
                                          nn.SiLU(), nn.Linear(head_width, 1), nn.Softplus()).to(anchor)
        if aux_dim:
            backbone.node_embedding = ConditionedScalarEmbedding(backbone.node_embedding, aux_dim)

    def forward(self, data, **kwargs):
        if self.aux_dim:
            self.backbone.node_embedding.features = data.get('node_aux')
        try:
            prediction = self.backbone(data, **kwargs)
            features = prediction['node_feats']
            if features.shape[-1] != self.feature_width:
                raise ValueError('Backbone node-feature layout changed')
            prediction['magnetic_moment_magnitude'] = self.magnetic_head(features[:, self.scalar_indices]).squeeze(-1)
            return prediction
        finally:
            if self.aux_dim:
                self.backbone.node_embedding.features = None


def masked_task_mse(predicted, target, mask):
    """Ignore missing targets; never fill absent magnetic labels with zero."""
    mask = mask.to(device=predicted.device, dtype=torch.bool)
    if not mask.any():
        return predicted.sum() * 0.0
    return (predicted[mask] - target.to(predicted)[mask]).square().mean()
