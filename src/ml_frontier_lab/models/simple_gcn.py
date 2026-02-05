from __future__ import annotations

import torch
from torch import nn


class SimpleGCN(nn.Module):
    """Small dense GCN-like model that works on synthetic adjacency matrices."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.dropout = nn.Dropout(dropout)
        self.num_layers = num_layers
        self.activ = nn.ReLU()

        dims = [in_features] + [hidden_dim] * (num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = a_hat @ h
            h = layer(h)
            if i < len(self.layers) - 1:
                h = self.activ(h)
                h = self.dropout(h)
        return h
