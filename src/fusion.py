"""Late-fusion classifier combining image embeddings and tabular features.

This is a *generic* late-fusion approach (concatenate → MLP) and does NOT
implement any patent-specific stacking or joint-normalisation strategy.
"""

import torch
import torch.nn as nn


class FusionClassifier(nn.Module):
    """Concatenates two embedding vectors and feeds them through an MLP."""

    def __init__(
        self,
        image_emb_dim: int,
        tabular_emb_dim: int,
        hidden_dims=(128, 64),
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        input_dim = image_emb_dim + tabular_emb_dim
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, image_emb, tabular_emb):
        x = torch.cat([image_emb, tabular_emb], dim=1)
        return self.mlp(x)
