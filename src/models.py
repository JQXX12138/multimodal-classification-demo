"""Model definitions: image branch (ResNet18) and tabular branch (MLP)."""

import torch
import torch.nn as nn
from torchvision import models


class ImageBranch(nn.Module):
    """ResNet18 backbone + classification head for image-only binary classification."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True, freeze_backbone: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()  # remove original head
        self.feature_dim = in_features  # 512

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        emb = self.backbone(x)
        logits = self.classifier(emb)
        return logits

    def extract_features(self, x):
        """Return the 512-dim embedding vector (before classifier head)."""
        return self.backbone(x)


class TabularBranch(nn.Module):
    """MLP for tabular-only binary classification."""

    def __init__(self, input_dim: int, hidden_dims=(64, 32), num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        self.encoder = nn.Sequential(*layers)
        self.embedding_dim = hidden_dims[-1] if hidden_dims else input_dim
        self.classifier = nn.Linear(self.embedding_dim, num_classes)

    def forward(self, x):
        emb = self.encoder(x)
        logits = self.classifier(emb)
        return logits

    def extract_features(self, x):
        return self.encoder(x)
