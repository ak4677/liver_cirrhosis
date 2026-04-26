"""
skin_cancer/model.py
Hybrid EfficientNet-B0 + Vision Transformer for skin lesion classification.

Architecture (matches checkpoint key structure):
  backbone.features.*        ← EfficientNet-B0 feature extractor
  backbone.classifier.*
  projection.*               ← 1×1 conv: 1280 → embed_dim
  pos_embedding              ← learnable [1, 49, embed_dim]
  transformer.*              ← 4-layer TransformerEncoder
  binary_head.*              ← Benign / Malignant
  multi_head.*               ← 7-class diagnosis

Input  : [B, 3, 224, 224]  (ImageNet-normalised)
Output : (out_multi [B, 7], out_binary [B, 1])
"""

import torch
import torch.nn as nn
from torchvision import models


class SkinCancerHybrid(nn.Module):
    def __init__(
        self,
        num_classes_binary: int = 1,
        num_classes_multi: int = 7,
        embed_dim: int = 768,
    ):
        super().__init__()

        # Full EfficientNet-B0 stored as self.backbone so checkpoint keys match:
        # "backbone.features.*" and "backbone.classifier.*"
        weights = models.EfficientNet_B0_Weights.DEFAULT
        self.backbone = models.efficientnet_b0(weights=weights)

        # Alias used by GradCAM: target_layer = model.backbone_features[-1]
        self.backbone_features = self.backbone.features

        # Project 1280 EfficientNet output channels → embed_dim
        self.projection = nn.Conv2d(1280, embed_dim, kernel_size=1)

        # Transformer encoder over 49 patch tokens (7×7 feature map)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # Learnable positional embedding: [1, 49, embed_dim]
        self.pos_embedding = nn.Parameter(torch.randn(1, 49, embed_dim))

        # Binary head — Benign (0) / Malignant (1) clinical screening
        self.binary_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes_binary),
        )

        # Multi-class head — 7-class fine-grained diagnosis
        self.multi_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes_multi),
        )

    def forward(self, x: torch.Tensor):
        # [B, 3, 224, 224] → [B, 1280, 7, 7]
        x = self.backbone.features(x)

        # [B, 1280, 7, 7] → [B, embed_dim, 7, 7]
        x = self.projection(x)

        # [B, embed_dim, 49] → [B, 49, embed_dim]
        x = x.flatten(2).transpose(1, 2)

        # Add positional embedding and encode
        x = x + self.pos_embedding
        x = self.transformer(x)

        # Global average pool: [B, 49, embed_dim] → [B, embed_dim]
        x = x.mean(dim=1)

        out_binary = self.binary_head(x)
        out_multi = self.multi_head(x)

        return out_multi, out_binary
