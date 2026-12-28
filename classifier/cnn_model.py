"""
Lightweight Custom CNN Architecture for Multi-Category Image Classification.

Supports 5 main categories and 23 subcategories at 128x128 RGB resolution,
designed for CPU-only inference with minimal RAM (<500 MB) and compact weights (<20 MB).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .categories import CATEGORY_HIERARCHY, CLASS_METADATA, INPUT_SIZE, NUM_CLASSES


class LightweightCNN(nn.Module):
    """Compact custom CNN using Conv2d, ReLU, MaxPool2d, Dropout, and Global Average Pooling."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout_rate: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 128x128 -> 64x64
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 4: 16x16 -> 8x8
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # Global Average Pooling reduces 8x8x192 -> 1x1x192 without heavy Dense layers
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits."""
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return Softmax class probabilities for inference."""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
