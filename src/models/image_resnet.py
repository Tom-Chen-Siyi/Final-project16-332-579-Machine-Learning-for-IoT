import torch
import torch.nn as nn
from torchvision import models


class ImageResNetModel(nn.Module):
    def __init__(self, NUM_CLASSES: int, is_for_multimodal: bool = False, pretrained: bool = False):
        super().__init__()
        self.is_for_multimodal = is_for_multimodal
        # Use resnet18 backbone
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # Remove final classifier
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.feature_proj = nn.Linear(in_features, 512)
        self.relu = nn.ReLU()
        if not self.is_for_multimodal:
            self.classifier = nn.Linear(512, NUM_CLASSES)

    def forward(self, x):
        feats = self.backbone(x)  # shape [B, in_features]
        feats = self.feature_proj(feats)
        feats = self.relu(feats)
        if not self.is_for_multimodal:
            logits = self.classifier(feats)
            return logits
        return feats

