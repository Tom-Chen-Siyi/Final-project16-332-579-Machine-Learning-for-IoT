import torch
import torch.nn as nn
import torch.nn.functional as F


class EarlyFusionModel(nn.Module):
    def __init__(self, text_model, image_model, num_classes: int):
        super().__init__()
        self.text_model = text_model
        self.image_model = image_model
        # assume image_model produces 512-d feats, text_model produces HIDDEN*2 or embedding_dim
        self.fusion = nn.Linear(self.image_model.fc1.out_features + self.text_model.fc.in_features if hasattr(self.text_model, 'fc') else 512 + 100, 512)
        self.nonlinear = nn.Linear(512, 512)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, text_inputs, image_inputs):
        image_features = self.image_model(image_inputs)
        text_features = self.text_model(text_inputs)
        fused = torch.cat((image_features, text_features), dim=1)
        fused = self.fusion(fused)
        fused = self.nonlinear(fused)
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        return probs


class LateFusionModel(nn.Module):
    def __init__(self, text_classifier, image_classifier, num_classes: int, alpha: float = 0.5):
        super().__init__()
        self.text_classifier = text_classifier
        self.image_classifier = image_classifier
        self.num_classes = num_classes
        self.alpha = alpha

    def forward(self, text_inputs, image_inputs):
        # both sub-models output logits
        image_logits = self.image_classifier(image_inputs)
        text_logits = self.text_classifier(text_inputs)
        logits = self.alpha * text_logits + (1.0 - self.alpha) * image_logits
        probs = F.softmax(logits, dim=-1)
        return probs

