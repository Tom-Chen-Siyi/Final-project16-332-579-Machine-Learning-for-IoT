import torch
import torch.nn as nn


class MultimodalModel(nn.Module):
    def __init__(self, text_model, image_model, num_classes):
        super(MultimodalModel, self).__init__()
        self.image_model = image_model
        self.text_model = text_model
        self.num_classes = num_classes

        # Determine feature dims robustly across backbones
        if hasattr(image_model, "fc1"):
            img_dim = image_model.fc1.out_features
        elif hasattr(image_model, "feature_proj"):
            img_dim = image_model.feature_proj.out_features
        else:
            # fallback to common default used in this repo
            img_dim = 512
        txt_has_lstm = getattr(text_model, "lstm1", None) is not None and not getattr(text_model, "remove_lstm", False)
        txt_dim = (text_model.lstm1.hidden_size * 2) if txt_has_lstm else text_model.embedding.embedding_dim
        fused_dim = img_dim + txt_dim
        self.fusion = nn.Linear(fused_dim, 512)
        self.nonlinear = nn.Linear(512, 512)
        self.classifier = nn.Linear(512, num_classes)

        # Note: original trained model does not include attention layers here

    def update_models(self, text_model: nn.Module, image_model: nn.Module):
        self.text_model = text_model
        self.image_model = image_model

    def forward(self, text_inputs, image_inputs):
        # Obtain modality-specific features
        img_feat = self.image_model(image_inputs)   # shape: (B, 512) when is_for_multimodal=True
        txt_feat = self.text_model(text_inputs)     # shape: (B, 2*hidden)

        # Concatenate features and pass through fusion + nonlinear + classifier
        fused = torch.cat((img_feat, txt_feat), dim=1)
        x = self.fusion(fused)
        x = self.nonlinear(x)
        out = self.classifier(x)
        return out
    
