import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import math


class LoRALinear(nn.Module):
    """
    A lightweight LoRA adapter wrapping a base Linear layer.
    y = W x + scale * B(Ax); when disabled or r<=0, it falls back to base.
    """
    def __init__(self, base_linear: nn.Linear, r: int = 0, lora_alpha: float = 1.0, enabled: bool = False, freeze_base: bool = True):
        super().__init__()
        self.enabled = enabled and r > 0
        self.base = base_linear
        self.r = r
        self.scale = lora_alpha / r if r > 0 else 1.0

        if self.enabled:
            in_f = self.base.in_features
            out_f = self.base.out_features
            self.A = nn.Linear(in_f, r, bias=False)
            self.B = nn.Linear(r, out_f, bias=False)
            # LoRA init: B to zeros so initial delta is 0
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)) if 'math' in globals() else nn.init.kaiming_uniform_(self.A.weight)
            nn.init.zeros_(self.B.weight)
            if freeze_base:
                for p in self.base.parameters():
                    p.requires_grad = False
        else:
            self.A = None
            self.B = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        return y + self.scale * self.B(self.A(x))


class AttentionMultimodalModel(nn.Module):
    """
    Attention-based fusion to match checkpoints trained with attention:
    attributes expected in state_dict:
    - image_attention, image_attention_Linear
    - text_attention, text_attention_Linear
    - fusion_layer, nonlinear_layer, classification_layer
    """
    def __init__(self, text_model, image_model, num_classes: int):
        super().__init__()
        self.image_model = image_model
        self.text_model = text_model
        self.num_classes = num_classes

        # Configs
        F = int(os.getenv('ATTN_FUSED_DIM', '256'))          # projection/attention dimension
        heads = int(os.getenv('ATTN_HEADS', '4'))
        lora_rank = int(os.getenv('LORA_RANK', '0'))
        lora_alpha = float(os.getenv('LORA_ALPHA', '8.0'))
        lora_enable = os.getenv('LORA_ENABLE', '0') == '1'
        lora_freeze = os.getenv('LORA_FREEZE_BASE', '1') == '1'
        # Optional fixed alpha mixing (override gating when provided)
        alpha_env = os.getenv('ATTN_ALPHA', '')
        self.use_fixed_alpha = False
        self.fixed_alpha = 0.5
        try:
            if alpha_env != '':
                alpha_val = float(alpha_env)
                if 0.0 <= alpha_val <= 1.0:
                    self.use_fixed_alpha = True
                    self.fixed_alpha = alpha_val
        except Exception:
            # ignore invalid value; fall back to gating path
            self.use_fixed_alpha = False

        # Optional adaptive alpha adaptor (sample-wise)
        # alpha = sigmoid(gain * (||i2t|| - ||t2i||)) in [0,1]
        self.use_adaptive_alpha = os.getenv('ATTN_ALPHA_ADAPT', '0') == '1'
        self.alpha_gain = float(os.getenv('ATTN_ALPHA_GAIN', '1.0'))
        self.alpha_eps = float(os.getenv('ATTN_ALPHA_EPS', '1e-6'))

        # Infer feature dims from sub-models
        if hasattr(image_model, "fc1"):
            img_dim = image_model.fc1.out_features
        elif hasattr(image_model, "feature_proj"):
            img_dim = image_model.feature_proj.out_features
        else:
            img_dim = 512
        # Text feature dim depends on whether LSTM is present
        text_has_lstm = getattr(text_model, 'lstm1', None) is not None and not getattr(text_model, 'remove_lstm', False)
        txt_dim = (text_model.lstm1.hidden_size * 2) if text_has_lstm else text_model.embedding.embedding_dim

        # Projections to a shared space for attention/cross-attention
        self.img_proj = LoRALinear(nn.Linear(img_dim, F), r=lora_rank, lora_alpha=lora_alpha, enabled=lora_enable, freeze_base=lora_freeze)
        self.txt_proj = LoRALinear(nn.Linear(txt_dim, F), r=lora_rank, lora_alpha=lora_alpha, enabled=lora_enable, freeze_base=lora_freeze)

        # Cross-attention: text queries to image keys/values and vice versa
        self.cross_txt_to_img = nn.MultiheadAttention(F, heads, batch_first=True)
        self.cross_img_to_txt = nn.MultiheadAttention(F, heads, batch_first=True)

        # Gating to merge the two attended vectors
        self.gate = LoRALinear(nn.Linear(F * 2, F), r=lora_rank, lora_alpha=lora_alpha, enabled=lora_enable, freeze_base=lora_freeze)

        # Nonlinear + classifier
        self.nonlinear_layer = LoRALinear(nn.Linear(F, F), r=lora_rank, lora_alpha=lora_alpha, enabled=lora_enable, freeze_base=lora_freeze)
        self.classification_layer = LoRALinear(nn.Linear(F, num_classes), r=lora_rank, lora_alpha=lora_alpha, enabled=lora_enable, freeze_base=lora_freeze)

    def forward(self, text_inputs, image_inputs):
        # image/text feature tensors expected shape (B, C)
        image_features = self.image_model(image_inputs)            # (B, C_img)
        text_features = self.text_model(text_inputs)               # (B, C_txt)

        # project to shared space
        img_h = self.img_proj(image_features)                      # (B, F)
        txt_h = self.txt_proj(text_features)                       # (B, F)

        # as 1-token sequences
        img_seq = img_h.unsqueeze(1)                               # (B, 1, F)
        txt_seq = txt_h.unsqueeze(1)                               # (B, 1, F)

        # cross attention
        txt2img, _ = self.cross_txt_to_img(txt_seq, img_seq, img_seq)   # (B,1,F) text queries attending image
        img2txt, _ = self.cross_img_to_txt(img_seq, txt_seq, txt_seq)   # (B,1,F) image queries attending text

        t2i = txt2img.squeeze(1)                                   # (B, F)
        i2t = img2txt.squeeze(1)                                   # (B, F)

        # fixed alpha mixing (if requested)
        if self.use_fixed_alpha:
            fused = self.fixed_alpha * i2t + (1.0 - self.fixed_alpha) * t2i
        # adaptive alpha mixing (per-sample)
        elif self.use_adaptive_alpha:
            i2t_norm = torch.norm(i2t, p=2, dim=1, keepdim=True).clamp_min(self.alpha_eps)  # (B,1)
            t2i_norm = torch.norm(t2i, p=2, dim=1, keepdim=True).clamp_min(self.alpha_eps)  # (B,1)
            alpha = torch.sigmoid(self.alpha_gain * (i2t_norm - t2i_norm))                  # (B,1)
            fused = alpha * i2t + (1.0 - alpha) * t2i
        else:
            # gating: learn a per-dimension mixture between two attended vectors
            gate_logits = self.gate(torch.cat([t2i, i2t], dim=1))  # (B, F)
            gate = torch.sigmoid(gate_logits)                      # (B, F)
            fused = gate * i2t + (1.0 - gate) * t2i                # (B, F)
        fused = F.relu(self.nonlinear_layer(fused))                # (B, F)

        logits = self.classification_layer(fused)                  # (B, num_classes)
        return logits

