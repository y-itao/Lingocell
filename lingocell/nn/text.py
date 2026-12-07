"""Text encoder: a biomedical BERT backbone followed by a projection into the shared space."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextProjection(nn.Module):
    """Two-layer projection from the backbone width to the embedding dimension."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(F.gelu(self.fc2(F.gelu(self.fc1(x)))))


class TextEncoder(nn.Module):
    """Encodes a natural-language description into the embedding space of cell identities.

    Parameters
    ----------
    backbone_config
        Keyword arguments of :class:`transformers.BertConfig` describing the backbone
        (PubMedBERT architecture).
    """

    def __init__(self, backbone_config: Dict, projection_hidden: int = 2048, d_model: int = 512):
        super().__init__()
        from transformers import BertConfig, BertModel

        config = BertConfig(**backbone_config)
        self.backbone = BertModel(config)
        self.projection = TextProjection(config.hidden_size, projection_hidden, d_model)
        self.text_norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                normalize: bool = True) -> torch.Tensor:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               return_dict=True).last_hidden_state
        t = self.text_norm(self.projection(hidden[:, 0, :]))
        return F.normalize(t, p=2, dim=-1) if normalize else t
