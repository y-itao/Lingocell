"""Expression encoder: a transformer over (gene identity, expression level) pairs."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueEncoder(nn.Module):
    """Embeds the ordered expression level of a gene with a two-layer perceptron."""

    def __init__(self, d_model: int, max_value: float = 512.0):
        super().__init__()
        self.linear1 = nn.Linear(1, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_value = max_value

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(values.unsqueeze(-1), max=self.max_value)
        x = F.relu(self.linear1(x))
        return self.norm(self.linear2(x))


class EncoderLayer(nn.Module):
    """Post-norm transformer encoder layer."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, layer_norm_eps: float = 1e-5):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)

    def _attend(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Memory-efficient multi-head self-attention using the parameters of ``self_attn``."""
        attn = self.self_attn
        batch, length, dim = x.shape
        heads = attn.num_heads
        q, k, v = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
        q = q.view(batch, length, heads, dim // heads).transpose(1, 2)
        k = k.view(batch, length, heads, dim // heads).transpose(1, 2)
        v = v.view(batch, length, heads, dim // heads).transpose(1, 2)
        mask = None if padding_mask is None else ~padding_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return attn.out_proj(out.transpose(1, 2).reshape(batch, length, dim))

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None,
                reference_attention: bool = False) -> torch.Tensor:
        if reference_attention:
            attended = self.self_attn(x, x, x, key_padding_mask=padding_mask, need_weights=False)[0]
        else:
            attended = self._attend(x, padding_mask)
        x = self.norm1(x + attended)
        x = self.norm2(x + self.linear2(F.relu(self.linear1(x))))
        return x


class ExpressionEncoder(nn.Module):
    """Encodes a cell from the identities and expression levels of its expressed genes.

    The encoder returns contextual gene representations and the representation of the ``<cls>``
    position. :meth:`identity` maps the latter to the cell identity embedding, which lives in the
    space shared with the text encoder.
    """

    #: If ``True`` the layers call ``torch.nn.MultiheadAttention`` directly instead of the
    #: memory-efficient attention used by default. Both evaluate the same function up to
    #: floating-point rounding.
    reference_attention: bool = False

    def __init__(self, vocab_size: int, pad_id: int, d_model: int = 512, n_heads: int = 8,
                 n_layers: int = 12, d_ff: int = 512):
        super().__init__()
        self.pad_id = int(pad_id)
        self.d_model = d_model
        self.gene_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.gene_norm = nn.LayerNorm(d_model)
        self.value_encoder = ValueEncoder(d_model)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.identity_norm = nn.LayerNorm(d_model)

    def forward(self, gene_ids: torch.Tensor, values: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        gene_ids : (batch, length) int64
            Gene token indices with ``<cls>`` at position 0.
        values : (batch, length) float
            Expression levels aligned with ``gene_ids``.
        padding_mask : (batch, length) bool, optional
            ``True`` at padded positions; derived from ``gene_ids`` if omitted.

        Returns
        -------
        dict with ``hidden`` (batch, length, d_model) and ``cls`` (batch, d_model).
        """
        if padding_mask is None:
            padding_mask = gene_ids.eq(self.pad_id)
        x = self.gene_norm(self.gene_embedding(gene_ids)) + self.value_encoder(values)
        for layer in self.layers:
            x = layer(x, padding_mask, self.reference_attention)
        return {"hidden": x, "cls": x[:, 0, :]}

    def identity(self, cls: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Map the ``<cls>`` representation to the cell identity embedding."""
        z = self.identity_norm(cls)
        return F.normalize(z, p=2, dim=-1) if normalize else z
