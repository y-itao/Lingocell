"""Spatial modules: the neighbourhood of a cell (neighbour identities, distances, image tokens) is read with
the cell's own identity as the query; the result is the niche embedding, orthogonal to the identity.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageAdapter(nn.Module):
    """Projects per-quadrant image features to image tokens."""

    def __init__(self, feature_dim: int = 1024, d_model: int = 512, n_tokens: int = 4):
        super().__init__()
        self.proj = nn.Linear(feature_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, d_model))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.proj(features.float())) + self.pos_embed)


class DistanceEncoder(nn.Module):
    """Encodes centre-to-neighbour distances (µm) with logarithmically spaced bins."""

    def __init__(self, n_bins: int = 32, max_distance: float = 50.0, d_model: int = 512):
        super().__init__()
        self.n_bins = n_bins
        self.max_distance = max_distance
        edges = torch.expm1(torch.linspace(0, math.log1p(max_distance), n_bins + 1))
        self.register_buffer("bin_edges", edges)
        self.proj = nn.Linear(n_bins, d_model)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        d = distances.clamp(min=0.0, max=self.max_distance)
        index = (torch.searchsorted(self.bin_edges, d.contiguous()) - 1).clamp(min=0, max=self.n_bins - 1)
        return self.proj(F.one_hot(index.long(), num_classes=self.n_bins).float())


class _FeedForward(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SpatialAttention(nn.Module):
    """Cross-attention from the centre identity (query) to neighbour and image tokens."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, n_neighbors: int = 20, n_image_tokens: int = 4):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.n_image_tokens = n_image_tokens
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = _FeedForward(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, center: torch.Tensor, neighbors: torch.Tensor, distance_encoding: torch.Tensor,
                image_tokens: torch.Tensor, neighbor_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        center : (batch, d_model) identity representation of the centre cells (query)
        neighbors : (batch, n_neighbors, d_model) identity representations of the neighbours
        distance_encoding : (batch, n_neighbors, d_model)
        image_tokens : (batch, n_image_tokens, d_model)
        neighbor_mask : (batch, n_neighbors) bool, ``True`` for valid neighbours
        """
        batch = center.shape[0]
        image_valid = torch.zeros(batch, self.n_image_tokens, dtype=torch.bool, device=center.device)
        key_padding_mask = torch.cat([~neighbor_mask, image_valid], dim=1)
        tokens = torch.cat([neighbors + distance_encoding, image_tokens], dim=1)
        attended, weights = self.attn(center.unsqueeze(1), tokens, tokens, key_padding_mask=key_padding_mask,
                                      need_weights=True, average_attn_weights=True)
        context = self.norm1(attended.squeeze(1))
        context = self.norm2(context + self.ffn(context))
        return {"context": context, "attention": weights.squeeze(1)}


class NicheHead(nn.Module):
    """Maps the attended context to the niche embedding, orthogonal to the centre-cell identity."""

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, context: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:
        u = F.normalize(identity, dim=-1)
        residual = context - (context * u).sum(dim=-1, keepdim=True) * u
        h = self.norm(self.proj(residual))
        return h - (h * u).sum(dim=-1, keepdim=True) * u


class SpatialEncoder(nn.Module):
    """Bundles the spatial modules and maps identities + neighbourhood to niche embeddings."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, n_neighbors: int = 20, n_image_tokens: int = 4,
                 image_feature_dim: int = 1024, distance_bins: int = 32, max_distance: float = 50.0):
        super().__init__()
        self.n_neighbors = n_neighbors
        self.n_image_tokens = n_image_tokens
        self.image_feature_dim = image_feature_dim
        self.image_adapter = ImageAdapter(image_feature_dim, d_model, n_image_tokens)
        self.distance_encoder = DistanceEncoder(distance_bins, max_distance, d_model)
        self.spatial_attention = SpatialAttention(d_model, n_heads, n_neighbors, n_image_tokens)
        self.niche_head = NicheHead(d_model)

    def forward(self, center: torch.Tensor, neighbors: torch.Tensor, distances: torch.Tensor,
                neighbor_mask: torch.Tensor, image_features: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        """Return the niche embedding, the attended context and the attention weights.

        ``center`` and ``neighbors`` are identity representations *before* L2 normalisation (the
        output of ``ExpressionEncoder.identity(..., normalize=False)``). Invalid neighbour slots must
        be zero-filled and flagged ``False`` in ``neighbor_mask``.
        """
        if image_features is None:
            image_features = torch.zeros(center.shape[0], self.n_image_tokens, self.image_feature_dim,
                                         dtype=center.dtype, device=center.device)
        image_tokens = self.image_adapter(image_features)
        out = self.spatial_attention(center, neighbors, self.distance_encoder(distances), image_tokens,
                                     neighbor_mask)
        out["niche"] = self.niche_head(out["context"], center)
        return out
