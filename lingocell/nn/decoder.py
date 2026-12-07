"""Language decoder: a LLaMA-architecture causal language model that reads the gene-level
representations of a cell through cross-attention in its upper layers.

The module is a self-contained PyTorch implementation of the decoder used by LingoCell. The
self-attention, feed-forward and normalisation layers follow the LLaMA architecture (grouped-query
attention with rotary position embeddings, RMSNorm, SiLU-gated feed-forward network); the layers
in the upper part of the stack carry an additional cross-attention block over the gene tokens.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rotary_tables(position_ids: torch.Tensor, head_dim: int, theta: float,
                  dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cosine / sine tables of the rotary position embedding for ``position_ids`` (batch, length)."""
    device = position_ids.device
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float().to(device) / head_dim))
    inv_freq = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    positions = position_ids[:, None, :].float()
    device_type = device.type if device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        freqs = (inv_freq.float() @ positions.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` (batch, heads, length, head_dim) by the tables (batch, length, head_dim)."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (x * cos) + (_rotate_half(x) * sin)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    batch, n_kv, length, head_dim = x.shape
    x = x[:, :, None, :, :].expand(batch, n_kv, n_rep, length, head_dim)
    return x.reshape(batch, n_kv * n_rep, length, head_dim)


class _Attention(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden_size // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.q_proj = nn.Linear(hidden_size, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def _split(self, x: torch.Tensor, n: int) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, n, self.head_dim).transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = x.shape
        return self.o_proj(x.transpose(1, 2).contiguous().reshape(batch, length, self.hidden_size))


class SelfAttention(_Attention):
    """Causal grouped-query self-attention with rotary position embeddings."""

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor,
                cache: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        q = apply_rotary(self._split(self.q_proj(x), self.n_heads), cos, sin)
        k = apply_rotary(self._split(self.k_proj(x), self.n_kv_heads), cos, sin)
        v = self._split(self.v_proj(x), self.n_kv_heads)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        k, v = _repeat_kv(k, self.n_rep), _repeat_kv(v, self.n_rep)
        weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        if mask is not None:
            weights = weights + mask[:, :, :, : k.shape[-2]]
        weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
        return self._merge(torch.matmul(weights, v))


class CrossAttention(_Attention):
    """Attention from decoder positions (queries) to the gene tokens of a cell (keys / values)."""

    def forward(self, x: torch.Tensor, memory: torch.Tensor, memory_mask: Optional[torch.Tensor],
                cos: torch.Tensor, sin: torch.Tensor, return_weights: bool = False,
                cache: Optional[Dict[str, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        q = apply_rotary(self._split(self.q_proj(x), self.n_heads), cos, sin)
        if cache is not None and "k" in cache:
            k, v = cache["k"], cache["v"]
        else:
            k = _repeat_kv(self._split(self.k_proj(memory), self.n_kv_heads), self.n_rep)
            v = _repeat_kv(self._split(self.v_proj(memory), self.n_kv_heads), self.n_rep)
            if cache is not None:
                cache["k"], cache["v"] = k, v
        if memory_mask is not None:
            memory_mask = memory_mask.expand(-1, -1, q.shape[2], -1)
        if return_weights:
            weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
            if memory_mask is not None:
                weights = weights + memory_mask
            weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
            return self._merge(torch.matmul(weights, v)), weights
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=memory_mask, dropout_p=0.0, is_causal=False)
        return self._merge(out), None


class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, n_heads: int, n_kv_heads: int,
                 eps: float, cross_attention: bool):
        super().__init__()
        self.self_attn = SelfAttention(hidden_size, n_heads, n_kv_heads)
        self.mlp = FeedForward(hidden_size, intermediate_size)
        self.input_norm = RMSNorm(hidden_size, eps)
        self.post_attention_norm = RMSNorm(hidden_size, eps)
        self.has_cross_attention = cross_attention
        if cross_attention:
            self.cross_attn = CrossAttention(hidden_size, n_heads, n_kv_heads)
            self.cross_attn_norm = RMSNorm(hidden_size, eps)

    def forward(self, x, mask, cos, sin, memory=None, memory_mask=None, return_weights=False, cache=None):
        self_cache = cache.setdefault("self", {}) if cache is not None else None
        x = x + self.self_attn(self.input_norm(x), mask, cos, sin, self_cache)
        weights = None
        if self.has_cross_attention and memory is not None:
            cross_cache = cache.setdefault("cross", {}) if cache is not None else None
            attended, weights = self.cross_attn(self.cross_attn_norm(x), memory, memory_mask, cos, sin,
                                                return_weights, cross_cache)
            x = x + attended
        x = x + self.mlp(self.post_attention_norm(x))
        return x, weights


class GeneAdapter(nn.Module):
    """Maps gene-level encoder representations to the width of the language decoder."""

    def __init__(self, d_model: int, hidden_size: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.output_scale = nn.Parameter(torch.ones(1))
        self.gate = nn.Parameter(torch.ones(hidden_size))

    def forward(self, gene_hidden: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.fc1(gene_hidden)))
        h = F.gelu(self.norm2(self.fc2(h)))
        return (h * self.output_scale) * self.gate


class CaptionDecoder(nn.Module):
    """Causal language model with cross-attention to gene tokens in its last layers."""

    def __init__(self, vocab_size: int = 32000, hidden_size: int = 2048, intermediate_size: int = 5632,
                 n_layers: int = 22, n_heads: int = 32, n_kv_heads: int = 4, rms_norm_eps: float = 1e-5,
                 rope_theta: float = 10000.0, n_cross_attention_layers: int = 12):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // n_heads
        self.rope_theta = rope_theta
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([
            DecoderLayer(hidden_size, intermediate_size, n_heads, n_kv_heads, rms_norm_eps,
                         cross_attention=i >= n_layers - n_cross_attention_layers)
            for i in range(n_layers)
        ])
        self.norm = RMSNorm(hidden_size, rms_norm_eps)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    @property
    def cross_attention_layers(self) -> List[int]:
        return [i for i, layer in enumerate(self.layers) if layer.has_cross_attention]

    @staticmethod
    def _memory_mask(memory_padding_mask: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        if memory_padding_mask is None:
            return None
        return memory_padding_mask.to(dtype)[:, None, None, :] * torch.finfo(dtype).min

    def forward(self, input_ids: torch.Tensor, memory: torch.Tensor,
                memory_padding_mask: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                return_cross_attentions: bool = False):
        """Teacher-forced forward pass.

        Parameters
        ----------
        input_ids : (batch, length)
        memory : (batch, n_gene_tokens, hidden_size)
            Adapted gene-level representations (see :class:`GeneAdapter`).
        memory_padding_mask : (batch, n_gene_tokens) bool
            ``True`` at padded gene positions.
        attention_mask : (batch, length), optional
            1 for real tokens and 0 for padding of ``input_ids``.

        Returns
        -------
        logits (batch, length, vocab) and, if requested, the list of cross-attention maps
        (batch, heads, length, n_gene_tokens), one per cross-attention layer.
        """
        batch, length = input_ids.shape
        x = self.embed_tokens(input_ids)
        dtype, device = x.dtype, x.device
        mask = torch.triu(torch.ones((length, length), dtype=torch.float32, device=device), diagonal=1)
        mask = (mask * torch.finfo(dtype).min)[None, None, :, :]
        if attention_mask is None:
            attention_mask = torch.ones((batch, length), dtype=torch.long, device=device)
        mask = mask + ((1.0 - attention_mask.float())[:, None, None, :] * torch.finfo(dtype).min)
        position_ids = torch.arange(length, dtype=torch.long, device=device).unsqueeze(0).expand(batch, -1)
        cos, sin = rotary_tables(position_ids, self.head_dim, self.rope_theta, dtype)
        memory_mask = self._memory_mask(memory_padding_mask, dtype)
        cross_attentions = []
        for layer in self.layers:
            x, weights = layer(x, mask, cos, sin, memory, memory_mask, return_cross_attentions)
            if return_cross_attentions and weights is not None:
                cross_attentions.append(weights)
        logits = self.lm_head(self.norm(x))
        if return_cross_attentions:
            return logits, cross_attentions
        return logits

    def _step_logits(self, new_ids: torch.Tensor, start: int, memory, memory_mask, caches) -> torch.Tensor:
        """Incremental forward of ``new_ids`` located at positions ``start …`` using cached states."""
        batch, n_new = new_ids.shape
        x = self.embed_tokens(new_ids)
        dtype, device = x.dtype, x.device
        total = start + n_new
        mask = None
        if n_new > 1:
            mask = torch.triu(torch.ones((n_new, total), dtype=torch.float32, device=device), diagonal=start + 1)
            mask = (mask * torch.finfo(dtype).min)[None, None, :, :]
        position_ids = torch.arange(start, total, dtype=torch.long, device=device).unsqueeze(0).expand(batch, -1)
        cos, sin = rotary_tables(position_ids, self.head_dim, self.rope_theta, dtype)
        for layer, cache in zip(self.layers, caches):
            x, _ = layer(x, mask, cos, sin, memory, memory_mask, False, cache)
        return self.lm_head(self.norm(x[:, -1:, :]))[:, -1, :]

    @torch.no_grad()
    def generate(self, memory: torch.Tensor, memory_padding_mask: Optional[torch.Tensor],
                 prompt_ids: torch.Tensor, max_new_tokens: int = 128, eos_token_id: int = 2,
                 pad_token_id: int = 2, do_sample: bool = False, temperature: float = 1.0,
                 top_k: int = 0, top_p: float = 1.0, repetition_penalty: float = 1.0,
                 use_cache: bool = True, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Autoregressive generation conditioned on the gene tokens of each cell.

        ``prompt_ids`` (batch, prompt_length) holds the tokenised instruction. Decoding is greedy by
        default; set ``do_sample=True`` for temperature / top-k / nucleus sampling. With
        ``use_cache=False`` every step recomputes the full sequence (slower, kept as a reference
        implementation).

        Returns the generated continuation only, (batch, n_generated), padded with ``pad_token_id``.
        """
        device = memory.device
        input_ids = prompt_ids.to(device)
        batch = memory.shape[0]
        if input_ids.shape[0] == 1 and batch > 1:
            input_ids = input_ids.expand(batch, -1)
        prompt_length = input_ids.shape[1]
        unfinished = (input_ids[:, -1] != eos_token_id).long()
        memory_mask = self._memory_mask(memory_padding_mask, memory.dtype)
        caches = [dict() for _ in self.layers] if use_cache else None

        for step in range(max_new_tokens):
            if use_cache:
                if step == 0:
                    logits = self._step_logits(input_ids, 0, memory, memory_mask, caches)
                else:
                    logits = self._step_logits(input_ids[:, -1:], input_ids.shape[1] - 1, memory, memory_mask, caches)
            else:
                logits = self.forward(input_ids, memory, memory_padding_mask)[:, -1, :]
            logits = logits.float()

            if repetition_penalty != 1.0:
                seen = torch.gather(logits, 1, input_ids)
                seen = torch.where(seen > 0, seen / repetition_penalty, seen * repetition_penalty)
                logits = logits.scatter(1, input_ids, seen)
            if do_sample:
                if temperature != 1.0:
                    logits = logits / temperature
                if top_k > 0:
                    kth = torch.topk(logits, top_k)[0][..., -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p < 1.0:
                    sorted_logits, sorted_index = torch.sort(logits, descending=True)
                    cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cumulative > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    logits = logits.masked_fill(remove.scatter(1, sorted_index, remove), float("-inf"))
                next_token = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator).squeeze(1)
            else:
                next_token = torch.argmax(logits, dim=-1)

            next_token = next_token * unfinished + pad_token_id * (1 - unfinished)
            input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)
            unfinished = unfinished * (next_token != eos_token_id).long()
            if int(unfinished.sum()) == 0:
                break
        return input_ids[:, prompt_length:]
