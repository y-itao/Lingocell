"""LingoCell description model: inference interface.

The description model turns the expression profile of a cell into a natural-language description
(cell type, tissue of origin, state). It packages an expression encoder, a gene adapter and a
language decoder that attends to the gene-level representations of the cell as a self-contained
``lingocell-description`` bundle.

All parameters are frozen; no method updates the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .io import Bundle, PathLike, default_device, resolve_decoder_base, sha256_of, strip_prefix
from .model import _progress, build_expression_encoder, concatenate_tokens
from .nn.decoder import CaptionDecoder, GeneAdapter
from .preprocess import ExpressionTokenizer, TokenizedCells
from .tokenizer import GeneVocab


@dataclass
class Description:
    """A generated cell description together with its decoder token indices."""

    text: str
    token_ids: List[int]


class LingoCellDescriber:
    """Frozen LingoCell description model.

    Use :meth:`from_pretrained` to construct the model from the ``lingocell-description`` checkpoint
    directory. The language decoder builds on a public base language model whose weights are read
    separately (see :meth:`load_decoder`).
    """

    def __init__(self, bundle: Bundle, device: Optional[Union[str, torch.device]] = None, verify: bool = False):
        self.bundle = bundle
        self.config = bundle.config
        if self.config.get("variant") != "description":
            raise ValueError(
                f"This checkpoint is a '{self.config.get('variant')}' bundle; LingoCellDescriber expects "
                "'lingocell-description'.")
        self.device = torch.device(device) if device is not None else default_device()
        self._verify = verify

        self.vocab = GeneVocab.from_file(bundle.path("vocab.json"))
        enc_cfg = self.config["expression_encoder"]
        self.tokenizer = ExpressionTokenizer(self.vocab, max_genes=enc_cfg["max_genes"], n_bins=enc_cfg["n_bins"],
                                             target_sum=enc_cfg["target_sum"], legacy_generator=True)
        self.encoder = build_expression_encoder(bundle, self.vocab, verify).to(self.device).eval().requires_grad_(False)
        self._decoder: Optional[CaptionDecoder] = None
        self._gene_adapter: Optional[GeneAdapter] = None
        self._decoder_tokenizer = None

    @classmethod
    def from_pretrained(cls, checkpoint_dir: PathLike, device: Optional[Union[str, torch.device]] = None,
                        verify: bool = False) -> "LingoCellDescriber":
        """Load the model from ``checkpoint_dir`` (the directory that contains ``config.json``).

        The language decoder is loaded lazily on first use. ``verify=True`` checks the SHA-256
        checksum of every weight file.
        """
        return cls(Bundle(checkpoint_dir), device=device, verify=verify)

    @property
    def embedding_dim(self) -> int:
        return int(self.config["embedding_dim"])

    def tokenize(self, adata, obs_indices: Optional[Sequence[int]] = None, gene_key: Optional[str] = None,
                 layer: Optional[str] = None, input_type: str = "auto",
                 rng: Optional[np.random.Generator] = None) -> TokenizedCells:
        """Tokenize cells of ``adata`` (all cells, or ``obs_indices``) into encoder inputs."""
        return concatenate_tokens([tokens for _, tokens in self.tokenizer.iter_adata(
            adata, batch_size=1024, gene_key=gene_key, layer=layer, input_type=input_type, obs_indices=obs_indices,
            rng=rng)])

    # ------------------------------------------------------------------ language decoder
    def load_decoder(self, base_model: Optional[PathLike] = None, verify_base: bool = False) -> CaptionDecoder:
        """Load the language decoder.

        The bundle provides the LingoCell decoder weights; the public base language model weights
        are loaded from ``base_model`` (a local ``model.safetensors`` or its directory), from
        ``LINGOCELL_DECODER_BASE``, or from the Hugging Face Hub at the pinned revision.
        """
        if self._decoder is not None:
            return self._decoder
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        cfg = self.config["caption_decoder"]
        base_path = resolve_decoder_base(cfg, base_model)
        if verify_base and sha256_of(base_path) != cfg["base_sha256"]:
            raise RuntimeError(f"{base_path} does not match the expected base language model weights.")
        base_cfg = cfg["base_config"]
        decoder = CaptionDecoder(
            vocab_size=base_cfg["vocab_size"], hidden_size=base_cfg["hidden_size"],
            intermediate_size=base_cfg["intermediate_size"], n_layers=base_cfg["num_hidden_layers"],
            n_heads=base_cfg["num_attention_heads"], n_kv_heads=base_cfg["num_key_value_heads"],
            rms_norm_eps=base_cfg["rms_norm_eps"], rope_theta=base_cfg.get("rope_theta", 10000.0),
            n_cross_attention_layers=cfg["n_cross_attention_layers"])
        state = {}
        for key, tensor in load_file(str(base_path)).items():
            key = key[len("model."):] if key.startswith("model.") else key
            key = key.replace(".input_layernorm.", ".input_norm.").replace(".post_attention_layernorm.", ".post_attention_norm.")
            state[key] = tensor.to(torch.float32)
        delta = self.bundle.tensors("caption_decoder.safetensors", verify=self._verify)
        state.update(strip_prefix(delta, "decoder."))
        decoder.load_state_dict(state, strict=True)
        adapter = GeneAdapter(self.embedding_dim, base_cfg["hidden_size"])
        adapter.load_state_dict(strip_prefix(delta, "gene_adapter."), strict=True)
        self._decoder = decoder.to(self.device).eval().requires_grad_(False)
        self._gene_adapter = adapter.to(self.device).eval().requires_grad_(False)
        self._decoder_tokenizer = AutoTokenizer.from_pretrained(str(self.bundle.path(cfg["tokenizer"])))
        return self._decoder

    def _prompt_ids(self) -> torch.Tensor:
        ids = self.config["caption_decoder"]["prompt_token_ids"]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def _memory(self, gene_ids: torch.Tensor, values: torch.Tensor):
        padding_mask = gene_ids.eq(self.vocab.pad_id)
        hidden = self.encoder(gene_ids, values, padding_mask)["hidden"]
        return self._gene_adapter(hidden), padding_mask

    @torch.no_grad()
    def describe_tokens(self, gene_ids, values, max_new_tokens: int = 128, do_sample: bool = False,
                        temperature: float = 0.8, top_k: int = 50, top_p: float = 0.9,
                        repetition_penalty: float = 1.1, use_cache: bool = True,
                        seed: Optional[int] = None) -> List[Description]:
        """Generate descriptions for tokenized cells (see :meth:`describe`)."""
        decoder = self.load_decoder()
        gene_ids = torch.as_tensor(gene_ids, dtype=torch.long, device=self.device)
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        memory, padding_mask = self._memory(gene_ids, values)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
        tok = self._decoder_tokenizer
        generated = decoder.generate(
            memory, padding_mask, self._prompt_ids(), max_new_tokens=max_new_tokens,
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty, use_cache=use_cache, generator=generator)
        results = []
        for row in generated.tolist():
            if tok.eos_token_id in row:
                row = row[: row.index(tok.eos_token_id)]
            results.append(Description(tok.decode(row, skip_special_tokens=True).strip(), row))
        return results

    def describe(self, adata, obs_indices: Optional[Sequence[int]] = None, batch_size: int = 8,
                 max_new_tokens: int = 128, do_sample: bool = False, temperature: float = 0.8, top_k: int = 50,
                 top_p: float = 0.9, repetition_penalty: float = 1.1, use_cache: bool = True,
                 seed: Optional[int] = None, gene_key: Optional[str] = None, layer: Optional[str] = None,
                 input_type: str = "auto", return_tokens: bool = False, progress: bool = False):
        """Generate a natural-language description (cell type, tissue of origin, state) for each cell.

        The same instruction is used for every cell, so differences between descriptions arise only
        from the expression input. By default greedy decoding is used with ``repetition_penalty=1.1``
        and up to ``max_new_tokens`` generated tokens. Cells with more expressed genes than fit into
        the input are represented by a deterministic per-cell subsample seeded by the position of the
        cell in ``adata``. Pass ``do_sample=True`` to sample instead.

        Returns a list of strings, or of :class:`Description` objects if ``return_tokens=True``.
        """
        self.load_decoder()
        n = adata.n_obs if obs_indices is None else len(obs_indices)
        iterator = self.tokenizer.iter_adata(adata, batch_size=batch_size, gene_key=gene_key, layer=layer,
                                             input_type=input_type, obs_indices=obs_indices)
        out: List[Description] = []
        for _, tokens in _progress(iterator, progress, total=(n + batch_size - 1) // batch_size, desc="describe"):
            out.extend(self.describe_tokens(
                tokens.gene_ids, tokens.values, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature, top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
                use_cache=use_cache, seed=seed))
        return out if return_tokens else [d.text for d in out]

    @torch.no_grad()
    def gene_attention(self, gene_ids, values, descriptions: Sequence[Description]) -> List[Dict[str, np.ndarray]]:
        """Cross-attention of the decoder from generated tokens to the input genes.

        For each cell the decoder is run once on the instruction followed by the cell's own description
        (teacher forcing). The attention of every cross-attention layer is averaged over heads and read
        at the decoder positions of the description tokens, as in the analyses of the manuscript.

        Returns one dict per cell with

        * ``attention`` – (n_layers, n_description_tokens, n_input_positions) array,
        * ``token_ids`` – description token indices,
        * ``token_spans`` – (n_description_tokens, 2) character offsets of each token in ``text``,
        * ``gene_ids`` – input gene token indices (position 0 is ``<cls>``; padding included).
        """
        decoder = self.load_decoder()
        gene_ids_t = torch.as_tensor(gene_ids, dtype=torch.long, device=self.device)
        values_t = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        prompt = self._prompt_ids()
        tok = self._decoder_tokenizer
        results = []
        for i, description in enumerate(descriptions):
            memory, padding_mask = self._memory(gene_ids_t[i: i + 1], values_t[i: i + 1])
            ids = list(description.token_ids)
            full = torch.cat([prompt, torch.tensor([ids], dtype=torch.long, device=self.device)], dim=1)
            _, maps = decoder(full, memory, padding_mask, return_cross_attentions=True)
            # row of description token k = decoder position at which token k is the input
            start = prompt.shape[1]
            attention = torch.stack([m[0].float().mean(0)[start: start + len(ids)] for m in maps]).cpu().numpy()
            spans, previous = [], 0
            for k in range(len(ids)):
                end = len(tok.decode(ids[: k + 1], skip_special_tokens=True))
                spans.append((previous, end))
                previous = end
            results.append({"attention": attention, "token_ids": np.asarray(ids),
                            "token_spans": np.asarray(spans, dtype=np.int64).reshape(-1, 2),
                            "gene_ids": np.asarray(gene_ids[i]), "text": tok.decode(ids, skip_special_tokens=True)})
        return results
