"""Conversion of expression profiles into the input sequences of the expression encoder.

Each cell is represented by its expressed genes (at most ``max_genes``) together with an ordered
expression level per gene. Counts are library-size normalised, log-transformed and discretised
*within the cell* into ``n_bins - 1`` ordered levels; level 0 is reserved for padding. A ``<cls>``
token that summarises the cell is placed at the first position.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .tokenizer import GeneVocab

_SYMBOL_COLUMNS = ("feature_name", "gene_symbols", "gene_symbol", "gene_name", "gene_names", "symbol", "name")


def bin_expression(values: np.ndarray, n_bins: int = 51) -> np.ndarray:
    """Discretise the expression values of one cell into ordered levels.

    Level boundaries are the within-cell quantiles of the expressed (non-zero) values, so the
    encoding is invariant to the sequencing depth of the cell. Expressed genes receive levels
    ``1 … n_bins - 1``; zeros stay ``0``.

    Adapted from the value-binning procedure of scGPT (Cui et al., 2024; MIT License).
    """
    values = np.asarray(values)
    if values.size == 0 or values.max() == 0:
        return np.zeros_like(values)
    if values.min() <= 0:
        nonzero = values.nonzero()
        edges = np.quantile(values[nonzero], np.linspace(0, 1, n_bins - 1))
        binned = np.zeros_like(values, dtype=np.int64)
        binned[nonzero] = np.digitize(values[nonzero], edges)
    else:
        edges = np.quantile(values, np.linspace(0, 1, n_bins - 1))
        binned = np.digitize(values, edges)
    return binned.astype(values.dtype)


#: Value that marks an expression level hidden from the encoder.
MASK_VALUE = -1.0


def mask_expression(gene_ids: np.ndarray, values: np.ndarray, pad_id: int, mask_ratio: float,
                    generator=None, seeds: Optional[Sequence[int]] = None) -> np.ndarray:
    """Hide a random fraction of the expression levels of each cell from the encoder.

    For every cell, ``max(1, int(mask_ratio * n))`` of its ``n`` expressed input genes (level > 0;
    ``<cls>`` and padding excluded) receive the mask value -1. Gene identities are not changed.

    Parameters
    ----------
    gene_ids, values : (batch, length)
        Encoder inputs of :class:`ExpressionTokenizer`.
    generator
        A CPU ``torch.Generator`` shared by all cells and consumed cell by cell.
    seeds
        One integer per cell, seeding an independent generator for that cell; used when no shared
        generator is given.

    Returns a new float32 array; the inputs are not modified.
    """
    import torch

    out = np.array(values, dtype=np.float32, copy=True)
    if mask_ratio <= 0:
        return out
    if generator is None and seeds is None:
        raise ValueError("pass either a shared `generator` or per-cell `seeds`")
    maskable = (out > 0) & (np.asarray(gene_ids) != pad_id)
    maskable[:, 0] = False
    for b in range(out.shape[0]):
        positions = np.flatnonzero(maskable[b])
        if positions.size == 0:
            continue
        g = generator if generator is not None else torch.Generator().manual_seed(int(seeds[b]))
        n_mask = max(1, int(positions.size * mask_ratio))
        order = torch.randperm(positions.size, generator=g).numpy()
        out[b, positions[order[:n_mask]]] = MASK_VALUE
    return out


def detect_input_type(matrix, n_rows: int = 256) -> str:
    """Guess whether ``matrix`` holds raw counts (``"counts"``) or log-normalised values (``"log1p"``)."""
    block = matrix[: min(n_rows, matrix.shape[0])]
    data = block.data if sp.issparse(block) else np.asarray(block).ravel()
    data = np.asarray(data)
    data = data[data != 0]
    if data.size == 0:
        return "counts"
    if np.any(data < 0):
        raise ValueError("Negative expression values found; provide raw counts or log1p-normalised values.")
    return "counts" if np.allclose(data, np.round(data)) else "log1p"


def resolve_gene_names(adata, vocab: GeneVocab, gene_key: Optional[str] = None) -> np.ndarray:
    """Return the gene symbols of ``adata`` that should be matched against the vocabulary.

    ``gene_key=None`` uses ``adata.var_names`` unless a symbol column of ``adata.var`` (for example
    ``feature_name`` in CELLxGENE files, whose index holds Ensembl identifiers) matches the
    vocabulary markedly better.
    """
    if gene_key is not None:
        if gene_key == "index":
            return np.asarray(adata.var_names.astype(str))
        return np.asarray(adata.var[gene_key].astype(str))
    names = np.asarray(adata.var_names.astype(str))
    best, best_hits = names, int((vocab.encode(names) >= 0).sum())
    for column in _SYMBOL_COLUMNS:
        if column in adata.var.columns:
            candidate = np.asarray(adata.var[column].astype(str))
            hits = int((vocab.encode(candidate) >= 0).sum())
            if hits > 1.2 * best_hits + 10:
                best, best_hits = candidate, hits
    if best_hits == 0:
        raise ValueError(
            "None of the genes could be matched to the LingoCell vocabulary. Genes must be given as "
            "HGNC symbols; use `gene_key` to select the column of `adata.var` that holds them."
        )
    if best_hits < 0.3 * len(names):
        warnings.warn(
            f"Only {best_hits} of {len(names)} genes are in the LingoCell vocabulary; check the gene identifiers.",
            stacklevel=2,
        )
    return best


@dataclass
class TokenizedCells:
    """Model inputs for a batch of cells."""

    gene_ids: np.ndarray  #: (n_cells, max_genes + 1) int64 token indices, ``<cls>`` first, padded
    values: np.ndarray  #: (n_cells, max_genes + 1) float32 expression levels (0 for ``<cls>`` and padding)
    n_genes: np.ndarray  #: (n_cells,) number of gene tokens per cell


class ExpressionTokenizer:
    """Turns rows of an expression matrix into encoder inputs.

    Parameters
    ----------
    vocab
        Gene vocabulary of the model.
    max_genes
        Maximum number of expressed genes kept per cell. Cells with more expressed genes are
        randomly subsampled (reproducibly, see ``seed``).
    n_bins
        Number of expression levels including the padding level.
    target_sum
        Library size used for normalisation of raw counts.
    seed
        Seed of the per-cell random generator that subsamples genes when a cell expresses more
        than ``max_genes`` genes; cell ``i`` uses ``seed + i``.
    legacy_generator
        Use ``numpy.random.RandomState`` instead of ``numpy.random.default_rng`` for per-cell gene
        subsampling (default for :class:`~lingocell.LingoCellDescriber`).
    """

    def __init__(self, vocab: GeneVocab, max_genes: int = 1200, n_bins: int = 51,
                 target_sum: float = 1e4, seed: int = 42, legacy_generator: bool = False):
        self.vocab = vocab
        self.max_genes = int(max_genes)
        self.n_bins = int(n_bins)
        self.target_sum = float(target_sum)
        self.seed = int(seed)
        self.legacy_generator = bool(legacy_generator)

    @property
    def max_level(self) -> int:
        return self.n_bins - 1

    def tokenize_row(self, indices: np.ndarray, data: np.ndarray, var_token_ids: np.ndarray,
                     row_index: int, input_type: str,
                     rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray, int]:
        """Tokenize one cell given the column indices and values of its non-zero entries.

        ``rng`` replaces the per-cell generator (``seed + row_index``) that subsamples the genes of
        cells with more than ``max_genes`` expressed genes.
        """
        length = self.max_genes + 1
        gene_ids = np.full((length,), self.vocab.pad_id, dtype=np.int64)
        values = np.zeros((length,), dtype=np.float32)
        gene_ids[0] = self.vocab.cls_id

        data = np.asarray(data, dtype=np.float32)
        keep = data != 0
        indices, data = np.asarray(indices)[keep], data[keep]
        if data.size and data.min() < 0:
            raise ValueError("Negative expression values found; provide raw counts or log1p-normalised values.")
        order = np.argsort(indices, kind="stable")
        indices, data = indices[order], data[order]
        total = float(data.sum())

        tokens = var_token_ids[indices]
        in_vocab = tokens >= 0
        tokens, selected = tokens[in_vocab], data[in_vocab]
        if tokens.size > self.max_genes:
            if rng is None:
                cell_seed = self.seed + int(row_index)
                rng = np.random.RandomState(cell_seed) if self.legacy_generator else np.random.default_rng(cell_seed)
            subset = rng.permutation(tokens.size)[: self.max_genes]
            tokens, selected = tokens[subset], selected[subset]

        if input_type == "counts":
            if total > 0 and selected.size > 0:
                selected = selected * (self.target_sum / total)
            selected = np.log1p(selected)
        elif input_type != "log1p":
            raise ValueError("input_type must be 'counts', 'log1p' or 'auto'")
        if selected.size > 0:
            selected = bin_expression(selected, n_bins=self.n_bins).astype(np.float32)

        n = int(tokens.size)
        gene_ids[1: 1 + n] = tokens
        values[1: 1 + n] = selected
        return gene_ids, values, n

    def tokenize_matrix(self, matrix, var_token_ids: np.ndarray, row_offset: int = 0,
                        input_type: str = "counts",
                        row_indices: Optional[Sequence[int]] = None,
                        rng: Optional[np.random.Generator] = None) -> TokenizedCells:
        """Tokenize all rows of ``matrix`` (cells x genes; sparse or dense).

        ``row_indices`` gives the global index of each row (used to seed gene subsampling); by default
        rows are numbered consecutively starting at ``row_offset``. With ``rng`` all rows draw from
        that generator instead, in the order of the matrix.
        """
        matrix = sp.csr_matrix(matrix)
        n = matrix.shape[0]
        gene_ids = np.empty((n, self.max_genes + 1), dtype=np.int64)
        values = np.empty((n, self.max_genes + 1), dtype=np.float32)
        n_genes = np.empty((n,), dtype=np.int64)
        indptr, indices, data = matrix.indptr, matrix.indices, matrix.data
        for i in range(n):
            lo, hi = indptr[i], indptr[i + 1]
            index = int(row_indices[i]) if row_indices is not None else row_offset + i
            gene_ids[i], values[i], n_genes[i] = self.tokenize_row(
                indices[lo:hi], data[lo:hi], var_token_ids, index, input_type, rng)
        return TokenizedCells(gene_ids, values, n_genes)

    def iter_adata(self, adata, batch_size: int = 256, gene_key: Optional[str] = None,
                   layer: Optional[str] = None, input_type: str = "auto",
                   obs_indices: Optional[Sequence[int]] = None,
                   rng: Optional[np.random.Generator] = None) -> Iterator[Tuple[np.ndarray, TokenizedCells]]:
        """Iterate over ``adata`` in batches, yielding ``(row_indices, TokenizedCells)``.

        Works with in-memory and backed AnnData objects. ``layer`` selects ``adata.layers[layer]``
        instead of ``adata.X``. With ``input_type="auto"`` integer-valued matrices are treated as raw
        counts and everything else as log1p-normalised expression. ``rng`` makes all cells draw their
        gene subsets from one generator, in the order of iteration, instead of from per-cell generators.
        """
        matrix = adata.layers[layer] if layer is not None else adata.X
        names = resolve_gene_names(adata, self.vocab, gene_key)
        var_token_ids = self.vocab.encode(names)
        if input_type == "auto":
            input_type = detect_input_type(matrix)
        rows = np.arange(adata.n_obs) if obs_indices is None else np.asarray(obs_indices, dtype=np.int64)
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start: start + batch_size]
            contiguous = batch_rows.size > 0 and np.array_equal(
                batch_rows, np.arange(batch_rows[0], batch_rows[0] + batch_rows.size))
            if contiguous:
                block = matrix[int(batch_rows[0]): int(batch_rows[-1]) + 1]
            else:
                order = np.argsort(batch_rows, kind="stable")
                block = sp.csr_matrix(matrix[np.asarray(batch_rows)[order]])
                block = block[np.argsort(order, kind="stable")]
            yield batch_rows, self.tokenize_matrix(block, var_token_ids, input_type=input_type,
                                                   row_indices=batch_rows, rng=rng)
