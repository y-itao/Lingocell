"""Semantic virtual perturbation of single cells.

The expression level of a gene is an explicit model input, so it can be raised or lowered without
changing anything else and the cell re-encoded by the frozen model. The *semantic response* to
editing gene ``g`` by ``delta`` levels is the change of a query score (see :mod:`lingocell.tl.query`):

    dS(g, delta) = S_q(z_edited) - S_q(z_baseline).

Edits act on the ordered expression levels of the model input (clipped to the valid range) and are
restricted to genes that are part of the cell's input sequence. Reading the same edited
representations with a different semantic direction interprets the same expression change with
respect to a different disease or process.

For two genes ``a`` and ``b`` edited in the same cells, the non-additive effect is

    eps = S_q(z_ab) - S_q(z_a) - S_q(z_b) + S_q(z_0),

positive when the joint response exceeds the sum of the single-gene responses (synergy) and
negative when it falls short of it (buffering).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from ..preprocess import TokenizedCells

_ASSETS = Path(__file__).resolve().parent.parent / "assets"
_RIBO_MITO = re.compile(r"^(RP[LS]\d|RPLP\d|RPSA$|MRP[LS]|MT-|MTRNR|MT1[A-Z]|MT2A$)")
_NONCODING = re.compile(r"-AS\d+$|^LINC\d|orf|MIR\d")
_EXTENDED = re.compile(r"^MTND|^MALAT1$|^NEAT1$|P\d+$")


@lru_cache(maxsize=1)
def _gene_lists() -> Tuple[frozenset, frozenset]:
    def read(name):
        with open(_ASSETS / "genelists" / name, "r", encoding="utf-8") as handle:
            return frozenset(line.strip() for line in handle if line.strip() and not line.startswith("#"))

    return read("housekeeping_HRT_Atlas.txt"), read("dissociation_vandenBrink2017.txt")


def is_technical_gene(gene: str, housekeeping: bool = True, dissociation: bool = True,
                      extended: bool = False) -> bool:
    """Whether ``gene`` belongs to a class that is excluded from candidate lists.

    The basic rule covers ribosomal and mitochondrial genes, antisense / long non-coding transcripts
    and open reading frames by name, dissociation-induced genes (van den Brink et al., 2017) and human
    housekeeping genes (HRT Atlas; Hounkpe et al., 2021). It is the rule of :func:`nominate_genes`.

    ``extended`` additionally applies a conservative name-based filter excluding highly abundant
    nuclear non-coding transcripts (``MALAT1``, ``NEAT1``), mitochondrial respiratory subunits
    (``MTND*``), and standard processed-pseudogene symbol patterns (``*P<digits>``, e.g.
    ``EEF1A1P5``). It is the default of :func:`dose_response_matrix`.
    """
    gene = str(gene)
    hk, vdb = _gene_lists()
    if _RIBO_MITO.match(gene) or _NONCODING.search(gene):
        return True
    if extended and _EXTENDED.search(gene):
        return True
    return (housekeeping and gene in hk) or (dissociation and gene in vdb)


def _extended_rule(gene: str) -> bool:
    return is_technical_gene(gene, extended=True)


# --------------------------------------------------------------------------------------
# single-gene scans
# --------------------------------------------------------------------------------------
@dataclass
class PerturbationScan:
    """Edited identity embeddings from a single-gene scan.

    Rows enumerate (cell, gene) pairs; for every signed dose in ``doses`` the scan holds the
    identity embedding of the cell after shifting that gene by the dose.
    """

    base: np.ndarray  #: (n_cells, 512) baseline identity embeddings
    cell_index: np.ndarray  #: (n_rows,) index of the cell (row of ``base``)
    genes: np.ndarray  #: (n_rows,) gene symbol
    levels: np.ndarray  #: (n_rows,) baseline expression level of the gene in the cell
    doses: Tuple[int, ...]  #: signed doses (expression levels)
    edited: Dict[int, np.ndarray] = field(default_factory=dict)  #: dose -> (n_rows, 512)

    @property
    def n_cells(self) -> int:
        return self.base.shape[0]

    def save(self, path: str) -> None:
        np.savez_compressed(path, base=self.base, cell_index=self.cell_index, genes=self.genes.astype(str),
                            levels=self.levels, doses=np.asarray(self.doses),
                            **{f"edited_{d}": v for d, v in self.edited.items()})

    @classmethod
    def load(cls, path: str) -> "PerturbationScan":
        data = np.load(path, allow_pickle=False)
        doses = tuple(int(d) for d in data["doses"])
        return cls(data["base"], data["cell_index"], data["genes"].astype(object), data["levels"], doses,
                   {d: data[f"edited_{d}"] for d in doses})


def _signed_doses(doses: Iterable[int], up: bool, down: bool) -> Tuple[int, ...]:
    doses = sorted({abs(int(d)) for d in doses if int(d) != 0})
    return tuple(([-d for d in reversed(doses)] if down else []) + ([d for d in doses] if up else []))


def scan_genes(model, tokens: TokenizedCells, doses: Sequence[int] = (2, 5, 10, 20, 40),
               genes: Optional[Iterable[str]] = None, min_fraction: float = 0.0, up: bool = True,
               down: bool = True, batch_size: int = 128, dtype=np.float16, progress: bool = False
               ) -> PerturbationScan:
    """Edit one gene at a time in every cell and re-encode.

    Parameters
    ----------
    model
        :class:`~lingocell.LingoCell` (or any object with ``encode_tokens``, ``vocab`` and ``max_level``).
    tokens
        Tokenized cells, e.g. ``model.tokenize(adata, obs_indices=...)``.
    doses
        Magnitudes of the edits in expression levels; each is applied upwards (clipped at the maximum
        level) and downwards (clipped at 0) unless ``up`` / ``down`` is false.
    genes
        Restrict the scan to these gene symbols. By default every gene of a cell's input is edited.
    min_fraction
        Only edit genes that are part of the input of at least this fraction of the cells.
    dtype
        Storage type of the edited embeddings (``float16`` halves memory; use ``float32`` for exactness).

    Returns
    -------
    :class:`PerturbationScan`. The embeddings are independent of any text, so one scan can be read
    with arbitrary semantic directions via :func:`responses`.
    """
    gene_ids = np.asarray(tokens.gene_ids)
    values = np.asarray(tokens.values, dtype=np.float32)
    vocab = model.vocab
    n_cells = gene_ids.shape[0]
    editable = gene_ids != vocab.pad_id
    editable[:, 0] = False
    if genes is not None:
        allowed = np.asarray([vocab[g] for g in genes if g in vocab], dtype=np.int64)
        editable &= np.isin(gene_ids, allowed)
    if min_fraction > 0:
        present, counts = np.unique(np.concatenate([np.unique(gene_ids[i][editable[i]]) for i in range(n_cells)]),
                                    return_counts=True)
        editable &= np.isin(gene_ids, present[counts >= min_fraction * n_cells])
    signed = _signed_doses(doses, up, down)
    max_level = float(model.max_level)

    base = np.concatenate([
        model.encode_tokens(gene_ids[s: s + batch_size], values[s: s + batch_size]).float().cpu().numpy()
        for s in range(0, n_cells, batch_size)])
    n_rows = int(editable.sum())
    edited = {d: np.empty((n_rows, base.shape[1]), dtype=dtype) for d in signed}
    cell_index = np.empty((n_rows,), dtype=np.int64)
    gene_names = np.empty((n_rows,), dtype=object)
    levels = np.empty((n_rows,), dtype=np.float32)
    device = model.device
    cursor = 0
    iterator = range(n_cells)
    if progress:
        from tqdm.auto import tqdm

        iterator = tqdm(iterator, desc="perturb")
    for i in iterator:
        positions = np.flatnonzero(editable[i])
        if positions.size == 0:
            continue
        n_pos = positions.size
        cell_index[cursor: cursor + n_pos] = i
        gene_names[cursor: cursor + n_pos] = vocab.decode(gene_ids[i][positions])
        levels[cursor: cursor + n_pos] = values[i][positions]
        g = torch.as_tensor(gene_ids[i], dtype=torch.long, device=device)
        v = torch.as_tensor(values[i], dtype=torch.float32, device=device)
        pos_t = torch.as_tensor(positions, dtype=torch.long, device=device)
        # all (dose, position) variants of this cell, encoded in chunks
        dose_grid = torch.as_tensor(signed, dtype=torch.float32, device=device).repeat_interleave(n_pos)
        pos_grid = pos_t.repeat(len(signed))
        out = torch.empty((dose_grid.numel(), base.shape[1]), dtype=torch.float32, device=device)
        for s in range(0, dose_grid.numel(), batch_size):
            p = pos_grid[s: s + batch_size]
            d = dose_grid[s: s + batch_size]
            vv = v.unsqueeze(0).repeat(p.numel(), 1)
            rows = torch.arange(p.numel(), device=device)
            vv[rows, p] = torch.clamp(vv[rows, p] + d, min=0.0, max=max_level)
            out[s: s + p.numel()] = model.encode_tokens(g.unsqueeze(0).expand(p.numel(), -1), vv).float()
        out = out.view(len(signed), n_pos, -1).cpu().numpy()
        for k, dose in enumerate(signed):
            edited[dose][cursor: cursor + n_pos] = out[k].astype(dtype)
        cursor += n_pos
    return PerturbationScan(base, cell_index, gene_names, levels, signed, edited)


def responses(scan: PerturbationScan, direction: np.ndarray, correct_common_response: bool = True
              ) -> pd.DataFrame:
    """Semantic responses of a scan along one semantic direction.

    Returns a long table with one row per (cell, gene) and one column per signed dose holding
    ``S_q(z_edited) - S_q(z_baseline)``. With ``correct_common_response`` the mean response over all
    edited genes of the same cell is subtracted for every *upward* dose (common-response correction);
    downward doses are reported as raw responses.
    """
    direction = np.asarray(direction, dtype=np.float32)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)  # noqa: E731
    base_score = unit(scan.base.astype(np.float32)) @ direction
    table = pd.DataFrame({"cell": scan.cell_index, "gene": scan.genes, "level": scan.levels})
    for dose in scan.doses:
        score = unit(scan.edited[dose].astype(np.float32)) @ direction - base_score[scan.cell_index]
        if dose > 0 and correct_common_response:
            score = score - pd.Series(score).groupby(scan.cell_index).transform("mean").to_numpy()
        table[dose] = score
    return table


def dose_response_matrix(scan: PerturbationScan, direction: np.ndarray, min_fraction: float = 0.4,
                         exclude_technical: Union[bool, Callable[[str], bool]] = True,
                         correct_common_response: bool = True) -> pd.DataFrame:
    """Gene x signed-dose matrix of mean semantic responses.

    Genes edited in fewer than ``min_fraction`` of the cells are dropped, as are technical genes if
    requested: ``exclude_technical=True`` applies the extended rule of :func:`is_technical_gene`
    (``extended=True``, the setting of the manuscript; note that it also removes protein-coding genes
    whose symbol ends in ``P`` and digits), and a callable ``gene -> bool`` is used as the exclusion
    rule instead, e.g. ``exclude_technical=tl.perturb.is_technical_gene`` for the basic rule. Columns
    are ordered from the strongest downward to the strongest upward dose with a zero column in the
    centre; ``loading`` is the mean response over the upward doses and ``n_cells`` the number of cells
    in which the gene was edited. Rows are sorted by decreasing loading.
    """
    table = responses(scan, direction, correct_common_response)
    grouped = table.groupby("gene")
    matrix = grouped[list(scan.doses)].mean()
    matrix["n_cells"] = grouped.size()
    keep = matrix["n_cells"] >= min_fraction * scan.n_cells
    if exclude_technical:
        rule = exclude_technical if callable(exclude_technical) else _extended_rule
        keep &= ~matrix.index.to_series().map(rule).astype(bool)
    matrix = matrix[keep].copy()
    matrix[0] = 0.0
    ordered = sorted(scan.doses + (0,))
    up = [d for d in scan.doses if d > 0]
    matrix["loading"] = matrix[up].mean(axis=1) if up else np.nan
    matrix = matrix.sort_values("loading", ascending=False)
    return matrix[["loading", "n_cells"] + ordered]


def nominate_genes(scan: PerturbationScan, direction: np.ndarray, dose: Optional[int] = None,
                   min_fraction: float = 0.4,
                   exclude_technical: Union[bool, Callable[[str], bool]] = True) -> pd.DataFrame:
    """Rank genes by the semantic response to raising their expression level by one dose.

    The response of every (cell, gene) is corrected for the mean response of all edited genes of the
    same cell (common-response correction) and averaged over the cells whose input contains the gene.
    Genes edited in fewer than ``min_fraction`` of the cells are dropped, as are technical genes:
    ``exclude_technical=True`` applies the basic rule of :func:`is_technical_gene`; a callable
    ``gene -> bool`` is used as the exclusion rule instead.

    ``dose`` selects the upward dose and may be omitted if the scan holds exactly one. For candidate
    lists the scan should cover all input genes of the cells (``scan_genes`` without ``genes`` and
    ``min_fraction``), so that the correction refers to the complete input.

    Returns a table indexed by gene and sorted by decreasing ``response``, with the columns
    ``response`` (mean corrected response), ``raw_response`` (mean uncorrected response), ``n_cells``
    and ``fraction`` (share of the cells in which the gene was edited).
    """
    upward = [d for d in scan.doses if d > 0]
    if dose is None:
        if len(upward) != 1:
            raise ValueError(f"the scan holds the upward doses {upward}; pass `dose`")
        dose = upward[0]
    dose = int(dose)
    if dose not in upward:
        raise ValueError(f"dose {dose} is not among the upward doses of the scan {upward}")
    table = pd.DataFrame({
        "gene": scan.genes,
        "response": responses(scan, direction, True)[dose].to_numpy(),
        "raw_response": responses(scan, direction, False)[dose].to_numpy(),
    })
    grouped = table.groupby("gene")
    out = grouped[["response", "raw_response"]].mean()
    out["n_cells"] = grouped.size()
    out["fraction"] = out["n_cells"] / scan.n_cells
    keep = out["fraction"] >= min_fraction
    if exclude_technical:
        rule = exclude_technical if callable(exclude_technical) else is_technical_gene
        keep &= ~out.index.to_series().map(rule).astype(bool)
    return out[keep].sort_values("response", ascending=False)


def cluster_response_profiles(matrix: pd.DataFrame, n_clusters: int = 5,
                              doses: Optional[Sequence[int]] = None,
                              representative_doses: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Group genes by the shape of their dose-response profile (Ward hierarchical clustering).

    ``doses`` are the signed doses used as clustering features (default: all non-zero doses of the
    matrix) and ``representative_doses`` those over which the representative gene of a cluster is
    chosen (default: all doses of the matrix).

    Returns a table indexed by gene with the cluster label (1 = highest mean loading) and a flag
    marking the representative gene of each cluster (closest to the cluster mean profile).
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    all_doses = [c for c in matrix.columns if isinstance(c, (int, np.integer))]
    if doses is None:
        doses = [c for c in all_doses if c != 0]
    if representative_doses is None:
        representative_doses = all_doses
    profiles = matrix[list(doses)].to_numpy(dtype=float)
    shown = matrix[list(representative_doses)].to_numpy(dtype=float)
    labels = fcluster(linkage(profiles, method="ward", optimal_ordering=True), t=n_clusters, criterion="maxclust")
    out = pd.DataFrame({"cluster": labels, "loading": matrix["loading"].to_numpy()}, index=matrix.index)
    order = out.groupby("cluster")["loading"].mean().sort_values(ascending=False).index.tolist()
    out["cluster"] = out["cluster"].map({c: i + 1 for i, c in enumerate(order)})
    out["representative"] = False
    for cluster in sorted(out["cluster"].unique()):
        members = np.flatnonzero(out["cluster"].to_numpy() == cluster)
        centre = shown[members].mean(axis=0)
        best = members[np.argmin(((shown[members] - centre) ** 2).sum(axis=1))]
        out.iloc[best, out.columns.get_loc("representative")] = True
    return out


# --------------------------------------------------------------------------------------
# gene pairs
# --------------------------------------------------------------------------------------
@dataclass
class PairScan:
    """Baseline, single-edit and joint-edit embeddings for one gene pair.

    Only cells in which both genes are part of the model input are included.
    """

    gene_a: str
    gene_b: str
    levels: Tuple[int, ...]  #: signed doses applied to each gene
    cells: np.ndarray  #: (n,) indices of the retained cells in the tokenized input
    base: np.ndarray  #: (n, 512)
    single_a: np.ndarray  #: (n, n_levels, 512)
    single_b: np.ndarray  #: (n, n_levels, 512)
    joint: np.ndarray  #: (n, n_levels, n_levels, 512); axis 1 = dose of gene a, axis 2 = dose of gene b


def _edit(values: torch.Tensor, position: int, dose: float, max_level: float) -> None:
    values[position] = torch.clamp(values[position] + dose, min=0.0, max=max_level)


def scan_pair(model, tokens: TokenizedCells, gene_a: str, gene_b: str,
              levels: Sequence[int] = (-20, -10, -5, -2, 2, 5, 10, 20), batch_size: int = 128,
              dtype=np.float16) -> PairScan:
    """Encode baseline, single-gene and joint edits of ``gene_a`` and ``gene_b`` over a dose grid.

    Embeddings are stored with ``dtype`` (half precision by default, as in :func:`scan_genes`).
    """
    vocab = model.vocab
    levels = tuple(int(x) for x in levels)
    gene_ids = np.asarray(tokens.gene_ids)
    values = np.asarray(tokens.values, dtype=np.float32)
    ta, tb = vocab[gene_a], vocab[gene_b]
    has_a = gene_ids == ta
    has_b = gene_ids == tb
    cells = np.flatnonzero(has_a.any(axis=1) & has_b.any(axis=1))
    n_levels = len(levels)
    dim = model.embedding_dim
    base = np.empty((len(cells), dim), dtype=dtype)
    single_a = np.empty((len(cells), n_levels, dim), dtype=dtype)
    single_b = np.empty_like(single_a)
    joint = np.empty((len(cells), n_levels, n_levels, dim), dtype=dtype)
    max_level = float(model.max_level)
    device = model.device
    for row, cell in enumerate(cells):
        pa, pb = int(has_a[cell].argmax()), int(has_b[cell].argmax())
        v = torch.as_tensor(values[cell], dtype=torch.float32, device=device)
        variants = [v.clone()]
        for dose in levels:
            x = v.clone()
            _edit(x, pa, dose, max_level)
            variants.append(x)
        for dose in levels:
            x = v.clone()
            _edit(x, pb, dose, max_level)
            variants.append(x)
        for dose_a in levels:
            for dose_b in levels:
                x = v.clone()
                _edit(x, pa, dose_a, max_level)
                _edit(x, pb, dose_b, max_level)
                variants.append(x)
        vv = torch.stack(variants)
        g = torch.as_tensor(gene_ids[cell], dtype=torch.long, device=device).unsqueeze(0).expand(vv.shape[0], -1)
        z = torch.cat([model.encode_tokens(g[s: s + batch_size], vv[s: s + batch_size]).float()
                       for s in range(0, vv.shape[0], batch_size)]).cpu().numpy()
        base[row] = z[0]
        single_a[row] = z[1: 1 + n_levels]
        single_b[row] = z[1 + n_levels: 1 + 2 * n_levels]
        joint[row] = z[1 + 2 * n_levels:].reshape(n_levels, n_levels, dim)
    return PairScan(gene_a, gene_b, levels, cells, base, single_a, single_b, joint)


def pair_interaction(scan: PairScan, direction: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Non-additive effect of a gene pair along a semantic direction.

    Returns a summary table over the dose grid (mean / median / s.e.m. of the per-cell interaction,
    the fraction of cells with a positive interaction, and the mean joint and single effects) and the
    per-cell arrays ``interaction`` (n, L, L), ``joint`` (n, L, L), ``single_a`` (n, L), ``single_b`` (n, L).
    """
    a = np.asarray(direction, dtype=np.float32)
    f0 = scan.base.astype(np.float32) @ a
    fa = scan.single_a.astype(np.float32) @ a
    fb = scan.single_b.astype(np.float32) @ a
    fab = scan.joint.astype(np.float32) @ a
    interaction = fab - fa[:, :, None] - fb[:, None, :] + f0[:, None, None]
    per_cell = {"interaction": interaction, "joint": fab - f0[:, None, None],
                "single_a": fa - f0[:, None], "single_b": fb - f0[:, None]}
    n = len(scan.cells)
    rows = []
    for i, dose_a in enumerate(scan.levels):
        for j, dose_b in enumerate(scan.levels):
            x = interaction[:, i, j]
            rows.append({
                "gene_a": scan.gene_a, "gene_b": scan.gene_b, "dose_a": dose_a, "dose_b": dose_b, "n_cells": n,
                "interaction_mean": float(x.mean()) if n else np.nan,
                "interaction_median": float(np.median(x)) if n else np.nan,
                "interaction_sem": float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
                "interaction_positive_fraction": float((x > 0).mean()) if n else np.nan,
                "joint_effect_mean": float(per_cell["joint"][:, i, j].mean()) if n else np.nan,
                "single_a_effect_mean": float(per_cell["single_a"][:, i].mean()) if n else np.nan,
                "single_b_effect_mean": float(per_cell["single_b"][:, j].mean()) if n else np.nan,
            })
    return pd.DataFrame(rows), per_cell


def screen_pairs(model, tokens: TokenizedCells, genes: Sequence[str], dose: int, direction: np.ndarray,
                 min_cells: int = 40, batch_size: int = 128, progress: bool = False, dtype=np.float16) -> pd.DataFrame:
    """Screen all pairs among ``genes`` at one co-directional dose (both genes shifted by ``dose``).

    For every cell the baseline, the single edits of the genes present in its input and the joint
    edits of all present pairs are encoded; interactions are then summarised per pair over the cells
    in which both genes are part of the input. Pairs observed in fewer than ``min_cells`` cells are
    omitted. Embeddings are rounded to ``dtype`` before they are scored (half precision by default, as
    in :func:`scan_pair`).
    """
    vocab = model.vocab
    genes = [g for g in genes if g in vocab]
    token = np.asarray([vocab[g] for g in genes], dtype=np.int64)
    gene_ids = np.asarray(tokens.gene_ids)
    values = np.asarray(tokens.values, dtype=np.float32)
    a = np.asarray(direction, dtype=np.float32)
    max_level = float(model.max_level)
    pairs = list(combinations(range(len(genes)), 2))
    acc: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = {p: [] for p in pairs}
    iterator = range(gene_ids.shape[0])
    if progress:
        from tqdm.auto import tqdm

        iterator = tqdm(iterator, desc="pair screen")
    for cell in iterator:
        position = {k: int(np.flatnonzero(gene_ids[cell] == t)[0]) for k, t in enumerate(token)
                    if (gene_ids[cell] == t).any()}
        present = sorted(position)
        if len(present) < 2:
            continue
        v = torch.as_tensor(values[cell], dtype=torch.float32, device=model.device)
        variants, index = [v.clone()], {}
        for k in present:
            x = v.clone()
            _edit(x, position[k], dose, max_level)
            index[(k,)] = len(variants)
            variants.append(x)
        for k1, k2 in combinations(present, 2):
            x = v.clone()
            _edit(x, position[k1], dose, max_level)
            _edit(x, position[k2], dose, max_level)
            index[(k1, k2)] = len(variants)
            variants.append(x)
        vv = torch.stack(variants)
        g = torch.as_tensor(gene_ids[cell], dtype=torch.long, device=model.device).unsqueeze(0).expand(vv.shape[0], -1)
        z = torch.cat([model.encode_tokens(g[s: s + batch_size], vv[s: s + batch_size]).float()
                       for s in range(0, vv.shape[0], batch_size)]).cpu().numpy()
        score = z.astype(dtype).astype(np.float32) @ a
        for k1, k2 in combinations(present, 2):
            sa, sb, sab = score[index[(k1,)]], score[index[(k2,)]], score[index[(k1, k2)]]
            acc[(k1, k2)].append((sab - sa - sb + score[0], sab - score[0], sa - score[0], sb - score[0]))
    rows = []
    for (k1, k2), records in acc.items():
        if len(records) < max(1, min_cells):
            continue
        x = np.asarray(records, dtype=np.float64)
        rows.append({
            "gene_a": genes[k1], "gene_b": genes[k2], "dose": dose, "n_cells": len(records),
            "single_a_mean": x[:, 2].mean(), "single_b_mean": x[:, 3].mean(),
            "additive_expected_mean": (x[:, 2] + x[:, 3]).mean(), "joint_observed_mean": x[:, 1].mean(),
            "interaction_mean": x[:, 0].mean(), "interaction_median": np.median(x[:, 0]),
            "interaction_sem": x[:, 0].std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan,
            "interaction_positive_fraction": (x[:, 0] > 0).mean(),
        })
    return pd.DataFrame(rows)
