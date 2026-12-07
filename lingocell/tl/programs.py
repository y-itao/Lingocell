"""Gene programs associated with donor influence, and scoring of fixed programs in external data.

A *program* is a small set of co-expressed genes whose expression in donor cells is associated with
the donors' influence on one observer type (:mod:`lingocell.tl.spatial_perturb`). Programs are
discovered in one spatial fold of the donors and must replicate in the other fold; their causal role
inside the model is then tested by program editing. The default parameters are those of the
manuscript.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

#: Gene-name prefixes excluded from program discovery (mitochondrial, ribosomal and haemoglobin genes).
TECHNICAL_PREFIXES = ("MT-", "MT_", "RPL", "RPS", "MRPL", "MRPS", "HB")


def log_normalize(counts, target_sum: float = 1e4, dense: bool = True):
    """log1p of library-size-normalised counts (cells x genes).

    Returns a dense float32 array, or a CSR matrix with ``dense=False``.
    """
    matrix = sp.csr_matrix(counts, dtype=np.float32)
    total = np.asarray(matrix.sum(axis=1)).ravel()
    total[total == 0] = 1.0
    matrix = sp.csr_matrix(matrix.multiply(target_sum / total[:, None]), dtype=np.float32)
    matrix.data = np.log1p(matrix.data)
    return matrix.toarray() if dense else matrix


def selective_influence(influence: Mapping[str, np.ndarray], observer: str) -> np.ndarray:
    """Influence on one observer type relative to the other observer types.

    ``z(I_observer) - mean_o z(I_o)`` over the remaining observer types ``o``, where ``z`` standardises
    the influence of the same donors across donors. It ranks donors by how much more they matter to
    one observer type than to the others.
    """
    def z(x):
        x = np.asarray(x, dtype=np.float64)
        return (x - x.mean()) / max(float(x.std()), 1e-12)

    others = [z(v) for k, v in influence.items() if k != observer]
    if not others:
        raise ValueError("selective influence needs at least two observer types")
    return z(influence[observer]) - np.mean(others, axis=0)


def _standardized_ranks(values: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    ranks = rankdata(values, axis=0).astype(np.float32)
    ranks -= ranks.mean(axis=0, keepdims=True)
    ranks /= np.maximum(ranks.std(axis=0, keepdims=True), 1e-12)
    return ranks


def _correlation_p(rho: np.ndarray, n: int) -> np.ndarray:
    from scipy.stats import t as student_t

    rho = np.clip(np.asarray(rho, dtype=np.float64), -0.999999, 0.999999)
    stat = np.abs(rho) * np.sqrt((n - 2) / np.maximum(1.0 - rho * rho, 1e-12))
    return 2.0 * student_t.sf(stat, df=n - 2)


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


@dataclass
class Program:
    """Result of :func:`discover_program`."""

    genes: List[str]  #: program genes in the order in which they were added
    orientation: int  #: +1: expression increases with influence, -1: decreases
    level: str  #: "A" (default thresholds) or "B" (relaxed correlation threshold)
    table: pd.DataFrame  #: statistics of every tested gene

    def __len__(self) -> int:
        return len(self.genes)


def discover_program(expression, genes: Sequence[str], influence: np.ndarray, folds: np.ndarray,
                     selective: Optional[np.ndarray] = None, orientation: Optional[int] = None,
                     min_detection: float = 0.05, exclude_prefixes: Sequence[str] = TECHNICAL_PREFIXES,
                     exclude_genes: Optional[Iterable[str]] = None, allowed_genes: Optional[Iterable[str]] = None,
                     min_correlation: float = 0.05, relaxed_correlation: Optional[float] = 0.03,
                     q_discovery: float = 0.05, p_validation: float = 0.05, max_candidates: int = 200,
                     max_genes: int = 12, min_genes: int = 6,
                     min_coexpression: Tuple[float, float] = (0.10, 0.05)) -> Program:
    """Find a gene program whose expression in donors is associated with their influence.

    Parameters
    ----------
    expression : (n_donors, n_genes)
        Log-normalised expression of the donors (:func:`log_normalize`), dense or sparse.
    genes
        Gene symbols of the columns.
    influence : (n_donors,)
        Donor influence on the observer type of interest.
    folds : (n_donors,)
        Spatial fold of each donor (0: discovery, 1: validation; :func:`spatial_perturb.spatial_folds`).
    selective : (n_donors,), optional
        Selective influence (:func:`selective_influence`). If given, candidate genes must be correlated
        with the selective influence and agree in sign with the influence itself; otherwise the
        influence is used for both.
    orientation
        ``+1`` or ``-1`` to fix the sign of the association; by default the sign with more candidate
        genes is chosen.
    min_detection, exclude_prefixes, exclude_genes, allowed_genes
        Genes must be detected in at least ``min_detection`` of the donors, must not start with one of
        the technical prefixes or be listed in ``exclude_genes`` (for example genes that are dominated
        by other lineages), and must be in ``allowed_genes`` if that is given (for example the model
        vocabulary, or the genes detectable in an external reference of the donor cell type).
    min_correlation, relaxed_correlation, q_discovery, p_validation
        A candidate has a Spearman correlation of at least ``min_correlation`` (with the chosen sign) in
        both folds, a Benjamini-Hochberg adjusted p-value below ``q_discovery`` in the discovery fold
        and a p-value below ``p_validation`` in the validation fold. If fewer than ``min_genes``
        candidates remain, ``relaxed_correlation`` replaces ``min_correlation`` (``None`` disables this).
    max_candidates, max_genes, min_coexpression
        Candidates are ranked by the smaller absolute correlation of the two folds. Starting from the
        best one, a gene is added if its median Spearman correlation with the genes already chosen is at
        least ``min_coexpression[0]`` in the discovery fold and ``min_coexpression[1]`` in the validation
        fold, until ``max_genes`` genes are reached.

    Returns
    -------
    :class:`Program`. ``genes`` is empty if fewer than ``min_genes`` genes could be assembled.
    """
    genes = np.asarray(genes, dtype=object)
    influence = np.asarray(influence, dtype=np.float64)
    folds = np.asarray(folds)
    teacher = influence if selective is None else np.asarray(selective, dtype=np.float64)
    matrix = sp.csr_matrix(expression) if sp.issparse(expression) else np.asarray(expression)
    detection = np.asarray((matrix > 0).mean(axis=0)).ravel()
    technical = np.asarray([str(g).upper().startswith(tuple(exclude_prefixes)) for g in genes])
    keep = (detection >= min_detection) & ~technical
    if exclude_genes is not None:
        keep &= ~np.isin(genes, list(exclude_genes))
    if allowed_genes is not None:
        keep &= np.isin(genes, list(allowed_genes))
    tested = np.flatnonzero(keep)
    block = matrix[:, tested]
    block = np.asarray(block.toarray() if sp.issparse(block) else block, dtype=np.float32)
    table = pd.DataFrame({"gene": genes[tested], "detection": detection[tested]})
    masks = {0: folds == 0, 1: folds == 1}
    if min(int(masks[0].sum()), int(masks[1].sum())) < 3:
        raise ValueError("both spatial folds need donors")
    ranks = {fold: _standardized_ranks(block[masks[fold]]) for fold in (0, 1)}
    for fold, suffix in ((0, "discovery"), (1, "validation")):
        n = int(masks[fold].sum())
        raw = _standardized_ranks(influence[masks[fold]][:, None])[:, 0]
        sel = _standardized_ranks(teacher[masks[fold]][:, None])[:, 0]
        table[f"rho_{suffix}"] = (ranks[fold] * raw[:, None]).mean(axis=0)
        table[f"rho_selective_{suffix}"] = (ranks[fold] * sel[:, None]).mean(axis=0)
        p = _correlation_p(table[f"rho_selective_{suffix}"].to_numpy(), n)
        table[f"p_{suffix}"] = p
        table[f"q_{suffix}"] = _bh(p)
    table["replicated"] = np.minimum(table["rho_selective_discovery"].abs(), table["rho_selective_validation"].abs())

    branches = {}
    for sign in (1, -1):
        base = ((sign * table["rho_discovery"] > 0) & (sign * table["rho_validation"] > 0)
                & (table["q_discovery"] < q_discovery) & (table["p_validation"] < p_validation))
        strict = table[base & (sign * table["rho_selective_discovery"] >= min_correlation)
                       & (sign * table["rho_selective_validation"] >= min_correlation)]
        if len(strict) >= min_genes or relaxed_correlation is None:
            branches[sign] = ("A", strict, strict)
        else:
            relaxed = table[base & (sign * table["rho_selective_discovery"] >= relaxed_correlation)
                            & (sign * table["rho_selective_validation"] >= relaxed_correlation)]
            branches[sign] = ("B", strict, relaxed)
    if orientation is None:
        orientation = max((1, -1), key=lambda s: (len(branches[s][1]),
                                                  float(branches[s][2]["replicated"].max()) if len(branches[s][2]) else -np.inf))
    elif orientation not in (1, -1):
        raise ValueError("orientation must be +1, -1 or None")
    level, _, candidates = branches[orientation]
    candidates = candidates.sort_values(["replicated", "rho_validation"], ascending=[False, orientation < 0],
                                        kind="stable").head(max_candidates)

    position = {g: i for i, g in enumerate(table["gene"])}
    selected: List[str] = []
    for gene in candidates["gene"]:
        if selected:
            i = position[gene]
            chosen = [position[g] for g in selected]
            med = [float(np.nanmedian((ranks[fold][:, [i]] * ranks[fold][:, chosen]).mean(axis=0))) for fold in (0, 1)]
            if not (med[0] >= min_coexpression[0] and med[1] >= min_coexpression[1]):
                continue
        selected.append(str(gene))
        if len(selected) >= max_genes:
            break
    table["candidate"] = table["gene"].isin(candidates["gene"])
    table["selected"] = table["gene"].isin(selected)
    table = table.set_index("gene").sort_values("replicated", ascending=False)
    return Program(selected if len(selected) >= min_genes else [], int(orientation), level, table)


# --------------------------------------------------------------------------------------
# fixed programs in external data
# --------------------------------------------------------------------------------------
def program_score(expression, genes: Sequence[str], program: Iterable[str], log_normalized: bool = True,
                  require_all: bool = False) -> np.ndarray:
    """Score of a fixed gene program in single cells: mean log1p(CP10K) over the program genes.

    ``expression`` is cells x genes; with ``log_normalized=False`` raw counts are normalised first.
    Program genes that are not measured are ignored unless ``require_all`` is true.
    """
    index = {g: i for i, g in enumerate(genes)}
    program = list(program)
    members = [index[g] for g in program if g in index]
    if not members or (require_all and len(members) != len(program)):
        raise ValueError(f"program genes not measured: {sorted(set(program) - set(index))}")
    if not log_normalized:
        expression = log_normalize(expression, dense=False)
    block = expression[:, members]
    block = block.toarray() if sp.issparse(block) else np.asarray(block)
    return block.astype(np.float64).mean(axis=1)


def spot_program_score(expression, genes: Sequence[str], program: Iterable[str], clip: float = 4.0,
                       log_normalized: bool = True) -> np.ndarray:
    """Score of a fixed gene program in the spots of one section.

    Each program gene is standardised across the spots of the section, clipped to ``[-clip, clip]`` and
    the standardised values are averaged. All program genes must be measured. Call once per section.
    """
    index = {g: i for i, g in enumerate(genes)}
    program = list(program)
    missing = [g for g in program if g not in index]
    if missing:
        raise ValueError(f"program genes not measured: {missing}")
    if not log_normalized:
        expression = log_normalize(expression, dense=False)
    block = expression[:, [index[g] for g in program]]
    block = (block.toarray() if sp.issparse(block) else np.asarray(block)).astype(np.float64)
    z = (block - block.mean(axis=0)) / np.maximum(block.std(axis=0), 1e-6)
    return np.clip(z, -clip, clip).mean(axis=1)


def match_covariates(covariates_a: np.ndarray, covariates_b: np.ndarray, caliper: float = 5.0,
                     method: str = "greedy", n_candidates: int = 200, seed: int = 0) -> Dict[str, np.ndarray]:
    """One-to-one matching of two groups on robustly scaled covariates.

    Covariates are centred on the pooled median and scaled by the pooled median absolute deviation
    (x 1.4826). ``method="greedy"`` visits the cells of group a in random order and pairs each with its
    nearest unused cell of group b; ``"optimal"`` solves the assignment problem. Pairs whose distance
    exceeds ``caliper`` are discarded.

    Returns ``index_a``, ``index_b`` and ``distance`` of the retained pairs.
    """
    from scipy.spatial import cKDTree

    a = np.asarray(covariates_a, dtype=np.float64).reshape(len(covariates_a), -1)
    b = np.asarray(covariates_b, dtype=np.float64).reshape(len(covariates_b), -1)
    pooled = np.vstack([a, b])
    centre = np.nanmedian(pooled, axis=0)
    scale = np.nanmedian(np.abs(pooled - centre), axis=0) * 1.4826
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    az, bz = (a - centre) / scale, (b - centre) / scale
    if method == "optimal":
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.distance import cdist

        cost = cdist(az, bz)
        left, right = linear_sum_assignment(cost)
        keep = cost[left, right] <= caliper
        return {"index_a": left[keep], "index_b": right[keep], "distance": cost[left[keep], right[keep]]}
    if method != "greedy":
        raise ValueError("method must be 'greedy' or 'optimal'")
    tree = cKDTree(bz)
    used = np.zeros(len(bz), dtype=bool)
    rng = np.random.default_rng(seed)
    ia, ib, dist = [], [], []
    for i in rng.permutation(len(az)):
        distances, candidates = tree.query(az[i], k=min(n_candidates, len(bz)))
        for distance, j in zip(np.atleast_1d(distances), np.atleast_1d(candidates)):
            if not used[int(j)]:
                if distance <= caliper:
                    used[int(j)] = True
                    ia.append(int(i))
                    ib.append(int(j))
                    dist.append(float(distance))
                break
    return {"index_a": np.asarray(ia, dtype=np.int64), "index_b": np.asarray(ib, dtype=np.int64),
            "distance": np.asarray(dist, dtype=np.float64)}


def matched_difference(score: np.ndarray, in_group_a: np.ndarray, covariates: np.ndarray, orientation: int = 1,
                       caliper: float = 5.0, method: str = "greedy", seed: int = 0) -> Dict[str, float]:
    """Paired difference of a program score between two environments after covariate matching.

    Cells (or spots) of the two environments are paired 1:1 on covariates that do not involve the
    program (:func:`match_covariates`). Returned are the number of pairs, the median of the paired
    differences ``score(a) - score(b)`` and the one-sided Wilcoxon signed-rank p-value for
    ``orientation * difference > 0``.
    """
    from scipy.stats import wilcoxon

    score = np.asarray(score, dtype=np.float64)
    a = np.asarray(in_group_a, dtype=bool)
    cov = np.asarray(covariates, dtype=np.float64).reshape(len(score), -1)
    match = match_covariates(cov[a], cov[~a], caliper=caliper, method=method, seed=seed)
    diff = score[a][match["index_a"]] - score[~a][match["index_b"]]
    oriented = orientation * diff
    p = float(wilcoxon(oriented, alternative="greater", zero_method="wilcox").pvalue) if np.any(diff != 0) else float("nan")
    return {"n_pairs": int(len(diff)), "median_difference": float(np.median(diff)) if len(diff) else float("nan"),
            "p_value": p}
