"""Niche stratification and composition-matched analysis.

The niche embedding describes the local molecular environment of a cell, read with the cell's own
identity as the query. Within one cell type it can be grouped to delineate local environments;
:func:`match_composition` and :func:`niche_state_correlation` test whether the niche embedding carries
information beyond the cell-type composition of the neighbourhood. The defaults are those of the
analysis of normal colon in the manuscript (fibroblasts, two niche groups, 15 spatial neighbours, ten
neighbour lineages).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

#: Lineages that define the neighbourhood composition (see :func:`lingocell.tl.spatial_annotate.lineage`).
COMPOSITION_LINEAGES = ("Epithelial", "Fibroblast", "Endothelial", "Mural", "Cardiomyocyte", "Neural", "T_NK",
                        "B_Plasma", "Myeloid", "Granulocyte_Mast")
#: Gene sets of the continuous molecular axis used for fibroblast environments of the colon.
CONTRACTILE_GENES = ("DES", "MYH11", "TAGLN", "ACTA2", "CNN1", "MYL9", "ACTG2", "LMOD1")
MATRIX_GENES = ("MMP2", "DCN", "LUM", "FBLN1", "C3", "GPX3", "PDGFRA", "COL14A1")


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def stratify_niche(niche: np.ndarray, n_groups: int = 2, seed: int = 0, n_init: int = 10) -> np.ndarray:
    """K-means grouping of L2-normalised niche embeddings (typically within one cell type).

    Returns integer group labels; the biological meaning of the groups is interpreted afterwards from
    neighbour composition, neighbourhood expression and tissue location.
    """
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=n_groups, random_state=seed, n_init=n_init).fit_predict(_unit(niche))


def niche_separation(identity: np.ndarray, niche: np.ndarray, groups: Sequence) -> Dict[str, float]:
    """Cosine silhouette of a grouping in identity space and in niche space.

    Groups that are well separated by the niche embedding but not by the identity embedding differ in
    their environment rather than in their own state.
    """
    from sklearn.metrics import silhouette_score

    groups = np.asarray(groups)
    return {"silhouette_identity": float(silhouette_score(_unit(identity), groups, metric="cosine")),
            "silhouette_niche": float(silhouette_score(_unit(niche), groups, metric="cosine"))}


def niche_domains(niche: np.ndarray, resolution: float = 0.8, n_neighbors: int = 15, n_pcs: int = 50,
                  seed: int = 0) -> np.ndarray:
    """Section-wide niches: Leiden clustering of the niche embeddings of all cells (requires ``scanpy``).

    The embeddings are reduced by PCA, a ``n_neighbors`` graph is built and clustered with the given
    resolution.
    """
    import anndata as ad
    import scanpy as sc

    x = np.asarray(niche, dtype=np.float32)
    adata = ad.AnnData(x)
    sc.pp.pca(adata, n_comps=min(n_pcs, x.shape[1] - 1, x.shape[0] - 1))
    sc.pp.neighbors(adata, n_neighbors=n_neighbors)
    sc.tl.leiden(adata, resolution=resolution, random_state=seed, key_added="niche")
    return adata.obs["niche"].to_numpy().astype(str)


def spatial_knn(coordinates: np.ndarray, k: int = 15) -> np.ndarray:
    """Indices of the ``k`` nearest spatial neighbours of every cell (no distance limit), (n_cells, k)."""
    from sklearn.neighbors import NearestNeighbors

    xy = np.asarray(coordinates)[:, :2]  # the floating-point type of the coordinates is kept
    if xy.dtype.kind != "f":
        xy = xy.astype(np.float64)
    _, index = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy)
    return index[:, 1:]


def neighbor_composition(neighbors: np.ndarray, labels: Sequence[str],
                         categories: Sequence[str] = COMPOSITION_LINEAGES) -> np.ndarray:
    """Fraction of each category among the spatial neighbours of every cell.

    ``neighbors`` is the index array of :func:`spatial_knn`; ``labels`` are per-cell labels (lineages by
    default). Labels outside ``categories`` count in the denominator only. Returns (n_cells,
    n_categories).
    """
    labels = np.asarray(labels, dtype=object)
    neighbor_labels = labels[np.asarray(neighbors)]
    return np.stack([(neighbor_labels == c).mean(axis=1) for c in categories], axis=1)


def neighbor_mean(neighbors: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mean of ``values`` (n_cells,) or (n_cells, d) over the spatial neighbours of every cell."""
    return np.asarray(values, dtype=np.float64)[np.asarray(neighbors)].mean(axis=1)


def molecular_axis(expression_log, genes: Sequence[str], neighbors: np.ndarray,
                   positive: Sequence[str] = CONTRACTILE_GENES, negative: Sequence[str] = MATRIX_GENES) -> np.ndarray:
    """Continuous molecular state of the neighbourhood of every cell.

    The mean log-normalised expression of the ``positive`` gene set minus that of the ``negative`` set
    (genes that are not measured are skipped), each averaged over the spatial neighbours of the cell.
    The default sets contrast a contractile with an extracellular-matrix program.
    """
    import scipy.sparse as sp

    index = {g: i for i, g in enumerate(genes)}

    def score(gene_set):
        columns = [index[g] for g in gene_set if g in index]
        if not columns:
            raise ValueError(f"none of the genes {list(gene_set)} is measured")
        block = expression_log[:, columns]
        return np.asarray(block.mean(axis=1)).ravel() if sp.issparse(block) else np.asarray(block).mean(axis=1)

    return neighbor_mean(neighbors, score(positive)) - neighbor_mean(neighbors, score(negative))


def match_composition(composition_a: np.ndarray, composition_b: np.ndarray, n_candidates: int = 20
                      ) -> Dict[str, np.ndarray]:
    """1:1 matching of two cell groups on their neighbourhood composition.

    Every cell of the smaller group is paired, in order, with the nearest not yet used cell among its
    ``n_candidates`` nearest cells of the other group (Euclidean distance between composition vectors);
    cells without a free candidate are dropped.

    Returns the matched row indices ``index_a`` / ``index_b`` and the L1 distance between the mean
    composition vectors of the two groups before and after matching.
    """
    from sklearn.neighbors import NearestNeighbors

    a = np.asarray(composition_a, dtype=np.float64)
    b = np.asarray(composition_b, dtype=np.float64)
    swap = a.shape[0] > b.shape[0]
    small, large = (b, a) if swap else (a, b)
    _, candidates = NearestNeighbors(n_neighbors=min(n_candidates, large.shape[0])).fit(large).kneighbors(small)
    used, rows, cols = set(), [], []
    for i in range(small.shape[0]):
        for j in candidates[i]:
            if int(j) not in used:
                used.add(int(j))
                rows.append(i)
                cols.append(int(j))
                break
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    index_a, index_b = (cols, rows) if swap else (rows, cols)
    return {
        "index_a": index_a, "index_b": index_b,
        "l1_before": float(np.abs(a.mean(axis=0) - b.mean(axis=0)).sum()),
        "l1_after": float(np.abs(a[index_a].mean(axis=0) - b[index_b].mean(axis=0)).sum()),
    }


def niche_state_correlation(niche: np.ndarray, molecular_state: np.ndarray,
                            composition: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Correlation between the leading niche axis and a continuous molecular state of the neighbours.

    The first principal component of the L2-normalised niche embeddings (oriented to correlate
    positively) is correlated with ``molecular_state`` (Pearson). If ``composition`` is given, the
    partial correlation after regressing the composition vectors out of both variables is also returned.
    """
    from sklearn.decomposition import PCA

    pc1 = PCA(n_components=1, random_state=0).fit_transform(_unit(niche)).ravel().astype(np.float64)
    state = np.asarray(molecular_state, dtype=np.float64)
    if np.corrcoef(pc1, state)[0, 1] < 0:
        pc1 = -pc1
    out = {"pearson_r": float(np.corrcoef(state, pc1)[0, 1]), "n": int(len(state))}
    if composition is not None:
        design = np.hstack([np.ones((len(state), 1)), np.asarray(composition, dtype=np.float64)])

        def residual(y):
            return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]

        out["partial_r"] = float(np.corrcoef(residual(state), residual(pc1))[0, 1])
    return out
