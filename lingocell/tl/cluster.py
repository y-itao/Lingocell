"""Clustering and integration benchmarks on frozen identity embeddings.

Identity embeddings are used without fine-tuning on the target data. The metrics follow the protocol
of the manuscript, which relies on ``scib-metrics``: Euclidean nearest neighbours of the embeddings
(pynndescent), Leiden clustering on the 15-neighbour graph for ten resolutions between 0.2 and 2.0,
choosing the partition with the highest normalised mutual information (NMI) against the reference
labels and reporting the adjusted Rand index (ARI) of the same partition.

For the benchmarks of the manuscript the embeddings were computed with ``mask_ratio=0.4`` and
``shared_rng=True`` (:meth:`lingocell.LingoCell.embed`).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

#: Metrics that enter the biological-conservation score and the batch-correction score.
BIO_METRICS = ("leiden_NMI", "leiden_ARI", "silhouette_label", "cLISI", "isolated_labels_F1", "isolated_labels_ASW",
               "graph_connectivity")
BATCH_METRICS = ("silhouette_batch", "iLISI", "kBET", "graph_connectivity", "PCR")

_RENAME = {
    "nmi_ari_cluster_labels_leiden_nmi": "leiden_NMI", "nmi_ari_cluster_labels_leiden_ari": "leiden_ARI",
    "nmi_ari_cluster_labels_kmeans_nmi": "kmeans_NMI", "nmi_ari_cluster_labels_kmeans_ari": "kmeans_ARI",
    "silhouette_label": "silhouette_label", "clisi_knn": "cLISI", "isolated_labels": "isolated_labels_ASW",
    "graph_connectivity": "graph_connectivity", "ilisi_knn": "iLISI", "kbet_per_label": "kBET",
    "pcr_comparison": "PCR", "bras": "BRAS",
}


def _require_scib():
    try:
        import scib_metrics  # noqa: F401
    except ImportError as error:  # pragma: no cover
        raise ImportError("this function requires the optional dependency `scib-metrics`") from error


def leiden_nmi_ari(embeddings: np.ndarray, labels: Sequence, n_neighbors: int = 15, seed: int = 42) -> Dict[str, float]:
    """NMI and ARI between Leiden clusters of the embeddings and reference labels.

    Neighbours are computed as in the ``scib-metrics`` benchmark (pynndescent, Euclidean, 90 neighbours,
    of which the nearest ``n_neighbors`` are used); the resolution is chosen by NMI among 0.2, 0.4, ...,
    2.0 and the ARI of that partition is returned.
    """
    _require_scib()
    from scib_metrics import nmi_ari_cluster_labels_leiden
    from scib_metrics.nearest_neighbors import pynndescent

    x = np.asarray(embeddings, dtype=np.float32)
    neighbors = pynndescent(x, n_neighbors=min(90, x.shape[0] - 1), random_state=0)
    result = nmi_ari_cluster_labels_leiden(neighbors.subset_neighbors(n=min(n_neighbors, neighbors.n_neighbors)),
                                           np.asarray(labels).astype(str), optimize_resolution=True, seed=seed)
    return {"nmi": float(result["nmi"]), "ari": float(result["ari"])}


def integration_benchmark(adata, embedding_keys: Sequence[str], batch_key: str, label_key: str,
                          pre_integrated_key: Optional[str] = None, n_jobs: int = 1) -> pd.DataFrame:
    """scIB metrics of embeddings stored in ``adata.obsm`` (via ``scib-metrics``), as raw values.

    Computed per embedding: Leiden and K-means NMI / ARI, label silhouette, cLISI, isolated-label
    silhouette, graph connectivity, iLISI, kBET, BRAS, the batch silhouette (``silhouette_batch`` with
    ``rescale=True``) and, if ``pre_integrated_key`` names an unintegrated low-dimensional representation
    in ``adata.obsm`` (for example a PCA of the log-normalised counts), principal-component regression.

    Returns a table with one row per embedding. Use :func:`aggregate_scores` to combine the metrics of
    several methods into the biological-conservation, batch-correction and total scores.
    """
    _require_scib()
    from scib_metrics import silhouette_batch
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

    has_pre = pre_integrated_key is not None and pre_integrated_key in adata.obsm
    benchmark = Benchmarker(
        adata, batch_key=batch_key, label_key=label_key, embedding_obsm_keys=list(embedding_keys),
        pre_integrated_embedding_obsm_key=pre_integrated_key if has_pre else None,
        bio_conservation_metrics=BioConservation(isolated_labels=True, nmi_ari_cluster_labels_leiden=True,
                                                 nmi_ari_cluster_labels_kmeans=True, silhouette_label=True,
                                                 clisi_knn=True),
        batch_correction_metrics=BatchCorrection(bras=True, ilisi_knn=True, kbet_per_label=True,
                                                 graph_connectivity=True, pcr_comparison=has_pre),
        n_jobs=n_jobs)
    benchmark.benchmark()
    raw = benchmark.get_results(min_max_scale=False, clean_names=False)
    table = raw.loc[list(embedding_keys)].rename(columns=_RENAME)
    table = table[[c for c in table.columns if c in set(_RENAME.values())]].astype(float)
    labels = np.asarray(adata.obs[label_key]).astype(str)
    batches = np.asarray(adata.obs[batch_key]).astype(str)
    table["silhouette_batch"] = [float(silhouette_batch(np.asarray(adata.obsm[k], dtype=np.float32), labels, batches, rescale=True))
                                 for k in embedding_keys]
    return table


def aggregate_scores(metrics: pd.DataFrame, bio_metrics: Sequence[str] = BIO_METRICS,
                     batch_metrics: Sequence[str] = BATCH_METRICS, bio_weight: float = 0.6) -> pd.DataFrame:
    """Combine raw metrics of several methods on one data set into aggregate scores.

    Every metric is min-max scaled across the methods (rows) of the table (0.5 if all methods are
    equal). A metric enters an aggregate only if it is available for all methods. ``Sbio`` and
    ``Sbatch`` are the means of the scaled biological-conservation and batch-correction metrics and
    ``Total = bio_weight * Sbio + (1 - bio_weight) * Sbatch``.
    """
    def scale(column: pd.Series) -> pd.Series:
        lo, hi = column.min(), column.max()
        if hi == lo:
            return pd.Series(0.5, index=column.index)
        return (column - lo) / (hi - lo)

    out = pd.DataFrame(index=metrics.index)
    for name, group in (("Sbio", bio_metrics), ("Sbatch", batch_metrics)):
        included = [m for m in group if m in metrics.columns and metrics[m].notna().all()]
        out[name] = pd.concat([scale(metrics[m].astype(float)) for m in included], axis=1).mean(axis=1) if included else np.nan
    out["Total"] = bio_weight * out["Sbio"] + (1 - bio_weight) * out["Sbatch"]
    return out
