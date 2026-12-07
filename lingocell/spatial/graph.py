"""Spatial neighbour graph."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpatialGraph:
    """Nearest spatial neighbours of every cell, sorted by increasing distance.

    Attributes
    ----------
    indices : (n_cells, k) int64
        Row index of each neighbour; ``-1`` where fewer than ``k`` neighbours lie within range.
    distances : (n_cells, k) float32
        Centre-to-neighbour distances in micrometres (0 at invalid slots).
    mask : (n_cells, k) bool
        ``True`` for valid neighbour slots.
    """

    indices: np.ndarray
    distances: np.ndarray
    mask: np.ndarray

    @property
    def k(self) -> int:
        return self.indices.shape[1]

    def subset(self, rows) -> "SpatialGraph":
        return SpatialGraph(self.indices[rows], self.distances[rows], self.mask[rows])


def spatial_neighbors(coordinates_um: np.ndarray, k: int = 20, max_distance: float = 50.0) -> SpatialGraph:
    """Find the ``k`` nearest neighbours of every cell within ``max_distance`` micrometres.

    Parameters
    ----------
    coordinates_um : (n_cells, 2)
        Cell centroid coordinates in micrometres.
    """
    from scipy.spatial import cKDTree

    coords = np.asarray(coordinates_um, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError("coordinates must have shape (n_cells, 2)")
    coords = coords[:, :2]
    n = coords.shape[0]
    tree = cKDTree(coords)
    kk = min(k + 1, n)
    distances, indices = tree.query(coords, k=kk, distance_upper_bound=max_distance)
    if kk == 1:
        distances, indices = distances[:, None], indices[:, None]
    # drop the cell itself (normally the first hit; handled explicitly for coincident centroids)
    is_self = indices == np.arange(n)[:, None]
    has_self = is_self.any(axis=1)
    self_pos = np.where(has_self, is_self.argmax(axis=1), kk - 1)
    keep = np.ones_like(indices, dtype=bool)
    keep[np.arange(n), self_pos] = False
    distances = distances[keep].reshape(n, kk - 1)
    indices = indices[keep].reshape(n, kk - 1)
    if kk - 1 < k:
        pad = k - (kk - 1)
        distances = np.concatenate([distances, np.full((n, pad), np.inf)], axis=1)
        indices = np.concatenate([indices, np.full((n, pad), n)], axis=1)
    mask = np.isfinite(distances)
    indices = np.where(mask, indices, -1).astype(np.int64)
    distances = np.where(mask, distances, 0.0).astype(np.float32)
    return SpatialGraph(indices, distances, mask)
