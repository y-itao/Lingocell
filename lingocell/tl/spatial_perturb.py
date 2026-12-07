"""Spatial virtual perturbation: how neighbour states change a cell's reading of its environment.

Terminology
-----------
observer
    The centre cell whose niche embedding is read. Its own expression, spatial geometry and image
    context are kept fixed.
donor
    A real cell (of one neighbour type) whose identity state is written into existing neighbour
    positions of the observers.
tissue axis
    A reference axis in niche space defined by two contrasting real environments of the observer
    type; coordinates are scaled so that the two reference means lie at 0 and 100.
influence
    ``I_c(d)``: the median, over observers of type ``c``, of the shift of the observers' niche
    coordinate along the tissue axis caused by placing donor ``d`` into their neighbourhoods.

Workflow
--------
1. :func:`environment_poles`, :meth:`TissueAxis.from_groups` - observers near two reference
   environments define the axis.
2. :func:`replacement_slots`, :func:`select_observers`, :func:`prepare_observers` - fix the observers
   and the neighbour slots that receive donor states.
3. :func:`sample_donors`, :func:`donor_influence` - global donor replacement, one influence value per
   donor.
4. :func:`edit_program`, :func:`program_effect`, :func:`summarize_program_effect` - raise or lower a gene
   program in the donors' expression input, re-encode the donors and test the change of their
   influence on donors that were not used to define the program.

The default parameters are those of the manuscript.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from ..preprocess import TokenizedCells
from ..spatial.graph import SpatialGraph


# --------------------------------------------------------------------------------------
# tissue axis
# --------------------------------------------------------------------------------------
@dataclass
class TissueAxis:
    """Reference axis in niche space between two environments (``negative`` -> 0, ``positive`` -> 100)."""

    negative: np.ndarray
    positive: np.ndarray

    @classmethod
    def from_groups(cls, niche_negative: np.ndarray, niche_positive: np.ndarray) -> "TissueAxis":
        """Axis through the mean niche embeddings of two groups of observers."""
        return cls(np.asarray(niche_negative, dtype=np.float64).mean(axis=0),
                   np.asarray(niche_positive, dtype=np.float64).mean(axis=0))

    def coordinate(self, niche) -> np.ndarray:
        """``A(n) = 100 * (n - a_neg) . (a_pos - a_neg) / ||a_pos - a_neg||^2``."""
        if torch.is_tensor(niche):
            neg = torch.as_tensor(self.negative, dtype=niche.dtype, device=niche.device)
            diff = torch.as_tensor(self.positive - self.negative, dtype=niche.dtype, device=niche.device)
            return 100.0 * ((niche - neg) @ diff) / float(diff.double().pow(2).sum())
        diff = self.positive - self.negative
        return 100.0 * ((np.asarray(niche, dtype=np.float64) - self.negative) @ diff) / float(diff @ diff)

    def separation(self, niche_all: np.ndarray, niche_negative: np.ndarray, niche_positive: np.ndarray) -> float:
        """Distance between the two reference means in units of the spread of all cells of the type.

        ``|mean A(positive) - mean A(negative)| / sd A(all)``; values below 1 indicate a weak axis.
        """
        spread = float(np.std(self.coordinate(niche_all)))
        gap = float(np.mean(self.coordinate(niche_positive)) - np.mean(self.coordinate(niche_negative)))
        return abs(gap) / max(spread, 1e-9)


def environment_poles(coordinates: np.ndarray, candidates: np.ndarray, negative_cells: Sequence[int],
                      positive_cells: Sequence[int], radii: Sequence[float] = (50.0, 75.0, 100.0, 150.0),
                      min_per_pole: int = 30) -> Dict[str, object]:
    """Cells of one type that lie next to two reference environments.

    Parameters
    ----------
    coordinates : (n_cells, 2)
        Cell centroids in micrometres.
    candidates : (n_cells,) bool
        Cells of the observer type.
    negative_cells, positive_cells
        Indices of the cells that make up the two reference environments (for example a
        tumour-adjacent stromal region and a tertiary-lymphoid-structure-associated region).
    radii, min_per_pole
        A candidate belongs to the pole of the nearer environment if it lies within the radius of one
        of its cells; the smallest radius that yields at least ``min_per_pole`` cells at both poles is
        used (the largest radius if none does).

    Returns a dict with the index arrays ``negative`` and ``positive`` and the chosen ``radius``.
    """
    from scipy.spatial import cKDTree

    xy = np.asarray(coordinates, dtype=np.float64)[:, :2]
    candidates = np.asarray(candidates, dtype=bool)
    d_neg, _ = cKDTree(xy[np.asarray(negative_cells, dtype=np.int64)]).query(xy, k=1)
    d_pos, _ = cKDTree(xy[np.asarray(positive_cells, dtype=np.int64)]).query(xy, k=1)
    chosen = None
    for radius in radii:
        near_pos = candidates & (d_pos <= radius) & (d_pos <= d_neg)
        near_neg = candidates & (d_neg <= radius) & (d_neg < d_pos)
        chosen = (float(radius), np.flatnonzero(near_neg), np.flatnonzero(near_pos))
        if near_pos.sum() >= min_per_pole and near_neg.sum() >= min_per_pole:
            break
    return {"radius": chosen[0], "negative": chosen[1], "positive": chosen[2]}


# --------------------------------------------------------------------------------------
# observers and donors
# --------------------------------------------------------------------------------------
def replacement_slots(graph: SpatialGraph, labels: Sequence[str], donor_types: Iterable[str],
                      rows: Optional[Sequence[int]] = None, n_slots: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Neighbour slots of each cell that can receive donor states.

    The ``n_slots`` nearest neighbours whose label is in ``donor_types`` are selected, so that donors
    only ever replace existing neighbours of their own type.

    Returns ``(slot_mask, evaluable)``: a boolean (n_rows, k) mask of the selected slots and a
    boolean (n_rows,) vector that is true for cells with ``n_slots`` such neighbours.
    """
    labels = np.asarray(labels, dtype=object)
    rows = np.arange(graph.indices.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
    index, mask, distance = graph.indices[rows], graph.mask[rows], graph.distances[rows]
    eligible = mask & (index >= 0) & np.isin(labels[np.clip(index, 0, None)], list(donor_types))
    slot_mask = np.zeros(eligible.shape, dtype=bool)
    for row in range(len(rows)):
        positions = np.flatnonzero(eligible[row])
        positions = positions[np.argsort(distance[row, positions], kind="stable")]
        if len(positions) >= n_slots:
            slot_mask[row, positions[:n_slots]] = True
    return slot_mask, slot_mask.sum(axis=1) == n_slots


def _stratified_pick(rng: np.random.Generator, cells: np.ndarray, coordinates: np.ndarray, n: int,
                     grid_um: float) -> np.ndarray:
    """One cell per grid square first, then the remaining cells, in random order."""
    cells = np.asarray(cells, dtype=np.int64)
    if len(cells) <= n:
        return cells
    cells = cells[rng.permutation(len(cells))]
    grid = np.floor(coordinates[cells] / grid_um).astype(np.int64)
    seen, first, rest = set(), [], []
    for i, key in enumerate(map(tuple, grid)):
        (first if key not in seen else rest).append(i)
        seen.add(key)
    return cells[np.asarray((first + rest)[:n], dtype=np.int64)]


def select_observers(coordinates: np.ndarray, pole_negative: Sequence[int], pole_positive: Sequence[int],
                     evaluable: Optional[np.ndarray] = None, n_per_side: int = 32, grid_um: float = 100.0,
                     seed: int = 0) -> Dict[str, np.ndarray]:
    """Spatially stratified set of observers from both poles of a tissue axis.

    ``n_per_side`` cells are drawn from each pole, one per ``grid_um`` square before any square
    contributes a second cell; if one pole has too few cells the other one fills the bank.
    ``evaluable`` (boolean, one entry per cell of the section) restricts the choice, for example to
    cells with enough replaceable neighbours (:func:`replacement_slots`).

    Returns a dict with ``rows`` (sorted cell indices) and ``side`` (``"negative"`` / ``"positive"``).
    """
    xy = np.asarray(coordinates, dtype=np.float64)[:, :2]
    rng = np.random.default_rng(seed)
    negative, positive = np.asarray(pole_negative, dtype=np.int64), np.asarray(pole_positive, dtype=np.int64)
    if evaluable is not None:
        evaluable = np.asarray(evaluable, dtype=bool)
        negative, positive = negative[evaluable[negative]], positive[evaluable[positive]]
    take_pos = _stratified_pick(rng, positive, xy, n_per_side, grid_um)
    take_neg = _stratified_pick(rng, negative, xy, n_per_side, grid_um)
    short = 2 * n_per_side - len(take_pos) - len(take_neg)
    if short > 0:
        pool_pos, pool_neg = np.setdiff1d(positive, take_pos), np.setdiff1d(negative, take_neg)
        if len(pool_pos) >= len(pool_neg) and len(pool_pos):
            take_pos = np.concatenate([take_pos, _stratified_pick(rng, pool_pos, xy, short, grid_um)])
        elif len(pool_neg):
            take_neg = np.concatenate([take_neg, _stratified_pick(rng, pool_neg, xy, short, grid_um)])
    rows = np.concatenate([take_neg, take_pos]).astype(np.int64)
    side = np.asarray(["negative"] * len(take_neg) + ["positive"] * len(take_pos), dtype=object)
    order = np.argsort(rows, kind="stable")
    return {"rows": rows[order], "side": side[order]}


def sample_donors(coordinates: np.ndarray, candidates: Sequence[int], n: int = 8000, grid_um: float = 100.0,
                  per_grid_cap: int = 20, seed: int = 0) -> np.ndarray:
    """Spatially stratified sample of donor cells.

    At most ``per_grid_cap`` cells are taken from each ``grid_um`` square, so that densely populated
    regions do not dominate the donor bank; ``n`` cells are then drawn at random from this pool.
    """
    xy = np.asarray(coordinates, dtype=np.float64)[:, :2]
    cells = np.asarray(candidates, dtype=np.int64)
    rng = np.random.default_rng(seed)
    cells = cells[rng.permutation(len(cells))]
    grid = np.floor(xy[cells] / grid_um).astype(np.int64)
    _, inverse = np.unique(grid, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    order = np.argsort(inverse, kind="stable")
    rank = np.empty(len(cells), dtype=np.int64)
    counts = np.bincount(inverse)
    starts = np.cumsum(np.r_[0, counts[:-1]])
    rank[order] = np.arange(len(cells)) - np.repeat(starts, counts)
    pool = cells[rank < per_grid_cap]
    if len(pool) > n:
        pool = pool[rng.permutation(len(pool))[:n]]
    return np.sort(pool)


def spatial_folds(coordinates: np.ndarray, grid_um: float = 100.0, seed: int = 20260826) -> np.ndarray:
    """Assign cells to two spatial folds by the grid square they lie in.

    Every ``grid_um`` square is assigned as a whole (by a hash of its position and ``seed``), so the two
    folds do not share squares. Fold 0 is used to discover gene programs, fold 1 to validate them.
    """
    grid = np.floor(np.asarray(coordinates, dtype=np.float64)[:, :2] / grid_um).astype(np.int64)
    cache: Dict[Tuple[int, int], int] = {}
    out = np.empty(len(grid), dtype=np.int8)
    for i, key in enumerate(map(tuple, grid)):
        if key not in cache:
            digest = hashlib.sha256(f"{seed}:{key[0]}:{key[1]}".encode()).digest()
            cache[key] = int(digest[0] & 1)
        out[i] = cache[key]
    return out


@dataclass
class Observers:
    """Fixed neighbourhoods of a set of observers (tensors on the model device)."""

    rows: np.ndarray
    slot_mask: torch.Tensor  #: (n_observers, k) bool, neighbour slots that receive the donor state
    evaluable: np.ndarray  #: (n_observers,) bool, observers that enter the influence
    center: torch.Tensor  #: (n_observers, 512)
    neighbors: torch.Tensor  #: (n_observers, k, 512)
    distances: torch.Tensor
    mask: torch.Tensor
    images: Optional[torch.Tensor]
    baseline: np.ndarray  #: (n_observers,) axis coordinate of the unperturbed niche
    axis: TissueAxis
    half_precision: bool = False

    def __len__(self) -> int:
        return len(self.rows)


def _niche(model, center, neighbors, distances, mask, images, half_precision):
    return model.niche_from_inputs(center, neighbors, distances, mask, images, amp=half_precision)["niche"].float()


def prepare_observers(model, states: np.ndarray, graph: SpatialGraph, rows: np.ndarray, slot_mask: np.ndarray,
                      axis: TissueAxis, image_features: Optional[np.ndarray] = None,
                      half_precision: bool = False) -> Observers:
    """Cache the neighbourhood tensors of the observers and their baseline axis coordinates.

    Parameters
    ----------
    states
        Identity states of all cells of the section (``SpatialEmbedding.states``).
    rows, slot_mask
        Observers and their replaceable slots (:func:`replacement_slots` evaluated for ``rows``).
    image_features
        The per-cell H&E features that were used to compute the niche embeddings (``None`` only if the
        section was embedded without image features).
    half_precision
        Round the identity states to half precision and evaluate the spatial modules with automatic
        mixed precision, as was done for the analyses of the manuscript.
    """
    device = model.device
    rows = np.asarray(rows, dtype=np.int64)
    slot_mask = np.asarray(slot_mask, dtype=bool)
    if half_precision:
        states = np.asarray(states).astype(np.float16).astype(np.float32)
    center, neighbors, distances, mask = model.gather_neighborhood(np.asarray(states, dtype=np.float32), graph, rows)
    center = torch.as_tensor(center, dtype=torch.float32, device=device)
    neighbors = torch.as_tensor(neighbors, dtype=torch.float32, device=device)
    distances = torch.as_tensor(distances, dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
    images = None
    if image_features is not None:
        images = torch.as_tensor(np.asarray(image_features[rows], dtype=np.float32), device=device)
    base = _niche(model, center, neighbors, distances, mask, images, half_precision)
    n_slots = slot_mask.sum(axis=1)
    evaluable = (n_slots == n_slots.max()) & (n_slots > 0) if len(rows) else np.zeros(0, dtype=bool)
    if not evaluable.any():
        raise ValueError("no observer has a replaceable neighbour slot; check `slot_mask`")
    return Observers(rows, torch.as_tensor(slot_mask, dtype=torch.bool, device=device), evaluable, center, neighbors,
                     distances, mask, images, np.asarray(axis.coordinate(base.cpu().numpy())), axis, half_precision)


@torch.no_grad()
def donor_influence(model, observers: Observers, donor_states: np.ndarray, batch_size: int = 4,
                    return_shifts: bool = False, progress: bool = False):
    """Influence of each donor state on the observers' niche coordinate.

    Each donor's identity state is written into the selected slots of every observer; the observers'
    own state, the distances, the remaining neighbours and the image context stay as observed. The
    influence is the median shift of the axis coordinate across the evaluable observers.

    Parameters
    ----------
    donor_states : (n_donors, 512)
        Identity states (before L2 normalisation) of the donors, e.g. rows of
        ``SpatialEmbedding.states`` or the output of ``model.encode_tokens`` for edited inputs.
    batch_size
        Number of donors evaluated per forward pass (each is combined with all observers).

    Returns
    -------
    (n_donors,) influences, plus the (n_donors, n_observers) matrix of individual shifts if
    ``return_shifts`` is true.
    """
    device = model.device
    donors = np.asarray(donor_states)
    if observers.half_precision:
        donors = donors.astype(np.float16)
    donors = torch.as_tensor(donors.astype(np.float32), device=device)
    n_obs, k, dim = observers.neighbors.shape
    slot_mask = observers.slot_mask
    influence = np.empty((donors.shape[0],), dtype=np.float64)
    shifts = np.empty((donors.shape[0], n_obs), dtype=np.float32) if return_shifts else None
    starts = range(0, donors.shape[0], batch_size)
    if progress:
        from tqdm.auto import tqdm

        starts = tqdm(starts, desc="donor replacement")
    for start in starts:
        d = donors[start: start + batch_size]
        b = d.shape[0]
        neighbors = torch.where(slot_mask[None, :, :, None], d[:, None, None, :],
                                observers.neighbors[None]).reshape(b * n_obs, k, dim)
        images = None
        if observers.images is not None:
            images = observers.images.unsqueeze(0).expand(b, *observers.images.shape).reshape(b * n_obs, *observers.images.shape[1:])
        out = _niche(model,
                     observers.center.unsqueeze(0).expand(b, -1, -1).reshape(b * n_obs, dim), neighbors,
                     observers.distances.unsqueeze(0).expand(b, -1, -1).reshape(b * n_obs, k),
                     observers.mask.unsqueeze(0).expand(b, -1, -1).reshape(b * n_obs, k), images,
                     observers.half_precision)
        shift = np.asarray(observers.axis.coordinate(out.cpu().numpy())).reshape(b, n_obs) - observers.baseline[None, :]
        influence[start: start + b] = np.median(shift[:, observers.evaluable], axis=1)
        if return_shifts:
            shifts[start: start + b] = shift
    return (influence, shifts) if return_shifts else influence


# --------------------------------------------------------------------------------------
# program editing
# --------------------------------------------------------------------------------------
def token_statistics(tokens: TokenizedCells, vocab) -> pd.DataFrame:
    """Per-gene statistics of the expression levels in a pool of tokenized cells.

    Returns a table indexed by gene symbol with ``prevalence`` (share of the cells whose input contains
    the gene), ``mean_level`` and the levels used as editing targets: ``raise_level`` (80th percentile,
    rounded up) and ``lower_level`` (20th percentile, rounded down), both at least 1.
    """
    gene_ids = np.asarray(tokens.gene_ids)
    values = np.asarray(tokens.values, dtype=np.float32)
    valid = (gene_ids != vocab.pad_id) & (values > 0)
    valid[:, 0] = False
    ids, levels = gene_ids[valid], values[valid]
    order = np.argsort(ids, kind="stable")
    ids, levels = ids[order], levels[order]
    unique, starts, counts = np.unique(ids, return_index=True, return_counts=True)
    rows = []
    for start, count in zip(starts, counts):
        v = levels[start: start + count]
        rows.append((count / gene_ids.shape[0], float(v.mean()), int(max(1, math.ceil(float(np.quantile(v, 0.8))))),
                     int(max(1, math.floor(float(np.quantile(v, 0.2)))))))
    return pd.DataFrame(rows, index=pd.Index(vocab.decode(unique), name="gene"),
                        columns=["prevalence", "mean_level", "raise_level", "lower_level"])


def edit_program(tokens: TokenizedCells, vocab, genes: Iterable[str], direction: str,
                 pool: Optional[TokenizedCells] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Raise or lower a gene program in the expression input of donor cells.

    For every program gene a target level is taken from the distribution of its expression levels in the
    donor ``pool`` (by default the edited cells themselves): the 80th percentile for ``direction="raise"``
    and the 20th percentile for ``"lower"``. A gene is raised to its target in the cells in which it lies
    below the target, or lowered to it in the cells in which it lies above; genes that are not part of a
    cell's input are not introduced, and all other inputs are left unchanged.

    Returns ``(values, n_changed)``: the edited value matrix and, per cell, the number of program genes
    whose level actually changed. Cells with ``n_changed == 0`` carry no information about the program.
    """
    aliases = {"up": "raise", "down": "lower"}
    direction = aliases.get(direction, direction)
    if direction not in ("raise", "lower"):
        raise ValueError("direction must be 'raise' or 'lower'")
    genes = list(genes)
    missing = [g for g in genes if g not in vocab]
    if missing:
        raise KeyError(f"program genes not in the model vocabulary: {missing}")
    gene_ids = np.asarray(tokens.gene_ids)
    values = np.array(tokens.values, dtype=np.float32, copy=True)
    reference = pool if pool is not None else tokens
    pool_ids, pool_values = np.asarray(reference.gene_ids), np.asarray(reference.values, dtype=np.float32)
    n_changed = np.zeros(gene_ids.shape[0], dtype=np.int32)
    for gene in genes:
        token = vocab[gene]
        observed = pool_values[(pool_ids == token) & (pool_values > 0)] if direction == "raise" else pool_values[pool_ids == token]
        hit = gene_ids == token
        if observed.size == 0 or not hit.any():
            continue
        before = values[hit]
        if direction == "raise":
            target = max(1, math.ceil(float(np.quantile(observed, 0.8))))
            after = np.maximum(before, target)
        else:
            target = max(1, math.floor(float(np.quantile(observed, 0.2))))
            after = np.minimum(before, target)
        values[hit] = after
        n_changed += np.bincount(np.nonzero(hit)[0][after != before], minlength=gene_ids.shape[0]).astype(np.int32)
    return values, n_changed


def program_effect(model, observers: Observers, tokens: TokenizedCells, genes: Iterable[str],
                   pool: Optional[TokenizedCells] = None, batch_size: int = 128,
                   influence_batch_size: int = 4) -> pd.DataFrame:
    """Change of donor influence after editing a gene program in the donors' expression input.

    For every donor the unedited input is re-encoded to give the reference influence ``I(d0)``; the
    program is then raised and lowered (:func:`edit_program`), the donor re-encoded and placed into the
    same observers and slots:

        dI(d, G, +/-) = I(d edited) - I(d0).

    Returns one row per donor with ``influence``, ``influence_raise``, ``influence_lower``,
    ``delta_raise``, ``delta_lower`` (``NaN`` for donors without an edited gene) and the number of
    changed genes in each direction, ``n_changed_raise`` and ``n_changed_lower``.
    """
    genes = list(genes)

    exact = {"amp": True, "reference_attention": True} if observers.half_precision else {}

    def encode(values: np.ndarray) -> np.ndarray:
        return np.concatenate([
            model.encode_tokens(tokens.gene_ids[s: s + batch_size], values[s: s + batch_size], **exact).float().cpu().numpy()
            for s in range(0, values.shape[0], batch_size)])

    reference = donor_influence(model, observers, encode(np.asarray(tokens.values, dtype=np.float32)), influence_batch_size)
    table = {"influence": reference}
    for direction in ("raise", "lower"):
        values, n_changed = edit_program(tokens, model.vocab, genes, direction, pool)
        edited = donor_influence(model, observers, encode(values), influence_batch_size)
        table[f"influence_{direction}"] = edited
        table[f"delta_{direction}"] = np.where(n_changed > 0, edited - reference, np.nan)
        table[f"n_changed_{direction}"] = n_changed
    return pd.DataFrame(table)


def matched_control_programs(tokens: TokenizedCells, vocab, genes: Sequence[str], n_sets: int = 20,
                             allowed: Optional[Iterable[str]] = None, exclude: Optional[Iterable[str]] = None,
                             n_nearest: int = 10, seed: int = 0) -> List[List[str]]:
    """Random gene sets matched to a program in prevalence and expression level.

    For every program gene one control gene is drawn from its ``n_nearest`` nearest genes in the plane of
    logit prevalence and log mean level (both standardised over the candidate genes), without replacement
    within a set. Editing the control sets in the same donors gives the range of effects expected from
    programs of the same size and abundance.
    """
    stats = token_statistics(tokens, vocab)
    candidates = stats.index if allowed is None else stats.index.intersection(list(allowed))
    candidates = [g for g in candidates if g not in set(exclude or ()) and g not in set(genes)]
    if len(candidates) < len(genes):
        raise ValueError("too few candidate genes for matched control programs")

    def features(table):
        p = table["prevalence"].to_numpy(dtype=np.float64)
        return np.c_[np.log((p + 1e-3) / (1.001 - p)), np.log1p(table["mean_level"].to_numpy(dtype=np.float64))]

    cand = features(stats.loc[candidates])
    scale = cand.std(axis=0)
    scale[scale < 1e-6] = 1.0
    target = features(stats.loc[[g for g in genes if g in stats.index]])
    sets = []
    for rep in range(n_sets):
        rng = np.random.default_rng(seed + rep)
        used, chosen = set(), []
        for row in target:
            order = np.argsort(np.linalg.norm((cand - row[None, :]) / scale[None, :], axis=1), kind="stable")
            pool = [candidates[i] for i in order if candidates[i] not in used][:n_nearest]
            pick = pool[int(rng.integers(0, len(pool)))]
            used.add(pick)
            chosen.append(pick)
        sets.append(chosen)
    return sets


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
def signed_rank_test(effects: Sequence[float], alternative: str = "greater") -> Dict[str, float]:
    """One-sided Wilcoxon signed-rank test of per-donor effects against zero."""
    from scipy.stats import wilcoxon

    x = np.asarray(effects, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0 or np.allclose(x, 0):
        return {"n": int(x.size), "median": float(np.median(x)) if x.size else float("nan"), "p_value": float("nan")}
    return {"n": int(x.size), "median": float(np.median(x)),
            "p_value": float(wilcoxon(x, alternative=alternative, zero_method="wilcox").pvalue)}


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    order = np.argsort(p[ok], kind="stable")
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.clip(ranked, 0, 1)
    out[ok] = adjusted
    return out


def summarize_program_effect(effects: pd.DataFrame, orientation: int = 1, folds: Optional[np.ndarray] = None,
                             validation_fold: int = 1, correction: str = "bh") -> pd.DataFrame:
    """Test the two editing directions of a program on the donors that were held out from its discovery.

    Parameters
    ----------
    effects
        Output of :func:`program_effect`.
    orientation
        ``+1`` if a higher program is expected to raise the influence (so that lowering it decreases the
        influence), ``-1`` for the opposite expectation.
    folds
        Spatial fold of each donor (:func:`spatial_folds`); only donors of ``validation_fold`` with at
        least one changed gene are tested. Without ``folds`` all edited donors are used.
    correction
        ``"bh"`` (Benjamini-Hochberg) or ``"bonferroni"`` over the two directions.

    Returns one row per direction with the number of donors, the median and mean change of influence, the
    fraction of donors that move in the expected direction, the one-sided Wilcoxon signed-rank p-value
    and the adjusted p-value.
    """
    if orientation not in (1, -1):
        raise ValueError("orientation must be +1 or -1")
    use = np.ones(len(effects), dtype=bool) if folds is None else np.asarray(folds) == validation_fold
    rows = []
    for direction, sign in (("lower", -orientation), ("raise", orientation)):
        values = effects.loc[use & (effects[f"n_changed_{direction}"].to_numpy() > 0), f"delta_{direction}"].to_numpy(dtype=float)
        test = signed_rank_test(values, "greater" if sign > 0 else "less")
        rows.append({"direction": direction, "expected_sign": sign, "n_donors": test["n"], "median_change": test["median"],
                     "mean_change": float(np.mean(values)) if len(values) else float("nan"),
                     "fraction_expected": float(np.mean(sign * values > 0)) if len(values) else float("nan"),
                     "p_value": test["p_value"]})
    out = pd.DataFrame(rows)
    p = out["p_value"].to_numpy()
    if correction == "bh":
        out["p_adjusted"] = benjamini_hochberg(p)
    elif correction == "bonferroni":
        out["p_adjusted"] = np.minimum(p * len(p), 1.0)
    else:
        raise ValueError("correction must be 'bh' or 'bonferroni'")
    return out
