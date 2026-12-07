"""Plotting helpers for the downstream analyses (requires ``matplotlib``)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def _dose_columns(matrix: pd.DataFrame) -> list:
    return sorted(c for c in matrix.columns if isinstance(c, (int, np.integer)))


def dose_response_clustermap(matrix: pd.DataFrame, n_clusters: int = 5, max_labels: int = 60,
                             figsize: Sequence[float] = (11, 9), cmap: str = "RdBu_r",
                             cluster_doses: Optional[Sequence[int]] = None):
    """Clustered heat map of single-gene dose-response profiles.

    Layout (left to right): Ward dendrogram of the response profiles, cluster band, gene x signed-dose
    heat map of the semantic response (red: towards the target description, blue: away from it), and
    the profile of the representative gene of each response pattern.

    Parameters
    ----------
    matrix
        Output of :func:`lingocell.tl.perturb.dose_response_matrix`.
    n_clusters
        Number of response patterns.
    cluster_doses
        Signed doses used as clustering features; by default all non-zero doses of the matrix. All
        doses of the matrix are shown in the heat map either way.

    Returns
    -------
    ``(figure, clusters)`` where ``clusters`` is the table of
    :func:`lingocell.tl.perturb.cluster_response_profiles` in the row order of the heat map.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    from scipy.cluster.hierarchy import dendrogram, fcluster, linkage

    doses = _dose_columns(matrix)
    features = [d for d in doses if d != 0] if cluster_doses is None else [int(d) for d in cluster_doses]
    profiles = matrix[features].to_numpy(dtype=float)
    link = linkage(profiles, method="ward", optimal_ordering=True)
    raw = fcluster(link, t=n_clusters, criterion="maxclust")
    loading = matrix["loading"].to_numpy(dtype=float)
    rank = pd.Series(loading).groupby(raw).mean().sort_values(ascending=False).index.tolist()
    label = np.asarray([rank.index(c) + 1 for c in raw])
    colors = {c: plt.cm.tab10((c - 1) % 10) for c in sorted(set(label))}

    n = len(matrix)
    members = {i: {label[i]} for i in range(n)}
    for i, row in enumerate(link):
        members[n + i] = members[int(row[0])] | members[int(row[1])]

    def link_color(node):
        return to_hex(colors[next(iter(members[node]))]) if len(members[node]) == 1 else "#9a9a9a"

    fig = plt.figure(figsize=figsize)
    outer = fig.add_gridspec(2, 2, height_ratios=[30, 1], width_ratios=[4.2, 1.4], hspace=0.06, wspace=0.16)
    top = outer[0, 0].subgridspec(1, 3, width_ratios=[1.0, 0.1, 3.0], wspace=0.03)
    ax_tree, ax_band, ax_heat = (fig.add_subplot(top[0, i]) for i in range(3))
    ax_bar = fig.add_subplot(outer[1, 0].subgridspec(1, 3, width_ratios=[1.0, 0.1, 3.0], wspace=0.03)[0, 2])

    tree = dendrogram(link, orientation="left", no_labels=True, link_color_func=link_color, ax=ax_tree)
    ax_tree.invert_yaxis()
    ax_tree.set_xticks([])
    ax_tree.set_yticks([])
    for spine in ax_tree.spines.values():
        spine.set_visible(False)
    order = tree["leaves"]
    ordered_label = label[order]
    boundaries = [i for i in range(1, n) if ordered_label[i] != ordered_label[i - 1]]

    ax_band.imshow(np.asarray([colors[c][:3] for c in ordered_label])[:, None, :], aspect="auto")
    ax_band.set_xticks([])
    ax_band.set_yticks([])

    values = matrix.iloc[order][doses].to_numpy(dtype=float)
    vmax = float(np.nanpercentile(np.abs(values), 98)) or 1e-6
    image = ax_heat.imshow(values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    for b in boundaries:
        ax_heat.axhline(b - 0.5, color="k", lw=1.0)
    ax_heat.set_xticks(range(len(doses)))
    ax_heat.set_xticklabels([f"{d:+d}" if d else "0" for d in doses], fontsize=8)
    ax_heat.set_xlabel("change of expression level")
    step = max(1, int(np.ceil(n / max_labels)))
    ax_heat.set_yticks(range(0, n, step))
    ax_heat.set_yticklabels(matrix.index[order][::step], fontsize=6)
    ax_heat.yaxis.tick_right()
    ax_heat.tick_params(axis="y", length=0, pad=1)
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    bar = fig.colorbar(image, cax=ax_bar, orientation="horizontal")
    bar.locator = MaxNLocator(nbins=5)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 2))
    bar.formatter = fmt
    bar.update_ticks()
    bar.set_label("semantic response", fontsize=9)
    bar.ax.tick_params(labelsize=8)

    seen = list(dict.fromkeys(ordered_label.tolist()))
    right = outer[0, 1].subgridspec(len(seen), 1, hspace=0.55)
    base_limit = float(np.nanpercentile(np.abs(matrix[doses].to_numpy(dtype=float)), 99)) or 1e-6
    representative = np.zeros(n, dtype=bool)
    all_values = matrix[doses].to_numpy(dtype=float)
    for k, cluster in enumerate(seen):
        idx = np.flatnonzero(label == cluster)
        centre = all_values[idx].mean(axis=0)
        best = idx[np.argmin(((all_values[idx] - centre) ** 2).sum(axis=1))]
        representative[best] = True
        ax = fig.add_subplot(right[k, 0])
        ax.fill_between(doses, 0, all_values[best], color=colors[cluster], alpha=0.4)
        ax.plot(doses, all_values[best], color=colors[cluster], lw=1.8)
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        panel_lim = max(base_limit, float(np.nanmax(np.abs(all_values[best]))) * 1.15)
        ax.set_ylim(-panel_lim, panel_lim)
        ax.set_yticks([])
        ax.set_title(f"pattern {cluster} (n={len(idx)}): {matrix.index[best]}", fontsize=8, loc="left", color=colors[cluster])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if k == len(seen) - 1:
            ax.set_xlabel("change of expression level", fontsize=8)
            ax.tick_params(axis="x", labelsize=7)
        else:
            ax.set_xticks([])
    clusters = pd.DataFrame({"cluster": label, "loading": loading, "representative": representative}, index=matrix.index)
    return fig, clusters.iloc[order]


def pair_interaction_heatmap(summary: pd.DataFrame, value: str = "interaction_mean", ax=None, cmap: str = "RdBu_r"):
    """Heat map of a gene-pair statistic over the dose grid (rows: dose of gene a, columns: dose of gene b).

    ``summary`` is the table returned by :func:`lingocell.tl.perturb.pair_interaction`.
    """
    import matplotlib.pyplot as plt

    grid = summary.pivot(index="dose_a", columns="dose_b", values=value).sort_index(ascending=False)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.6))
    vmax = float(np.nanmax(np.abs(grid.to_numpy()))) or 1e-9
    image = ax.imshow(grid.to_numpy(), cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels([f"{d:+d}" for d in grid.columns])
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels([f"{d:+d}" for d in grid.index])
    ax.set_xlabel(f"{summary['gene_b'].iloc[0]} (change of expression level)")
    ax.set_ylabel(f"{summary['gene_a'].iloc[0]} (change of expression level)")
    ax.figure.colorbar(image, ax=ax, label=value.replace("_", " "))
    return ax


def spatial_map(coordinates: np.ndarray, values, ax=None, size: float = 3.0, palette: Optional[Dict] = None,
                cmap: str = "viridis", label: Optional[str] = None):
    """Scatter plot of cells in tissue coordinates coloured by a categorical or continuous variable."""
    import matplotlib.pyplot as plt

    xy = np.asarray(coordinates, dtype=float)[:, :2]
    values = np.asarray(values)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.2, 5))
    if values.dtype.kind in "OUSb":
        categories = sorted(set(values.tolist()), key=str)
        colors = palette or {c: plt.cm.tab20(i % 20) for i, c in enumerate(categories)}
        for c in categories:
            mask = values == c
            ax.scatter(xy[mask, 0], xy[mask, 1], s=size, color=colors[c], label=f"{c} ({int(mask.sum())})",
                       linewidths=0, rasterized=True)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, markerscale=3, fontsize=7,
                  title=label)
    else:
        points = ax.scatter(xy[:, 0], xy[:, 1], s=size, c=values.astype(float), cmap=cmap, linewidths=0,
                            rasterized=True)
        ax.figure.colorbar(points, ax=ax, label=label, shrink=0.7)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax
