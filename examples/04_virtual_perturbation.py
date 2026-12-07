"""Semantic virtual perturbation: single genes and gene pairs.

    python examples/04_virtual_perturbation.py

Expression levels are explicit model inputs. Each expressed gene of a cell is shifted up and down
by a few expression levels, the cell is re-encoded by the frozen model, and the response is read as
the change of a disease query score. The demo uses a handful of cells; real analyses use tens to
hundreds of cells of one type (the scan scales linearly with cells x genes x doses).
"""
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np

import lingocell as lc
from lingocell import tl

matplotlib.use("Agg")  # figures are written to files

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.environ.get("LINGOCELL_CHECKPOINTS", ROOT / "checkpoints"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

model = lc.LingoCell.from_pretrained(CHECKPOINTS / "lingocell-sc")
adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_cells.h5ad")

# cells to perturb and the semantic direction used as read-out ---------------------------------------
cell_type, tissue, disease = "natural killer cell", "blood", "COVID-19"
cells = np.flatnonzero(adata.obs["cell_type"].astype(str).to_numpy() == cell_type)
tokens = model.tokenize(adata, obs_indices=cells)
reference, target = tl.query.disease_prompts(cell_type, tissue, disease)
direction = tl.query.semantic_direction(model, target, reference)

# 1. single-gene scan --------------------------------------------------------------------------------
# every gene present in the input of at least half of the cells is shifted by +/-5, 10 and 20 levels
scan = tl.perturb.scan_genes(model, tokens, doses=(5, 10, 20), min_fraction=0.5, batch_size=128, progress=True)
scan.save(str(OUT / "demo_perturbation_scan.npz"))  # text-independent: can be re-read with any direction

# gene x signed-dose matrix; upward doses are corrected for the response shared by all genes of a cell
matrix = tl.perturb.dose_response_matrix(scan, direction, min_fraction=0.5)
matrix.to_csv(OUT / "demo_dose_response_matrix.tsv", sep="\t")
print(f"{len(matrix)} genes x {len(scan.doses)} doses; genes whose increase moves the cells towards '{disease}':")
print(matrix.head(8).round(5).to_string())

# response patterns (Ward clustering of the dose-response profiles)
clusters = tl.perturb.cluster_response_profiles(matrix, n_clusters=4)
print("\nresponse patterns:", clusters["cluster"].value_counts().sort_index().to_dict(),
      "| representative genes:", clusters.index[clusters["representative"]].tolist())
figure, _ = lc.pl.dose_response_clustermap(matrix, n_clusters=4)
figure.savefig(OUT / "demo_dose_response_clustermap.png", dpi=200, bbox_inches="tight")

# 2. gene pairs: non-additive effects ------------------------------------------------------------------
gene_a, gene_b = matrix[matrix["n_cells"] >= 0.7 * scan.n_cells].index[:2]  # leading genes present in most cells
pair = tl.perturb.scan_pair(model, tokens, gene_a, gene_b, levels=(-10, 10))
summary, per_cell = tl.perturb.pair_interaction(pair, direction)
print(f"\n{gene_a} x {gene_b} in {len(pair.cells)} cells whose input contains both genes")
print(summary[["dose_a", "dose_b", "single_a_effect_mean", "single_b_effect_mean", "joint_effect_mean",
               "interaction_mean", "interaction_positive_fraction"]].round(6).to_string(index=False))
lc.pl.pair_interaction_heatmap(summary).figure.savefig(OUT / "demo_pair_interaction.png", dpi=200, bbox_inches="tight")

# screen all pairs among the leading genes at a co-directional dose
screen = tl.perturb.screen_pairs(model, tokens, matrix.index[:6].tolist(), dose=10, direction=direction, min_cells=2)
screen.to_csv(OUT / "demo_pair_screen.tsv", sep="\t", index=False)
print("\nresults written to", OUT)
