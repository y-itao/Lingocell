"""Spatial transcriptomics: reference-free annotation and identity-conditioned niches.

    python examples/05_spatial_annotation_and_niche.py

The spatial model returns two representations per cell: the identity embedding (from the cell's own
expression) and the niche embedding (its neighbourhood read with the cell's identity as the query).
The demo region (3,000 cells of a Visium HD section of normal colon) ships without H&E features; see
`lingocell/spatial/image.py` for computing them from a registered H&E image.
"""
import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd

import lingocell as lc
from lingocell import tl

matplotlib.use("Agg")  # figures are written to files

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.environ.get("LINGOCELL_CHECKPOINTS", ROOT / "checkpoints"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

model = lc.LingoCellSpatial.from_pretrained(CHECKPOINTS / "lingocell-spatial")
adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_visiumhd_colon.h5ad")  # counts; obsm['spatial'] in µm
xy = np.asarray(adata.obsm["spatial"], dtype=float)

# 1. identity and niche embeddings (20 nearest neighbours within 50 µm) -------------------------------
emb = model.embed(adata, spatial_key="spatial", microns_per_unit=1.0, batch_size=128)
adata.obsm["X_lingocell_identity"] = emb.identity
adata.obsm["X_lingocell_niche"] = emb.niche

# 2. annotation with the pretrained prototypes ---------------------------------------------------------
# candidates: the curated cell types of the organ; quality control: confidence >= 0.4, >= 100 transcripts
print("organs with a curated candidate list:", tl.spatial_annotate.curated_tissues())
annotation = tl.spatial_annotate.annotate_spatial(model, emb.identity, tissue="colon",
                                                  total_counts=adata.obs["total_counts"].to_numpy())
for column in ("cell_type", "confidence", "major_type", "lineage", "malignant_similarity", "passes_qc"):
    adata.obs[column] = annotation[column].to_numpy()
ok = annotation["passes_qc"].to_numpy()
major = annotation["major_type"].to_numpy()
lineage = annotation["lineage"].to_numpy()
print(f"{ok.sum()} of {len(ok)} cells pass quality control ({annotation.attrs['n_candidate_prototypes']} candidate prototypes)")
print("major types:", pd.Series(major[ok]).value_counts().to_dict())
lc.pl.spatial_map(xy[ok], major[ok], label="major type").figure.savefig(
    OUT / "demo_spatial_major_types.png", dpi=200, bbox_inches="tight")

# marker check of the annotation (mean log-normalised expression per lineage)
expression = tl.programs.log_normalize(adata.X)
genes = list(adata.var_names)
panels = {"T": ["CD3E", "CD3D", "CD2"], "B": ["MS4A1", "CD79A"], "plasma": ["JCHAIN", "MZB1"],
          "epithelial": ["EPCAM", "KRT8"], "fibroblast": ["COL1A1", "DCN", "LUM"],
          "smooth muscle": ["DES", "MYH11"], "endothelial": ["PECAM1", "VWF"], "myeloid": ["CD68", "LYZ"]}
markers = pd.DataFrame({k: tl.programs.program_score(expression, genes, v) for k, v in panels.items()})
print(markers[ok].groupby(lineage[ok]).mean().round(2).to_string())

# 3. niches within one cell type (settings of the manuscript: fibroblasts, two groups) -----------------
fibroblasts = np.flatnonzero(ok & (lineage == "Fibroblast"))
groups = tl.niche.stratify_niche(emb.niche[fibroblasts], n_groups=2)
print("separation of the two groups:", tl.niche.niche_separation(emb.identity[fibroblasts], emb.niche[fibroblasts], groups))
neighbors = tl.niche.spatial_knn(xy, k=15)  # 15 nearest cells of any type
composition = tl.niche.neighbor_composition(neighbors, lineage)
for g in (0, 1):
    mean = composition[fibroblasts[groups == g]].mean(axis=0)
    top = ", ".join(f"{tl.niche.COMPOSITION_LINEAGES[j]} {mean[j]:.2f}" for j in np.argsort(-mean)[:4])
    print(f"fibroblast niche group {g} (n={np.sum(groups == g)}): neighbours = {top}")

# does the niche embedding carry information beyond neighbour composition?
a, b = fibroblasts[groups == 0], fibroblasts[groups == 1]
match = tl.niche.match_composition(composition[a], composition[b])
print(f"composition matching: {len(match['index_a'])} pairs, L1 distance {match['l1_before']:.3f} -> {match['l1_after']:.3f}")
state = tl.niche.molecular_axis(expression, genes, neighbors)  # contractile minus matrix program of the neighbours
rows = np.r_[a[match["index_a"]], b[match["index_b"]]]
print("niche axis vs neighbour molecular state:", tl.niche.niche_state_correlation(emb.niche[rows], state[rows], composition[rows]))

# 4. section-wide niches ------------------------------------------------------------------------------
adata.obs["niche_domain"] = tl.niche.niche_domains(emb.niche, resolution=0.5)
lc.pl.spatial_map(xy, adata.obs["niche_domain"].to_numpy(), label="niche").figure.savefig(
    OUT / "demo_spatial_niches.png", dpi=200, bbox_inches="tight")
adata.write_h5ad(OUT / "demo_visiumhd_colon_lingocell.h5ad", compression="gzip")
print("results written to", OUT)
