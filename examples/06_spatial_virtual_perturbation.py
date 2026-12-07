"""Spatial virtual perturbation: which neighbour states change a cell's reading of its environment?

    python examples/06_spatial_virtual_perturbation.py

Observers keep their own expression, spatial geometry and image context. The identity states of real
donor cells (here fibroblasts) are written into existing fibroblast positions of the observers'
neighbourhoods, and the shift of the observers' niche embedding along a tissue axis is recorded (donor
influence). Donor expression is then related to influence in one spatial fold, a gene program is
assembled and replicated in the other fold, and the program is raised or lowered in the donors'
expression input to test whether the influence moves in the expected direction.

The demo region (3,000 cells of normal colon) is far smaller than a tissue section. The parameters
marked "manuscript:" are therefore relaxed here, and the two reference environments are simply the
epithelial and the smooth-muscle compartment; in the manuscript they are a tumour-adjacent stromal
region and a region associated with tertiary lymphoid structures. The numbers printed by this script
illustrate the workflow and carry no biological conclusion.
"""
import os
from pathlib import Path

import anndata as ad
import numpy as np

import lingocell as lc
from lingocell import tl
from lingocell.tl import spatial_perturb as sp

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.environ.get("LINGOCELL_CHECKPOINTS", ROOT / "checkpoints"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

model = lc.LingoCellSpatial.from_pretrained(CHECKPOINTS / "lingocell-spatial")
adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_visiumhd_colon.h5ad")
xy = np.asarray(adata.obsm["spatial"], dtype=float)
emb = model.embed(adata, batch_size=128)
annotation = tl.spatial_annotate.annotate_spatial(model, emb.identity, tissue="colon",
                                                  total_counts=adata.obs["total_counts"].to_numpy())
ok = annotation["passes_qc"].to_numpy()
lineage = np.where(ok, annotation["lineage"].to_numpy(), "unassigned")
major = annotation["major_type"].to_numpy()

DONOR = "Fibroblast"
counts = {name: int(np.sum(lineage == name)) for name in ("T_NK", "B_Plasma", "Myeloid")}
OBSERVER = max(counts, key=counts.get)  # most abundant immune lineage of the demo region
print(f"observers: {OBSERVER} ({counts[OBSERVER]} cells) | donors: {DONOR} ({np.sum(lineage == DONOR)} cells)")

# 1. tissue axis: observers next to two reference environments ----------------------------------------
environment_a = np.flatnonzero(ok & (major == "Smooth muscle/Mural"))
environment_b = np.flatnonzero(ok & (lineage == "Epithelial"))
candidates = lineage == OBSERVER
poles = sp.environment_poles(xy, candidates, environment_a, environment_b, min_per_pole=10)  # manuscript: 30
axis = sp.TissueAxis.from_groups(emb.niche[poles["negative"]], emb.niche[poles["positive"]])
separation = axis.separation(emb.niche[candidates], emb.niche[poles["negative"]], emb.niche[poles["positive"]])
print(f"poles within {poles['radius']:.0f} µm: {len(poles['negative'])} / {len(poles['positive'])} observers; "
      f"separation of the reference means {separation:.2f} s.d.")

# 2. observers and the neighbour slots that receive donor states --------------------------------------
# the nearest fibroblast neighbours of an observer are replaced (manuscript: 4 slots, 32 observers per pole)
slot_mask, evaluable = sp.replacement_slots(emb.graph, lineage, [DONOR], n_slots=2)
chosen = sp.select_observers(xy, poles["negative"], poles["positive"], evaluable=evaluable, n_per_side=16)
rows = chosen["rows"]
observers = sp.prepare_observers(model, emb.states, emb.graph, rows, slot_mask[rows], axis)
print(f"{len(observers)} observers ({np.sum(chosen['side'] == 'negative')} / {np.sum(chosen['side'] == 'positive')} per pole)")

# 3. global donor replacement: influence of every donor (manuscript: 8,000 donors) ---------------------
donors = sp.sample_donors(xy, np.flatnonzero(lineage == DONOR), n=300)
influence = sp.donor_influence(model, observers, emb.states[donors])
print("donor influence (axis units; 0 and 100 are the two reference means):",
      np.quantile(influence, [0.05, 0.5, 0.95]).round(2))

# 4. gene program associated with influence: discovery in spatial fold 0, replication in fold 1 --------
folds = sp.spatial_folds(xy[donors])
expression = tl.programs.log_normalize(adata.X[donors])
genes = list(adata.var_names)
program = tl.programs.discover_program(expression, genes, influence, folds,
                                       allowed_genes=[g for g in genes if g in model.vocab])
program.table.to_csv(OUT / "demo_influence_gene_association.tsv", sep="\t")
program_genes = program.genes
if not program_genes:  # expected for a few hundred donors: no gene passes the thresholds in both folds
    ranked = program.table[np.sign(program.table["rho_discovery"]) == program.orientation]
    program_genes = ranked.index[:8].tolist()
    print("no program passed the thresholds; continuing with the 8 best-replicated genes for illustration")
print(f"program (orientation {program.orientation:+d}): {program_genes}")

# 5. program editing: change the program in the donors' expression input and re-encode ----------------
donor_tokens = model.tokenize(adata, obs_indices=donors)
effect = sp.program_effect(model, observers, donor_tokens, program_genes)
summary = sp.summarize_program_effect(effect, orientation=program.orientation, folds=folds)
print(summary.round(4).to_string(index=False))
effect.to_csv(OUT / "demo_program_editing.tsv", sep="\t", index=False)
print("results written to", OUT)
