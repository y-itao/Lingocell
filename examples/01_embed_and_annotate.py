"""Identity embeddings, zero-shot annotation and clustering.

Run from the repository root:

    python examples/01_embed_and_annotate.py

The script embeds the demo cells with the frozen single-cell model, annotates them (i) zero-shot
from text descriptions of the candidate cell types and (ii) with the pretrained cell-type
prototypes, and evaluates Leiden clustering of the embeddings against the author labels.
"""
import os
from pathlib import Path

import anndata as ad
import numpy as np

import lingocell as lc
from lingocell import tl

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.environ.get("LINGOCELL_CHECKPOINTS", ROOT / "checkpoints"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

model = lc.LingoCell.from_pretrained(CHECKPOINTS / "lingocell-sc")
adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_cells.h5ad")  # raw counts, gene symbols in var_names

# 1. identity embeddings (n_cells x 512, L2-normalised) -------------------------------------------
adata.obsm["X_lingocell"] = model.embed(adata, batch_size=64)
labels = adata.obs["cell_type"].astype(str).to_numpy()
tissue = adata.obs["tissue_general"].astype(str).to_numpy()

# 2. zero-shot annotation: only a candidate vocabulary is required ------------------------------------
# every candidate type is described by four short sentences that name the type and the tissue in which
# it is most frequent in the data set (the templates of the manuscript)
candidates = sorted(set(labels))
zero_shot = tl.annotate.annotate_zero_shot(model, adata.obsm["X_lingocell"], candidates,
                                           tissue=tl.annotate.dominant_tissue(labels, tissue))
adata.obs["lingocell_zero_shot"] = zero_shot.labels
adata.obs["lingocell_zero_shot_score"] = zero_shot.scores
print("zero-shot annotation :", tl.annotate.evaluate(labels, zero_shot))

# 3. annotation with the pretrained cell-type prototypes ---------------------------------------------
prototypes = tl.annotate.annotate_with_prototypes(model, adata.obsm["X_lingocell"])
adata.obs["lingocell_prototype"] = prototypes.labels
print("prototype annotation :", tl.annotate.evaluate(labels, prototypes), f"({len(model.cell_types)} prototypes)")

# 4. clustering of the frozen embeddings (requires the optional dependency scib-metrics) -------------
try:
    scores = tl.cluster.leiden_nmi_ari(adata.obsm["X_lingocell"], labels)
    print(f"Leiden clustering    : NMI={scores['nmi']:.3f} ARI={scores['ari']:.3f}")
except ImportError as error:
    print("clustering metrics skipped:", error)

adata.write_h5ad(OUT / "demo_cells_annotated.h5ad", compression="gzip")
np.save(OUT / "demo_cells_identity.npy", adata.obsm["X_lingocell"])
print("results written to", OUT)
