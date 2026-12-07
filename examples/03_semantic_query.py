"""Natural-language queries of cell embeddings.

    python examples/03_semantic_query.py

A query consists of a reference and a target description; their embedding difference is a semantic
direction on which every cell is scored. The example scores the demo cells for three biological
processes and builds a disease direction for one cell type.
"""
import os
from pathlib import Path

import anndata as ad
import pandas as pd

import lingocell as lc
from lingocell import tl

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.environ.get("LINGOCELL_CHECKPOINTS", ROOT / "checkpoints"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

model = lc.LingoCell.from_pretrained(CHECKPOINTS / "lingocell-sc")
adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_cells.h5ad")
z = model.embed(adata, batch_size=64)
cell_type = adata.obs["cell_type"].astype(str).to_numpy()

# 1. process queries: target = process description, reference = homeostatic description ----------------
processes = {
    "angiogenesis": "Genes up-regulated during formation of blood vessels (angiogenesis)",
    "interferon-alpha response": "Genes up-regulated in response to alpha interferon proteins",
    "oxidative phosphorylation": "Genes encoding proteins involved in oxidative phosphorylation",
}
references, targets = zip(*[tl.query.process_prompts(text) for text in processes.values()])
directions = tl.query.semantic_direction(model, list(targets), list(references))
scores = pd.DataFrame(tl.query.query_score(z, directions), columns=list(processes), index=adata.obs_names)
by_type = scores.groupby(cell_type).mean()
for name in processes:
    print(f"{name:28s} highest-scoring cell types: {', '.join(by_type[name].sort_values(ascending=False).index[:3])}")
scores.to_csv(OUT / "demo_process_scores.tsv", sep="\t")

# 2. disease direction: identical cell type and tissue, only the disease clause differs -----------------
# the Cell Ontology definition of the cell type is inserted automatically (see tl.annotate.ontology_definitions)
reference, target = tl.query.disease_prompts("natural killer cell", "blood", "COVID-19")
print("\nreference:", reference)
print("target   :", target)
covid = tl.query.semantic_direction(model, target, reference)
nk_cells = cell_type == "natural killer cell"
print(f"COVID-19 query score of {nk_cells.sum()} natural killer cells:", tl.query.query_score(z[nk_cells], covid).round(4))

# The same embeddings can be read with any other direction, e.g. a second disease:
reference, target = tl.query.disease_prompts("natural killer cell", "blood", "systemic lupus erythematosus")
lupus = tl.query.semantic_direction(model, target, reference)
print("systemic lupus erythematosus query score              :", tl.query.query_score(z[nk_cells], lupus).round(4))
print("results written to", OUT)
