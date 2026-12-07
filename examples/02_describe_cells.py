"""Natural-language descriptions of single cells and their molecular basis.

    python examples/02_describe_cells.py

For a few demo cells the description model generates a description (cell type, tissue of origin,
state). The fields of each description are extracted with fixed rules, and the cross-attention of the
decoder is used to rank the input genes by their relevance for the generated cell-type phrase.

The description model has its own weights (``lingocell-description``). Its language decoder builds on
the public TinyLlama-1.1B-Chat-v1.0 weights, which are fetched from the
Hugging Face Hub on first use (set LINGOCELL_DECODER_BASE to a local copy to work offline).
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

model = lc.LingoCellDescriber.from_pretrained(CHECKPOINTS / "lingocell-description")
adata = ad.read_h5ad(ROOT / "examples" / "data" / "demo_cells.h5ad")
cells = list(range(16))

# 1. generate descriptions ------------------------------------------------------------------------------
# settings of the manuscript: complete expression input, the same instruction for every cell, greedy
# decoding with a repetition penalty of 1.1 and at most 128 new tokens
descriptions = model.describe(adata, obs_indices=cells, batch_size=8, return_tokens=True)
table = pd.DataFrame([tl.describe.parse_description(d.text) for d in descriptions])
table.insert(0, "author_cell_type", adata.obs["cell_type"].astype(str).to_numpy()[cells])
table.insert(1, "author_tissue", adata.obs["tissue"].astype(str).to_numpy()[cells])
table["description"] = [d.text for d in descriptions]
table.to_csv(OUT / "demo_descriptions.tsv", sep="\t", index=False)
for author, text in zip(table["author_cell_type"], table["description"]):
    print(f"[{author}]\n    {text}\n")

# 2. which input genes does the decoder attend to while naming the cell type? ---------------------------
# the cell-type phrase is the text between "consists of a " and the next comma; MALAT1, NEAT1 and
# mitochondrial / ribosomal-protein genes do not take part in the within-cell ranking
tokens = model.tokenize(adata, obs_indices=cells)
attention = model.gene_attention(tokens.gene_ids, tokens.values, descriptions)
relevance, phrases = {}, {}
for i, cell in enumerate(attention):
    located = tl.describe.identity_phrase(cell["text"])
    if located is not None:
        phrases[i] = located[0]
        relevance[i] = tl.describe.phrase_relevance(cell, model.vocab)
relevance = pd.DataFrame(relevance).T  # cells x genes, NaN where a gene is not part of the input
for i in relevance.index[:4]:
    top = relevance.loc[i].dropna().sort_values(ascending=False).head(8)
    print(f"{phrases[i]:40s} top genes: {', '.join(top.index)}")

# 3. association between genes and generated phrases across cells --------------------------------------
# rankings of single cells are noisy; the association is informative with hundreds of cells per phrase
# (the manuscript requires a gene in at least 20 cells with and 20 cells without the phrase, the default)
association = tl.describe.gene_phrase_association(relevance, [phrases[i] for i in relevance.index], min_cells=2)
association.to_csv(OUT / "demo_gene_phrase_association.tsv", sep="\t", index=False)
print(f"{len(association)} gene-phrase pairs; results written to {OUT}")
