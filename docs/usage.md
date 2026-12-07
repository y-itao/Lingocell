# Usage guide

All analyses run on frozen pretrained models: single-cell analyses read the identity embedding,
spatial analyses read the identity and niche embeddings, and both kinds of virtual perturbation
modify gene expression inputs and compare model read-outs before and after editing. Complete
interactive walkthroughs reproducing the main manuscript figures are provided in
[`tutorials/`](../tutorials), and lightweight CLI/script examples in [`examples/`](../examples).

- [1. Input data](#1-input-data)
- [2. Single-cell model (`lingocell-sc`)](#2-single-cell-model-lingocell-sc)
  - [2.1 Identity embeddings](#21-identity-embeddings)
  - [2.2 Annotation](#22-annotation)
  - [2.3 Clustering and integration benchmarks](#23-clustering-and-integration-benchmarks)
  - [2.4 Natural-language queries](#24-natural-language-queries)
  - [2.5 Semantic virtual perturbation](#25-semantic-virtual-perturbation)
- [3. Description model (`lingocell-description`)](#3-description-model-lingocell-description)
  - [3.1 Generating descriptions](#31-generating-descriptions)
  - [3.2 Genes associated with a generated phrase](#32-genes-associated-with-a-generated-phrase)
- [4. Spatial model (`lingocell-spatial`)](#4-spatial-model-lingocell-spatial)
  - [4.1 Identity and niche embeddings](#41-identity-and-niche-embeddings)
  - [4.2 H&E image features](#42-he-image-features)
  - [4.3 Reference-free annotation](#43-reference-free-annotation)
  - [4.4 Niche analysis](#44-niche-analysis)
  - [4.5 Spatial virtual perturbation](#45-spatial-virtual-perturbation)
- [5. Command-line interface](#5-command-line-interface)
- [6. Performance notes](#6-performance-notes)

## 1. Input data

| Requirement | Details |
|---|---|
| Container | `AnnData` (cells x genes), in memory or backed |
| Species | human |
| Genes | HGNC symbols in `adata.var_names`, or in a column of `adata.var` (e.g. `feature_name` for CELLxGENE files; detected automatically or set with `gene_key`). Genes outside the 60,694-gene vocabulary are ignored |
| Expression | raw counts (recommended) or log1p-normalised values; `input_type="auto"` treats integer-valued matrices as counts. Use `layer=` to read `adata.layers[...]` |
| Spatial data | one row per segmented cell; centroid coordinates in `adata.obsm["spatial"]`, converted to micrometres with `microns_per_unit` |
| Image features (optional) | `adata.obsm["image_features"]` with shape `(n_cells, 4, 1024)`, see [4.2](#42-he-image-features) |

Expression levels are assigned within each cell from the ranks of its expressed genes, so raw counts and
normalised values of the same cell give the same model input. Cells that express more than 1,200
vocabulary genes are represented by a deterministic per-cell subsample of 1,200 genes (seeded by
`model.tokenizer.seed` plus the cell index), ensuring that each cell's representation is independent of
batch ordering. The analyses of the manuscript used fixed conventions for these draws; they are listed in
[Settings of the manuscript](#7-settings-of-the-manuscript).

## 2. Single-cell model (`lingocell-sc`)

```python
import anndata as ad
import lingocell as lc
from lingocell import tl

model = lc.LingoCell.from_pretrained("checkpoints/lingocell-sc")   # device="cuda" if available
adata = ad.read_h5ad("examples/data/demo_cells.h5ad")
```

### 2.1 Identity embeddings

```python
z = model.embed(adata, batch_size=64)        # (n_cells, 512), L2-normalised
adata.obsm["X_lingocell"] = z
t = model.encode_text(["This sample consists of a T cell."])   # (1, 512), same space
```

`model.tokenize(adata, obs_indices=...)` returns the encoder inputs (`gene_ids`, `values`) and
`model.encode_tokens(gene_ids, values)` encodes them, which is the entry point for edited inputs.

**Benchmark setting.** To match the pretraining input condition (Methods, *Expression recovery*), the
single-cell clustering, integration, and zero-shot benchmarks in the manuscript encode each dataset with
a random 40% of expression levels hidden (gene identities retained):

```python
z_benchmark = model.embed(adata, mask_ratio=0.4, shared_rng=True)
```

The default `mask_ratio=0` encodes the complete expression profile and is used for semantic queries,
cell descriptions, and virtual perturbation.

### 2.2 Annotation

**Zero-shot annotation** needs only a candidate vocabulary. Each candidate type `c` is represented by the
normalised mean embedding of four short descriptions that name the type and a tissue
(`tl.annotate.MANUSCRIPT_TEMPLATES`), and a cell is assigned to

$$\hat y_i = \arg\max_{c}\; z_i^\top \bar t_c .$$

```python
labels = adata.obs["cell_type"].astype(str)
candidates = sorted(labels.unique())
tissue = tl.annotate.dominant_tissue(labels, adata.obs["tissue_general"].astype(str))   # type -> most frequent tissue
result = tl.annotate.annotate_zero_shot(model, z, candidates, tissue=tissue)
result.labels, result.scores, result.top_labels            # top-1 label, similarity, top-5 labels
tl.annotate.evaluate(labels, result)                       # top-1 / top-5 accuracy, macro F1
```

`tissue` may also be one string for all types or be omitted (the word "human" then takes its place).
Custom prompt templates can be passed via `templates=`, with optional Cell Ontology definitions from
`definitions=tl.annotate.ontology_definitions()`.

**Prototype annotation** assigns cells to the expression-side prototypes of the 785 pretraining cell types:

```python
result = tl.annotate.annotate_with_prototypes(model, z, candidates=None)
```

### 2.3 Clustering and integration benchmarks

The metrics are computed with `scib-metrics` (optional dependency) as in the manuscript.

```python
scores = tl.cluster.leiden_nmi_ari(z_benchmark, labels)     # {"nmi": ..., "ari": ...}
```

Leiden clustering runs on the 15-nearest-neighbour graph of the embeddings for the resolutions 0.2, 0.4,
..., 2.0; the partition with the highest NMI against the labels is kept and its ARI is reported.

```python
adata.obsm["X_lingocell"] = z_benchmark
metrics = tl.cluster.integration_benchmark(adata, ["X_lingocell", "X_other"], batch_key="batch",
                                           label_key="cell_type", pre_integrated_key="X_pca_pre")
summary = tl.cluster.aggregate_scores(metrics)              # Sbio, Sbatch, Total = 0.6 Sbio + 0.4 Sbatch
```

`integration_benchmark` returns raw metric values, one row per embedding. `aggregate_scores` min-max
scales every metric across the methods of the table before averaging, so the aggregate scores are relative
to the set of compared methods and are meaningful only for two or more methods on the same data.

### 2.4 Natural-language queries

A reference description $T_0$ and a target description $T_1$ define a semantic direction
$a_q = t_1 - t_0$; the query score of a cell is $S_q(z_i) = z_i^\top a_q$.

```python
reference, target = tl.query.process_prompts("Genes up-regulated in response to alpha interferon proteins")
direction = tl.query.semantic_direction(model, target, reference)
score = tl.query.query_score(z, direction)

reference, target = tl.query.disease_prompts("alveolar macrophage", "lung", "COVID-19")   # differ only in the disease clause
covid = tl.query.semantic_direction(model, target, reference)
tl.query.engagement(z_disease, z_normal, covid)    # cos(mean shift of the population, direction)
```

`disease_prompts` keeps the cell type, its Cell Ontology definition (taken from the bundled table unless
`definition` is given) and the tissue fixed, so that the two descriptions differ only in the disease clause.
Two prompt styles are supported:

| `style` | Description |
|---|---|
| `"standard"` (default) | Concise prompt contrasting a normal adult and a patient with `disease`. |
| `"extended"` | Full-context prompt including matched background pathway clauses. |

Use the same `style` consistently across comparisons within an analysis.

`semantic_direction` truncates descriptions to 128 text tokens, as in the manuscript (`max_length`). A very
long definition can push the disease clause beyond this limit; the direction then vanishes and a warning is
issued (pass a shorter `definition`, or a larger `max_length`).

### 2.5 Semantic virtual perturbation

For a gene `g` that is part of a cell's input, its expression level is shifted by `delta` levels (clipped
to the valid range 0-50) with all other inputs unchanged, and the cell is re-encoded. The semantic
response is

$$\Delta S_{igq}(\delta) = S_q\big(z_i^{g,\delta}\big) - S_q(z_i).$$

```python
tokens = model.tokenize(adata, obs_indices=cells)                              # cells of one type
scan = tl.perturb.scan_genes(model, tokens, doses=(2, 5, 10, 20, 40), min_fraction=0.4)
matrix = tl.perturb.dose_response_matrix(scan, direction, min_fraction=0.4)    # genes x signed doses, + loading
clusters = tl.perturb.cluster_response_profiles(matrix, n_clusters=5, doses=[-20, -10, -5, -2, 2, 5, 10, 20])
```

* A scan stores edited identity embeddings, which do not depend on any text; `tl.perturb.responses(scan,
  direction)` reads the same scan with any semantic direction.
* For upward edits the mean response of all edited genes of the same cell is subtracted (common-response
  correction); downward edits are reported as raw responses.
* `min_fraction` restricts the analysis to genes present in the input of a minimum fraction of the cells.
* Technical genes are excluded by name (`tl.perturb.is_technical_gene`): ribosomal and mitochondrial
  genes, antisense and long non-coding transcripts, HRT Atlas housekeeping genes and dissociation-induced
  genes. The dose-response matrix additionally drops `MALAT1`, `NEAT1` and symbols ending in `P` plus
  digits, the usual form of processed-pseudogene names (`extended=True`, the setting of the manuscript).
  Pass `exclude_technical=tl.perturb.is_technical_gene` for the basic rule, `False` for no exclusion, or
  any predicate `gene -> bool`.
* `tl.perturb.nominate_genes(scan, direction, dose=10)` ranks genes by the corrected response to one upward
  dose; use it with a scan of all input genes to nominate candidate genes of a cell type for a disease direction.
* Response patterns are obtained by Ward clustering of the dose-response profiles (`cluster_doses`
  optionally selects a subset of doses as clustering features while all doses remain displayed).

For two genes `a` and `b`, the baseline, both single edits and the joint edit are encoded in the cells whose
input contains both genes, and the non-additive effect is

$$\varepsilon_{iabq} = S_q(z_i^{ab}) - S_q(z_i^{a}) - S_q(z_i^{b}) + S_q(z_i^{0}),$$

positive for synergy and negative for buffering:

```python
pair = tl.perturb.scan_pair(model, tokens, "NAPSA", "SFTPB", levels=(-20, -10, -5, -2, 2, 5, 10, 20))
summary, per_cell = tl.perturb.pair_interaction(pair, direction)
screen = tl.perturb.screen_pairs(model, tokens, genes, dose=-10, direction=direction, min_cells=40)
```

`lc.pl.dose_response_clustermap(matrix, cluster_doses=[-20, -10, -5, -2, 2, 5, 10, 20])` draws the clustered
gene x dose heat map with one representative profile per response pattern, and
`lc.pl.pair_interaction_heatmap(summary)` the interaction over the dose grid.

All edits act on the ordered expression levels of the model input and therefore describe relative changes
on the encoding scale.

## 3. Description model (`lingocell-description`)

```python
describer = lc.LingoCellDescriber.from_pretrained("checkpoints/lingocell-description")
```

Each bundle is self-contained and should be loaded as a single unit. The base language model of the
decoder is fetched on first use (see [`checkpoints/README.md`](../checkpoints/README.md)).

### 3.1 Generating descriptions

```python
descriptions = describer.describe(adata, obs_indices=range(16), return_tokens=True)
fields = [tl.describe.parse_description(d.text) for d in descriptions]   # cell_type / tissue / disease / sex / stage
tl.describe.field_metrics([d.text for d in descriptions], reference_texts)   # accuracy and weighted F1 per field
```

By default `describe` uses greedy decoding with `repetition_penalty=1.1` and `max_new_tokens=128`
(increase `max_new_tokens` to 200–256 when full multi-sentence descriptions are desired). Pass
`do_sample=True` with `temperature`, `top_k`, `top_p` and `seed` to sample instead.

### 3.2 Genes associated with a generated phrase

The cross-attention of the decoder links every description token to the input genes. For one cell,
`phrase_relevance` takes the attention at the tokens of a phrase (by default the cell-type phrase, the
text between "consists of a " and the next comma), averages it over heads and phrase tokens, converts it
to a relative rank among the genes of the cell within each of the 12 cross-attention layers and averages
the ranks over layers. `<cls>` and padding positions, `MALAT1`, `NEAT1` and mitochondrial and
ribosomal-protein genes do not take part in the ranking.

```python
tokens = describer.tokenize(adata, obs_indices=range(16))
attention = describer.gene_attention(tokens.gene_ids, tokens.values, descriptions)
relevance = tl.describe.phrase_relevance(attention[0], describer.vocab)     # gene -> [0, 1]
phrase = tl.describe.identity_phrase(attention[0]["text"])                  # (phrase, start, end) or None
```

Across cells, `tl.describe.gene_phrase_association(relevance_table, phrases)` contrasts the relevance of a
gene in cells that generated a phrase with its relevance in cells that generated another phrase,

$$D_{gw} = \mathbb{E}[R_{ig}\mid w_i = w] - \mathbb{E}[R_{ig}\mid w_i \neq w],$$

both expectations over the cells whose input contains the gene. A gene-phrase pair is reported if the gene
is present in at least 20 cells of each group (`min_cells`); the table also gives the prevalence of the
gene in the input of the cells that generated the phrase.

## 4. Spatial model (`lingocell-spatial`)

```python
sp = lc.LingoCellSpatial.from_pretrained("checkpoints/lingocell-spatial")
section = ad.read_h5ad("examples/data/demo_visiumhd_colon.h5ad")
```

### 4.1 Identity and niche embeddings

```python
emb = sp.embed(section, spatial_key="spatial", microns_per_unit=1.0)
emb.identity      # (n_cells, 512) identity embeddings, L2-normalised
emb.niche         # (n_cells, 512) niche embeddings, orthogonal to the identity of each cell
emb.graph         # 20 nearest spatial neighbours within 50 µm (indices, distances, mask)
emb.states        # identity states before L2 normalisation (inputs of the spatial modules)
```

All cells of a section should be embedded together because the niche of a cell is read from the identity
states of its neighbours. `sp.niche_from_inputs(center, neighbors, distances, mask, image_features)` is the
low-level entry point that accepts arbitrary neighbour states. `sp.embed(section, half_precision=True)`
evaluates the identity states and the spatial modules with mixed precision on CUDA devices and reads
neighbour states in half precision; this is the numerical path of the sections analysed in the manuscript
and the recommended setting for whole sections. The default evaluates everything in single precision; the
two paths differ by rounding (cosine similarity of the niche embeddings above 0.9999), which can move a
few cells across a threshold of a downstream analysis.

### 4.2 H&E image features

Morphology enters the model as four 1,024-d feature vectors per cell. The configuration used for the
manuscript is:

| Step | Setting |
|---|---|
| Image | full-resolution H&E image registered to the expression data (about 0.27 µm per pixel) |
| Patch | 128 µm x 128 µm centred on the cell centroid, resampled to 768 x 768 pixels |
| Tiles | 2 x 2 tiles of 384 x 384 pixels (top-left, top-right, bottom-left, bottom-right) |
| Encoder | MUSK `musk_large_patch16_384` (`hf_hub:xiangjx/musk`), called with `with_head=False, out_norm=False, ms_aug=False, return_global=True` |
| Normalisation | mean 0.5 and standard deviation 0.5 per channel |
| Output | `(n_cells, 4, 1024)`, stored in half precision |

`lingocell.spatial.image.extract_image_features(image, centers_px, microns_per_pixel)` implements this
configuration (requires `lingocell[image]` and the MUSK package and weights from their authors). Store the
result in `adata.obsm["image_features"]`. Image features are optional; without them zeros are substituted.

### 4.3 Reference-free annotation

Each cell is assigned to its nearest candidate prototype by cosine similarity,
$\hat c_i = \arg\max_{c \in \mathcal{C}_T} \cos(h_i, p_c)$, and this similarity is returned as the
assignment confidence. The candidate set $\mathcal{C}_T$ of an organ can be drawn from the built-in
organ cell-type lists (`tl.spatial_annotate.curated_tissues()`: breast, colon, heart, kidney, lung,
lymphoid, ovary, pancreas, prostate), supplied explicitly via `candidates=[...]`, or left unrestricted
across all atlas prototypes (`tissue=None`).

```python
annotation = tl.spatial_annotate.annotate_spatial(sp, emb.identity, tissue="colon",
                                                  total_counts=section.obs["total_counts"])
# columns: prototype, cell_type, confidence, major_type, lineage, malignant_similarity, passes_qc
```

* **Quality control.** `passes_qc` marks cells with `confidence >= 0.4`, at least 100 transcripts (when
  `total_counts` is given), and a resolved major type (`major_type != "Other"`).
* **Major types and lineages.** Fine prototype names are summarised into major types and broad lineages
  via `tl.spatial_annotate.major_type` and `tl.spatial_annotate.lineage`.
* **Malignant similarity.** Every call also returns the continuous cosine similarity of each cell to the
  malignancy-associated prototypes (`malignant_similarity`). Set `include_malignant=True` if you want
  malignant prototypes to participate directly in nearest-prototype matching without post-hoc gating.

`lc.pl.spatial_map(section.obsm["spatial"], annotation["major_type"])` shows a label or score in tissue
coordinates.

### 4.4 Niche analysis

```python
lineage = annotation["lineage"].to_numpy()
fibroblasts = np.flatnonzero(annotation["passes_qc"] & (lineage == "Fibroblast"))
groups = tl.niche.stratify_niche(emb.niche[fibroblasts], n_groups=2)       # K-means on normalised niche embeddings
tl.niche.niche_separation(emb.identity[fibroblasts], emb.niche[fibroblasts], groups)   # silhouette in both spaces
domains = tl.niche.niche_domains(emb.niche, resolution=0.8)                # section-wide Leiden clustering
```

To test whether the niche embedding carries information beyond the cell-type composition of the
neighbourhood, the two groups are matched 1:1 on the composition of their 15 nearest neighbours and the
leading niche axis is correlated with a continuous molecular state of the neighbours:

```python
neighbors = tl.niche.spatial_knn(section.obsm["spatial"], k=15)            # 15 nearest cells, no distance limit
composition = tl.niche.neighbor_composition(neighbors, lineage)            # fractions of ten lineages
a, b = fibroblasts[groups == 0], fibroblasts[groups == 1]
match = tl.niche.match_composition(composition[a], composition[b])         # index_a, index_b, L1 before / after
expression = tl.programs.log_normalize(section.X)
state = tl.niche.molecular_axis(expression, list(section.var_names), neighbors)   # contractile minus matrix program
rows = np.r_[a[match["index_a"]], b[match["index_b"]]]
tl.niche.niche_state_correlation(emb.niche[rows], state[rows], composition[rows])   # Pearson r and partial r
```

The gene sets of the molecular axis (`tl.niche.CONTRACTILE_GENES`, `tl.niche.MATRIX_GENES`) are those of
the fibroblast analysis of normal colon and can be replaced with `positive=` and `negative=`.

### 4.5 Spatial virtual perturbation

An **observer** is the centre cell whose niche is read; a **donor** is a real cell whose identity state is
written into existing neighbour positions of the observers. For observer type `c`, two reference
environments with mean niche embeddings $a_c^-$ and $a_c^+$ define a tissue axis

$$A_c(n) = 100\,\frac{(n - a_c^-)^\top (a_c^+ - a_c^-)}{\lVert a_c^+ - a_c^- \rVert_2^2},$$

and the influence of donor `d` is the median shift of the observers along this axis,
$I_c(d) = \mathrm{median}_{o}\,[A_c(n_o(d)) - A_c(n_o^0)]$. Observer expression, the remaining neighbours,
the geometry and the image context are unchanged.

```python
from lingocell.tl import spatial_perturb as spp

xy = section.obsm["spatial"]
# 1. tissue axis: observers next to two reference environments (index arrays of cells)
poles = spp.environment_poles(xy, lineage == "T_NK", environment_a, environment_b)   # 50-150 µm, >= 30 per pole
axis = spp.TissueAxis.from_groups(emb.niche[poles["negative"]], emb.niche[poles["positive"]])

# 2. observers (32 per pole, spread over a 100 µm grid) and their four nearest fibroblast neighbours
slot_mask, evaluable = spp.replacement_slots(emb.graph, lineage, ["Fibroblast"], n_slots=4)
rows = spp.select_observers(xy, poles["negative"], poles["positive"], evaluable=evaluable)["rows"]
observers = spp.prepare_observers(sp, emb.states, emb.graph, rows, slot_mask[rows], axis,
                                  image_features=section.obsm.get("image_features"), half_precision=True)

# 3. donors (8,000 fibroblasts, at most 20 per 100 µm square) and their influence
donors = spp.sample_donors(xy, np.flatnonzero(lineage == "Fibroblast"))
influence = spp.donor_influence(sp, observers, emb.states[donors])
```

Gene programs are discovered in one spatial fold of the donors and must replicate in the other
(`spp.spatial_folds` assigns whole 100 µm squares to a fold). A candidate gene is correlated with influence
in both folds (Spearman correlation of at least 0.05 with the same sign, adjusted p < 0.05 in the discovery
fold, p < 0.05 in the validation fold); a program of 6-12 co-expressed genes is then assembled greedily.
`tl.programs.selective_influence` restricts the search to genes associated with the influence on one
observer type relative to the others.

```python
folds = spp.spatial_folds(xy[donors])
expression = tl.programs.log_normalize(section.X[donors])
program = tl.programs.discover_program(expression, list(section.var_names), influence, folds,
                                       allowed_genes=[g for g in section.var_names if g in sp.vocab])
```

The program is then tested inside the model by editing it in the donors' expression input: every program
gene is raised to the 80th percentile, or lowered to the 20th percentile, of its expression levels among
the donors, in the cells in which it lies below (above) that level; genes that are not part of a cell's
input are not introduced. Each donor is re-encoded and placed into the same observers and slots,

$$\Delta I_c(d, G, \pm) = I_c(d^{G,\pm}) - I_c(d^0),$$

and the change is tested on the donors of the validation fold with a one-sided Wilcoxon signed-rank test
per direction (Benjamini-Hochberg or Bonferroni correction over the two directions):

```python
effect = spp.program_effect(sp, observers, sp.tokenize(section, obs_indices=donors), program.genes)
spp.summarize_program_effect(effect, orientation=program.orientation, folds=folds)
controls = spp.matched_control_programs(sp.tokenize(section, obs_indices=donors), sp.vocab, program.genes)
```

`matched_control_programs` draws random gene sets matched to the program in prevalence and expression
level. `tl.programs.program_score`, `spot_program_score` and `matched_difference` score a fixed program in
external single-cell or spot-level data and compare it between two environments after covariate matching.

## 5. Command-line interface

```bash
lingocell-embed          --input cells.h5ad   --checkpoint checkpoints/lingocell-sc          --output cells_lingocell.h5ad
lingocell-describe       --input cells.h5ad   --checkpoint checkpoints/lingocell-description --output descriptions.tsv --max-cells 100
lingocell-embed-spatial  --input section.h5ad --checkpoint checkpoints/lingocell-spatial     --output section_lingocell.h5ad --half-precision
```

Outputs ending in `.h5ad` store embeddings in `.obsm` (`X_lingocell`, or `X_lingocell_identity` and
`X_lingocell_niche`); outputs ending in `.npz` store the arrays with the cell names.

## 6. Performance notes

* Every input sequence has 1,201 positions. `batch_size=64` needs a few GB of GPU memory for embedding;
  description generation and perturbation scans scale with the same sequence length.
* `amp=True` enables mixed precision for embedding (faster; cosine similarity to full precision > 0.9999).
  Semantic virtual perturbation measures small differences between embeddings and runs in full precision.
* A single-gene scan encodes `n_cells x n_genes x n_doses` sequences; restrict it with `genes=` or
  `min_fraction=` and start with tens to hundreds of cells of one type.
* The language decoder (about 1.2 billion parameters) is loaded on first use of `describe`. CPU execution
  is supported but slow.
* Donor replacement evaluates `n_donors x n_observers` neighbourhoods; `batch_size` of
  `donor_influence` is the number of donors per forward pass.

## 7. Settings of the manuscript

The tutorials in [`tutorials/`](../tutorials) use the settings with which the corresponding analyses of
the manuscript were run:

| Analysis (main figure) | Weights | Settings |
|---|---|---|
| Clustering and integration benchmarks (Fig. 2) | `lingocell-sc` | `model.embed(adata, mask_ratio=0.4, shared_rng=True)` (matching the pretraining input condition); metrics with `scib-metrics` (`tl.cluster`); aggregate scores after min-max scaling across the compared methods |
| Cell descriptions (Fig. 3) | `lingocell-description` | complete expression input; fixed instruction; greedy decoding, repetition penalty 1.1, at most 128 new tokens |
| Genes associated with description phrases (Fig. 3) | `lingocell-description` | cross-attention at the decoder positions predicting the cell-type phrase (`tl.describe.phrase_relevance(..., predictive=True)`), averaged over heads and phrase tokens, ranked within cell and layer and averaged over the 12 cross-attention layers; at least 20 cells per group |
| Language queries (Fig. 4) | `lingocell-sc` | complete expression input; reference and target descriptions differing only in the disease clause (`tl.query.disease_prompts`, max 128 text tokens); `style="standard"` for healthy alveolar macrophage screening and `style="extended"` for LUAD epithelial analyses |
| Semantic virtual perturbation (Fig. 4) | `lingocell-sc` | doses of ±2, ±5, ±10, ±20 and ±40 expression levels (clipped to 0–50); upward doses corrected for the common cell response; genes present in at least 40% of cells; five response patterns by Ward clustering on doses up to ±20; gene pairs on the −20…+20 grid in cells carrying both genes |
| Spatial embeddings (Fig. 5, 6) | `lingocell-spatial` | 20 nearest neighbours within 50 µm and four MUSK H&E tokens per cell; `sp.embed(section, half_precision=True)` |
| Spatial annotation (Fig. 5) | `lingocell-spatial` | `tl.spatial_annotate.annotate_spatial` with the organ candidate cell-type list; confidence ≥ 0.4, ≥ 100 transcripts, major type not `Other` |
| Niches within a cell type (Fig. 5) | `lingocell-spatial` | K-means (`k=2`) on normalized niche embeddings; 1:1 matching on 15-nearest-neighbour lineage composition; molecular axis = contractile minus matrix gene set (`tl.niche`) |
| Spatial virtual perturbation (Fig. 6) | `lingocell-spatial` | contrasting lymphoid-follicle and tumor-adjacent stroma reference environments; 4 nearest fibroblast neighbour slots replaced; donor influence = median observer shift; editing to 80th / 20th donor percentiles; one-sided Wilcoxon signed-rank test on the held-out validation fold with multiple-testing correction over both directions |
