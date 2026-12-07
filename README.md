# LingoCell

**LingoCell interprets gene perturbations through natural language and tissue niches**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
[![Web Server](https://img.shields.io/badge/Web%20Server-lingocell.com-2b8cbe.svg)](https://lingocell.com/)

LingoCell is a foundation model bridging single-cell and spatial transcriptomics. By aligning editable gene expression representations with natural language in single cells and carrying those identities into tissue sections via identity-conditioned spatial attention, LingoCell supports cell annotation, cross-batch integration, de novo cell description generation, free-text semantic querying, single-cell virtual perturbation, microenvironmental niche discovery, and observer-dependent spatial virtual perturbation—all on **frozen pretrained models** without task-specific fine-tuning.

This repository provides the **inference package, downstream analysis toolkit, and six end-to-end Jupyter Notebook tutorials** reproducing the main results of the manuscript on public single-cell and Visium HD datasets. An interactive web portal is also available at [lingocell.com](https://lingocell.com/).

---

## Contents

- [Model Architecture & Pretrained Variants](#model-architecture--pretrained-variants)
- [Tutorials Reproducing Manuscript Figures](#tutorials-reproducing-manuscript-figures)
- [Installation](#installation)
- [Downloading Weights & Public Tutorial Datasets (Google Drive)](#downloading-weights--public-tutorial-datasets-google-drive)
- [Quick Start](#quick-start)
- [Command-Line Interface](#command-line-interface)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [License & Acknowledgements](#license--acknowledgements)

---

## Model Architecture & Pretrained Variants

Matching the sequential multi-stage modeling design of the manuscript (**Fig. 1**), LingoCell is released as three self-contained, frozen `safetensors` inference bundles. Each bundle pairs the expression encoder matched to its modality and stage with its corresponding language or spatial modules (see [`docs/model_cards.md`](docs/model_cards.md) for architectural details):

| Bundle | Python Class | Pretraining Stage & Modality | Capabilities & Manuscript Figures |
| :--- | :--- | :--- | :--- |
| **`lingocell-sc`** | `lc.LingoCell` | **Stage 1 (Expression–Language Pretraining)** on >11M human single cells | Frozen identity embeddings, clustering, batch integration, zero-shot text & prototype annotation, free-text semantic queries, single-gene & two-gene virtual perturbation (**Fig. 2, Fig. 4**) |
| **`lingocell-description`** | `lc.LingoCellDescriber` | **Stage 2 (Conditional Language Generation)** pairing the expression encoder with a TinyLlama-1.1B cross-attention decoder | De novo natural-language cell descriptions (identity, tissue, disease, zonation) and token-to-gene cross-attention attribution (**Fig. 3**) |
| **`lingocell-spatial`** | `lc.LingoCellSpatial` | **Spatial Stage (Measurement Adaptation & Niche Modeling)** on single-cell-resolution Visium HD sections | Reference-free spatial cell annotation, continuous malignancy scoring, identity-conditioned niche stratification, and spatial virtual perturbation by neighbor replacement & gene-program editing (**Fig. 5, Fig. 6**) |

> Each bundle is loaded and used as a single self-contained unit; do not mix expression encoders across bundles. For `lingocell-description`, only the LingoCell adapter and cross-attention parameters are packaged; the public [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) base weights are fetched automatically from Hugging Face Hub on first use.

---

## Tutorials Reproducing Manuscript Figures

All six Jupyter Notebooks under [`tutorials/`](tutorials/) are fully executed on public datasets with the frozen pretrained weights and the analysis settings of the manuscript, and include embedded figures and quantitative summaries. Published values shown next to the computed ones are read from [`tutorials/reference/`](tutorials/reference/):

| Notebook | Manuscript Figures | Model Bundle | Public Dataset(s) | Key Reproduced Results |
| :--- | :---: | :--- | :--- | :--- |
| [**`01_singlecell_embedding_and_integration.ipynb`**](tutorials/01_singlecell_embedding_and_integration.ipynb) | **Fig. 2c, 2f**; Tables S2, S3 | `lingocell-sc` | PBMC10K (11,989 cells), Pancreas (15,737 cells, 8 batches) | PBMC10K Leiden **ARI = 0.887, NMI = 0.843** (published 0.887 / 0.843); Pancreas integration without batch labels **S<sub>bio</sub> = 0.774, S<sub>batch</sub> = 0.533** (published 0.775 / 0.533), the highest biological conservation among the eight methods that do not use batch labels |
| [**`02_zeroshot_annotation_and_prototypes.ipynb`**](tutorials/02_zeroshot_annotation_and_prototypes.ipynb) | **Fig. 2d**; Table S4a | `lingocell-sc` | Pancreas (15,737 cells, 13 labels) | Prototype landscape of 206 cell types in 14 classes; all 37 similarities ≥ 0.30 among 29 representative prototypes lie within one family; zero-shot annotation **Top-1 = 64.5%, Top-5 = 99.1%, macro-F1 = 0.595** (as published) |
| [**`03_cell_description_and_zonation.ipynb`**](tutorials/03_cell_description_and_zonation.ipynb) | **Fig. 3c–e** | `lingocell-description` | MacParland human liver (GSE115469; 8,444 cells) | Descriptions of liver cell types; **893 of 900** hepatocytes receive an explicit zonation description (344 periportal, 249 midzonal, 300 pericentral) that follows the portal-to-central expression coordinate; zone-associated genes of the decoder attention (`CPT1A`, `ABCA1` midzonal; `CBR1`, `ALDH6A1` pericentral) |
| [**`04_semantic_query_and_perturbation.ipynb`**](tutorials/04_semantic_query_and_perturbation.ipynb) | **Fig. 4a, 4d–g** | `lingocell-sc` | Lung single-nucleus atlas (Melms *et al.*, GSE171524; 15,947 nuclei); healthy alveolar macrophages (48 cells); LuCA LUAD epithelial cells (200 cells) | Free-text process queries peak in the expected lineages (angiogenesis → endothelial cells, EMT → fibroblasts, complement system → immune cells); single-gene upregulation in healthy alveolar macrophages scored against LUAD, sarcoidosis and COVID-19 (146 candidate genes; the 21 genes of Fig. 4d); bidirectional dose responses of **85 genes × 11 expression levels** in five groups (surfactant/MHC-II, secretory/immune, near-inert, keratin/metabolic, invasion/EMT); positive non-additive effects in **27 of 27** alveolar-differentiation gene pairs and **28 of 45** malignancy/invasion gene pairs; `NAPSA`–`SFTPB` co-downregulation read against four diseases (LUAD +1.13, LUSC +0.60, COVID-19 −0.47, IPF −1.36 × 10⁻³) |
| [**`05_spatial_annotation_and_niche.ipynb`**](tutorials/05_spatial_annotation_and_niche.ipynb) | **Fig. 5a, 5b** | `lingocell-spatial` | 10x Visium HD kidney (145,368 cells) and normal colon (73,758 cells) | Reference-free annotation resolves **20 cell classes** in kidney and **27** in normal colon, supported by nephron marker genes; colon fibroblasts (3,075 cells) separate in the niche embedding (silhouette 0.302 vs. 0.052 in the identity embedding) and niche PC1 follows the neighbour contractile–matrix axis after 1:1 composition matching (**r = 0.918, partial r = 0.921**; 353 pairs) |
| [**`06_spatial_virtual_perturbation.ipynb`**](tutorials/06_spatial_virtual_perturbation.ipynb) | **Fig. 6a, 6b, 6e–i** | `lingocell-spatial` | CRC section P5, Visium HD (de Oliveira *et al.*, GSE280318; 149,041 cells) | Reference-free annotation with canonical markers (27,954 tumor cells); the 17 functional niches on the niche embedding; spatial in silico perturbation with the reference environments, observers and fibroblast donors of the manuscript: donor influence reproduces the published values (r > 0.9999), all 33 program genes correlate with influence in the expected direction (median ρ = +0.317, +0.158 and −0.240 for the T-cell, macrophage and tumor-cell programs), and bidirectional program editing shifts all three observers as published (adjusted P, down / up: T cells 3.0 × 10⁻⁴ / 1.0 × 10⁻⁵; macrophages 8.8 × 10⁻⁵⁹ / 4.8 × 10⁻³⁷; tumor cells < 10⁻⁸⁴) |

Lightweight Python CLI examples on small bundled demonstration files (`examples/data/`) are also available in [`examples/`](examples/).

---

## Installation

LingoCell requires Python 3.10+ and PyTorch 2.1+. A CUDA-capable GPU is recommended for whole-section spatial inference and perturbation scans; all APIs also run on CPU.

```bash
git clone https://github.com/y-itao/Lingocell.git
cd Lingocell

conda create -n lingocell python=3.10 -y
conda activate lingocell

# 1. Install PyTorch matching your CUDA / platform (https://pytorch.org/get-started/locally/)
pip install torch

# 2. Install LingoCell with analysis & Google Drive download extras
pip install -e ".[analysis,download]"
```

Exact validated package versions are listed in [`requirements.txt`](requirements.txt). Optional H&E tile feature extraction from raw whole-slide images requires `pip install -e ".[image]"` together with [MUSK](https://github.com/lilab-stanford/MUSK).

---

## Downloading Weights & Public Tutorial Datasets (Google Drive)

To keep the git repository lightweight, pretrained model archives (1.6 GB total) and standardized public tutorial `.h5ad` files (3.3 GB total) are hosted in the public **[LingoCell Google Drive folder](https://drive.google.com/drive/folders/1Itu8ISP5why5iJ-7bTODcjHoY2ommVpR?usp=drive_link)**.

### Option 1 — Automatic download & SHA-256 verification

Download and verify the pretrained weight bundles into `checkpoints/` and the tutorial datasets into `tutorials/data/`:

```bash
python scripts/download_assets.py --weights all --data all --verify
```

The notebooks also fetch a missing bundle or dataset on first use.

### Option 2 — Direct Google Drive links

#### Pretrained Weights (extract into `checkpoints/`)

| Bundle | Archive | Size | SHA-256 (prefix) | Google Drive |
| :--- | :--- | :---: | :---: | :--- |
| `lingocell-sc` | `lingocell-sc.tar.gz` | 578 MB | `c799b03de05a` | [Download](https://drive.google.com/file/d/1d7cn0419lhuEqTJRMBPmFvbodmQuNy5H/view?usp=sharing) |
| `lingocell-description` | `lingocell-description.tar.gz` | 842 MB | `f01652ee592b` | [Download](https://drive.google.com/file/d/19hVokN10nMNRZmE0AmlhK5RsPvLzFW0v/view?usp=sharing) |
| `lingocell-spatial` | `lingocell-spatial.tar.gz` | 191 MB | `bdeaa322caf8` | [Download](https://drive.google.com/file/d/1ZQoKfnVh2WutCQffqnBA1qyJvsTm9RBz/view?usp=sharing) |

```bash
tar -xzf lingocell-sc.tar.gz -C checkpoints/
(cd checkpoints && sha256sum -c SHA256SUMS)   # optional file-level verification
```

#### Public Tutorial Datasets (place in `tutorials/data/`)

All tutorial `.h5ad` files are standardized public datasets containing only expression matrices, public metadata, spatial centroids (`obsm["spatial"]` in µm), and pre-extracted fp16 MUSK H&E tile features (`obsm["image_features"]` for Visium HD sections). Download them from the `tutorial_data/` subfolder of the **[LingoCell Google Drive folder](https://drive.google.com/drive/folders/1Itu8ISP5why5iJ-7bTODcjHoY2ommVpR?usp=drive_link)** and place them in `tutorials/data/`:

| File | Size | Public Source | Used In |
| :--- | :---: | :--- | :---: |
| `pbmc10k.h5ad` | 15 MB | 10x Genomics / `scvi-tools` | Tutorial 01 |
| `pancreas.h5ad` | 122 MB | `scIB` Cross-Platform Pancreas (8 batches) | Tutorials 01, 02 |
| `macparland_liver.h5ad` | 27 MB | MacParland *et al.* (GSE115469) | Tutorial 03 |
| `gse171524_lung.h5ad` | 33 MB | Melms *et al.* (GSE171524) | Tutorial 04 |
| `hlca_healthy_am.h5ad` | 2.2 MB | 48 healthy alveolar macrophages (Human Lung Cell Atlas / CZ CELLxGENE) | Tutorial 04 |
| `luca_luad_epithelial.h5ad` | 2.5 MB | 200 lung adenocarcinoma epithelial cells of the Lung Cancer Atlas (CZ CELLxGENE) | Tutorial 04 |
| `visiumhd_kidney.h5ad` | 1.2 GB | 10x Genomics Public Visium HD | Tutorial 05 |
| `visiumhd_normal_colon.h5ad` | 639 MB | 10x Genomics / GSE280318 | Tutorial 05 |
| `visiumhd_crc_p5.h5ad` | 1.4 GB | de Oliveira *et al.* (GSE280318) | Tutorial 06 |

---

## Quick Start

### 1. Single-Cell Embeddings, Zero-Shot Annotation & Semantic Perturbation

```python
import anndata as ad
import lingocell as lc
from lingocell import tl

model = lc.LingoCell.from_pretrained("checkpoints/lingocell-sc")
adata = ad.read_h5ad("examples/data/demo_cells.h5ad")

# Identity embeddings: (n_cells, 512), L2-normalized, aligned with text
z = model.embed(adata, batch_size=128)
adata.obsm["X_lingocell"] = z

# Classifier-free zero-shot annotation from candidate cell types
labels = adata.obs["cell_type"].astype(str)
tissue = tl.annotate.dominant_tissue(labels, adata.obs["tissue_general"].astype(str))
ann = tl.annotate.annotate_zero_shot(model, z, sorted(labels.unique()), tissue=tissue)

# Free-text disease direction & single-gene virtual perturbation
ref, tgt = tl.query.disease_prompts("natural killer cell", "blood", "COVID-19")
direction = tl.query.semantic_direction(model, tgt, ref)
scores = tl.query.query_score(z, direction)

cells = (labels == "natural killer cell").to_numpy().nonzero()[0]
scan = tl.perturb.scan_genes(model, model.tokenize(adata, obs_indices=cells), doses=(5, 10), min_fraction=0.5)
matrix = tl.perturb.dose_response_matrix(scan, direction, min_fraction=0.5)
```

### 2. Natural-Language Cell Descriptions

```python
describer = lc.LingoCellDescriber.from_pretrained("checkpoints/lingocell-description")
print(describer.describe(adata, obs_indices=[0])[0])
```

### 3. Spatial Annotation, Niche Analysis & Spatial Virtual Perturbation

```python
sp = lc.LingoCellSpatial.from_pretrained("checkpoints/lingocell-spatial")
section = ad.read_h5ad("examples/data/demo_visiumhd_colon.h5ad")

# Jointly compute identity and identity-conditioned niche embeddings
emb = sp.embed(section, spatial_key="spatial", half_precision=True)

# Reference-free annotation against curated organ prototypes + continuous malignancy similarity
ann = tl.spatial_annotate.annotate_spatial(
    sp, emb.identity, tissue="colon", total_counts=section.obs["total_counts"].to_numpy()
)

# Stratify local microenvironments within a single cell type
fibs = (ann["passes_qc"] & (ann["lineage"] == "Fibroblast")).to_numpy()
niche_groups = tl.niche.stratify_niche(emb.niche[fibs], n_groups=2)
```

For full documentation of every API function and mathematical quantity, see [`docs/usage.md`](docs/usage.md).

---

## Command-Line Interface

```bash
lingocell-embed         --input cells.h5ad   --checkpoint checkpoints/lingocell-sc          --output cells_lingocell.h5ad
lingocell-describe      --input cells.h5ad   --checkpoint checkpoints/lingocell-description --output descriptions.tsv --max-cells 100
lingocell-embed-spatial --input section.h5ad --checkpoint checkpoints/lingocell-spatial     --output section_lingocell.h5ad --half-precision
```

---

## Repository Structure

```text
Lingocell/
├── lingocell/                Core inference package and downstream analysis toolkit
│   ├── model.py              LingoCell (expression + text encoders)
│   ├── describer.py          LingoCellDescriber (expression-conditioned language decoder & gene attention)
│   ├── spatial_model.py      LingoCellSpatial (identity + identity-conditioned niche embeddings)
│   ├── hub.py                Google Drive asset registry & integrity verification helpers
│   ├── nn/                   Inference network modules
│   ├── spatial/              Spatial k-NN graph & optional MUSK H&E feature extractor
│   ├── tl/                   Downstream tools (annotate, cluster, describe, query, perturb,
│   │                         spatial_annotate, niche, spatial_perturb, programs)
│   ├── assets/               Cell Ontology definitions, organ cell-type lists, technical gene lists
│   ├── pl.py                 Publication plotting helpers
│   └── cli.py                CLI entry points
├── tutorials/                Six executed Jupyter Notebook tutorials reproducing Fig. 2–6
│   ├── data/                 Public tutorial datasets (downloaded separately)
│   └── reference/            Published values and cell lists read by the tutorials
├── examples/                 Lightweight Python scripts & tiny bundled demo files
├── scripts/                  Asset download helper (scripts/download_assets.py)
├── checkpoints/              Pretrained model bundles (downloaded separately) & SHA256SUMS
├── docs/                     Usage guide (usage.md) and model cards (model_cards.md)
└── tests/                    Unit tests and pretrained model regression tests (`pytest tests`)
```

---

## Citation

If you use LingoCell in your research, please cite:

```bibtex
@article{yang2026lingocell,
  title   = {LingoCell interprets gene perturbations through natural language and tissue niches},
  author  = {Yang, Yitao and Xu, Wanzhe and Zhang, Zhenhua and Cui, Yang and Yu, Xin and Gu, Wenchao and Wang, Junjian and Nakai, Kenta},
  year    = {2026},
  url     = {https://github.com/y-itao/Lingocell}
}
```

---

## License & Acknowledgements

This code is released under the [MIT License](LICENSE). LingoCell builds upon open-source contributions from [scGPT](https://github.com/bowang-lab/scGPT), [PubMedBERT](https://huggingface.co/microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext), [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0), and [MUSK](https://github.com/lilab-stanford/MUSK), and utilizes public single-cell and spatial datasets from [CZ CELLxGENE Discover](https://cellxgene.cziscience.com/), 10x Genomics, and GEO. See [`NOTICE`](NOTICE) for full third-party license details.
