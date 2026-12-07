# LingoCell Model Cards

LingoCell is distributed as three self-contained, frozen inference bundles corresponding to the three sequential modeling stages described in the manuscript (**Fig. 1**). All weights are packaged in `safetensors` format for inference and downstream analysis only.

## Overview of Model Variants

| Model Bundle | Python Class | Size | Pretraining Stage & Target Distribution | Downstream Capabilities |
| :--- | :--- | :---: | :--- | :--- |
| **`lingocell-sc`** | `lingocell.LingoCell` | ~624 MB | **Stage 1 (Expression–Language Pretraining)**: dissociated single-cell expression Transformer aligned with PubMedBERT text encoder and 785 cell-type prototypes on >11M CELLxGENE cells. | Frozen cell embeddings, Leiden clustering, cross-batch integration, zero-shot text annotation, prototype annotation, free-text semantic queries, single-gene & combinatorial virtual perturbations (**Fig. 2, Fig. 4**). |
| **`lingocell-description`** | `lingocell.LingoCellDescriber` | ~912 MB | **Stage 2 (Expression-Conditioned Language Generation)**: expression encoder paired with a gene-to-LLM adapter and 12 cross-attention layers integrated into TinyLlama-1.1B for de novo cell description generation. | Free-text descriptions of cell identity, tissue origin, disease state and zonation; token-to-gene cross-attention attribution (**Fig. 3**). |
| **`lingocell-spatial`** | `lingocell.LingoCellSpatial` | ~208 MB | **Spatial Stage (Measurement Adaptation & Spatial Self-Supervised Pretraining)**: expression encoder adapted to sparse spatial transcriptomics and coupled with an 8-head identity-conditioned spatial attention module (20 nearest neighbors + 4 MUSK H&E tokens) and 786 spatial prototypes. | Reference-free single-cell-resolution spatial annotation, continuous malignancy scoring, identity-conditioned niche embeddings, spatial virtual perturbation by neighbor replacement & gene-program editing (**Fig. 5, Fig. 6**). |

## Why Three Independent Bundles?

Each bundle is packaged as an independent, self-contained unit for both modality specialization and practical deployment:

1. **Modality and task specialization**: `lingocell-sc` targets dissociated single-cell expression–language alignment and semantic perturbation, `lingocell-description` packages the conditional language generation pipeline for free-text cell descriptions, and `lingocell-spatial` targets single-cell-resolution spatial transcriptomics with neighborhood and histological context.
2. **Self-contained loading**: Each checkpoint bundle packages all components needed for its modality together with its matched vocabulary and metadata. Always load weights from a single bundle via its corresponding Python class.
3. **Lightweight modular downloads**: Users performing only single-cell embedding or spatial niche analyses do not need to download language-decoder parameters. For `lingocell-description`, the public TinyLlama-1.1B base weights are fetched automatically from Hugging Face Hub on first use.

## Architecture Summary

- **Gene Expression Encoder**: 12-layer Transformer (`d_model=512`, 8 heads, `d_ff=512`), encoding up to 1,200 non-zero genes per cell with 51 within-cell ordered expression bins plus a leading `<cls>` token.
- **Text Encoder (`lingocell-sc`)**: PubMedBERT (`microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`, hidden 768) projected to the shared 512-dimensional L2-normalized embedding space.
- **Language Decoder (`lingocell-description`)**: TinyLlama-1.1B (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`, 22 layers, hidden 2048) augmented with cross-attention in its last 12 layers conditioned on gene-level encoder representations.
- **Spatial Module (`lingocell-spatial`)**: 8-head cross-attention queried by the central cell's identity state over its 20 spatially nearest neighbors (within 50 µm) with binned distance encodings and 4 × 1024-d H&E morphology tokens extracted by frozen MUSK (`musk_large_patch16_384`), followed by orthogonal projection against the central cell's identity direction to yield the complementary `niche` embedding.
