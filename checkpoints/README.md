# Pretrained Model Weights

Pretrained LingoCell weights are distributed externally via **Google Drive** as three modular `safetensors` archives (~1.6 GB compressed; ~1.74 GB unpacked) to keep the git history lightweight.

## Directory Layout

Download and extract the archives into `checkpoints/` (or run `python scripts/download_assets.py --weights all`):

```text
checkpoints/
├── SHA256SUMS
├── lingocell-sc/                      # ~624 MB — Single-cell alignment & perturbation (Fig. 2, Fig. 4)
│   ├── config.json
│   ├── vocab.json
│   ├── cell_types.json                # 785 cell-type prototypes
│   ├── expression_encoder.safetensors
│   ├── text_encoder.safetensors
│   ├── prototypes.safetensors
│   └── text_tokenizer/
├── lingocell-description/             # ~912 MB — Cell description generation (Fig. 3)
│   ├── config.json
│   ├── vocab.json
│   ├── expression_encoder.safetensors
│   ├── caption_decoder.safetensors    # Cross-attention + adapter (base TinyLlama auto-fetched from HF)
│   └── decoder_tokenizer/
└── lingocell-spatial/                 # ~208 MB — Spatial annotation, niches & spatial perturbation (Fig. 5, Fig. 6)
    ├── config.json
    ├── vocab.json
    ├── cell_types.json                # 786 spatial prototypes
    ├── expression_encoder.safetensors
    ├── spatial_modules.safetensors
    └── prototypes.safetensors
```

## Download Links (Google Drive)

All three archives are hosted in the public [LingoCell Google Drive folder](https://drive.google.com/drive/folders/1Itu8ISP5why5iJ-7bTODcjHoY2ommVpR?usp=drive_link):

| Bundle | Archive | Compressed Size | SHA-256 (first 12) | Direct Google Drive Link |
| :--- | :--- | :---: | :---: | :--- |
| `lingocell-sc` | `lingocell-sc.tar.gz` | 578 MB | `c799b03de05a` | [Download](https://drive.google.com/file/d/1d7cn0419lhuEqTJRMBPmFvbodmQuNy5H/view?usp=sharing) |
| `lingocell-description` | `lingocell-description.tar.gz` | 842 MB | `f01652ee592b` | [Download](https://drive.google.com/file/d/19hVokN10nMNRZmE0AmlhK5RsPvLzFW0v/view?usp=sharing) |
| `lingocell-spatial` | `lingocell-spatial.tar.gz` | 191 MB | `bdeaa322caf8` | [Download](https://drive.google.com/file/d/1ZQoKfnVh2WutCQffqnBA1qyJvsTm9RBz/view?usp=sharing) |

## Integrity Verification

```bash
cd checkpoints && sha256sum -c SHA256SUMS
```

Each bundle is a self-contained unit corresponding to a distinct modeling stage (see [docs/model_cards.md](../docs/model_cards.md)). Do not mix expression encoders across bundles.
