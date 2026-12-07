"""Asset registry and download helpers for LingoCell checkpoints and tutorial datasets.

Model weight bundles and standardized public tutorial ``.h5ad`` datasets are hosted on
Google Drive to keep the git repository lightweight.
"""
from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Dict, Optional

from .io import PathLike, sha256_of

#: Registry of pretrained model bundles hosted on Google Drive.
WEIGHT_BUNDLES: Dict[str, Dict[str, str]] = {
    "lingocell-sc": {
        "archive": "lingocell-sc.tar.gz",
        "subdir": "lingocell-sc",
        "gdrive_id": "1d7cn0419lhuEqTJRMBPmFvbodmQuNy5H",
        "sha256": "c799b03de05ab42634ec6ab5895162586f2f9066b30c9e9d6308fe325b80e6c0",
        "description": "Single-cell expression-language alignment model (Fig. 2 & Fig. 4)",
    },
    "lingocell-description": {
        "archive": "lingocell-description.tar.gz",
        "subdir": "lingocell-description",
        "gdrive_id": "19hVokN10nMNRZmE0AmlhK5RsPvLzFW0v",
        "sha256": "f01652ee592b4c7e53bb4be4db4a05de94294a1edab9405e61163f31ddae3ad4",
        "description": "Expression-conditioned natural-language cell description model (Fig. 3)",
    },
    "lingocell-spatial": {
        "archive": "lingocell-spatial.tar.gz",
        "subdir": "lingocell-spatial",
        "gdrive_id": "1ZQoKfnVh2WutCQffqnBA1qyJvsTm9RBz",
        "sha256": "bdeaa322caf86802acfd1a43969f57821d775ee71e879ccd657fbfe9d52d512a",
        "description": "Spatially adapted tissue identity and niche foundation model (Fig. 5 & Fig. 6)",
    },
}

#: Registry of standardized public tutorial datasets hosted on Google Drive.
TUTORIAL_DATASETS: Dict[str, Dict[str, str]] = {
    "pbmc10k": {
        "file": "pbmc10k.h5ad",
        "gdrive_id": "1jYGeufTbBuylWLOU6lWjfFoBfdKOLnhi",
        "sha256": "5a070a86efcb765a01bfe5b2c0ee70973ef95869219655d1e90477ceab208cc8",
        "description": "Public 10x PBMC10K single-cell benchmark (11,989 cells; Notebook 01)",
    },
    "pancreas": {
        "file": "pancreas.h5ad",
        "gdrive_id": "17leKe0VqSo0WAB_YkeAoPSS9lxtK9bAy",
        "sha256": "52ed38de9e96db2439fc4c9721c714ed6fef909b8d0e60d61660a642420679b5",
        "description": "Public cross-platform Pancreas scIB benchmark (15,737 cells, 8 batches; Notebooks 01-02)",
    },
    "macparland_liver": {
        "file": "macparland_liver.h5ad",
        "gdrive_id": "1-yJ1gyEn7_qhCMNZUDXVS5_jf4V8mamS",
        "sha256": "fdb3099ff5f2676c8c2565b9adc97304f17323d349ad0c3a6225c6a6618684ee",
        "description": "Public MacParland et al. human liver atlas (GSE115469, 8,444 cells; Notebook 03)",
    },
    "gse171524_lung": {
        "file": "gse171524_lung.h5ad",
        "gdrive_id": "1W123B0j55Cx1-dmtuguSr9PGQrNTfo2_",
        "sha256": "f2fa70afb849d3756392bacbd4d3b602cfc6183d197597cb8a69418c8e87c559",
        "description": "Public Melms et al. lung single-nucleus atlas (GSE171524, 15,947 cells; Notebook 04)",
    },
    "hlca_healthy_am": {
        "file": "hlca_healthy_am.h5ad",
        "gdrive_id": "1FFeV_B4mTlsQ5z_ayIftQkJ00MPLuTHD",
        "sha256": "5badfa3be9a6cec7b278a0186c466f0fe957d45ab88005e1c92ab5b195574010",
        "description": "Public HLCA healthy alveolar macrophages subset (48 cells; Notebook 04)",
    },
    "luca_luad_epithelial": {
        "file": "luca_luad_epithelial.h5ad",
        "gdrive_id": "1jXm0MxVYg410zoTwiT1P5RrHlDYW9YIX",
        "sha256": "0e721842ec4d25f43fd3b4948be8be513f9dd42de6a04a321625c8291d9e9780",
        "description": "Public LuCA lung adenocarcinoma epithelial cells subset (200 cells; Notebook 04)",
    },
    "visiumhd_kidney": {
        "file": "visiumhd_kidney.h5ad",
        "gdrive_id": "1nnOAScAnzah4VvrlaOzizYGgYwGdx4Wt",
        "sha256": "179bcebb402ac1af7a3cc2c39964362bbc584354ec4500e7a64c55d594b52f26",
        "description": "Public 10x Visium HD human kidney section (145,368 cells; Notebook 05)",
    },
    "visiumhd_normal_colon": {
        "file": "visiumhd_normal_colon.h5ad",
        "gdrive_id": "1tIMyiqpoYDM368NRrqf4y99u8iJDrnZI",
        "sha256": "0f8114f84bfa4a4e12888bb2498c6b4116bacafbe6163b1cf0bdeb225a586d1b",
        "description": "Public 10x Visium HD normal colon section (73,758 cells; Notebook 05)",
    },
    "visiumhd_crc_p5": {
        "file": "visiumhd_crc_p5.h5ad",
        "gdrive_id": "1E1M0yTy_KQbsIJ7w1i5DbirhFT2vNwp2",
        "sha256": "cfb39b1f9c899f5e24c6a4ba08e890cb8dc4b2fdc690a074c072342db5fcae4c",
        "description": "Public de Oliveira et al. CRC Visium HD P5 section (GSE280318, 149,041 cells; Notebook 06)",
    },
}


def _gdrive_download(file_id: str, output_path: Path) -> Path:
    if not file_id:
        raise RuntimeError(
            f"Automated download ID is not set for '{output_path.name}'. "
            "Please download the file from the LingoCell Google Drive folder (see README.md) and place it at "
            f"{output_path}."
        )
    try:
        import gdown
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Automatic Google Drive download requires `gdown` (`pip install gdown`).") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, str(output_path), quiet=False)
    return output_path


def ensure_checkpoint(variant: str, checkpoints_dir: PathLike = "checkpoints", verify: bool = False) -> Path:
    """Return the local directory of a model bundle, downloading from Google Drive if needed."""
    if variant not in WEIGHT_BUNDLES:
        raise KeyError(f"Unknown variant '{variant}'. Choose from: {sorted(WEIGHT_BUNDLES)}")
    meta = WEIGHT_BUNDLES[variant]
    root = Path(checkpoints_dir).expanduser()
    target_dir = root / meta["subdir"]
    if (target_dir / "config.json").is_file():
        return target_dir
    archive = root / meta["archive"]
    if not archive.is_file():
        _gdrive_download(meta["gdrive_id"], archive)
    if verify and meta["sha256"]:
        actual = sha256_of(archive)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {archive}: expected {meta['sha256']}, got {actual}")
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=root)
    return target_dir


def ensure_dataset(name: str, data_dir: PathLike = "tutorials/data", verify: bool = False) -> Path:
    """Return the local path of a public tutorial ``.h5ad``, downloading from Google Drive if needed."""
    if name not in TUTORIAL_DATASETS:
        raise KeyError(f"Unknown tutorial dataset '{name}'. Choose from: {sorted(TUTORIAL_DATASETS)}")
    meta = TUTORIAL_DATASETS[name]
    target = Path(data_dir).expanduser() / meta["file"]
    if target.is_file():
        return target
    _gdrive_download(meta["gdrive_id"], target)
    if verify and meta["sha256"]:
        actual = sha256_of(target)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {target}: expected {meta['sha256']}, got {actual}")
    return target
