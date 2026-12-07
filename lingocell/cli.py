"""Command-line entry points.

``lingocell-embed``          identity embeddings for an ``.h5ad`` file (``lingocell-sc`` weights)
``lingocell-describe``       natural-language descriptions for the cells of an ``.h5ad`` file (``lingocell-description`` weights)
``lingocell-embed-spatial``  identity and niche embeddings for a spatial ``.h5ad`` file (``lingocell-spatial`` weights)
"""
from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="input .h5ad file (cells x genes)")
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory containing config.json")
    parser.add_argument("--output", required=True, help="output file")
    parser.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gene-key", default=None, help="column of .var with HGNC symbols ('index' for var_names)")
    parser.add_argument("--layer", default=None, help="layer holding the expression matrix (default: .X)")
    parser.add_argument("--input-type", default="auto", choices=["auto", "counts", "log1p"])


def _write(adata, arrays: dict, output: str) -> None:
    if output.endswith(".h5ad"):
        for key, value in arrays.items():
            adata.obsm[key] = value
        adata.write_h5ad(output, compression="gzip")
    elif output.endswith(".npz"):
        np.savez_compressed(output, obs_names=np.asarray(adata.obs_names.astype(str)), **arrays)
    else:
        raise SystemExit("--output must end with .h5ad or .npz")


def embed_main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compute LingoCell identity embeddings.")
    _common(parser)
    parser.add_argument("--amp", action="store_true", help="mixed precision on CUDA (faster, slightly less precise)")
    parser.add_argument("--mask-ratio", type=float, default=0.0,
                        help="fraction of expressed genes whose level is hidden from the encoder (manuscript benchmarks: 0.4)")
    parser.add_argument("--shared-rng", action="store_true",
                        help="one random stream for the whole file instead of one per cell (manuscript benchmarks)")
    args = parser.parse_args(argv)
    import anndata as ad

    from .model import LingoCell

    model = LingoCell.from_pretrained(args.checkpoint, device=args.device)
    adata = ad.read_h5ad(args.input)
    embedding = model.embed(adata, batch_size=args.batch_size, gene_key=args.gene_key, layer=args.layer,
                            input_type=args.input_type, mask_ratio=args.mask_ratio, shared_rng=args.shared_rng,
                            amp=args.amp, progress=True)
    _write(adata, {"X_lingocell": embedding}, args.output)
    print(f"wrote {embedding.shape[0]} x {embedding.shape[1]} identity embeddings to {args.output}")


def describe_main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate natural-language descriptions of cells.")
    _common(parser)
    parser.add_argument("--max-cells", type=int, default=0, help="describe only the first N cells (0 = all)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--sample", action="store_true", help="sample instead of greedy decoding")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--decoder-base", default=None, help="local copy of the base language model weights")
    args = parser.parse_args(argv)
    import anndata as ad
    import pandas as pd

    from .describer import LingoCellDescriber

    model = LingoCellDescriber.from_pretrained(args.checkpoint, device=args.device)
    model.load_decoder(args.decoder_base)
    adata = ad.read_h5ad(args.input)
    index = None if args.max_cells <= 0 else list(range(min(args.max_cells, adata.n_obs)))
    texts = model.describe(adata, obs_indices=index, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                           do_sample=args.sample, repetition_penalty=args.repetition_penalty, seed=args.seed,
                           gene_key=args.gene_key, layer=args.layer,
                           input_type=args.input_type, progress=True)
    names = adata.obs_names.astype(str)[: len(texts)] if index is not None else adata.obs_names.astype(str)
    pd.DataFrame({"cell": names, "description": texts}).to_csv(args.output, sep="\t", index=False)
    print(f"wrote {len(texts)} descriptions to {args.output}")


def embed_spatial_main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compute LingoCell identity and niche embeddings for one section.")
    _common(parser)
    parser.add_argument("--spatial-key", default="spatial", help="key of .obsm with cell centroids")
    parser.add_argument("--microns-per-unit", type=float, default=1.0, help="factor converting coordinates to micrometres")
    parser.add_argument("--image-key", default="image_features", help="key of .obsm with (n, 4, 1024) H&E features")
    parser.add_argument("--half-precision", action="store_true",
                        help="mixed precision with a half-precision neighbour bank (numerical path of the manuscript)")
    args = parser.parse_args(argv)
    import anndata as ad

    from .spatial_model import LingoCellSpatial

    model = LingoCellSpatial.from_pretrained(args.checkpoint, device=args.device)
    adata = ad.read_h5ad(args.input)
    out = model.embed(adata, spatial_key=args.spatial_key, microns_per_unit=args.microns_per_unit,
                      image_key=args.image_key, batch_size=args.batch_size, gene_key=args.gene_key,
                      layer=args.layer, input_type=args.input_type, half_precision=args.half_precision, progress=True)
    _write(adata, {"X_lingocell_identity": out.identity, "X_lingocell_niche": out.niche}, args.output)
    print(f"wrote identity and niche embeddings of {out.identity.shape[0]} cells to {args.output}")
