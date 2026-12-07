#!/usr/bin/env python3
"""Download LingoCell pretrained weights and public tutorial datasets from Google Drive."""
from __future__ import annotations

import argparse
from pathlib import Path

from lingocell.hub import TUTORIAL_DATASETS, WEIGHT_BUNDLES, ensure_checkpoint, ensure_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LingoCell weights and tutorial datasets.")
    parser.add_argument(
        "--weights",
        nargs="*",
        default=[],
        help=f"Weight bundles to download ('all' or any of: {', '.join(WEIGHT_BUNDLES)})",
    )
    parser.add_argument(
        "--data",
        nargs="*",
        default=[],
        help=(
            f"Tutorial datasets to download ('all' or any of: {', '.join(TUTORIAL_DATASETS)}). "
            "If automated file IDs are not registered in lingocell/hub.py, download from the Google Drive tutorial_data/ folder."
        ),
    )
    parser.add_argument("--all", action="store_true", help="Download all weights and all tutorial datasets.")
    parser.add_argument("--checkpoints-dir", default="checkpoints", help="Target directory for checkpoints.")
    parser.add_argument("--data-dir", default="tutorials/data", help="Target directory for tutorial .h5ad files.")
    parser.add_argument("--verify", action="store_true", help="Verify SHA-256 checksums after download.")
    args = parser.parse_args()

    weights = list(WEIGHT_BUNDLES) if (args.all or "all" in args.weights) else args.weights
    datasets = list(TUTORIAL_DATASETS) if (args.all or "all" in args.data) else args.data
    if not weights and not datasets:
        parser.print_help()
        return

    for w in weights:
        p = ensure_checkpoint(w, checkpoints_dir=Path(args.checkpoints_dir), verify=args.verify)
        print(f"[ready] weight bundle '{w}' -> {p}")
    for d in datasets:
        p = ensure_dataset(d, data_dir=Path(args.data_dir), verify=args.verify)
        print(f"[ready] tutorial dataset '{d}' -> {p}")


if __name__ == "__main__":
    main()
