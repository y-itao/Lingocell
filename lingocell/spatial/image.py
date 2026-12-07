"""H&E image features for the spatial model.

Tissue morphology around each cell is summarised by an image patch centred on the cell. The patch
is resampled to 768 x 768 pixels and divided into 2 x 2 tiles of 384 x 384 pixels; each tile is embedded
by a frozen pathology foundation
model (MUSK, ``musk_large_patch16_384``; Xiang et al., Nature 2025), giving four 1,024-dimensional
feature vectors per cell (ordered top-left, top-right, bottom-left, bottom-right).

This module is a reference implementation of that procedure. It needs the optional dependencies
``timm``, ``torchvision``, ``Pillow`` and the ``musk`` package (https://github.com/lilab-stanford/MUSK),
whose weights are distributed by their authors under their own licence. Image features are optional:
:class:`~lingocell.LingoCellSpatial` substitutes zeros when none are provided.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch

PATCH_SIZE_UM = 128.0
_PATCH_PIXELS = 768  # the 128 um patch is resampled to 768 x 768 and cut into 2 x 2 tiles of 384 x 384
_INCEPTION_MEAN = (0.5, 0.5, 0.5)
_INCEPTION_STD = (0.5, 0.5, 0.5)


def musk_encoder(device: Optional[str] = None, weights: str = "hf_hub:xiangjx/musk",
                 input_size: int = 384) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a callable that embeds a batch of RGB tiles (B, 3, H, W; values in [0, 1]) with MUSK."""
    from timm.models import create_model
    from musk import modeling, utils  # noqa: F401  (registers the architecture with timm)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = create_model("musk_large_patch16_384")
    utils.load_model_and_may_interpolate(weights, model, "model|module", "")
    model = model.to(device=device, dtype=dtype).eval()
    mean = torch.tensor(_INCEPTION_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(_INCEPTION_STD, device=device, dtype=dtype).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode(tiles: torch.Tensor) -> torch.Tensor:
        tiles = tiles.to(device=device, dtype=torch.float32)
        if tuple(tiles.shape[-2:]) != (input_size, input_size):
            tiles = torch.nn.functional.interpolate(tiles, size=(input_size, input_size), mode="bicubic",
                                                    align_corners=False, antialias=True).clamp(0, 1)
        tiles = ((tiles.to(dtype) - mean) / std)
        features = model(image=tiles, with_head=False, out_norm=False, ms_aug=False, return_global=True)[0]
        return features.float()

    return encode


def extract_image_features(image: np.ndarray, centers_px: np.ndarray, microns_per_pixel: float,
                           encoder: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                           patch_size_um: float = PATCH_SIZE_UM, batch_size: int = 64,
                           progress: bool = False) -> np.ndarray:
    """Compute the per-cell image features expected by :class:`~lingocell.LingoCellSpatial`.

    Parameters
    ----------
    image : (H, W, 3) uint8
        RGB H&E image registered to the expression data.
    centers_px : (n_cells, 2)
        Cell centroids as (x, y) pixel coordinates of ``image``.
    microns_per_pixel
        Pixel size of ``image`` in micrometres.
    encoder
        Callable mapping RGB tiles (B, 3, H, W) in [0, 1] to feature vectors; defaults to
        :func:`musk_encoder`.

    Returns
    -------
    (n_cells, 4, feature_dim) float16 array.
    """
    from PIL import Image

    if encoder is None:
        encoder = musk_encoder()
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("image must be an RGB array of shape (H, W, 3)")
    image = image[:, :, :3]
    height, width = image.shape[:2]
    patch_px = max(2, int(round(patch_size_um / float(microns_per_pixel))))
    half = patch_px // 2
    centers = np.asarray(centers_px, dtype=np.float64)
    n = centers.shape[0]
    features = None
    iterator = range(0, n, batch_size)
    if progress:
        from tqdm.auto import tqdm

        iterator = tqdm(iterator, desc="image features")
    quarter = _PATCH_PIXELS // 2
    for start in iterator:
        tiles = []
        for x, y in centers[start: start + batch_size]:
            cx, cy = int(round(x)), int(round(y))
            x0, y0 = cx - half, cy - half
            patch = np.zeros((patch_px, patch_px, 3), dtype=np.uint8)
            sx0, sy0 = max(x0, 0), max(y0, 0)
            sx1, sy1 = min(x0 + patch_px, width), min(y0 + patch_px, height)
            if sx1 > sx0 and sy1 > sy0:
                patch[sy0 - y0: sy1 - y0, sx0 - x0: sx1 - x0] = image[sy0:sy1, sx0:sx1]
            patch = np.asarray(Image.fromarray(patch).resize((_PATCH_PIXELS, _PATCH_PIXELS)))
            tiles.extend([patch[:quarter, :quarter], patch[:quarter, quarter:],
                          patch[quarter:, :quarter], patch[quarter:, quarter:]])
        batch = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float() / 255.0
        out = encoder(batch).float().cpu().numpy()
        out = out.reshape(-1, 4, out.shape[-1])
        if features is None:
            features = np.zeros((n, 4, out.shape[-1]), dtype=np.float16)
        features[start: start + out.shape[0]] = out.astype(np.float16)
    if features is None:
        features = np.zeros((0, 4, 1024), dtype=np.float16)
    return features
