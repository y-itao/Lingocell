"""LingoCell spatial model: identity and niche embeddings for spatial transcriptomics.

Every cell receives two complementary representations:

* the **identity embedding**, computed from the cell's own expression and used for cell
  annotation, and
* the **niche embedding**, obtained by reading the cell's spatial neighbourhood (neighbour
  identities, centre-to-neighbour distances and H&E morphology) with the cell's own identity as
  the query, and used to stratify local environments and for spatial virtual perturbation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from .io import Bundle, PathLike, default_device
from .model import _progress, build_expression_encoder, concatenate_tokens
from .nn.spatial import SpatialEncoder
from .preprocess import ExpressionTokenizer, TokenizedCells
from .spatial.graph import SpatialGraph, spatial_neighbors
from .tokenizer import GeneVocab


@dataclass
class SpatialEmbedding:
    """Output of :meth:`LingoCellSpatial.embed`."""

    identity: np.ndarray  #: (n_cells, 512) L2-normalised identity embeddings
    niche: np.ndarray  #: (n_cells, 512) niche embeddings (orthogonal to the cell's identity)
    states: np.ndarray  #: (n_cells, 512) identity states before L2 normalisation (inputs of the spatial modules)
    graph: SpatialGraph  #: spatial neighbour graph used for the niche embeddings
    neighbor_attention: np.ndarray  #: (n_cells, k) attention on each neighbour slot
    image_attention: np.ndarray  #: (n_cells, 4) attention on the image tokens


class LingoCellSpatial:
    """Frozen LingoCell model for single-cell-resolution spatial transcriptomics (e.g. Visium HD)."""

    def __init__(self, bundle: Bundle, device: Optional[Union[str, torch.device]] = None, verify: bool = False):
        self.bundle = bundle
        self.config = bundle.config
        if self.config.get("variant") != "spatial":
            raise ValueError(
                f"This checkpoint is a '{self.config.get('variant')}' bundle; LingoCellSpatial expects 'lingocell-spatial'.")
        self.device = torch.device(device) if device is not None else default_device()
        self.vocab = GeneVocab.from_file(bundle.path("vocab.json"))
        enc_cfg = self.config["expression_encoder"]
        self.tokenizer = ExpressionTokenizer(self.vocab, max_genes=enc_cfg["max_genes"], n_bins=enc_cfg["n_bins"],
                                             target_sum=enc_cfg["target_sum"])
        self.encoder = build_expression_encoder(bundle, self.vocab, verify).to(self.device).eval().requires_grad_(False)
        sp_cfg = self.config["spatial"]
        self.n_neighbors = int(sp_cfg["n_neighbors"])
        self.max_distance = float(sp_cfg["max_distance_um"])
        spatial = SpatialEncoder(
            d_model=enc_cfg["d_model"], n_heads=sp_cfg["n_heads"], n_neighbors=self.n_neighbors,
            n_image_tokens=sp_cfg["n_image_tokens"], image_feature_dim=sp_cfg["image_feature_dim"],
            distance_bins=sp_cfg["distance_bins"], max_distance=self.max_distance)
        spatial.load_state_dict(bundle.tensors("spatial_modules.safetensors", verify=verify), strict=True)
        self.spatial = spatial.to(self.device).eval().requires_grad_(False)
        self.cell_types: List[str] = bundle.json("cell_types.json")
        prototypes = bundle.tensors("prototypes.safetensors", verify=verify)
        #: Expression-side spatial cell-type prototypes, shape (n_types, 512).
        self.prototypes: Dict[str, np.ndarray] = {"expression": prototypes["expression"].float().numpy()}

    @classmethod
    def from_pretrained(cls, checkpoint_dir: PathLike, device: Optional[Union[str, torch.device]] = None,
                        verify: bool = False) -> "LingoCellSpatial":
        """Load the spatial model from ``checkpoint_dir`` (the directory that contains ``config.json``)."""
        return cls(Bundle(checkpoint_dir), device=device, verify=verify)

    @property
    def embedding_dim(self) -> int:
        return int(self.config["embedding_dim"])

    @property
    def max_level(self) -> int:
        return self.tokenizer.max_level

    # ------------------------------------------------------------------ identity
    @torch.no_grad()
    def encode_tokens(self, gene_ids, values, normalize: bool = False, amp: bool = False,
                      reference_attention: Optional[bool] = None) -> torch.Tensor:
        """Identity representation of tokenized cells.

        With ``normalize=False`` (default) the *identity state* consumed by the spatial modules is
        returned; ``normalize=True`` gives the L2-normalised identity embedding used for annotation.
        ``amp`` evaluates the encoder with automatic mixed precision on CUDA devices.
        ``reference_attention`` overrides ``self.encoder.reference_attention`` for this call.
        """
        gene_ids = torch.as_tensor(gene_ids, dtype=torch.long, device=self.device)
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        previous = self.encoder.reference_attention
        if reference_attention is not None:
            self.encoder.reference_attention = bool(reference_attention)
        try:
            if amp and self.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    cls = self.encoder(gene_ids, values)["cls"]
                cls = cls.float()
            else:
                cls = self.encoder(gene_ids, values)["cls"]
        finally:
            self.encoder.reference_attention = previous
        return self.encoder.identity(cls, normalize=normalize)

    def tokenize(self, adata, obs_indices: Optional[Sequence[int]] = None, gene_key: Optional[str] = None,
                 layer: Optional[str] = None, input_type: str = "auto",
                 rng: Optional[np.random.Generator] = None) -> TokenizedCells:
        """Tokenize cells of ``adata`` (all cells, or ``obs_indices``) into encoder inputs.

        Cells with more expressed genes than fit into the input are represented by a random subset of
        their genes, drawn from a per-cell generator or, if given, from ``rng`` in the order of the cells.
        """
        return concatenate_tokens([tokens for _, tokens in self.tokenizer.iter_adata(
            adata, batch_size=1024, gene_key=gene_key, layer=layer, input_type=input_type, obs_indices=obs_indices,
            rng=rng)])

    def identity_states(self, adata, batch_size: int = 64, obs_indices: Optional[Sequence[int]] = None,
                        gene_key: Optional[str] = None, layer: Optional[str] = None, input_type: str = "auto",
                        shared_rng: bool = False, seed: Optional[int] = None, amp: bool = False,
                        reference_attention: Optional[bool] = None, progress: bool = False) -> np.ndarray:
        """Identity states (before L2 normalisation) of the cells of ``adata``; (n_cells, 512).

        ``shared_rng`` draws the random gene subsets of cells with more than 1,200 expressed genes from
        one random stream for the whole call (seeded with ``seed``, by default the tokenizer seed)
        instead of from an independent stream per cell. ``amp`` and ``reference_attention`` are passed to
        :meth:`encode_tokens`.
        """
        n = adata.n_obs if obs_indices is None else len(obs_indices)
        out = np.empty((n, self.embedding_dim), dtype=np.float32)
        rng = np.random.default_rng(self.tokenizer.seed if seed is None else int(seed)) if shared_rng else None
        iterator = self.tokenizer.iter_adata(adata, batch_size=batch_size, gene_key=gene_key, layer=layer,
                                             input_type=input_type, obs_indices=obs_indices, rng=rng)
        cursor = 0
        for _, tokens in _progress(iterator, progress, total=(n + batch_size - 1) // batch_size, desc="identity"):
            h = self.encode_tokens(tokens.gene_ids, tokens.values, amp=amp, reference_attention=reference_attention)
            out[cursor: cursor + h.shape[0]] = h.float().cpu().numpy()
            cursor += h.shape[0]
        return out

    # ------------------------------------------------------------------ niche
    @torch.no_grad()
    def niche_from_inputs(self, center: torch.Tensor, neighbors: torch.Tensor, distances: torch.Tensor,
                          neighbor_mask: torch.Tensor, image_features: Optional[torch.Tensor] = None,
                          amp: bool = False
                          ) -> Dict[str, torch.Tensor]:
        """Low-level niche computation from explicit neighbourhood tensors.

        Parameters
        ----------
        center : (batch, 512) identity states of the centre cells
        neighbors : (batch, k, 512) identity states placed in the neighbour slots
        distances : (batch, k) centre-to-neighbour distances (µm)
        neighbor_mask : (batch, k) bool, ``True`` for occupied slots
        image_features : (batch, 4, feature_dim), optional
        amp : evaluate the spatial modules with automatic mixed precision on CUDA devices

        Returns a dict with ``niche`` (batch, 512), ``context`` (batch, 512) and ``attention``
        (batch, k + 4). This entry point allows neighbour states to be replaced or edited, which is
        the basis of spatial virtual perturbation.
        """
        center = torch.as_tensor(center, dtype=torch.float32, device=self.device)
        neighbors = torch.as_tensor(neighbors, dtype=torch.float32, device=self.device)
        distances = torch.as_tensor(distances, dtype=torch.float32, device=self.device)
        neighbor_mask = torch.as_tensor(neighbor_mask, dtype=torch.bool, device=self.device)
        neighbors = neighbors * neighbor_mask.unsqueeze(-1)
        if image_features is not None:
            image_features = torch.as_tensor(image_features, device=self.device).float()
        if amp and self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = self.spatial(center, neighbors, distances, neighbor_mask, image_features)
            return {k: v.float() for k, v in out.items()}
        return self.spatial(center, neighbors, distances, neighbor_mask, image_features)

    def gather_neighborhood(self, states: np.ndarray, graph: SpatialGraph, rows: np.ndarray,
                            neighbor_states: Optional[np.ndarray] = None):
        """Collect the neighbourhood tensors of ``rows`` from ``states`` and ``graph`` (numpy).

        The neighbour slots are filled from ``neighbor_states`` if given, otherwise from ``states``.
        """
        index = graph.indices[rows]
        mask = graph.mask[rows]
        bank = states if neighbor_states is None else neighbor_states
        neighbors = bank[np.clip(index, 0, None)] * mask[..., None]
        return states[rows], neighbors, graph.distances[rows], mask

    def compute_niche(self, states: np.ndarray, graph: SpatialGraph, image_features: Optional[np.ndarray] = None,
                      rows: Optional[Sequence[int]] = None, batch_size: int = 4096,
                      neighbor_states: Optional[np.ndarray] = None, amp: bool = False,
                      progress: bool = False) -> Dict[str, np.ndarray]:
        """Niche embeddings for ``rows`` (all cells by default) given identity states and a graph.

        ``neighbor_states`` optionally provides the states read in the neighbour slots (same shape as
        ``states``); ``amp`` evaluates the spatial modules with automatic mixed precision.
        """
        if graph.k != self.n_neighbors:
            raise ValueError(f"the model reads {self.n_neighbors} neighbours per cell, graph has {graph.k}")
        rows = np.arange(states.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
        niche = np.empty((len(rows), self.embedding_dim), dtype=np.float32)
        attention = np.empty((len(rows), graph.k + self.spatial.n_image_tokens), dtype=np.float32)
        starts = range(0, len(rows), batch_size)
        for start in _progress(starts, progress, desc="niche"):
            batch = rows[start: start + batch_size]
            center, neighbors, distances, mask = self.gather_neighborhood(states, graph, batch, neighbor_states)
            images = None if image_features is None else np.asarray(image_features[batch], dtype=np.float32)
            out = self.niche_from_inputs(center, neighbors, distances, mask, images, amp=amp)
            niche[start: start + len(batch)] = out["niche"].float().cpu().numpy()
            attention[start: start + len(batch)] = out["attention"].float().cpu().numpy()
        return {"niche": niche, "attention": attention}

    def embed(self, adata, spatial_key: str = "spatial", microns_per_unit: float = 1.0,
              image_key: Optional[str] = "image_features", image_features: Optional[np.ndarray] = None,
              graph: Optional[SpatialGraph] = None, batch_size: int = 64, gene_key: Optional[str] = None,
              layer: Optional[str] = None, input_type: str = "auto", amp: bool = False,
              half_precision: bool = False, shared_rng: bool = False, seed: Optional[int] = None,
              progress: bool = False) -> SpatialEmbedding:
        """Compute identity and niche embeddings for a tissue section.

        Parameters
        ----------
        adata
            Cells x genes with cell centroids in ``adata.obsm[spatial_key]``. All cells of one section
            should be embedded together, because each cell's niche is read from its neighbours.
        microns_per_unit
            Factor converting the stored coordinates to micrometres (e.g. the pixel size).
        image_key, image_features
            Per-cell H&E features of shape (n_cells, 4, 1024), given directly or stored in
            ``adata.obsm[image_key]`` (see :mod:`lingocell.spatial.image`). Without image features zeros
            are substituted and the niche embedding relies on neighbour expression and distance only.
        graph
            Precomputed :class:`~lingocell.spatial.graph.SpatialGraph`; by default the 20 nearest
            neighbours within 50 µm are used.
        amp
            Compute the identity states with automatic mixed precision on CUDA devices (faster).
        half_precision
            Evaluate identity encoding and spatial attention in FP16 mixed precision on CUDA devices
            for lower memory usage and faster whole-section inference (matching the numerical path of
            the manuscript).
        shared_rng, seed
            See :meth:`identity_states`.
        """
        states = self.identity_states(adata, batch_size=batch_size, gene_key=gene_key, layer=layer,
                                      input_type=input_type, shared_rng=shared_rng, seed=seed,
                                      amp=amp or half_precision,
                                      reference_attention=True if half_precision else None, progress=progress)
        if graph is None:
            coordinates = np.asarray(adata.obsm[spatial_key], dtype=np.float64)[:, :2] * float(microns_per_unit)
            graph = spatial_neighbors(coordinates, k=self.n_neighbors, max_distance=self.max_distance)
        if image_features is None and image_key is not None and image_key in adata.obsm:
            image_features = adata.obsm[image_key]
        if image_features is not None:
            image_features = np.asarray(image_features)
            image_features = image_features.reshape(adata.n_obs, self.spatial.n_image_tokens, -1)
        bank = states.astype(np.float16).astype(np.float32) if half_precision else None
        out = self.compute_niche(states, graph, image_features, neighbor_states=bank, amp=half_precision,
                                 progress=progress)
        identity = F.normalize(torch.from_numpy(states), dim=-1).numpy()
        k = graph.k
        return SpatialEmbedding(identity=identity, niche=out["niche"], states=states, graph=graph,
                                neighbor_attention=out["attention"][:, :k], image_attention=out["attention"][:, k:])
