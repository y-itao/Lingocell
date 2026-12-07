"""LingoCell: a unified transcriptome model linking cell expression, natural language and tissue context.

This package provides the inference interface of the pretrained LingoCell models:

* :class:`LingoCell` - single-cell model (identity embeddings and text embeddings in one space);
* :class:`LingoCellDescriber` - description model (natural-language descriptions of single cells);
* :class:`LingoCellSpatial` - spatial model (identity and niche embeddings);
* :mod:`lingocell.tl` - downstream analyses (annotation, semantic queries, virtual perturbation, niche
  analysis and spatial virtual perturbation);
* :mod:`lingocell.pl` - plotting helpers.
"""
from ._version import __version__
from .describer import Description, LingoCellDescriber
from .model import LingoCell
from .spatial_model import LingoCellSpatial, SpatialEmbedding
from .tokenizer import GeneVocab
from . import pl, tl  # noqa: E402  (plotting helpers and analysis tools)

__all__ = ["LingoCell", "LingoCellDescriber", "LingoCellSpatial", "SpatialEmbedding", "Description", "GeneVocab",
           "tl", "pl", "__version__"]
