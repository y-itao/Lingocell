"""Cell annotation in the shared expression-language space.

Two reference types are supported:

* **text references** (zero-shot): every candidate cell type is represented by the mean embedding
  of a few short descriptions containing the type name and a tissue (optionally also its ontology
  definition), and a cell is assigned to the most similar type;
* **prototype references**: the expression-side cell-type prototypes learned during pretraining.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np

_ASSETS = Path(__file__).resolve().parent.parent / "assets"

#: Standard zero-shot cell-type description templates. ``{tissue}`` is the tissue context
#: ("human" if no tissue is specified).
MANUSCRIPT_TEMPLATES = (
    "A {cell_type} cell.",
    "A human {cell_type}.",
    "A {cell_type} from {tissue} tissue.",
    "A human {cell_type} in {tissue}.",
)
DEFAULT_TEMPLATES = MANUSCRIPT_TEMPLATES


@lru_cache(maxsize=1)
def ontology_definitions() -> Dict[str, str]:
    """Bundled Cell Ontology definitions for standard human cell types."""
    with open(_ASSETS / "cell_type_definitions.json", "r", encoding="utf-8") as handle:
        return {k: v for k, v in json.load(handle).items() if v}


def dominant_tissue(cell_types: Sequence[str], tissues: Sequence[str]) -> Dict[str, str]:
    """Most frequent tissue of every cell type in a data set (per-cell labels and tissues)."""
    import pandas as pd

    table = pd.DataFrame({"cell_type": np.asarray(cell_types, dtype=object), "tissue": np.asarray(tissues, dtype=object)})
    return {str(k): str(v.value_counts().index[0]) for k, v in table.groupby("cell_type")["tissue"] if len(v)}


def type_descriptions(cell_type: str, tissue: Optional[str] = None, definition: Optional[str] = None,
                      templates: Sequence[str] = DEFAULT_TEMPLATES) -> List[str]:
    """Render the description templates for one candidate cell type.

    Templates that need a tissue or a definition are skipped if that field is not given.
    """
    out = []
    for template in templates:
        if "{definition}" in template and not definition:
            continue
        if "{tissue}" in template and not tissue:
            continue
        out.append(template.format(cell_type=cell_type, definition=definition, tissue=tissue))
    if not out:
        raise ValueError(f"No template could be rendered for {cell_type!r}")
    return out


def text_references(model, cell_types: Sequence[str], tissue: Union[None, str, Mapping[str, str]] = None,
                    definitions: Optional[Mapping[str, str]] = None, templates: Sequence[str] = DEFAULT_TEMPLATES,
                    default_tissue: Optional[str] = "human", max_length: Optional[int] = 64) -> np.ndarray:
    """Embed candidate cell types as text.

    For each type the rendered descriptions are encoded, averaged and L2-normalised. Every distinct
    description is encoded once, so types that share a name (for example two states annotated with the
    same ontology term) receive identical embeddings.

    Parameters
    ----------
    model
        :class:`~lingocell.LingoCell` (provides ``encode_text``).
    cell_types
        Candidate type names.
    tissue
        Tissue context: one value for all types, or a mapping from type name to tissue (for example
        :func:`dominant_tissue` of the data set). Types without a tissue use ``default_tissue``; with
        ``default_tissue=None`` their tissue templates are skipped.
    definitions
        Optional mapping from type name to a definition fragment for templates with a ``{definition}``
        placeholder (e.g. :func:`ontology_definitions`).
    max_length
        Maximum number of text tokens (``None``: the limit of the text encoder).

    Returns
    -------
    (n_types, 512) array of type embeddings.
    """
    definitions = definitions or {}
    texts, owner = [], []
    for index, cell_type in enumerate(cell_types):
        t = tissue if isinstance(tissue, str) else (tissue or {}).get(cell_type)
        rendered = type_descriptions(cell_type, t or default_tissue, definitions.get(cell_type), templates)
        texts.extend(rendered)
        owner.extend([index] * len(rendered))
    unique_texts = list(dict.fromkeys(texts))
    position = {text: i for i, text in enumerate(unique_texts)}
    embedded = model.encode_text(unique_texts, max_length=max_length)[[position[text] for text in texts]]
    owner = np.asarray(owner)
    refs = np.stack([embedded[owner == i].mean(axis=0) for i in range(len(cell_types))])
    return refs / np.linalg.norm(refs, axis=1, keepdims=True)


@dataclass
class Annotation:
    """Result of assigning cells to reference types."""

    labels: np.ndarray  #: (n_cells,) assigned type
    scores: np.ndarray  #: (n_cells,) similarity to the assigned type
    top_labels: np.ndarray  #: (n_cells, k) best-matching types in decreasing order
    top_scores: np.ndarray  #: (n_cells, k)


def assign(embeddings: np.ndarray, references: np.ndarray, labels: Sequence[str], top_k: int = 5,
           chunk_size: int = 65536) -> Annotation:
    """Assign each cell to the reference with the highest cosine similarity.

    ``embeddings`` (n_cells, d) and ``references`` (n_types, d) are L2-normalised internally. Exact
    ties between references are resolved in favour of the reference listed first.
    """
    labels = np.asarray(labels, dtype=object)
    refs = np.asarray(references, dtype=np.float32)
    refs = refs / np.linalg.norm(refs, axis=1, keepdims=True)
    k = min(top_k, len(labels))
    top_index = np.empty((embeddings.shape[0], k), dtype=np.int64)
    top_scores = np.empty((embeddings.shape[0], k), dtype=np.float32)
    for start in range(0, embeddings.shape[0], chunk_size):
        z = np.asarray(embeddings[start: start + chunk_size], dtype=np.float32)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        sims = z @ refs.T
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        top_index[start: start + z.shape[0]] = order
        top_scores[start: start + z.shape[0]] = np.take_along_axis(sims, order, axis=1)
    return Annotation(labels[top_index[:, 0]], top_scores[:, 0], labels[top_index], top_scores)


def annotate_zero_shot(model, embeddings: np.ndarray, cell_types: Sequence[str],
                       tissue: Union[None, str, Mapping[str, str]] = None,
                       top_k: int = 5, **kwargs) -> Annotation:
    """Zero-shot annotation: assign cells to the most similar candidate type description.

    Only the candidate vocabulary ``cell_types`` is required; no classifier is fitted on the target data.
    Further keyword arguments are passed to :func:`text_references`.
    """
    return assign(embeddings, text_references(model, cell_types, tissue=tissue, **kwargs), cell_types, top_k=top_k)


def annotate_with_prototypes(model, embeddings: np.ndarray, candidates: Optional[Iterable[str]] = None,
                             exclude: Iterable[str] = ("unknown",), top_k: int = 5) -> Annotation:
    """Assign cells to the expression-side cell-type prototypes of ``model``.

    ``candidates`` restricts the assignment to a subset of prototype names; ``exclude`` removes names.
    """
    names = np.asarray(model.cell_types, dtype=object)
    keep = np.ones(len(names), dtype=bool)
    if candidates is not None:
        keep &= np.isin(names, list(candidates))
    if exclude:
        keep &= ~np.isin(names, list(exclude))
    if not keep.any():
        raise ValueError("no prototype left after applying `candidates` / `exclude`")
    return assign(embeddings, model.prototypes["expression"][keep], names[keep], top_k=top_k)


def evaluate(true_labels: Sequence[str], annotation: Annotation) -> Dict[str, float]:
    """Top-1 / top-k accuracy and macro-averaged F1 of an annotation against reference labels."""
    from sklearn.metrics import f1_score

    true = np.asarray(true_labels, dtype=object)
    top1 = float(np.mean(annotation.labels == true))
    topk = float(np.mean((annotation.top_labels == true[:, None]).any(axis=1)))
    macro_f1 = float(f1_score(true, annotation.labels, average="macro", zero_division=0))
    return {"top1_accuracy": top1, f"top{annotation.top_labels.shape[1]}_accuracy": topk, "macro_f1": macro_f1}
