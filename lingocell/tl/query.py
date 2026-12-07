"""Natural-language queries of cell embeddings.

A query is a pair of descriptions: a *reference* ``T0`` (a homeostatic description, or a normal
description matched for cell type and tissue) and a *target* ``T1`` (a biological process or a
disease state). Their embedding difference defines a semantic direction

    a_q = t1 - t0,

and the query score of a cell with identity embedding ``z`` is

    S_q(z) = z · a_q = z · t1 - z · t0.

Larger scores mean that the cell lies closer to the target description. Because cells and text
share one space, the same embeddings can be read with any number of directions.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

#: Reference used for process queries.
HOMEOSTATIC_REFERENCE = "This cell is associated with normal homeostatic cellular function."


_NEUTRAL_PATHWAYS = ("Genes involved in intracellular transport", "Genes involved in RNA processing")


def disease_prompts(cell_type: str, tissue: str, disease: str, definition: Optional[str] = "auto",
                    style: str = "standard") -> Tuple[str, str]:
    """Reference / target descriptions that differ only in the disease clause.

    The cell type, its definition and the tissue are held fixed so that the direction isolates the
    disease concept. By default the bundled Cell Ontology definition is inserted after the cell-type
    name (:func:`lingocell.tl.annotate.ontology_definitions`); pass a string to use another definition
    or ``None`` to omit it.

    Two prompt styles are provided:

    ``style="standard"``
        Concise disease prompt contrasting a normal adult and a patient with ``disease``.
    ``style="extended"``
        Full-context disease prompt including matched background pathway clauses.

    >>> disease_prompts("alveolar macrophage", "lung", "COVID-19", definition=None)[1]
    'This sample consists of a alveolar macrophage. It originates from lung of a patient with COVID-19.'
    """
    if definition == "auto":
        from .annotate import ontology_definitions

        definition = ontology_definitions().get(cell_type)
    head = f"This sample consists of a {cell_type}, {definition}." if definition else f"This sample consists of a {cell_type}."
    if style == "standard":
        return (f"{head} It originates from {tissue} of a normal adult.",
                f"{head} It originates from {tissue} of a patient with {disease}.")
    if style == "extended":
        tail = f" This cell is associated with {_NEUTRAL_PATHWAYS[0]}. Additionally, it involves {_NEUTRAL_PATHWAYS[1]}."
        return (f"{head} It originates from {tissue} of a normal adult human during adulthood.{tail}",
                f"{head} It originates from {tissue} of an adult human with {disease} during adulthood.{tail}")
    raise ValueError("style must be 'standard' or 'extended'")


def process_prompts(process: str, reference: str = HOMEOSTATIC_REFERENCE) -> Tuple[str, str]:
    """Reference / target descriptions for a biological-process query.

    ``process`` is a free-text description of the process, e.g.
    ``"Genes up-regulated during formation of blood vessels (angiogenesis)"``.
    """
    return reference, f"This cell is associated with {process}."


def semantic_direction(model, target: Union[str, Sequence[str]], reference: Union[str, Sequence[str]],
                       max_length: Optional[int] = 128) -> np.ndarray:
    """Semantic direction(s) ``a_q = t1 - t0`` for one or several (target, reference) pairs.

    Descriptions are truncated to ``max_length`` text tokens (128 in the manuscript; ``None`` uses the
    limit of the text encoder). If a long description is truncated before the clause in which target
    and reference differ, the direction vanishes; a warning is issued in that case.

    Returns an array of shape (512,) for a single pair and (n_pairs, 512) otherwise.
    """
    single = isinstance(target, str)
    targets = [target] if single else list(target)
    references = [reference] * len(targets) if isinstance(reference, str) else list(reference)
    if len(references) != len(targets):
        raise ValueError("`target` and `reference` must have the same length")
    embedded = model.encode_text(targets + references, max_length=max_length)
    directions = embedded[: len(targets)] - embedded[len(targets):]
    if np.any(np.linalg.norm(directions, axis=1) < 1e-8):
        import warnings

        warnings.warn("a target and its reference are identical after truncation to "
                      f"{max_length} text tokens; shorten the descriptions or raise `max_length`", stacklevel=2)
    return directions[0] if single else directions


def query_score(embeddings: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Query score ``S_q(z) = z · a_q`` of each cell (rows of ``embeddings``).

    With several directions (n_directions, 512) the result has shape (n_cells, n_directions).
    """
    z = np.asarray(embeddings, dtype=np.float32)
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    return z @ np.asarray(direction, dtype=np.float32).T


def engagement(disease_embeddings: np.ndarray, normal_embeddings: np.ndarray, direction: np.ndarray) -> float:
    """Agreement between an observed state change and a disease description.

    Computes ``E = cos(mean(z_disease) - mean(z_normal), a_q)`` for one cell type, i.e. whether the
    population shift from normal to diseased cells points along the semantic direction.
    """
    shift = np.asarray(disease_embeddings, dtype=np.float64).mean(axis=0) - np.asarray(normal_embeddings, dtype=np.float64).mean(axis=0)
    direction = np.asarray(direction, dtype=np.float64)
    denom = np.linalg.norm(shift) * np.linalg.norm(direction)
    return float(shift @ direction / denom) if denom > 0 else float("nan")
