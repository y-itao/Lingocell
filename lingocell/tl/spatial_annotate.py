"""Reference-free annotation of spatial transcriptomics with cell-type prototypes.

Identity embeddings of the spatial model are compared with the expression-side cell-type prototypes
learned during pretraining; neither a matched single-cell reference nor a classifier fitted on the
target section is needed:

1. candidate prototypes can be restricted to the cell types of an organ (:func:`curated_cell_types`),
   supplied explicitly via ``candidates``, or left unrestricted across the full atlas;
2. every cell is assigned to its nearest candidate prototype by cosine similarity (``confidence``);
3. fine cell types are summarised into major types (:func:`major_type`) and broad lineages
   (:func:`lineage`), together with a continuous ``malignant_similarity`` score against
   malignancy-associated prototypes.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_ASSETS = Path(__file__).resolve().parent.parent / "assets"

#: Prototypes whose name contains one of these words represent malignant states.
MALIGNANT_KEYWORDS = ("malignant", "neoplas", "tumor", "tumour", "carcinoma")
#: Lineages returned by :func:`lineage`.
LINEAGES = ("Epithelial", "T_NK", "B_Plasma", "Myeloid", "Granulocyte_Mast", "Fibroblast", "Mural", "Endothelial",
            "Cardiomyocyte", "Neural", "Adipocyte", "Other")

# Ordered substring rules: the first keyword found in the (lower-cased, separator-normalised) name of a
# fine cell type defines its major type.
_MAJOR_RULES = [
    # epithelium (specific first)
    ("best4", "BEST4+ epithelial"), ("goblet", "Goblet"), ("paneth", "Paneth"), ("tuft", "Tuft"),
    ("enteroendocrine", "Enteroendocrine"), ("m cell of gut", "M cell"),
    ("transit amplifying", "Stem/TA"), ("crypt stem", "Stem/TA"),
    ("colonocyte", "Colonocyte/Enterocyte"), ("colon epithelial", "Colonocyte/Enterocyte"),
    ("enterocyte", "Colonocyte/Enterocyte"), ("gut absorptive", "Colonocyte/Enterocyte"),
    ("intestinal epithelial", "Colonocyte/Enterocyte"),
    ("luminal", "Luminal epithelial"), ("lactocyte", "Luminal epithelial"),
    ("mammary gland epithelial", "Mammary epithelial"),
    # lung epithelium
    ("pulmonary alveolar", "Alveolar (AT1/AT2)"), ("alveolar epithelial", "Alveolar (AT1/AT2)"),
    ("pneumocyte", "Alveolar (AT1/AT2)"),
    ("lung secretory", "Club/Secretory"), ("club cell", "Club/Secretory"), ("serous cell of epithelium", "Club/Secretory"),
    ("lung multiciliated", "Ciliated"), ("multiciliated", "Ciliated"), ("ciliated epithelial", "Ciliated"),
    ("neuroendocrine cell of epithelium", "Pulmonary neuroendocrine"),
    ("epithelial cell of lung", "Lung epithelial"), ("lower respiratory", "Lung epithelial"),
    ("respiratory tract epithelial", "Lung epithelial"),
    ("submucosal gland", "Club/Secretory"),
    # kidney epithelium
    ("proximal tubule", "Proximal tubule"), ("proximal convoluted", "Proximal tubule"),
    ("distal convoluted", "Distal/connecting tubule"), ("distal tubule", "Distal/connecting tubule"),
    ("connecting tubule", "Distal/connecting tubule"),
    ("loop of henle", "Loop of Henle"),
    ("kidney collecting duct", "Collecting duct"), ("renal principal", "Collecting duct"),
    ("renal intercalated", "Collecting duct"), ("renal alpha-intercalated", "Collecting duct"),
    ("renal beta-intercalated", "Collecting duct"), ("collecting duct", "Collecting duct"),
    ("intercalated cell", "Collecting duct"), ("principal cell", "Collecting duct"),
    ("podocyte", "Podocyte"), ("mesangial", "Mesangial"),
    ("kidney interstitial cell", "Fibroblast"),
    ("nephron", "Kidney epithelial"), ("kidney epithelial", "Kidney epithelial"), ("kidney cell", "Kidney epithelial"),
    ("myoepithelial", "Basal/Myoepithelial"), ("basal cell", "Basal/Myoepithelial"),
    ("malignant", "Malignant"), ("tumor", "Malignant"),
    ("endocardial", "Endocardial"),
    ("cardiac muscle", "Cardiomyocyte"), ("cardiomyocyte", "Cardiomyocyte"), ("cardiac myocyte", "Cardiomyocyte"),
    ("ventricular cardiac", "Cardiomyocyte"), ("atrial cardiac", "Cardiomyocyte"),
    # immune
    ("regulatory t", "Treg"), ("treg", "Treg"),
    ("cd8", "CD8 T"),
    ("cd4", "CD4 T"), ("helper t", "CD4 T"), ("t follicular", "CD4 T"), ("t helper", "CD4 T"),
    ("natural killer", "NK/ILC"), ("nk cell", "NK/ILC"), ("nkt", "NK/ILC"),
    ("innate lymphoid", "NK/ILC"), (" ilc", "NK/ILC"),
    ("gamma delta", "T cell (other)"), ("mucosal invariant", "T cell (other)"),
    ("intraepithelial", "T cell (other)"), ("thymocyte", "T cell (other)"),
    (" t cell", "T cell (other)"), ("alpha beta t", "T cell (other)"),
    ("plasma", "Plasma"), ("antibody secreting", "Plasma"),
    ("centroblast", "B cell"), ("centrocyte", "B cell"), ("b cell", "B cell"), ("b lineage", "B cell"),
    ("mast", "Mast"), ("basophil", "Mast"),
    ("neutrophil", "Neutrophil"), ("granulocyte", "Neutrophil"),
    ("plasmacytoid dendritic", "pDC"), ("dendritic", "cDC"),
    ("monocyte", "Monocyte"),
    ("langerhans", "Macrophage"), ("macrophage", "Macrophage"), ("phagocyte", "Macrophage"), ("histiocyte", "Macrophage"),
    ("myeloid", "Myeloid (other)"), ("leukocyte", "Immune (other)"), ("lymphocyte", "Immune (other)"),
    # stroma / vascular
    ("myofibroblast", "Myofibroblast"),
    ("fibroblast", "Fibroblast"), ("stromal", "Fibroblast"), ("mesenchymal", "Fibroblast"),
    ("adventitial", "Fibroblast"), ("reticular cell", "Fibroblast"),
    ("pericyte", "Pericyte"), ("smooth muscle", "Smooth muscle/Mural"), ("mural", "Smooth muscle/Mural"),
    ("lymphatic", "Lymphatic endothelial"), ("capillary endothel", "Capillary endothelial"),
    ("artery", "Arterial endothelial"), ("arteriol", "Arterial endothelial"), ("arterial", "Arterial endothelial"),
    ("vein", "Venous endothelial"), ("venule", "Venous endothelial"), ("venous", "Venous endothelial"),
    ("endothel", "Endothelial (other)"), ("adipocyte", "Adipocyte"),
    # neural
    ("enteroglial", "Enteric glia"), ("enteric glial", "Enteric glia"), ("cajal", "ICC"),
    ("enteric neuron", "Neuron"), ("schwann", "Glia"), ("glial", "Glia"), ("glia", "Glia"), ("neuron", "Neuron"),
    ("stem cell", "Stem/TA"),
]
_ENDOTHELIAL_MAJORS = {"Endothelial (other)", "Capillary endothelial", "Arterial endothelial", "Venous endothelial",
                       "Lymphatic endothelial"}


def major_type(cell_type: str) -> str:
    """Major type of a fine cell-type name (ordered keyword rules; ``"Other"`` if none applies)."""
    s = " " + str(cell_type).lower().replace("_", " ").replace("-", " ") + " "
    for keyword, major in _MAJOR_RULES:
        if keyword in s:
            return major
    return "Other"


def _lineage_raw(name: str) -> str:
    s = str(name).lower().replace("_", " ").replace("-", " ")
    if s in ("none", "nan", "unassigned", "exclude", "") or "unknown" in s:
        return "EXCLUDE"
    if "intraepithelial" in s and ("lymphocyte" in s or "t cell" in s):
        return "T_NK"
    if ("mesenchymal" in s or "stromal" in s or "adventitial" in s or "reticular cell" in s
            or "follicular dendritic" in s):
        return "Fibroblast"
    if ("tumor" in s or "malignant" in s or "epithel" in s or "goblet" in s or "enterocyt" in s
            or "colonocyte" in s or "paneth" in s or "best4" in s or "tuft" in s
            or "stem cell" in s or "transit amplifying" in s or "acinar" in s or "ductal" in s
            or "secretory" in s or "club cell" in s or "pneumocyte" in s or "basal cell" in s
            or "pulmonary alveolar type" in s or "multiciliated" in s or "ciliated cell" in s
            or "hepatocyte" in s or "keratinocyte" in s or "tubul" in s or "podocyte" in s
            or "enteroendocrine" in s or "m cell of gut" in s or "gut absorptive" in s
            or "luminal" in s or "lactocyte" in s):
        return "Epithelial"
    if "caf" in s or "fibroblast" in s or "myofibroblast" in s or "stellate" in s:
        return "Fibroblast"
    if "endothel" in s or "lymphatic" in s:
        return "Endothelial"
    if "cardiomyocyte" in s or "cardiac muscle" in s or ("cardiac" in s and "myocyte" in s) or "ventricular" in s:
        return "Cardiomyocyte"
    if "pericyte" in s or "smooth muscle" in s or "mural" in s or s == "vsm" or "myocyte" in s:
        return "Mural"
    if "mast" in s or "basophil" in s or "eosinophil" in s:
        return "Granulocyte_Mast"
    if ((s.startswith("t cell") or " t cell" in s) or "cd4" in s or "cd8" in s or "treg" in s or "regulatory t" in s
            or "nk cell" in s or "natural killer" in s or "nkt" in s or " ilc" in s or "innate lymphoid" in s
            or "t follicular" in s or "t helper" in s or "thymocyte" in s or "intraepithelial" in s
            or "mucosal invariant" in s):
        return "T_NK"
    if ("b cell" in s or "plasma" in s or "memory b" in s or "centroblast" in s or "centrocyte" in s
            or "antibody secreting" in s or "b lineage" in s):
        return "B_Plasma"
    if ("macrophage" in s or "monocyte" in s or "dendritic" in s or s.startswith("dc")
            or "myeloid" in s or "kupffer" in s or "microglia" in s or "histiocyte" in s
            or "phagocyte" in s or "langerhans" in s):
        return "Myeloid"
    if "neutrophil" in s or "granulocyte" in s or "mast" in s or "eosinophil" in s or "basophil" in s:
        return "Granulocyte_Mast"
    if "glia" in s or "neuron" in s or "enteric" in s or "schwann" in s or "neural" in s:
        return "Neural"
    if "adipo" in s:
        return "Adipocyte"
    return "Other"


def lineage(cell_type: str) -> str:
    """Broad lineage of a cell-type name (one of :data:`LINEAGES`)."""
    value = _lineage_raw(cell_type)
    return value if value in LINEAGES else "Other"


# --------------------------------------------------------------------------------------
# candidate prototypes
# --------------------------------------------------------------------------------------
def curated_tissues() -> List[str]:
    """Organs with a curated list of candidate cell types."""
    return sorted(p.stem for p in (_ASSETS / "curated_cell_types").glob("*.txt"))


@lru_cache(maxsize=None)
def curated_cell_types(tissue: str) -> Tuple[str, ...]:
    """Curated candidate cell types of an organ (cell types found in that organ in the pretraining atlas)."""
    path = _ASSETS / "curated_cell_types" / f"{tissue}.txt"
    if not path.is_file():
        raise KeyError(f"no curated list for '{tissue}'; available: {curated_tissues()}")
    return tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def is_malignant_name(cell_type: str) -> bool:
    return any(keyword in str(cell_type).lower() for keyword in MALIGNANT_KEYWORDS)


def candidate_prototypes(cell_types: Sequence[str], tissue: Optional[str] = None,
                         candidates: Optional[Sequence[str]] = None,
                         include_malignant: bool = False) -> np.ndarray:
    """Indices of the prototypes that take part in the assignment.

    Parameters
    ----------
    cell_types
        Prototype names of the model (``model.cell_types``).
    tissue
        An organ with a curated list of candidate cell types (:func:`curated_tissues`). ``None`` keeps
        all prototypes.
    candidates
        Explicit list of candidate cell-type names (overrides ``tissue``), for organs without a curated
        list.
    include_malignant
        If ``True``, malignancy-associated prototypes are included directly in the candidate pool.
        If ``False`` (default), they are omitted from the normal tissue assignment pool and scored
        separately via :func:`malignant_similarity`.
    """
    names = np.asarray(cell_types, dtype=object)
    if candidates is None and tissue is not None:
        candidates = curated_cell_types(tissue)
    allowed = np.ones(len(names), dtype=bool) if candidates is None else np.isin(names, list(candidates))
    malignant = np.asarray([is_malignant_name(n) for n in names])
    if include_malignant:
        return np.flatnonzero(allowed | malignant)
    return np.flatnonzero(allowed & ~malignant)


def _unit(x: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


# --------------------------------------------------------------------------------------
# malignancy similarity
# --------------------------------------------------------------------------------------
def malignant_similarity(model, identity: np.ndarray) -> np.ndarray:
    """Highest cosine similarity of each cell to the malignancy-associated prototypes."""
    index = np.flatnonzero([is_malignant_name(n) for n in model.cell_types])
    if index.size == 0:
        raise ValueError("the model has no malignancy-associated prototypes")
    return (_unit(identity, 1e-8) @ _unit(model.prototypes["expression"], 1e-8)[index].T).max(axis=1)


# --------------------------------------------------------------------------------------
# annotation
# --------------------------------------------------------------------------------------
def annotate_spatial(model, identity: np.ndarray, tissue: Optional[str] = None,
                     candidates: Optional[Sequence[str]] = None, total_counts: Optional[np.ndarray] = None,
                     min_confidence: float = 0.4, min_counts: float = 100,
                     include_malignant: bool = False) -> pd.DataFrame:
    """Annotate the cells of a tissue section by nearest-prototype cosine similarity.

    Parameters
    ----------
    model
        :class:`~lingocell.LingoCellSpatial`.
    identity
        (n_cells, 512) identity embeddings or identity states of all cells of the section.
    tissue / candidates
        Organ with a curated candidate list (:func:`curated_tissues`), or an explicit list of
        candidate cell types. When both are ``None``, all non-malignant prototypes participate.
    total_counts
        Transcript count of each cell, used for quality control.
    min_confidence, min_counts
        Cells pass quality control if their confidence is at least ``min_confidence``, they have at least
        ``min_counts`` transcripts (if ``total_counts`` is given) and their major type is not ``"Other"``.
    include_malignant
        Whether malignancy-associated prototypes directly participate in nearest-prototype matching.

    Returns
    -------
    DataFrame with one row per cell: ``prototype`` (index of the assigned prototype), ``cell_type``
    (fine type), ``confidence`` (cosine similarity to the assigned prototype), ``major_type``,
    ``lineage``, ``malignant_similarity`` and ``passes_qc``.
    """
    names = np.asarray(model.cell_types, dtype=object)
    z = _unit(identity, 1e-8)
    prototypes = _unit(model.prototypes["expression"], 1e-8)
    keep = candidate_prototypes(names, tissue, candidates, include_malignant=include_malignant)
    if keep.size == 0:
        raise ValueError("no candidate prototype matches the requested tissue / candidates")
    similarity = z @ prototypes[keep].T
    confidence = similarity.max(axis=1)
    prototype = keep[similarity.argmax(axis=1)]
    fine = names[prototype].copy()
    cancer = malignant_similarity(model, identity)
    major = np.asarray([major_type(f) for f in fine], dtype=object)
    passes = (confidence >= min_confidence) & (major != "Other")
    if total_counts is not None:
        passes &= np.asarray(total_counts, dtype=np.float64) >= min_counts
    out = pd.DataFrame({"prototype": prototype, "cell_type": fine, "confidence": confidence.astype(np.float32),
                        "major_type": major, "lineage": [lineage(f) for f in fine],
                        "malignant_similarity": cancer.astype(np.float32), "passes_qc": passes})
    out.attrs["n_candidate_prototypes"] = int(keep.size)
    return out
