"""Analysis of generated cell descriptions.

* :func:`parse_description` extracts the cell-type, tissue and disease fields of a description with
  fixed rules, so that generated and reference descriptions can be compared field by field
  (:func:`field_metrics`).
* :func:`phrase_relevance` and :func:`gene_phrase_association` link a generated phrase to the input
  genes through the cross-attention of the language decoder.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


_CELL_TYPE = re.compile(r"(?:consists of|is) an? (?P<cell_type>[^,.]+)", re.IGNORECASE)
_ORIGIN = re.compile(
    r"originates from (?:the )?(?P<tissue>.+?) of an? (?P<donor>[^.]*?)(?: during (?P<stage>[^.]+))?\.",
    re.IGNORECASE)
_SEX = re.compile(r"\b(male|female)\b", re.IGNORECASE)


def parse_description(text: str) -> Dict[str, Optional[str]]:
    """Extract ``cell_type``, ``tissue``, ``disease``, ``sex`` and ``stage`` from a description.

    Fields that cannot be located are returned as ``None``.

    >>> parse_description("This sample consists of a mast cell, a cell found in most tissues. "
    ...                   "It originates from the lung of a normal female during adulthood.")["tissue"]
    'lung'
    """
    out: Dict[str, Optional[str]] = {"cell_type": None, "tissue": None, "disease": None, "sex": None, "stage": None}
    text = " ".join(str(text).split())
    match = _CELL_TYPE.search(text)
    if match:
        out["cell_type"] = match.group("cell_type").strip()
    match = _ORIGIN.search(text)
    if match:
        out["tissue"] = match.group("tissue").strip()
        donor = match.group("donor").strip()
        out["stage"] = match.group("stage").strip() if match.group("stage") else None
        sex = _SEX.search(donor)
        out["sex"] = sex.group(1).lower() if sex else None
        if donor.lower().startswith("normal"):
            out["disease"] = "normal"
        elif "with " in donor:
            out["disease"] = donor.split("with ", 1)[1].strip() or None
    return out


def field_metrics(generated: Sequence[str], reference: Sequence[str],
                  fields: Sequence[str] = ("cell_type", "tissue", "disease")) -> pd.DataFrame:
    """Field-level accuracy and class-weighted F1 of generated versus reference descriptions."""
    from sklearn.metrics import f1_score

    gen = pd.DataFrame([parse_description(t) for t in generated])
    ref = pd.DataFrame([parse_description(t) for t in reference])
    rows = []
    for name in fields:
        true = ref[name].fillna("").str.lower().str.strip()
        pred = gen[name].fillna("").str.lower().str.strip()
        valid = true != ""
        rows.append({
            "field": name, "n": int(valid.sum()),
            "accuracy": float((true[valid] == pred[valid]).mean()) if valid.any() else np.nan,
            "weighted_f1": float(f1_score(true[valid], pred[valid], average="weighted", zero_division=0)) if valid.any() else np.nan,
        })
    return pd.DataFrame(rows)


#: Highly abundant genes that do not take part in the within-cell ranking of attention.
ABUNDANT_GENES = ("MALAT1", "NEAT1")
ABUNDANT_PREFIXES = ("MT-", "RPL", "RPS")


def is_abundant_gene(gene: str) -> bool:
    """``MALAT1``, ``NEAT1`` and mitochondrial / ribosomal-protein genes (``MT-``, ``RPL``, ``RPS``)."""
    gene = str(gene)
    return gene in ABUNDANT_GENES or gene.startswith(ABUNDANT_PREFIXES)


def identity_phrase(text: str, anchor: str = "consists of a ", stop: str = ",") -> Optional[Tuple[str, int, int]]:
    """Locate the cell-type phrase of a description: the text between ``anchor`` and the next ``stop``.

    Returns ``(phrase, start, end)`` with character offsets into ``text``, or ``None`` if the
    description does not have this form.
    """
    at = text.find(anchor)
    if at < 0:
        return None
    start = at + len(anchor)
    end = text.find(stop, start)
    if end <= start:
        return None
    raw = text[start:end]
    start += len(raw) - len(raw.lstrip())
    end -= len(raw) - len(raw.rstrip())
    if end <= start:
        return None
    return text[start:end], start, end


def _topness(values: np.ndarray) -> np.ndarray:
    """Ranks scaled to [0, 1] (1 = largest value); ties keep their input order."""
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return np.ones(len(values), dtype=float)
    order = np.argsort(values, kind="mergesort")
    out = np.empty(len(values), dtype=float)
    out[order] = np.arange(len(values), dtype=float) / (len(values) - 1)
    return out


def phrase_relevance(attention: Dict[str, np.ndarray], vocab, phrase: Optional[str] = None,
                     exclude: Optional[Callable[[str], bool]] = is_abundant_gene,
                     predictive: bool = False) -> pd.Series:
    """Relative relevance of each input gene for a generated phrase in one cell.

    Parameters
    ----------
    attention
        One element of the list returned by :meth:`lingocell.LingoCellDescriber.gene_attention`.
    vocab
        Gene vocabulary of the model.
    phrase
        Substring of the generated description. By default the cell-type phrase is used
        (:func:`identity_phrase`).
    exclude
        Predicate marking genes that do not take part in the ranking (default:
        :func:`is_abundant_gene`). ``None`` keeps all genes.
    predictive
        Read the attention at the decoder positions that predicted the tokens of the phrase (the
        position preceding each token) instead of the positions at which these tokens are read. The
        gene-phrase associations of the manuscript use ``predictive=True``.

    Returns
    -------
    pandas.Series indexed by gene symbol with values in [0, 1]: the attention paid to each gene
    while the phrase was generated (mean over heads and over the tokens of the phrase), converted to a
    relative rank within every cross-attention layer and averaged across layers (1 = most attended).
    ``<cls>`` and padding positions are ignored. The series is empty if the phrase cannot be located.
    """
    text = attention["text"]
    if phrase is None:
        located = identity_phrase(text)
        if located is None:
            return pd.Series(dtype=float)
        _, start, end = located
    else:
        start = text.lower().find(phrase.lower())
        if start < 0:
            raise ValueError(f"phrase {phrase!r} does not occur in the description")
        end = start + len(phrase)
    spans = attention["token_spans"]
    tokens = np.flatnonzero((spans[:, 1] > start) & (spans[:, 0] < end))
    if predictive:
        tokens = tokens[tokens >= 1] - 1
    if tokens.size == 0:
        return pd.Series(dtype=float)
    weights = attention["attention"][:, tokens, :].mean(axis=1)  # (layers, positions)
    gene_ids = np.asarray(attention["gene_ids"])
    symbols = np.asarray(vocab.decode(gene_ids), dtype=object)
    eligible = gene_ids != vocab.pad_id
    eligible[0] = False
    if exclude is not None:
        eligible &= ~np.fromiter((exclude(s) for s in symbols), dtype=bool, count=len(symbols))
    index = np.flatnonzero(eligible)
    if index.size == 0:
        return pd.Series(dtype=float)
    ranks = np.stack([_topness(layer[index]) for layer in weights])
    return pd.Series(ranks.mean(axis=0), index=symbols[index])


def gene_phrase_association(relevance: pd.DataFrame, phrases: Sequence[str], min_cells: int = 20) -> pd.DataFrame:
    """Association between genes and generated phrases across cells.

    Parameters
    ----------
    relevance
        Cells x genes table of relative relevances (rows from :func:`phrase_relevance`, ``NaN`` where a
        gene is not part of a cell's input).
    phrases
        The phrase generated for each cell (same order as the rows of ``relevance``); compared without
        regard to case and surrounding white space. Cells without a phrase are ignored.
    min_cells
        A gene-phrase pair is reported if the gene is part of the input of at least ``min_cells`` cells
        that generated the phrase and of at least ``min_cells`` cells that generated another phrase.

    Returns
    -------
    Long table with, for every phrase ``w`` and gene ``g``,

    * ``association`` = mean relevance of ``g`` in cells that generated ``w`` minus its mean relevance
      in cells that generated another phrase (both means over cells whose input contains ``g``),
    * ``mean_relevance``, ``n_cells_gene_present`` and ``n_cells_gene_present_other``,
    * ``n_cells_phrase`` and ``prevalence`` = fraction of the cells generating ``w`` whose input
      contains ``g``.
    """
    columns = ["phrase", "gene", "association", "mean_relevance", "n_cells_gene_present",
               "n_cells_gene_present_other", "n_cells_phrase", "prevalence"]
    labels = np.asarray(["" if p is None else str(p).strip().lower() for p in phrases], dtype=object)
    values = relevance.to_numpy(dtype=float)
    has_phrase = labels != ""
    present = ~np.isnan(values) & has_phrase[:, None]
    total_sum = np.where(present, values, 0.0).sum(axis=0)
    total_count = present.sum(axis=0)
    rows: List[pd.DataFrame] = []
    for phrase in pd.unique(labels[has_phrase]):
        inside = labels == phrase
        n_in = present[inside].sum(axis=0)
        sum_in = np.where(present[inside], values[inside], 0.0).sum(axis=0)
        n_out = total_count - n_in
        ok = (n_in >= min_cells) & (n_out >= min_cells)
        if not ok.any():
            continue
        mean_in = sum_in[ok] / n_in[ok]
        mean_out = (total_sum[ok] - sum_in[ok]) / n_out[ok]
        rows.append(pd.DataFrame({
            "phrase": phrase, "gene": relevance.columns[ok], "association": mean_in - mean_out,
            "mean_relevance": mean_in, "n_cells_gene_present": n_in[ok], "n_cells_gene_present_other": n_out[ok],
            "n_cells_phrase": int(inside.sum()), "prevalence": n_in[ok] / inside.sum(),
        }))
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.concat(rows, ignore_index=True)[columns]
