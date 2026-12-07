"""Gene vocabulary used by the LingoCell expression encoder."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Union

import numpy as np

PAD_TOKEN = "<pad>"
CLS_TOKEN = "<cls>"


class GeneVocab:
    """Mapping between gene symbols and the token indices of the expression encoder.

    Genes are identified by HGNC symbols. Symbols that are not part of the vocabulary are
    ignored when a cell is tokenized.
    """

    def __init__(self, token_to_id: Dict[str, int]):
        self.token_to_id = {str(k): int(v) for k, v in token_to_id.items()}
        if PAD_TOKEN not in self.token_to_id or CLS_TOKEN not in self.token_to_id:
            raise ValueError(f"vocabulary must define {PAD_TOKEN!r} and {CLS_TOKEN!r}")
        self.id_to_token: List[str] = [""] * (max(self.token_to_id.values()) + 1)
        for token, index in self.token_to_id.items():
            self.id_to_token[index] = token
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.cls_id = self.token_to_id[CLS_TOKEN]

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "GeneVocab":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def __len__(self) -> int:
        return len(self.id_to_token)

    def __contains__(self, gene: str) -> bool:
        return gene in self.token_to_id

    def __getitem__(self, gene: str) -> int:
        return self.token_to_id[gene]

    def encode(self, genes: Iterable[str]) -> np.ndarray:
        """Return token indices for ``genes``; unknown symbols are encoded as ``-1``."""
        get = self.token_to_id.get
        return np.fromiter((get(str(g), -1) for g in genes), dtype=np.int64)

    def decode(self, ids: Iterable[int]) -> List[str]:
        return [self.id_to_token[int(i)] for i in ids]

    @property
    def genes(self) -> List[str]:
        """All gene symbols in the vocabulary (special tokens excluded)."""
        return [t for t in self.id_to_token if t and not (t.startswith("<") and t.endswith(">"))]
