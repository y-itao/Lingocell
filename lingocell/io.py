"""Loading of LingoCell checkpoint bundles."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional, Union

import torch

PathLike = Union[str, Path]

#: Environment variable that may point to a local copy of the base language model weights.
DECODER_BASE_ENV = "LINGOCELL_DECODER_BASE"


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256_of(path: PathLike, chunk_size: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Bundle:
    """A checkpoint directory containing ``config.json`` and safetensors weight files."""

    def __init__(self, directory: PathLike):
        self.directory = Path(directory).expanduser()
        config_path = self.directory / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"{config_path} not found. Download the LingoCell weights and pass the directory that "
                "contains config.json (see checkpoints/README.md)."
            )
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config: Dict = json.load(handle)
        self._files = {entry["file"]: entry for entry in self.config.get("files", [])}

    def path(self, name: str) -> Path:
        path = self.directory / name
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint file: {path}")
        return path

    def json(self, name: str):
        with open(self.path(name), "r", encoding="utf-8") as handle:
            return json.load(handle)

    def tensors(self, name: str, verify: bool = False) -> Dict[str, torch.Tensor]:
        from safetensors.torch import load_file

        path = self.path(name)
        if verify and name in self._files:
            expected = self._files[name]["sha256"]
            if sha256_of(path) != expected:
                raise RuntimeError(f"Checksum mismatch for {path}; the file is corrupted or incomplete.")
        return load_file(str(path))


def strip_prefix(tensors: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    return {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}


def resolve_decoder_base(config: Dict, base_model: Optional[PathLike] = None) -> Path:
    """Locate the weights of the public base language model that the decoder builds on.

    Resolution order: explicit ``base_model`` argument (file, or directory containing the file),
    the ``LINGOCELL_DECODER_BASE`` environment variable, the Hugging Face cache / hub.
    """
    filename = config["base_file"]
    candidate = base_model or os.environ.get(DECODER_BASE_ENV)
    if candidate:
        candidate = Path(candidate).expanduser()
        path = candidate / filename if candidate.is_dir() else candidate
        if not path.is_file():
            raise FileNotFoundError(f"Base language model weights not found at {path}")
        return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(config["base_model"], filename, revision=config["base_revision"]))
