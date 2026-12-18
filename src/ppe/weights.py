"""Fetch model weights from Hugging Face on first use."""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import ModelConfig


def ensure_weights(cfg: ModelConfig) -> Path:
    """Return the local weights path, downloading them if missing."""
    if cfg.path.exists():
        return cfg.path
    from huggingface_hub import hf_hub_download

    print(f"Downloading {cfg.hf_repo}/{cfg.hf_filename} -> {cfg.path}")
    cached = hf_hub_download(repo_id=cfg.hf_repo, filename=cfg.hf_filename)
    cfg.path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(cached, cfg.path)
    return cfg.path
