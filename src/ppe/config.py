"""Typed loading of configs/default.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class ModelConfig:
    hf_repo: str
    hf_filename: str
    path: Path
    device: str
    imgsz: int
    conf: float
    iou: float


@dataclass(frozen=True)
class ClassRoles:
    person: frozenset[str]
    helmet_ok: frozenset[str]
    helmet_missing: frozenset[str]
    vest_ok: frozenset[str]
    vest_missing: frozenset[str]


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    classes: ClassRoles
    required: tuple[str, ...]


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    m = raw["model"]
    model_path = Path(m["path"])
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    roles = {k: frozenset(v) for k, v in raw["classes"].items()}
    return Config(
        model=ModelConfig(
            hf_repo=m["hf_repo"],
            hf_filename=m["hf_filename"],
            path=model_path,
            device=m["device"],
            imgsz=int(m["imgsz"]),
            conf=float(m["conf"]),
            iou=float(m["iou"]),
        ),
        classes=ClassRoles(**roles),
        required=tuple(raw["required"]),
    )
