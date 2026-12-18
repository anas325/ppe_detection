"""Thin wrapper around an Ultralytics YOLO model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from .config import ModelConfig
from .weights import ensure_weights


@dataclass(frozen=True)
class Detection:
    label: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original pixels


class Detector:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.model = YOLO(str(ensure_weights(cfg)))
        self.names: dict[int, str] = self.model.names

    def predict(
        self,
        image_rgb: np.ndarray,
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> list[Detection]:
        """Run inference. Ultralytics letterboxes the image to imgsz x imgsz."""
        result = self.model.predict(
            image_rgb[:, :, ::-1],  # Ultralytics expects BGR for numpy input
            imgsz=imgsz or self.cfg.imgsz,
            conf=conf if conf is not None else self.cfg.conf,
            iou=self.cfg.iou,
            device=self.cfg.device,
            verbose=False,
        )[0]
        return [
            Detection(self.names[int(c)], float(p), tuple(map(float, b)))
            for b, p, c in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            )
        ]
