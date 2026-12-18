"""End-to-end: image in -> annotated image + reports out."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .compliance import PersonReport, evaluate
from .config import Config
from .detector import Detection, Detector
from .visualize import draw


@dataclass
class Result:
    annotated: np.ndarray
    detections: list[Detection]
    reports: list[PersonReport]


class PPEPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.detector = Detector(cfg.model)

    def run(self, image_rgb: np.ndarray, conf: float | None = None, imgsz: int | None = None) -> Result:
        dets = self.detector.predict(image_rgb, conf=conf, imgsz=imgsz)
        reports = evaluate(dets, self.cfg.classes, self.cfg.required)
        annotated = draw(image_rgb, dets, reports, self.cfg.classes, self.cfg.required)
        return Result(annotated, dets, reports)
