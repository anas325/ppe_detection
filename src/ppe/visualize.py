"""Draw detections and verdicts on an image."""
from __future__ import annotations

import cv2
import numpy as np

from .compliance import PersonReport, Verdict
from .config import ClassRoles
from .detector import Detection

# RGB colours
PRESENT = (34, 197, 94)    # PPE detected (green)
MISSING = (239, 68, 68)    # explicit "No-X" detection (red)
_VERDICT_COLOR = {
    Verdict.COMPLIANT: PRESENT,
    Verdict.NON_COMPLIANT: MISSING,
    Verdict.UNVERIFIED: (245, 158, 11),
}


def _label(img: np.ndarray, x: int, y: int, text: str, color, scale: float) -> None:
    """Small filled tag, placed above (x, y) or below it if there is no room."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = 2
    top = y - th - 2 * pad
    if top < 0:
        top = y
    cv2.rectangle(img, (x, top), (x + tw + 2 * pad, top + th + 2 * pad), color, -1)
    cv2.putText(img, text, (x + pad, top + th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def draw(
    image_rgb: np.ndarray,
    detections: list[Detection],
    reports: list[PersonReport],
    roles: ClassRoles,
    required: tuple[str, ...],
) -> np.ndarray:
    """Persons: thin box coloured by verdict. PPE: green = present, red = missing."""
    out = image_rgb.copy()
    k = max(out.shape[:2]) / 1000
    scale = max(0.3, 0.38 * k)
    thick = max(1, round(1.5 * k))

    present = frozenset().union(*({"helmet": roles.helmet_ok, "vest": roles.vest_ok}[i] for i in required))
    missing = frozenset().union(*({"helmet": roles.helmet_missing, "vest": roles.vest_missing}[i] for i in required))

    for r in reports:
        x1, y1, x2, y2 = map(int, r.person.box)
        color = _VERDICT_COLOR[r.verdict]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, max(1, thick - 1))
        _label(out, x1, y1, r.verdict.value, color, scale)

    for d in detections:
        if d.label in present:
            color = PRESENT
        elif d.label in missing:
            color = MISSING
        else:
            continue
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        _label(out, x1, y2, d.label.replace("_", " "), color, scale)
    return out
