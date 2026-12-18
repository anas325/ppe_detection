"""Turn raw detections into per-person PPE compliance verdicts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .config import ClassRoles
from .detector import Detection


class ItemStatus(str, Enum):
    OK = "ok"            # positive detection inside the person box
    MISSING = "missing"  # explicit "No-X" detection inside the person box
    UNKNOWN = "unknown"  # nothing detected either way


class Verdict(str, Enum):
    COMPLIANT = "compliant"
    NON_COMPLIANT = "non-compliant"
    UNVERIFIED = "unverified"  # no violation seen, but some item not confirmed


@dataclass
class PersonReport:
    person: Detection
    items: dict[str, ItemStatus] = field(default_factory=dict)
    verdict: Verdict = Verdict.UNVERIFIED


def _center_inside(det: Detection, box: tuple[float, float, float, float]) -> bool:
    cx = (det.box[0] + det.box[2]) / 2
    cy = (det.box[1] + det.box[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _item_status(inside: list[Detection], ok: frozenset[str], missing: frozenset[str]) -> ItemStatus:
    best_ok = max((d.conf for d in inside if d.label in ok), default=0.0)
    best_missing = max((d.conf for d in inside if d.label in missing), default=0.0)
    if best_ok == 0.0 and best_missing == 0.0:
        return ItemStatus.UNKNOWN
    return ItemStatus.OK if best_ok >= best_missing else ItemStatus.MISSING


def evaluate(
    detections: list[Detection],
    roles: ClassRoles,
    required: tuple[str, ...] = ("helmet", "vest"),
) -> list[PersonReport]:
    """Associate PPE detections with each person (by box-center containment)."""
    people = [d for d in detections if d.label in roles.person]
    others = [d for d in detections if d.label not in roles.person]
    pairs = {
        "helmet": (roles.helmet_ok, roles.helmet_missing),
        "vest": (roles.vest_ok, roles.vest_missing),
    }

    reports = []
    for person in people:
        inside = [d for d in others if _center_inside(d, person.box)]
        report = PersonReport(person=person)
        for item in required:
            ok, missing = pairs[item]
            report.items[item] = _item_status(inside, ok, missing)
        statuses = report.items.values()
        if any(s is ItemStatus.MISSING for s in statuses):
            report.verdict = Verdict.NON_COMPLIANT
        elif all(s is ItemStatus.OK for s in statuses):
            report.verdict = Verdict.COMPLIANT
        else:
            report.verdict = Verdict.UNVERIFIED
        reports.append(report)
    return reports
