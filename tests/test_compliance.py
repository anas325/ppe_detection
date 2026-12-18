import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from ppe.compliance import ItemStatus, Verdict, evaluate  # noqa: E402
from ppe.config import ClassRoles  # noqa: E402
from ppe.detector import Detection  # noqa: E402

ROLES = ClassRoles(
    person=frozenset({"Worker"}),
    helmet_ok=frozenset({"Hard_hat"}),
    helmet_missing=frozenset({"No-Helmet"}),
    vest_ok=frozenset({"Vest"}),
    vest_missing=frozenset({"No-Vest"}),
)
PERSON = Detection("Worker", 0.9, (0, 0, 100, 200))


def _d(label, box=(40, 10, 60, 30), conf=0.8):
    return Detection(label, conf, box)


def test_compliant():
    r = evaluate([PERSON, _d("Hard_hat"), _d("Vest", (30, 80, 70, 140))], ROLES)[0]
    assert r.verdict is Verdict.COMPLIANT


def test_missing_helmet_is_non_compliant():
    r = evaluate([PERSON, _d("No-Helmet"), _d("Vest", (30, 80, 70, 140))], ROLES)[0]
    assert r.items["helmet"] is ItemStatus.MISSING
    assert r.verdict is Verdict.NON_COMPLIANT


def test_nothing_seen_is_unverified():
    assert evaluate([PERSON], ROLES)[0].verdict is Verdict.UNVERIFIED


def test_ppe_on_other_person_not_attributed():
    far = _d("Hard_hat", (500, 10, 520, 30))
    assert evaluate([PERSON, far], ROLES)[0].items["helmet"] is ItemStatus.UNKNOWN


def test_higher_confidence_wins():
    dets = [PERSON, _d("Hard_hat", conf=0.4), _d("No-Helmet", conf=0.7), _d("Vest", (30, 80, 70, 140))]
    assert evaluate(dets, ROLES)[0].items["helmet"] is ItemStatus.MISSING
