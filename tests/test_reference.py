import pytest

from formless.reference import MARKS, angle, measure


def test_calibration_exclusions():
    a = measure("late", MARKS["late"])
    assert a["unscored"]["right.wrist"] == "missing"
    assert len(a["errors"]) == 8
    assert not a["single_view"]["short"]
    b = measure("wind", MARKS["wind"])
    assert set(b["errors"]) == {"left.elbow", "left.wrist", "head"}
    assert b["unscored"]["right.elbow"] == "excluded"
    raw = measure("wind", MARKS["wind"], False)
    assert b["projected"]["head"] == raw["projected"]["head"]
    assert b["projected"]["left.wrist"] != raw["projected"]["left.wrist"]


def test_known_angle():
    assert angle(
        {"left.shoulder": (0, 1), "left.elbow": (0, 0), "left.wrist": (2, 0)}
    ) == pytest.approx(90)
