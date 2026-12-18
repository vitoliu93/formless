from dataclasses import replace
from pathlib import Path

import pytest

from formless.pose import Pose, Side, curve
from formless.pose_study import report, study
from formless.replay import Recording


def test_symmetric_mass():
    left = Side(*[(400, 500)] * 9)
    right = Side(*[(600, 500)] * 9)
    pose = Pose((1000, 1460), (500, 500), (500, 500), (500, 500), left, right, "right")
    assert pose.center() == (500, 500)
    with pytest.raises(ValueError):
        pose.projection()
    assert replace(pose, head=(600, 500)).center() == (508, 500)


def test_straight_gesture():
    assert curve([(0, 0), (2, 2), (4, 4)], steps=2) == [(0, 0), (2, 2), (4, 4)]


def test_wind(tmp_path):
    pose = Pose.load(Path(__file__).parents[1] / "examples/wind.json")
    values = report(pose)
    assert values["shoulder_deg"] > 0 > values["pelvis_deg"]
    assert values["inside"]
    assert values["projection"] == pytest.approx((pose.center()[0], 1319))
    other = replace(pose, support="left")
    assert not other.projection()[1]
    assert other.center() == pose.center()
    assert other.action()[-1] != pose.action()[-1]
    study(pose, None, tmp_path)
    recording = Recording.load(tmp_path / "action.json")
    assert len(recording.strokes) == 1
    assert recording.reference().getextrema()[0][0] < 220
