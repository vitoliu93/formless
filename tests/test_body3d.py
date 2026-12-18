import itertools
from math import dist

import pytest

from formless.body3d import ARM, BODY, LINKS, SPINE, joint
from formless.rig3d import POSE
from formless.views import VIEWS, camera


def test_spine():
    assert len(SPINE) == 24
    assert all(BODY[a][1] > BODY[b][1] for a, b in itertools.pairwise(SPINE))
    for a, b, c, sign in [
        ("C1", "C4", "C7", 1),
        ("T1", "T6", "T12", -1),
        ("L1", "L3", "L5", 1),
    ]:
        t = (BODY[b][1] - BODY[a][1]) / (BODY[c][1] - BODY[a][1])
        chord = BODY[a][2] + t * (BODY[c][2] - BODY[a][2])
        assert sign * (BODY[b][2] - chord) > 0


def test_lengths():
    for a, b in LINKS:
        assert dist(BODY[a], BODY[b]) > 0
        if a in ("left.hip", "left.knee", "left.ankle", "left.heel", "left.toe"):
            assert BODY[a] == POSE[a]
            continue
        if a.startswith("left.") and b.startswith("left."):
            assert dist(BODY[a], BODY[b]) == pytest.approx(
                dist(
                    BODY[a.replace("left.", "right.")],
                    BODY[b.replace("left.", "right.")],
                )
            )
    assert dist(BODY["left.sc"], BODY["left.ac"]) == pytest.approx(160)
    assert BODY["left.ac"][1] > BODY["right.ac"][1]
    assert BODY["left.inferior"][0] > abs(BODY["right.inferior"][0])
    for side in ["left.", "right."]:
        assert dist(BODY[side + "shoulder"], BODY[side + "elbow"]) == pytest.approx(
            ARM[0]
        )
        assert dist(BODY[side + "elbow"], BODY[side + "wrist"]) == pytest.approx(ARM[1])
    with pytest.raises(ValueError):
        joint((0, 0, 0), (0, 0, 600), (0, 1, 0))


def test_contact_and_fixed_landmarks():
    for _, yaw, pitch in VIEWS:
        cam = camera(yaw, pitch)
        for k in (
            "head",
            "forehead",
            "pelvis",
            "left.wrist",
            "right.wrist",
            "left.ankle",
            "right.ankle",
        ):
            assert cam.project(BODY[k]) == cam.project(POSE[k])
        assert cam.project(BODY["left.index.tip"]) == cam.project(POSE["forehead"])
