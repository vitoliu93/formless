from dataclasses import replace
from math import cos, dist, radians, sin, sqrt

import pytest

from formless.mannequin import FLAT, Depth, solve
from formless.mannequin_views import camera
from formless.measurement import landmarks
from formless.space import SPACE
from formless.stances import GROUND, STANCES, WAITING, build

ALL = STANCES | WAITING
BONES = {
    ("pelvis", "waist"): FLAT.spine[0],
    ("chest", "neck"): FLAT.spine[2],
    ("left.shoulder", "left.elbow"): FLAT.arm[0],
    ("right.elbow", "right.wrist"): FLAT.arm[1],
    ("left.wrist", "left.hand"): FLAT.arm[2],
    ("right.hip", "right.knee"): FLAT.leg[0],
    ("left.knee", "left.ankle"): FLAT.leg[1],
    ("left.hip", "right.hip"): FLAT.pelvis,
    ("left.shoulder", "right.shoulder"): 2 * FLAT.shoulder,
}


def drawn_before(s):
    """The stance formulas as they were before the figure moved into space."""

    def move(origin, length, angle, up=False):
        a = radians(angle)
        return origin[0] + length * sin(a), origin[1] + (
            -1 if up else 1
        ) * length * cos(a)

    heights = [
        GROUND - 60 - 318 * cos(radians(a)) - 286 * cos(radians(b)) for a, b in s.legs
    ]
    dx = sqrt(114**2 - (heights[0] - heights[1]) ** 2) / 2
    hips = [(s.hip_x - dx, heights[0]), (s.hip_x + dx, heights[1])]
    points = {}
    points["waist"] = move(
        ((hips[0][0] + hips[1][0]) / 2, sum(heights) / 2), 108, s.spine[0], True
    )
    chest = move(points["waist"], 188, s.spine[1], True)
    points["neck"] = move(chest, 57, s.spine[2], True)
    points["head"] = move(points["neck"], 105, s.spine[3], True)
    for i, side in enumerate(("left", "right")):
        p = points[f"{side}.shoulder"] = move(chest, (-84, 84)[i], 90 - s.shoulders)
        for name, length, angle in zip(
            ("elbow", "wrist", "hand"), (160, 145, 62), s.arms[i]
        ):
            p = points[f"{side}.{name}"] = move(p, length, angle)
        p = points[f"{side}.hip"] = hips[i]
        for name, length, angle in zip(("knee", "ankle"), (318, 286), s.legs[i]):
            p = points[f"{side}.{name}"] = move(p, length, angle)
        points[f"{side}.heel"] = (p[0] + 32, GROUND)
        points[f"{side}.toe"] = (p[0] - 94, GROUND)
    return points


@pytest.mark.parametrize("name", ALL)
def test_front_view_is_the_old_drawing(name):
    new, old = landmarks(build(ALL[name])), drawn_before(ALL[name])
    assert new.keys() == old.keys()
    for key, point in old.items():
        assert new[key] == pytest.approx(point, abs=1e-9)


@pytest.mark.parametrize("name", SPACE)
def test_depth_keeps_every_bone_length(name):
    flat, deep = solve(ALL[name]), solve(SPACE[name])
    for (a, b), length in BONES.items():
        assert dist(flat[a], flat[b]) == pytest.approx(length)
        assert dist(deep[a], deep[b]) == pytest.approx(length)
    assert all(p[2] == 0 for p in flat.values())
    for side in ("left", "right"):
        assert deep[f"{side}.ankle"][1] == pytest.approx(FLAT.ankle)
        assert deep[f"{side}.heel"][1] == deep[f"{side}.toe"][1] == 0
        assert deep[f"{side}.toe"][2] > deep[f"{side}.heel"][2]


def test_depth_leans_to_the_viewer_and_shortens_the_front_view():
    s = STANCES["waiting"]
    deep = solve(s, depth=Depth(arms=((60, 0, 0), (0, 0, 0))))
    flat = solve(s)
    assert deep["left.elbow"][2] == pytest.approx(FLAT.arm[0] * sin(radians(60)))
    seen = dist(deep["left.shoulder"][:2], deep["left.elbow"][:2])
    assert seen == pytest.approx(FLAT.arm[0] / 2)
    assert deep["right.elbow"] == flat["right.elbow"]


def test_left_is_the_left_of_the_front_view():
    points = solve(STANCES["waiting"])
    front, back = camera(points, 0, 0), camera(points, 180, 0)
    left, right = points["left.shoulder"], points["right.shoulder"]
    assert front.project(left)[0] < front.project(right)[0]
    assert back.project(left)[0] > back.project(right)[0]


def test_build_is_a_style_choice():
    s = STANCES["waiting"]
    short = solve(s, replace(FLAT, leg=(250, 230)))
    assert short["pelvis"][1] < solve(s)["pelvis"][1] - 100
    assert short["left.heel"][1] == 0
    assert dist(short["left.hip"], short["left.knee"]) == pytest.approx(250)
