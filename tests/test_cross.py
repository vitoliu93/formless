import pytest

from formless.mannequin import solve
from formless.sound import ARM_BONES, LEG_BONES, cross, mix, span
from formless.space import TURNED


def figure():
    return solve(TURNED["hope"])


def lay_across(points, side, bone, target):
    """Put one bone of an arm straight through the point target, along Z."""
    x, y, z = target
    a, b = {"forearm": ("elbow", "wrist"), "hand": ("wrist", "hand")}[bone]
    points[f"{side}.{a}"] = (x, y, z - 70)
    points[f"{side}.{b}"] = (x, y, z + 70)


def apart_from_all(side):
    """A figure whose one arm hangs far from the rest, to build a case on."""
    points = figure()
    for i, name in enumerate(("shoulder", "elbow", "wrist", "hand")):
        points[f"{side}.{name}"] = (900.0, 900.0 - 100 * i, 0.0)
    return points


def middle(points, a, b):
    return mix(points[a], points[b], 0.5)


@pytest.mark.parametrize("name", TURNED)
def test_baseline_stances_are_clear(name):
    assert cross(solve(TURNED[name])) == []


@pytest.mark.parametrize(
    ("side", "a", "b", "expected"),
    [
        ("left", "right.shoulder", "right.elbow", "左前臂穿过右上臂"),
        ("right", "left.shoulder", "left.elbow", "右前臂穿过左上臂"),
        ("left", "right.elbow", "right.wrist", "左前臂穿过右前臂"),
        ("left", "left.hip", "left.knee", "左前臂穿过左大腿"),
        ("left", "right.hip", "right.knee", "左前臂穿过右大腿"),
        ("right", "right.knee", "right.ankle", "右前臂穿过右小腿"),
    ],
)
def test_forearm_through_a_bone(side, a, b, expected):
    points = figure()
    lay_across(points, side, "forearm", middle(points, a, b))
    # A very short hand stays with the wrist.
    points[f"{side}.hand"] = tuple(c + 1 for c in points[f"{side}.wrist"])
    assert expected in cross(points)


def test_hand_is_named_first_and_each_pair_once():
    points = apart_from_all("left")
    lay_across(points, "left", "hand", (900.0, 650.0, 0.0))
    points["left.elbow"] = (900.0, 650.0, -300.0)
    for name, y in (("shoulder", 650.0), ("elbow", 650.0)):
        points[f"right.{name}"] = (800.0 if name == "shoulder" else 1000.0, y, 0.0)
    points["right.wrist"] = (1000.0, 300.0, 300.0)
    points["right.hand"] = (1000.0, 200.0, 300.0)
    assert cross(points) == ["左手穿过右上臂"]


def test_bones_of_one_arm_are_not_compared():
    points = apart_from_all("left")
    points["left.hand"] = points["left.shoulder"]
    points["left.wrist"] = (900.0, 800.0, 1.0)
    assert cross(points) == []


def test_radii_follow_the_contract():
    assert [bone[-1] for bone in ARM_BONES + LEG_BONES] == [12, 9, 5, 26, 16]


@pytest.mark.parametrize(("off", "expected"), [(10.7, True), (10.9, False)])
def test_threshold_is_six_tenths_of_the_radii(off, expected):
    points = apart_from_all("left")
    for name, x in (("elbow", 800.0), ("wrist", 1000.0)):
        points[f"left.{name}"] = (x, 500.0, 0.0)
    points["left.shoulder"] = (600.0, 500.0, 0.0)
    points["left.hand"] = (1100.0, 500.0, 0.0)
    points["right.elbow"] = (900.0, 500.0 + off, -70.0)
    points["right.wrist"] = (900.0, 500.0 + off, 70.0)
    points["right.shoulder"] = (900.0, 800.0, -70.0)
    points["right.hand"] = (900.0, 800.0, 70.0)
    assert ("左前臂穿过右前臂" in cross(points)) is expected


@pytest.mark.parametrize(
    ("a", "b", "c", "d", "expected"),
    [
        ((0, 0, 0), (10, 0, 0), (2, 3, 0), (8, 3, 0), 3),
        ((0, 0, 0), (10, 0, 0), (13, 4, 0), (20, 4, 0), 5),
        ((-5, 0, 0), (5, 0, 0), (0, -5, 0), (0, 5, 0), 0),
        ((-5, 0, 0), (5, 0, 0), (0, -5, 2), (0, 5, 2), 2),
        ((0, 0, 0), (10, 0, 0), (13, 4, 0), (13, 20, 0), 5),
    ],
    ids=["parallel", "parallel-apart", "crossing", "skew", "endpoints"],
)
def test_distance_between_segments(a, b, c, d, expected):
    assert span(a, b, c, d) == pytest.approx(expected)
