"""The fine layer of the one skeleton. docs/skeleton.md has the rules."""

import itertools
from dataclasses import replace
from functools import cache
from math import acos, atan2, cos, degrees, dist, isfinite, radians, sin

import pytest

from formless import detail as fine
from formless.builds import BUILDS
from formless.detail import (
    ACROMION,
    BACK,
    BLADE,
    CLAVICLE,
    DIGITS,
    ELEVATION,
    INFERRED,
    LINKS,
    RAISE,
    RIGID,
    SPINE,
    UPRIGHT,
    UPWARD,
    detail,
    frame,
    skeleton,
)
from formless.intent import dot, minus, stand, unit
from formless.mannequin import FLAT, Depth, solve, spin
from formless.poses import POSES
from formless.space import INTENTS

SIDES = ("left", "right")
ALL = INTENTS | POSES
CASES = list(itertools.product(ALL, BUILDS))
MILD = [(name, build) for name in ("waiting", "hope", "akimbo") for build in BUILDS]


@cache
def posed(name, build="standard"):
    return stand(ALL[name], build=BUILDS[build])


@cache
def whole(name, build="standard"):
    return skeleton(posed(name, build), BUILDS[build])


def lifted(side, angle, build=FLAT):
    """An upright figure that lifts one arm to its own side by an angle."""
    i, sign = SIDES.index(side), 1 if side == "right" else -1
    arms = [(0, 0, 0), (0, 0, 0)]
    arms[i] = (sign * angle,) * 3
    stance = replace(UPRIGHT, arms=tuple(arms))
    points = solve(stance, build)
    return points, detail(points, stance, build)


def upward(points, fine_points, side):
    """Degrees by which the inner edge of the blade leans away from the spine."""
    side_way, up, _ = frame(points, "shoulder", "waist", "chest")
    edge = minus(fine_points[f"{side}.inferior"], fine_points[f"{side}.medial"])
    sign = 1 if side == "right" else -1
    return degrees(atan2(sign * dot(edge, side_way), -dot(edge, up)))


# Every pose of every build


@pytest.mark.parametrize("name, build", CASES)
def test_every_pose_of_every_build_has_every_point(name, build):
    stance, sizes = posed(name, build), BUILDS[build]
    joints = solve(stance, sizes)
    points = whole(name, build)
    assert {k: points[k] for k in joints} == joints
    extra = set(points) - set(joints)
    assert len(extra) == 25 + 2 + 2 * (5 + 20)
    assert {name for link in LINKS for name in link} <= set(points)
    assert all(isfinite(c) for p in points.values() for c in p)
    assert points.inferred == INFERRED <= extra


def test_the_inferred_points_are_the_blade_and_the_fingers():
    names = {
        f"{side}.{k}"
        for side in SIDES
        for k in (
            "ac",
            *BLADE,
            *(
                f"{digit}.{joint}"
                for digit, joints in DIGITS.items()
                for joint in joints
            ),
        )
    }
    assert INFERRED == names
    assert len(INFERRED) == 48
    assert not INFERRED & {*BACK, "sternum", "xiphoid", "left.sc", "right.sc"}
    assert detail(solve(UPRIGHT), UPRIGHT).inferred == INFERRED


# Lengths


@pytest.mark.parametrize("build", BUILDS)
def test_no_bone_changes_its_length_with_the_pose(build):
    sizes = BUILDS[build]
    rest = skeleton(UPRIGHT, sizes)
    for name in ALL:
        points = whole(name, build)
        for a, b in RIGID:
            assert dist(points[a], points[b]) == pytest.approx(
                dist(rest[a], rest[b]), abs=1e-6
            ), (name, a, b)
        for side in SIDES:
            collar = dist(points[f"{side}.sc"], points[f"{side}.ac"])
            assert collar == pytest.approx(CLAVICLE * sizes.shoulder)


@pytest.mark.parametrize("build", BUILDS)
def test_every_size_follows_the_build(build):
    sizes, here, base = (
        BUILDS[build],
        skeleton(UPRIGHT, BUILDS[build]),
        skeleton(UPRIGHT),
    )
    for a, b in RIGID:
        scale = (
            sizes.arm[2] / FLAT.arm[2] if "wrist" in a or a.count(".") == 2 else None
        )
        scale = scale or sizes.shoulder / FLAT.shoulder
        assert dist(here[a], here[b]) == pytest.approx(scale * dist(base[a], base[b]))
    for side in SIDES:
        tips = [here[f"{side}.{digit}.tip"] for digit in DIGITS]
        reach = [dist(here[f"{side}.wrist"], tip) for tip in tips]
        assert 0.6 * sizes.arm[2] < max(reach) <= sizes.arm[2]


def test_the_straight_middle_finger_ends_at_the_hand_end():
    knuckle, _, bones, _ = fine.FINGERS["middle"]
    assert knuckle[0] + sum(bones) == pytest.approx(1, abs=0.005)


# The spine


@pytest.mark.parametrize("name, build", [("upright", b) for b in BUILDS] + MILD)
def test_the_neck_and_the_loins_bow_ahead_and_the_chest_bows_back(name, build):
    sizes = BUILDS[build]
    stance = UPRIGHT if name == "upright" else posed(name, build)
    points = skeleton(stance, sizes)
    chest = frame(points, "shoulder", "waist", "chest")
    hips = frame(points, "hip", "pelvis", "waist")

    def bow(first, middle, last, ahead):
        chord = unit(minus(points[last], points[first]))
        off = minus(points[middle], points[first])
        return dot(minus(off, tuple(dot(off, chord) * c for c in chord)), ahead)

    assert bow("C1", "C4", "C7", chest[2]) > 0.02 * sizes.shoulder
    assert bow("T1", "T7", "T12", chest[2]) < -0.1 * sizes.shoulder
    assert bow("L1", "L3", "sacrum", hips[2]) > 0.1 * sizes.shoulder


@pytest.mark.parametrize("name, build", CASES)
def test_the_spine_stays_in_the_back_of_the_trunk(name, build):
    sizes, points = BUILDS[build], whole(name, build)
    line = [points[k] for k in fine.AXIS]
    for key in (*SPINE, "sacrum"):
        gap = min(
            dist(points[key], fine.nearest(points[key], a, b))
            for a, b in itertools.pairwise(line)
        )
        assert gap < 0.62 * sizes.shoulder, key
    chest = frame(points, "shoulder", "waist", "chest")
    for key in ("T3", "T6", "T9"):
        behind = dot(minus(points[key], points["sternum"]), chest[2])
        assert behind < -0.5 * sizes.shoulder
    assert dot(minus(points["xiphoid"], points["sternum"]), chest[1]) < 0


def test_the_spine_follows_a_bend_and_a_turn():
    stance = replace(UPRIGHT, depth=Depth())
    straight = skeleton(stance)
    bent = skeleton(replace(stance, spine=(0, 30, 30, 30)))
    assert bent["T6"][0] > straight["T6"][0] + 20
    assert bent["L4"] == pytest.approx(straight["L4"], abs=4)
    turned = skeleton(replace(stance, depth=Depth(turn=(0, 40))))
    assert turned["sacrum"] == pytest.approx(straight["sacrum"], abs=1e-6)
    lean = [turned[k][0] - straight[k][0] for k in ("L5", "L3", "L1", "T12", "T6")]
    assert lean == sorted(lean) and lean[0] > 0
    assert lean[-1] == pytest.approx(-BACK["T6"][2] * FLAT.shoulder * sin(radians(40)))


# The shoulder girdle


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("build", BUILDS)
def test_the_girdle_follows_a_rising_arm(side, build):
    sizes = BUILDS[build]
    turns, rises, heights, rest = [], [], [], None
    for angle in range(0, 181, 5):
        points, found = lifted(side, angle, sizes)
        assert points == solve(UPRIGHT, sizes) | {
            k: p for k, p in points.items() if k.startswith(f"{side}.")
        }
        sc, ac = found[f"{side}.sc"], found[f"{side}.ac"]
        assert dist(sc, ac) == pytest.approx(CLAVICLE * sizes.shoulder)
        turns.append(upward(points, found, side))
        way = unit(minus(ac, sc))
        rest = rest or way
        rises.append(degrees(acos(min(1, dot(way, rest)))))
        heights.append(ac[1])
    for row, total in ((turns, UPWARD), (rises, ELEVATION)):
        steps = [b - a for a, b in itertools.pairwise(row)]
        assert min(steps) > -1e-9
        inside = [
            step
            for angle, step in zip(range(0, 181, 5), steps)
            if RAISE[0] <= angle and angle + 5 <= RAISE[1]
        ]
        assert min(inside) > 0.1
        assert row[-1] - row[0] == pytest.approx(total, abs=1e-6)
    assert (
        heights == sorted(heights) and heights[-1] > heights[0] + 0.1 * sizes.shoulder
    )


def test_a_hanging_arm_has_the_end_of_the_collar_bone_over_its_joint():
    points, found = lifted("left", 0)
    for side in SIDES:
        ac, joint = found[f"{side}.ac"], points[f"{side}.shoulder"]
        assert dist(ac, joint) == pytest.approx(ACROMION * FLAT.shoulder)
        assert ac[1] > joint[1]
    high = lifted("left", 150)[1]
    assert dist(high["left.ac"], points["left.shoulder"]) < 0.36 * FLAT.shoulder
    assert high["right.ac"] == pytest.approx(found["right.ac"])


def test_the_two_sides_are_mirror_images():
    for angle in (0, 60, 140):
        _, left = lifted("left", angle)
        _, right = lifted("right", angle)
        for key, (x, y, z) in left.items():
            if key.startswith("left."):
                twin = right["right." + key.removeprefix("left.")]
                assert twin == pytest.approx((-x, y, z), abs=1e-9), key


# Sides and axes


def test_left_is_the_left_of_the_front_picture():
    points = skeleton(replace(UPRIGHT, depth=Depth(head=0)))
    for key, p in points.items():
        if key.endswith((".heel", ".toe")):
            continue
        if key.startswith("left."):
            assert p[0] < 0, key
        elif key.startswith("right."):
            assert p[0] > 0, key
        elif key not in ("head",):
            assert p[0] == pytest.approx(0), key
    assert all(points[k][2] < 0 for k in (*SPINE, "sacrum"))
    assert points["sternum"][2] > 0 and points["xiphoid"][2] > 0
    for side in SIDES:
        assert points[f"{side}.sc"][2] > 0 > points[f"{side}.medial"][2]
        assert points[f"{side}.thumb.tip"][2] > points[f"{side}.little.tip"][2]
        assert abs(points[f"{side}.sc"][0]) < abs(points[f"{side}.ac"][0])


# The hands


@pytest.mark.parametrize(
    "name, side, target",
    [
        ("akimbo", "left", "waist"),
        ("akimbo", "right", "waist"),
        ("wind", "left", "head"),
    ],
)
@pytest.mark.parametrize("build", BUILDS)
def test_a_palm_on_the_body_faces_it(name, side, target, build):
    sizes, points = BUILDS[build], whole(name, build)
    chest = frame(points, "shoulder", "waist", "chest")
    _, _, out = fine.palm(points, side, chest, sizes)
    middle = fine.mix(points[f"{side}.wrist"], points[f"{side}.hand"], 0.5)
    spot = points[target]
    if target != "head":
        spot = fine.nearest(middle, points["pelvis"], points[target])
    assert dot(out, unit(minus(spot, middle))) > 0.8
    curl = minus(points[f"{side}.middle.tip"], points[f"{side}.middle.mcp"])
    assert dot(curl, out) > 0


def test_the_thumb_of_a_bent_arm_lies_on_the_side_of_the_upper_arm():
    stance = replace(UPRIGHT, arms=((0, 0, 0), (0, 0, 0)))
    depth = Depth(arms=((0, 80, 80), (0, 80, 80)))
    points = skeleton(replace(stance, depth=depth))
    for side in SIDES:
        thumb = minus(points[f"{side}.thumb.tip"], points[f"{side}.little.tip"])
        assert thumb[1] > 10
        palm = minus(points[f"{side}.middle.tip"], points[f"{side}.middle.mcp"])
        assert palm[0] * points[f"{side}.wrist"][0] < 0


# The whole figure turns and moves


@pytest.mark.parametrize("name", ["late", "wind", "laces", "chin", "arms_out"])
@pytest.mark.parametrize("angle", [-110, 35, 180])
def test_the_fine_points_turn_with_the_figure(name, angle):
    stance = posed(name)
    here, there = whole(name), skeleton(spin(stance, angle))
    ox, _, oz = here["pelvis"]
    c, s = cos(radians(angle)), sin(radians(angle))
    for key, (x, y, z) in here.items():
        x, z = x - ox, z - oz
        want = (ox + x * c - z * s, y, oz + x * s + z * c)
        assert there[key] == pytest.approx(want, abs=1e-6), key


def test_the_fine_points_move_with_the_figure():
    stance = posed("chin")
    here = whole("chin")
    depth = replace(stance.depth, hip_z=stance.depth.hip_z + 70)
    there = skeleton(replace(stance, hip_x=stance.hip_x - 40, depth=depth))
    for key, (x, y, z) in here.items():
        assert there[key] == pytest.approx((x - 40, y, z + 70), abs=1e-6), key


def test_one_millimetre_scale():
    tall = FLAT.ankle + sum(FLAT.leg) + sum(FLAT.spine)
    assert solve(UPRIGHT)["head"][1] == pytest.approx(tall)
    assert fine.MM * tall == pytest.approx(1600)
