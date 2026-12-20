"""The fine layer of the one skeleton. docs/skeleton.md has the rules."""

import itertools
from dataclasses import replace
from functools import cache
from math import atan2, cos, degrees, dist, hypot, isfinite, radians, sin

import pytest

from formless import detail as fine
from formless.builds import BUILDS
from formless.detail import (
    ACROMION,
    BACK,
    BLADE,
    CLAVICLE,
    INFERRED,
    LINKS,
    RAISE,
    RIGID,
    SPINE,
    UPRIGHT,
    detail,
    frame,
    skeleton,
)
from formless.intent import across, dot, minus, outward, stand, unit
from formless.mannequin import FLAT, Depth, solve, spin
from formless.motion import jumps, play
from formless.moves import MOVES
from formless.poses import POSES
from formless.shells import HIPS, RIBS, depth, shells
from formless.sound import mix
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
    """Degrees of the inner edge of the blade from straight down, seen along the
    line from the shoulder joint to the outer end of the collar bone."""
    chest = frame(points, "shoulder", "waist", "chest")
    sign = outward(side)
    joint = points[f"{side}.shoulder"]
    axis = unit(minus(fine_points[f"{side}.ac"], joint))
    wide = across(tuple(sign * c for c in chest[0]), axis)
    high = tuple(sign * c for c in fine.cross(axis, wide))
    edge = minus(fine_points[f"{side}.inferior"], fine_points[f"{side}.medial"])
    return degrees(atan2(dot(edge, wide), -dot(edge, high)))


def nearest(p, a, b):
    ab = minus(b, a)
    return mix(a, b, max(0, min(1, dot(minus(p, a), ab) / dot(ab, ab))))


# Every pose of every build


@pytest.mark.parametrize("name, build", CASES)
def test_every_pose_of_every_build_has_every_point(name, build):
    stance, sizes = posed(name, build), BUILDS[build]
    joints = solve(stance, sizes)
    points = whole(name, build)
    assert {k: points[k] for k in joints} == joints
    extra = set(points) - set(joints)
    assert len(extra) == 25 + 2 + 2 * 5 == 37
    assert {name for link in LINKS for name in link} <= set(points)
    assert all(isfinite(c) for p in points.values() for c in p)
    assert points.inferred == INFERRED <= extra


def test_the_inferred_points_are_the_end_of_the_collar_bone_and_the_blade():
    names = {
        f"{side}.{k}" for side in SIDES for k in ("ac", "ridge", "medial", "inferior")
    }
    assert INFERRED == names
    assert len(INFERRED) == 8
    assert not INFERRED & {*BACK, "sternum", "xiphoid", "left.sc", "right.sc"}
    assert detail(solve(UPRIGHT), UPRIGHT, FLAT).inferred == INFERRED


def test_the_hand_is_the_one_bone_of_the_mannequin():
    joints = solve(UPRIGHT)
    points = skeleton(UPRIGHT)
    for side in SIDES:
        mine = {k for k in points if k.startswith(f"{side}.")}
        assert mine - set(joints) == {
            f"{side}.{k}" for k in ("sc", "ac", "ridge", "medial", "inferior")
        }
    assert not any(k.count(".") > 1 for k in points)
    assert not any("wrist" in k or "hand" in k for link in LINKS for k in link)


# The chains, written out here on their own

CHAINS = [
    chain
    for side in SIDES
    for chain in (
        ("head", "C1", "C2", "C3", "C4", "C5", "C6", "C7"),
        ("C7", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11"),
        ("T11", "T12", "L1", "L2", "L3", "L4", "L5", "sacrum", "pelvis"),
        ("T3", "sternum", "xiphoid"),
        ("sternum", f"{side}.sc", f"{side}.ac"),
        (f"{side}.ac", f"{side}.ridge", f"{side}.medial", f"{side}.inferior"),
        (f"{side}.ac", f"{side}.shoulder", f"{side}.inferior"),
        (f"{side}.shoulder", f"{side}.ridge"),
    )
]
STIFF = [
    pair
    for side in SIDES
    for pair in (
        *itertools.combinations(
            (f"{side}.{k}" for k in ("shoulder", "ac", "ridge", "medial", "inferior")),
            2,
        ),
        (f"{side}.sc", f"{side}.ac"),
    )
]


def test_the_lines_are_the_chains_written_out_here():
    want = {pair for chain in CHAINS for pair in itertools.pairwise(chain)}
    assert set(LINKS) == want
    assert len(LINKS) == len(want) == 26 + 2 + 2 * (2 + 3 + 2 + 1)
    assert set(RIGID) == set(STIFF)
    assert len(RIGID) == len(STIFF) == 2 * (10 + 1)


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
            tip = dist(points[f"{side}.ac"], points[f"{side}.shoulder"])
            assert tip == pytest.approx(ACROMION * sizes.shoulder)


def test_another_build_than_the_one_of_the_joints_is_refused():
    child = BUILDS["child"]
    joints = solve(UPRIGHT, child)
    assert detail(joints, UPRIGHT, child)
    with pytest.raises(ValueError, match="与比例不符"):
        detail(joints, UPRIGHT, FLAT)
    with pytest.raises(ValueError, match="与比例不符"):
        detail(solve(UPRIGHT), UPRIGHT, BUILDS["broad"])
    with pytest.raises(TypeError):
        detail(joints, UPRIGHT)


@pytest.mark.parametrize("build", BUILDS)
def test_every_size_follows_the_build(build):
    sizes, here, base = (
        BUILDS[build],
        skeleton(UPRIGHT, BUILDS[build]),
        skeleton(UPRIGHT),
    )
    for a, b in RIGID:
        assert dist(here[a], here[b]) == pytest.approx(
            sizes.shoulder / FLAT.shoulder * dist(base[a], base[b])
        )


@pytest.mark.parametrize("name, build", CASES)
def test_the_vertebrae_follow_each_other_down_the_back(name, build):
    points = whole(name, build)
    order = ["head", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    order += [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]
    order += ["sacrum"]
    assert order[1:-1] == list(SPINE) and order[1:] == list(BACK)
    places = [bone + t for bone, t, _ in BACK.values()]
    assert places == sorted(places, reverse=True) and len(set(places)) == len(places)
    steps = [minus(points[b], points[a]) for a, b in itertools.pairwise(order)]
    assert min(hypot(*s) for s in steps[1:]) > 0.04 * BUILDS[build].shoulder
    for one, two in itertools.pairwise(steps):
        assert dot(unit(one), unit(two)) > 0.5, name
    # Each one lies lower along the line of the trunk than the one before.
    line = [points[k] for k in fine.AXIS]

    def place(p):
        best = min(
            (dist(p, nearest(p, a, b)), i, a, b)
            for i, (a, b) in enumerate(itertools.pairwise(line))
        )
        _, i, a, b = best
        return i + dot(minus(p, a), minus(b, a)) / dist(a, b) ** 2

    down = [place(points[k]) for k in order[1:]]
    assert all(a > b for a, b in itertools.pairwise(down)), name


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
            dist(points[key], nearest(points[key], a, b))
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
    turns, heights, blades = [], [], []
    for angle in range(0, 181, 5):
        points, found = lifted(side, angle, sizes)
        assert points == solve(UPRIGHT, sizes) | {
            k: p for k, p in points.items() if k.startswith(f"{side}.")
        }
        sc, ac = found[f"{side}.sc"], found[f"{side}.ac"]
        joint = points[f"{side}.shoulder"]
        assert dist(sc, ac) == pytest.approx(CLAVICLE * sizes.shoulder)
        assert dist(ac, joint) == pytest.approx(ACROMION * sizes.shoulder)
        turns.append(upward(points, found, side))
        heights.append(ac[1] - joint[1])
        blades.append([found[f"{side}.{k}"] for k in BLADE])
    steps = [b - a for a, b in itertools.pairwise(turns)]
    assert min(steps) > -1e-9
    inside = [
        step
        for angle, step in zip(range(0, 181, 5), steps)
        if RAISE[0] <= angle and angle + 5 <= RAISE[1]
    ]
    assert min(inside) > 0.1
    assert turns[-1] - turns[0] == pytest.approx(27, abs=1e-6)
    assert heights == sorted(heights)
    # The end of the collar bone comes up its circle.
    assert heights[-1] - heights[0] > 0.04 * sizes.shoulder
    assert heights[-1] == pytest.approx(max(heights))
    # The blade is one stiff piece: its three points keep their distances.
    for a, b in itertools.combinations(range(3), 2):
        spans = [dist(row[a], row[b]) for row in blades]
        assert max(spans) - min(spans) < 1e-9


def test_a_hanging_arm_has_the_end_of_the_collar_bone_over_its_joint():
    points, found = lifted("left", 0)
    chest = frame(points, "shoulder", "waist", "chest")
    for side in SIDES:
        ac, joint = found[f"{side}.ac"], points[f"{side}.shoulder"]
        assert dist(ac, joint) == pytest.approx(ACROMION * FLAT.shoulder)
        assert ac[1] > joint[1] and dot(minus(ac, joint), chest[2]) > 0
        # The blade lies behind the joint, its lower end below and nearer the spine.
        for key in BLADE:
            assert found[f"{side}.{key}"][2] < joint[2]
            assert abs(found[f"{side}.{key}"][0]) < abs(joint[0])
        assert found[f"{side}.inferior"][1] < found[f"{side}.medial"][1] - 40
    high = lifted("left", 150)[1]
    assert high["left.ac"][1] > found["left.ac"][1]
    assert high["right.ac"] == pytest.approx(found["right.ac"])


@pytest.mark.parametrize("name, build", CASES)
def test_the_shoulder_piece_is_stiff_in_every_pose(name, build):
    sizes = BUILDS[build]
    rest, points = skeleton(UPRIGHT, sizes), whole(name, build)
    for a, b in STIFF:
        assert dist(points[a], points[b]) == pytest.approx(
            dist(rest[a], rest[b]), abs=1e-6
        ), (a, b)
        assert dist(rest[a], rest[b]) > 0.1 * sizes.shoulder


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
        assert abs(points[f"{side}.sc"][0]) < abs(points[f"{side}.ac"][0])


# Small changes


@pytest.mark.parametrize("build", BUILDS)
def test_small_changes_of_a_pose_move_the_fine_points_a_little(build):
    sizes = BUILDS[build]
    for name in ALL:
        stance = posed(name, build)
        here = whole(name, build)
        joints = solve(stance, sizes)
        for i, bone, by in itertools.product(range(2), (0, 2), (1e-4, -1e-4)):
            arms = [list(a) for a in stance.arms]
            arms[i][bone] += by
            near = replace(stance, arms=tuple(tuple(a) for a in arms))
            moved = max(
                dist(a, b) for a, b in zip(solve(near, sizes).values(), joints.values())
            )
            there = skeleton(near, sizes)
            shift = max(dist(there[k], here[k]) for k in here if k not in joints)
            if bone:
                # The hand does not move the spine or the girdle.
                assert shift < 1e-9, name
            else:
                assert shift < 20 * moved + 1e-9, name


# The blade and the drawn rib cage

FLOOR = {"standard": 0.767, "tall": 0.772, "broad": 0.748, "child": 0.764}
"""How deep a point of a blade lies in the drawn rib cage at its worst, in the
poses of each build. 1 is the surface. docs/skeleton.md has it as a limit."""
MOVING = 0.897
"""The same at the worst frame of the movements."""


def blades(stance, sizes):
    """The least depth of the points of both blades, and of a side that hangs."""
    joints = solve(stance, sizes)
    points = detail(joints, stance, sizes)
    _, ribs, _ = shells(joints, stance, sizes)
    low = hang = 9.0
    for side in SIDES:
        here = min(depth(points[f"{side}.{k}"], ribs) for k in BLADE)
        low = min(low, here)
        if fine.raised(joints, side, ribs[1]) == 0:
            hang = min(hang, here)
    return low, hang


@pytest.mark.parametrize("build", BUILDS)
def test_the_blades_go_no_deeper_into_the_ribs_than_they_do_now(build):
    found = [blades(posed(name, build), BUILDS[build]) for name in ALL]
    assert min(low for low, _ in found) >= FLOOR[build] - 0.001
    # Under an arm that hangs the blade lies outside.
    assert min(hang for _, hang in found) > 1.1


@cache
def played(name, build):
    return play(MOVES[name], build=BUILDS[build])


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("name", MOVES)
def test_the_fine_points_of_a_movement_do_not_jump(name, build):
    sizes = BUILDS[build]
    row = [skeleton(stance, sizes) for stance in played(name, build)]
    joints = set(solve(played(name, build)[0], sizes))
    assert jumps([{k: p for k, p in f.items() if k in joints} for f in row]) == []
    assert jumps(row) == []
    found = [blades(stance, sizes) for stance in played(name, build)]
    assert min(low for low, _ in found) >= MOVING - 0.001
    assert min(hang for _, hang in found) > 1.1


def test_the_shells_are_the_drawn_head_and_trunk():
    assert len(RIBS) == 5 and len(HIPS) == 3
    for sizes in BUILDS.values():
        points = solve(UPRIGHT, sizes)
        head, ribs, hips = shells(points, UPRIGHT, sizes)
        temple = hypot(*sizes.temple)
        assert head[2] == pytest.approx(
            tuple(temple * c for c in (0.819, 1.177, 1.024))
        )
        assert depth(points["head"], head) == 0
        top = fine.plus(points["head"], head[1][1], 1.177 * temple)
        assert depth(top, head) == pytest.approx(1)
        middle = mix(points["waist"], points["chest"], 0.59)
        assert depth(middle, ribs) == 0
        side = fine.plus(middle, ribs[1][0], sizes.shoulder)
        assert depth(side, ribs) == pytest.approx(1 / 0.868)
        wide = fine.plus(
            mix(points["pelvis"], points["waist"], 0.139), hips[1][0], sizes.pelvis
        )
        assert depth(wide, hips) == pytest.approx(1 / 0.770)
        assert depth(points["left.ankle"], ribs) > 1e6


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
