"""The fine layer of the one skeleton. docs/skeleton.md has the rules."""

import itertools
from dataclasses import replace
from functools import cache
from math import asin, atan2, cos, degrees, dist, hypot, isfinite, radians, sin

import pytest

from formless import detail as fine
from formless.builds import BUILDS
from formless.detail import (
    ACROMION,
    BACK,
    BLADE,
    CLAVICLE,
    DIGITS,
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
from formless.motion import jumps, play
from formless.moves import MOVES
from formless.poses import POSES
from formless.sound import audit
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
    assert detail(solve(UPRIGHT), UPRIGHT, FLAT).inferred == INFERRED


# The chains, written out here on their own

FINGER = ("mcp", "pip", "dip", "tip")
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
        (f"{side}.wrist", *(f"{side}.thumb.{k}" for k in ("cmc", "mcp", "ip", "tip"))),
        *(
            (f"{side}.wrist", *(f"{side}.{digit}.{k}" for k in FINGER))
            for digit in ("index", "middle", "ring", "little")
        ),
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
# A relaxed hand in its own axes, as shares of its length: to the fingers, to the
# thumb, out of the palm.
TIPS = {
    "thumb": (0.576, 0.361, 0.213),
    "index": (0.897, 0.150, 0.197),
    "middle": (0.894, 0.000, 0.277),
    "ring": (0.794, -0.123, 0.301),
    "little": (0.650, -0.231, 0.277),
}


def test_the_lines_are_the_chains_written_out_here():
    want = {pair for chain in CHAINS for pair in itertools.pairwise(chain)}
    assert set(LINKS) == want
    assert len(LINKS) == len(want) == 26 + 2 + 2 * (2 + 3 + 2 + 1 + 5 * 4)
    hands = {
        pair
        for chain in CHAINS
        if "wrist" in chain[0]
        for pair in itertools.pairwise(chain)
    }
    assert set(RIGID) == hands | set(STIFF)
    assert len(RIGID) == 2 * (20 + 10 + 1)


@pytest.mark.parametrize("build", BUILDS)
def test_the_tips_of_a_free_hand_stand_where_the_table_puts_them(build):
    sizes = BUILDS[build]
    stance = replace(UPRIGHT, arms=((-70, -70, -70), (70, 70, 70)))
    points = skeleton(stance, sizes)
    chest = frame(points, "shoulder", "waist", "chest")
    for side in SIDES:
        along, thumb, out = fine.palm(points, side, chest, sizes)
        wrist = points[f"{side}.wrist"]
        assert along == pytest.approx(unit(minus(points[f"{side}.hand"], wrist)))
        for digit, spot in TIPS.items():
            off = minus(points[f"{side}.{digit}.tip"], wrist)
            here = tuple(dot(off, axis) / sizes.arm[2] for axis in (along, thumb, out))
            assert here == pytest.approx(spot, abs=0.002), (side, digit)
        # A bone of a finger is shorter than the one before, and none is folded.
        for digit in ("index", "middle", "ring", "little"):
            chain = [points[f"{side}.{digit}.{k}"] for k in FINGER]
            bones = [dist(a, b) for a, b in itertools.pairwise(chain)]
            assert bones == sorted(bones, reverse=True) and bones[-1] > 0
            assert dist(wrist, chain[-1]) > dist(wrist, chain[0])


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
    knuckle, spread, bones, _ = fine.FINGERS["middle"]
    way = (cos(radians(spread)), sin(radians(spread)), 0)
    tip = tuple(k + sum(bones) * c for k, c in zip(knuckle, way, strict=True))
    assert dist(tip, (1, 0, 0)) < 0.005
    assert dist(fine.HAND["middle"][0], knuckle) == 0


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
            (dist(p, fine.nearest(p, a, b)), i, a, b)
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
    assert 0.6 * UPWARD < turns[-1] - turns[0] < 1.6 * UPWARD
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
    assert dot(out, unit(minus(spot, middle))) > (0.3 if target == "head" else 0.7)
    curl = minus(points[f"{side}.middle.tip"], points[f"{side}.middle.mcp"])
    assert dot(curl, out) > 0


def test_the_thumb_of_a_free_hand_points_up_and_ahead():
    hang = skeleton(replace(UPRIGHT, depth=Depth(head=0)))
    out = skeleton(replace(UPRIGHT, arms=((-90, -90, -90), (90, 90, 90))))
    depth = Depth(arms=((0, 80, 80), (0, 80, 80)))
    ahead = skeleton(replace(UPRIGHT, depth=depth))
    for side in SIDES:
        thumb = minus(hang[f"{side}.thumb.tip"], hang[f"{side}.little.tip"])
        assert thumb[2] > 10 and abs(thumb[1]) < 0.5 * thumb[2]
        thumb = minus(out[f"{side}.thumb.tip"], out[f"{side}.little.tip"])
        assert thumb[1] > 5 and thumb[2] > 5
        thumb = minus(ahead[f"{side}.thumb.tip"], ahead[f"{side}.little.tip"])
        assert thumb[1] > 10


def pointing(way, off=0.0):
    """An upright figure whose arms are straight and point one way of the trunk.

    `way` is outward, up, ahead. `off` turns the arms by so many degrees more.
    """
    x, y, z = unit(way)
    plane = degrees(atan2(x, -y))
    depth = degrees(asin(max(-1, min(1, z)))) + off
    return replace(
        UPRIGHT,
        arms=((-plane,) * 3, (plane,) * 3),
        depth=Depth(head=0, arms=((depth,) * 3,) * 2, feet=(90, 90)),
    )


@pytest.mark.parametrize(
    "way",
    [fine.WAY, tuple(-c for c in fine.WAY), (1, 0, 0.25), (0.3, 0.6, 0.74)],
)
def test_a_hand_that_points_along_the_way_of_the_thumb_has_a_thumb(way):
    stance = pointing(way)
    joints = solve(stance)
    for side, sign in zip(SIDES, (-1, 1)):
        hand = unit(minus(joints[f"{side}.hand"], joints[f"{side}.wrist"]))
        assert hand == pytest.approx(unit((sign * way[0], way[1], way[2])), abs=1e-6)
    points = skeleton(stance)
    assert all(isfinite(c) for p in points.values() for c in p)
    for off in (1e-6, -1e-6, 1e-3):
        near = pointing(way, off)
        moved = max(dist(a, b) for a, b in zip(solve(near).values(), joints.values()))
        there = skeleton(near)
        fine_moved = max(dist(there[k], points[k]) for k in points)
        assert fine_moved < 4 * moved + 1e-9


def test_the_arms_of_the_first_review_have_their_thumbs():
    base = replace(UPRIGHT, depth=Depth(head=0))
    angle = degrees(asin(0.25))
    rows = []
    for off in (-1e-6, 0, 1e-6):
        depth = Depth(head=0, arms=((angle + off, 0, 0),) * 2, feet=(90, 90))
        stance = replace(base, arms=((-90,) * 3, (90,) * 3), depth=depth)
        assert audit(solve(stance)) == []
        rows.append(skeleton(stance))
    for there in rows[1:]:
        assert max(dist(there[k], rows[0][k]) for k in there) < 1e-4


@pytest.mark.parametrize("build", BUILDS)
def test_small_changes_of_a_pose_move_the_fingers_a_little(build):
    sizes = BUILDS[build]
    for name in ALL:
        stance = posed(name, build)
        here = whole(name, build)
        joints = solve(stance, sizes)
        for i, by in itertools.product(range(2), (1e-4, -1e-4)):
            arms = [list(a) for a in stance.arms]
            arms[i][2] += by
            near = replace(stance, arms=tuple(tuple(a) for a in arms))
            moved = max(
                dist(a, b) for a, b in zip(solve(near, sizes).values(), joints.values())
            )
            there = skeleton(near, sizes)
            assert max(dist(there[k], here[k]) for k in here) < 20 * moved + 1e-9, name


# The fingers and the drawn head and trunk


def skull(points, stance, sizes, p):
    """Where p is in the drawn head: under 1 is inside. Written out on its own."""
    beside, top, face = fine.crown(stance)
    off = minus(p, points["head"])
    temple = hypot(*sizes.temple)
    return hypot(
        *(
            dot(off, axis) / (temple * r)
            for axis, r in zip((beside, top, face), (0.819, 1.177, 1.024), strict=True)
        )
    )


def bones(points, side):
    for digit, joints in DIGITS.items():
        chain = [f"{side}.wrist", *(f"{side}.{digit}.{k}" for k in joints)]
        yield from itertools.pairwise(chain)


def outside(points, stance, sizes, label):
    around = tuple(fine.shells(points, stance, sizes))
    assert len(around) == 3
    for side in SIDES:
        for a, b in bones(points, side):
            first = a.endswith("wrist")
            for i in range(8 if first else 0, 9):
                p = fine.mix(points[a], points[b], i / 8)
                assert skull(points, stance, sizes, p) >= 1, (label, a, b)
                assert min(fine.depth(p, s) for s in around) >= 1, (label, a, b)


@pytest.mark.parametrize("name, build", CASES)
def test_no_finger_enters_the_drawn_head_or_trunk(name, build):
    outside(whole(name, build), posed(name, build), BUILDS[build], name)


@cache
def played(name, build):
    return play(MOVES[name], build=BUILDS[build])


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("name", MOVES)
def test_the_fingers_of_a_movement_neither_jump_nor_enter_the_body(name, build):
    sizes = BUILDS[build]
    row = [skeleton(stance, sizes) for stance in played(name, build)]
    joints = set(solve(played(name, build)[0], sizes))
    assert jumps([{k: p for k, p in f.items() if k in joints} for f in row]) == []
    assert jumps(row) == []
    for i, (stance, points) in enumerate(zip(played(name, build), row)):
        outside(points, stance, sizes, (name, i))


def test_the_shells_are_the_drawn_head_and_trunk():
    assert len(fine.RIBS) == 5 and len(fine.HIPS) == 3
    for sizes in BUILDS.values():
        points = solve(UPRIGHT, sizes)
        head, ribs, hips = fine.shells(points, UPRIGHT, sizes)
        temple = hypot(*sizes.temple)
        assert head[2] == pytest.approx(
            tuple(temple * c for c in (0.819, 1.177, 1.024))
        )
        assert fine.depth(points["head"], head) == 0
        top = fine.plus(points["head"], head[1][1], 1.177 * temple)
        assert fine.depth(top, head) == pytest.approx(1)
        assert fine.depth(fine.mix(points["waist"], points["chest"], 0.59), ribs) == 0
        side = fine.plus(
            fine.mix(points["waist"], points["chest"], 0.59), ribs[1][0], sizes.shoulder
        )
        assert fine.depth(side, ribs) == pytest.approx(1 / 0.868)
        wide = fine.plus(
            fine.mix(points["pelvis"], points["waist"], 0.139), hips[1][0], sizes.pelvis
        )
        assert fine.depth(wide, hips) == pytest.approx(1 / 0.770)
        assert fine.depth(points["left.ankle"], ribs) > 1e6
        assert fine.clear(side, (ribs,), (1, 0, 0)) == side
        inside = fine.mix(points["waist"], points["chest"], 0.5)
        moved = fine.clear(
            fine.plus(inside, ribs[1][0], 5), (head, ribs, hips), (1, 0, 0)
        )
        assert fine.depth(moved, ribs) == pytest.approx(1 + fine.PAD)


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
