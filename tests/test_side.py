"""Arms that open to the side, and a head that tilts to the side."""

import json
import re
from dataclasses import asdict, replace
from math import cos, dist, hypot, nan, radians, sin
from pathlib import Path

import pytest
from test_intent import BASELINE as TURNED_BASELINE
from test_intent import SIX, SQUAT, STAND, check, dot, minus, two

from formless.intent import Hand, Intent, arrange, stand
from formless.mannequin import FLAT, Depth, solve, spin
from formless.poses import LABELS, POSES
from formless.sound import audit, cross, reach
from formless.space import INTENTS
from formless.standing import checked_pose, load_stance

STOOD = json.loads((Path(__file__).parent / "data/stood_baseline.json").read_text())
SIDES = ("left", "right")
ARM = ("shoulder", "elbow", "wrist", "hand")
DOWN = replace(STAND, arms=((0, 0, 0),) * 2)


def pair(side, mine, its=0):
    return (mine, its) if side == "left" else (its, mine)


def own(side):
    return 1 if side == "right" else -1


def clear_of_head(points):
    for side in SIDES:
        bone = points[f"{side}.shoulder"], points[f"{side}.elbow"]
        assert reach(points["head"], *bone) >= hypot(*FLAT.temple) - 4


def test_without_the_new_fields_every_figure_stays():
    intents = INTENTS | POSES
    assert len(STOOD) == 10 and TURNED_BASELINE.keys() == set(SIX) <= STOOD.keys()
    for name, joints in STOOD.items():
        points = solve(stand(intents[name]))
        assert max(dist(points[k], p) for k, p in joints.items()) < 1e-9


@pytest.mark.parametrize("side", SIDES)
def test_an_arm_at_ninety_degrees_is_level_and_points_to_its_side(side):
    points = solve(arrange(Intent(DOWN, spread=pair(side, 90))))
    far = 0
    for name, size in zip(ARM, (0, *FLAT.arm), strict=True):
        far += size
        x, y, z = minus(points[f"{side}.{name}"], points[f"{side}.shoulder"])
        assert (x, y, z) == pytest.approx((0, 0, own(side) * far), abs=1e-9)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("given", [40, (100, 70, 20), (30, 150, 150)])
def test_each_bone_leans_by_its_own_angle(side, given):
    arms = ((-20, -50, -50),) * 2
    points = solve(arrange(Intent(replace(STAND, arms=arms), spread=pair(side, given))))
    leans = given if isinstance(given, tuple) else (given,) * 3
    for i, (a, t) in enumerate(zip(arms[0], leans, strict=True)):
        bone = minus(points[f"{side}.{ARM[i + 1]}"], points[f"{side}.{ARM[i]}"])
        a, t = radians(a), radians(t)
        want = sin(a) * cos(t), -cos(a) * cos(t), own(side) * sin(t)
        assert bone == pytest.approx([FLAT.arm[i] * c for c in want], abs=1e-9)


@pytest.mark.parametrize("side", SIDES)
def test_a_hand_with_a_place_takes_no_spread(side):
    label = {"left": "左", "right": "右"}[side]
    hands = two(side, Hand("hip"))
    for given in (30, (0, 0, 5)):
        with pytest.raises(ValueError, match=f"{label}手 hip 不用 spread"):
            arrange(Intent(STAND, **hands, spread=pair(side, given)))
    plain = arrange(Intent(STAND, **hands))
    assert arrange(Intent(STAND, **hands, spread=pair(side, (0, 0, 0)))) == plain


@pytest.mark.parametrize("side", SIDES)
def test_a_spread_out_of_range_is_refused(side):
    label = {"left": "左", "right": "右"}[side]
    for bad in (-30.1, 150.1, nan, (0, 0, 151), (0, -31, 0), (10, 10)):
        with pytest.raises(ValueError, match=f"{label}手臂的 spread"):
            arrange(Intent(DOWN, spread=pair(side, bad)))
    for good in (-30, 150):
        arrange(Intent(DOWN, spread=pair(side, good)))


@pytest.mark.parametrize("tilt", [-35, 0, 35])
@pytest.mark.parametrize("angle", [0, -90, 180])
def test_open_arms_pass_through_nothing(angle, tilt):
    for given in range(0, 151, 15):
        body = replace(STAND, arms=((angle,) * 3,) * 2)
        points = solve(arrange(Intent(body, spread=(given, given), tilt=tilt)))
        assert audit(points) == cross(points) == []
        clear_of_head(points)


@pytest.mark.parametrize("side", SIDES)
def test_an_open_upper_arm_moves_out_of_the_head(side):
    body = replace(STAND, arms=((-160, 60, 60),) * 2)
    clear_of_head(solve(arrange(Intent(body, spread=pair(side, (-10, 100, 130), 90)))))


def test_an_open_arm_stays_open_after_the_balance_step():
    """Here the balance step takes the other hand off the knee."""
    aim = Intent(SQUAT, right=Hand("knee"), spread=(80, 0))
    first = arrange(aim)
    ready = spin(stand(aim), aim.view)
    assert ready.hip_x != pytest.approx(first.hip_x, abs=1)
    assert ready.arms[1] != pytest.approx(first.arms[1], abs=0.01)
    a, b = solve(first), solve(ready)
    for p, q in (("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "hand")):
        bones = [minus(x[f"left.{q}"], x[f"left.{p}"]) for x in (a, b)]
        assert bones[0] == pytest.approx(bones[1], abs=1e-6)


@pytest.mark.parametrize("look", [20, 55, 90])
@pytest.mark.parametrize("pitch", [-30, 0, 20])
@pytest.mark.parametrize("tilt", [-35, 12, 35])
def test_a_tilt_moves_the_head_to_the_side_and_nothing_else(tilt, pitch, look):
    plain = Intent(replace(DOWN, pitch=pitch), look=look, spread=(30, 30))
    before, after = arrange(plain), arrange(replace(plain, tilt=tilt))
    a, b = solve(before), solve(after)
    assert a.keys() == b.keys()
    for name in a.keys() - {"head"}:
        assert a[name] == b[name]
    assert (after.pitch, after.depth.head) == (before.pitch, before.depth.head)
    assert dist(b["neck"], b["head"]) == pytest.approx(FLAT.spine[3])
    h, p = radians(look + plain.view), radians(pitch)
    nose = -sin(h) * cos(p), sin(p), cos(h) * cos(p)
    right = cos(h), 0, sin(h)
    old, new = (minus(x["head"], x["neck"]) for x in (a, b))
    assert dot(new, nose) == pytest.approx(dot(old, nose))
    crown = sin(h) * sin(p), cos(p), -cos(h) * sin(p)
    flat = [(dot(v, crown), dot(v, right)) for v in (old, new)]
    (c, r), (c2, r2) = flat
    t = radians(tilt)
    assert (c2, r2) == pytest.approx((c * cos(t) - r * sin(t), r * cos(t) + c * sin(t)))
    assert (r2 - r) * tilt > 0


def test_a_tilt_out_of_range_is_refused():
    for bad in (35.1, -35.1, nan):
        with pytest.raises(ValueError, match="tilt 不能超过 35°"):
            arrange(Intent(STAND, tilt=bad))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("place", ["brow", "temple", "cheek"])
@pytest.mark.parametrize("tilt", [-35, -15, 15, 35])
def test_a_hand_at_the_head_follows_the_tilt(tilt, place, side):
    for look, pitch in ((20, 0), (55, -25), (90, 20)):
        body = replace(STAND, pitch=pitch)
        aim = Intent(body, **two(side, Hand(place)), look=look, tilt=tilt)
        for stance in (arrange(aim), spin(stand(aim), aim.view)):
            points = solve(stance)
            assert audit(points) == cross(points) == []
            check(aim, points, side)


def test_the_tilt_stays_with_the_figure(tmp_path):
    aim = Intent(STAND, tilt=20)
    ready = stand(aim)
    assert ready.depth.tilt == 20
    path = tmp_path / "stance.json"
    path.write_text(json.dumps(asdict(ready)))
    assert load_stance(path) == ready
    data = json.loads(re.sub(r', "tilt": 20', "", path.read_text()))
    assert "tilt" not in data["depth"]
    path.write_text(json.dumps(data))
    assert load_stance(path).depth == replace(ready.depth, tilt=0)
    assert Depth().tilt == 0


def test_a_drawing_with_too_much_tilt_is_refused():
    ready = stand(Intent(STAND, tilt=20))
    checked_pose(ready)
    with pytest.raises(ValueError, match="tilt"):
        checked_pose(replace(ready, depth=replace(ready.depth, tilt=36)))


def test_the_two_waves_differ_only_in_the_raised_arm():
    ahead, aside = (arrange(POSES[k]) for k in ("wave", "wave_side"))
    a, b = solve(ahead), solve(aside)
    moved = {"left.elbow", "left.wrist", "left.hand"}
    assert {k for k in a if dist(a[k], b[k]) > 1e-9} == moved
    for points, along, still in ((a, 0, 2), (b, 2, 0)):
        bone = minus(points["left.elbow"], points["left.shoulder"])
        assert bone[along] < -100 and abs(bone[still]) < 1e-9
        assert points["left.hand"][1] > points["head"][1] + 97


def test_open_arms_are_level_and_out_to_both_sides():
    points = solve(arrange(POSES["arms_out"]))
    for side in SIDES:
        x, y, z = minus(points[f"{side}.hand"], points[f"{side}.shoulder"])
        assert own(side) * z > 360 and abs(x) < 1e-9 and abs(y) < 20


def test_the_tilted_figure_is_a_copy_with_one_change():
    aim = POSES["akimbo_tilt"]
    assert aim.tilt and replace(aim, tilt=0) == POSES["akimbo"]
    a, b = (solve(stand(POSES[k])) for k in ("akimbo", "akimbo_tilt"))
    assert {k for k in a if dist(a[k], b[k]) > 1e-9} == {"head"}


def test_the_new_figures_have_names():
    assert LABELS.keys() == POSES.keys()
    names = [LABELS[k] for k in ("wave_side", "arms_out", "akimbo_tilt")]
    assert names == ["侧面挥手", "张开双臂", "歪头"]
