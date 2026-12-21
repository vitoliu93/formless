import itertools
import json
import re
import subprocess
import sys
from dataclasses import replace
from math import cos, dist, hypot, radians, sin
from pathlib import Path

import pytest

from formless import intent
from formless.intent import Hand, Intent, arrange, pose, stand
from formless.mannequin import FLAT, Depth, solve, spin
from formless.sound import WRIST, audit, bend, cross, gap, margin, mix, reach
from formless.stances import STANCES, WAITING, Stance
from formless.steady import steady

BASELINE = json.loads((Path(__file__).parent / "data/turned_baseline.json").read_text())
FOLDED = Hand("upper_arm")
SIX = {
    "waiting": (Hand(), Hand(), 70),
    "looking": (Hand("wrist"), Hand("behind"), 85),
    "wind": (Hand("brow"), Hand(), 75),
    "quiet": (Hand("front"), Hand("wrist"), 60),
    "hope": (Hand(), Hand(), 70),
    "late": (FOLDED, FOLDED, 65),
}
STAND = Stance(
    520,
    ((-6, 2), (-2, 6)),
    (0, -2, -8, -8),
    0,
    -5,
    ((0, -40, -40), (0, -40, -40)),
    None,
)
CROUCH = Stance(
    520,
    ((-100, 30), (-96, 34)),
    (-60, -75, -75, -40),
    0,
    -20,
    ((-30, -40, -40), (-30, -40, -40)),
    None,
)
KNEEL = replace(CROUCH, legs=((-110, 10), (-60, 70)), spine=(-70, -80, -80, -50))
SQUAT = replace(CROUCH, legs=((-96, 28), (-96, 36)), spine=(-25, -40, -50, -10))
"""Its balance step takes a hand off the knee."""
SIDES = ("left", "right")
RADII = {"shoulder": 12, "elbow": 9, "wrist": 5, "hip": 26, "knee": 16}


def other(side):
    return "right" if side == "left" else "left"


FREE = Hand()


def two(side, mine, its=FREE):
    return {side: mine, other(side): its}


def minus(a, b):
    return tuple(p - q for p, q in zip(a, b, strict=True))


def dot(a, b):
    return sum(p * q for p, q in zip(a, b, strict=True))


def palm(points, side):
    return mix(points[f"{side}.wrist"], points[f"{side}.hand"], 0.5)


def to_spine(points, p):
    names = ("pelvis", "waist", "chest")
    return min(reach(p, points[a], points[b]) for a, b in itertools.pairwise(names))


def check(aim, points, side, build=FLAT):
    """The contract's table, written apart from the solver."""
    k = build.limb
    hand = getattr(aim, side)
    p, pelvis, head = palm(points, side), points["pelvis"], points["head"]
    h = radians(aim.look + aim.view)
    out = minus(p, head)
    ahead = dot(out, (-sin(h), 0, cos(h)))
    nodded, tilt = radians(aim.body.pitch), radians(aim.tilt)
    nose = (-sin(h) * cos(nodded), sin(nodded), cos(h) * cos(nodded))
    crown = (sin(h) * sin(nodded), cos(nodded), -cos(h) * sin(nodded))
    right = (cos(h), 0, sin(h))
    chin = [-c * cos(tilt) - r * sin(tilt) for c, r in zip(crown, right, strict=True)]
    ear = [r * cos(tilt) - c * sin(tilt) for c, r in zip(crown, right, strict=True)]
    beside = dot(out, ear) * (1 if side == "right" else -1)
    skin, part = gap(points, p, build)
    joint = other(side)
    leg = hand.of or side
    if hand.place == "front":
        assert p[0] < pelvis[0] and abs(p[1] - pelvis[1]) <= 80 * k
    elif hand.place == "behind":
        assert p[0] > pelvis[0] and abs(p[1] - pelvis[1]) <= 80 * k
    elif hand.place == "brow":
        assert part == "头" and 5 * k <= skin <= 7 * k and out[1] > 0 and ahead > 0
    elif hand.place == "temple":
        assert part == "头" and 5 * k <= skin <= 7 * k and beside > 0
    elif hand.place == "cheek":
        low = dot(out, chin) / build.head
        assert 45 <= low <= 85 and dot(out, nose) > 0 and beside > 0
        assert dist(p, head) <= 90 * build.head
        assert points[f"{side}.elbow"][1] < points[f"{side}.shoulder"][1]
        arm = (points[f"{side}.{k}"] for k in ("elbow", "wrist", "hand"))
        assert bend(*arm) <= WRIST
        assert cross(points, build) == []
    elif hand.place == "cup":
        tip, wrist = points[f"{side}.hand"], points[f"{side}.wrist"]
        end = minus(tip, head)
        jaw, wide = 76 * build.head, build.temple[0]
        aside = dot(end, ear) * (1 if side == "right" else -1)
        assert 0.6 * jaw <= dot(end, chin) <= 1.15 * jaw and dot(end, nose) > 0
        assert -0.3 * wide <= aside <= wide
        assert dot(out, chin) > dot(end, chin)
        assert (tip[1] - wrist[1]) / dist(tip, wrist) > 0.3
        shoulder, elbow = points[f"{side}.shoulder"], points[f"{side}.elbow"]
        assert (elbow[1] - shoulder[1]) / dist(elbow, shoulder) <= -0.2
        across = minus(shoulder, points[f"{joint}.shoulder"])
        assert dot(minus(elbow, shoulder), across) > 0
        assert dot(minus(wrist, elbow), across) < 0
        assert bend(shoulder, elbow, wrist) >= 120
        assert cross(points, build) == []
    elif hand.place == "hip":
        assert part == "躯干" and 4 * k <= skin <= 8 * k
        assert pelvis[1] <= p[1] <= points["waist"][1]
        elbow, wrist = points[f"{side}.elbow"], points[f"{side}.wrist"]
        assert to_spine(points, elbow) > to_spine(points, wrist)
    elif hand.place in ("wrist", "elbow"):
        assert 22 * k <= dist(p, points[f"{joint}.{hand.place}"]) <= 30 * k
    elif hand.place == "upper_arm":
        bone = points[f"{joint}.shoulder"], points[f"{joint}.elbow"]
        assert 20 * k <= reach(p, *bone) <= 24 * k
    elif hand.place == "knee":
        assert 20 * k <= dist(p, points[f"{leg}.knee"]) <= 32 * k
    elif hand.place == "foot":
        bone = points[f"{leg}.ankle"], points[f"{leg}.toe"]
        assert 14 * k <= reach(p, *bone) <= 30 * k


def span(points, a, b):
    """Distance between two bones."""
    (p, q), (r, s) = ([points[k] for k in bone] for bone in (a, b))
    return min(
        *(reach(mix(p, q, i / 16), r, s) for i in range(17)),
        *(reach(mix(r, s, i / 16), p, q) for i in range(17)),
    )


def bones(side, names):
    return [
        ((f"{side}.{a}", f"{side}.{b}"), RADII[a]) for a, b in itertools.pairwise(names)
    ]


ARM = ("shoulder", "elbow", "wrist", "hand")


def solved(aim):
    """Arrange the figure and check all that every figure must meet."""
    points = solve(arrange(aim))
    assert audit(points) == []
    for side in SIDES:
        check(aim, points, side)
        hand = getattr(aim, side)
        arm = [points[f"{side}.{k}"] for k in ("elbow", "wrist", "hand")]
        assert bend(*arm) <= 80
        assert min(p[1] for p in arm) >= 0
        if hand.place == "free":
            continue
        rest = [b for leg in SIDES for b in bones(leg, ("hip", "knee", "ankle"))]
        rest += bones(other(side), ARM)
        for (a, r), (b, q) in itertools.product(bones(side, ARM), rest):
            assert span(points, a, b) >= 0.6 * (r + q) - 1, (a, b)
    return points


@pytest.mark.parametrize("name", SIX)
def test_the_six_figures_keep_their_joints(name):
    left, right, look = SIX[name]
    points = solve(pose(Intent((STANCES | WAITING)[name], left, right, look)))
    assert points.keys() == BASELINE[name].keys()
    assert max(dist(points[k], BASELINE[name][k]) for k in points) <= 2
    assert audit(points) == []


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "place", ["free", "front", "behind", "brow", "temple", "cheek", "cup", "hip"]
)
def test_one_hand_on_a_standing_body(side, place):
    solved(Intent(STAND, **two(side, Hand(place))))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("place", ["knee", "foot"])
def test_one_hand_on_the_leg_of_a_crouching_body(side, place):
    solved(Intent(CROUCH, **two(side, Hand(place))))


@pytest.mark.parametrize("side", SIDES)
def test_one_hand_on_the_other_knee(side):
    solved(Intent(CROUCH, **two(side, Hand("knee", other(side)))))


def test_a_hand_does_not_go_into_the_bend_of_the_knee():
    body = replace(CROUCH, legs=((-100, 30),) * 2, spine=(-60, -70, -70, -50))
    points = solved(Intent(body, left=Hand("knee", "right")))
    assert palm(points, "left")[0] < points["right.knee"][0] + 5


def test_a_hand_at_the_foot_stays_above_the_ground():
    ahead = ((-90, -100, -100),) * 2
    low = replace(KNEEL, spine=(-80, -95, -95, -60), arms=ahead)
    solved(Intent(low, right=Hand("foot")))


def test_both_hands_tie_one_shoe():
    solved(Intent(KNEEL, Hand("foot", "left"), Hand("foot", "left")))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("its", ["free", "front", "behind"])
@pytest.mark.parametrize("place", ["wrist", "elbow", "upper_arm"])
def test_one_hand_on_the_other_arm(side, place, its):
    solved(Intent(STAND, **two(side, Hand(place), Hand(its))))


@pytest.mark.parametrize("body", [STAND, CROUCH], ids=["stand", "crouch"])
def test_folded_arms(body):
    points = solved(Intent(body, FOLDED, FOLDED))
    fore = [(f"{side}.elbow", f"{side}.wrist") for side in SIDES]
    assert span(points, *fore) >= 16


@pytest.mark.parametrize("place", ["front", "behind", "hip", "temple", "cup"])
def test_both_hands_at_the_same_place(place):
    solved(Intent(STAND, Hand(place), Hand(place)))


@pytest.mark.parametrize("look", [20, 55, 90])
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("place", ["brow", "temple", "cheek"])
def test_the_hand_follows_the_head(place, side, look):
    solved(Intent(STAND, **two(side, Hand(place)), look=look))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("place", ["front", "behind"])
def test_the_hand_reaches_its_place_from_raised_arms(place, side):
    raised = replace(STAND, arms=((-100, -100, -100),) * 2)
    solved(Intent(raised, **two(side, Hand(place))))


@pytest.mark.parametrize("side", SIDES)
def test_a_free_arm_comes_out_of_the_body(side):
    body = replace(STAND, spine=(-15, -20, -15, -10), arms=((20, 20, 20),) * 2)
    solved(Intent(body, twist=40))
    i = SIDES.index(side)
    arms = list(STAND.arms)
    arms[i] = (0, -175, -175)
    with pytest.raises(ValueError, match=f"{'左右'[i]}手摆不到 free"):
        arrange(Intent(replace(STAND, arms=tuple(arms))))


@pytest.mark.parametrize(("side", "label"), [("left", "左"), ("right", "右")])
@pytest.mark.parametrize("place", ["knee", "foot"])
def test_a_hand_out_of_reach_is_named(side, label, place):
    with pytest.raises(ValueError, match=f"{label}手摆不到 {place}"):
        arrange(Intent(STAND, **two(side, Hand(place))))


def test_folded_arms_out_of_reach_are_named():
    body = replace(STAND, spine=(-85, -85, -85, -85))
    with pytest.raises(ValueError, match="左手和右手摆不到 upper_arm"):
        arrange(Intent(body, FOLDED, FOLDED))


def test_folded_arms_that_do_not_meet_the_contract_are_refused():
    """The arms can fold here, but only with a forearm through a thigh."""
    legs, spine = ((-121, 24), (-118, 27)), (-27, -34, -38, -27)
    with pytest.raises(ValueError, match="左手和右手摆不到 upper_arm"):
        arrange(Intent(replace(CROUCH, legs=legs, spine=spine), FOLDED, FOLDED))


def test_folded_arms_of_another_build():
    build = replace(FLAT, arm=(170, 150, 66))
    aim = Intent(STAND, FOLDED, FOLDED)
    points = solve(arrange(aim, build), build)
    assert audit(points, build) == cross(points, build) == []
    for side in SIDES:
        check(aim, points, side)


@pytest.mark.parametrize("side", SIDES)
def test_a_hand_on_the_hip_of_a_kneeling_body(side):
    solved(Intent(KNEEL, **two(side, Hand("hip"))))


@pytest.mark.parametrize(("i", "label"), [(0, "左"), (1, "右")])
def test_a_free_hand_does_not_go_into_the_ground(i, label):
    arms = list(KNEEL.arms)
    arms[i] = (0, 0, 0)
    with pytest.raises(ValueError, match=f"{label}手摆不到 free：.*地面"):
        arrange(Intent(replace(KNEEL, arms=tuple(arms))))


def test_arrange_checks_the_whole_figure_for_crossing_limbs(monkeypatch):
    """The last check stands alone: here the check of each hand sees nothing."""
    monkeypatch.setattr(intent, "crowd", lambda *_: [])
    with pytest.raises(ValueError, match="这个身体摆不成：.*左前臂穿过左大腿"):
        arrange(Intent(CROUCH, Hand("hip")))


def test_a_body_with_depth_is_refused():
    with pytest.raises(ValueError, match="body 不能带 depth"):
        arrange(Intent(replace(STAND, depth=Depth())))


def test_a_hand_stays_on_the_knee_after_the_balance_step():
    aim = Intent(SQUAT, Hand("hip"), Hand("knee", "right"))
    assert margin(solve(arrange(aim))) < 1
    stance = stand(aim)
    points = solve(stance)
    assert 20 <= dist(palm(points, "right"), points["right.knee"]) <= 32
    assert margin(points) >= 15
    assert audit(points) == cross(points) == []
    working = solve(spin(stance, aim.view))
    for side in SIDES:
        check(aim, working, side)


def test_a_hand_that_does_not_stay_in_its_place_is_named(monkeypatch):
    def knock(stance, *args):
        stance = steady(stance, *args)
        left, right = stance.arms
        return replace(stance, arms=(left, tuple(a - 15 for a in right)))

    monkeypatch.setattr(intent, "steady", knock)
    with pytest.raises(ValueError, match="站稳之后右手摆不到 knee$"):
        stand(Intent(SQUAT, Hand("hip"), Hand("knee", "right")))


def test_stand_checks_the_figure_after_the_balance_step(monkeypatch):
    def topple(stance, *_):
        return replace(stance, spine=tuple(a - 60 for a in stance.spine))

    monkeypatch.setattr(intent, "steady", topple)
    with pytest.raises(ValueError, match="站稳之后摆不成：.*重心在双脚之外"):
        stand(Intent(STAND))


def test_bad_hands_are_refused():
    with pytest.raises(ValueError, match="右手的位置未知：nose"):
        arrange(Intent(STAND, right=Hand("nose")))
    with pytest.raises(ValueError, match="左手 knee 的 of"):
        arrange(Intent(CROUCH, Hand("knee", "both")))
    with pytest.raises(ValueError, match="左手 wrist 和右手 elbow 互相依赖"):
        arrange(Intent(STAND, Hand("wrist"), Hand("elbow")))


def test_a_body_that_falls_over_is_refused():
    with pytest.raises(ValueError, match="左手 free、右手 free .*重心在双脚之外"):
        arrange(Intent(replace(STAND, spine=(-60, -60, -60, -60))))


def test_pose_turns_the_arranged_figure():
    aim = Intent(STAND, Hand("hip"), Hand("cheek"), look=40, view=50, twist=5)
    solved(aim)
    assert pose(aim) == spin(arrange(aim), -50)
    assert arrange(aim).depth.turn == (90, 85)
    assert arrange(aim).depth.head == 90


@pytest.mark.parametrize("place", ["front", "brow", "cheek", "hip", "elbow"])
def test_another_build(place):
    build = replace(FLAT, arm=(170, 150, 66), trunk=56, temple=(60, 40))
    aim = Intent(STAND, Hand(place))
    stance = arrange(aim, build)
    points = solve(stance, build)
    assert audit(points, build) == []
    assert pose(aim, build) == spin(stance, -35, build)
    if place == "brow":
        assert dist(palm(points, "left"), points["head"]) == pytest.approx(
            hypot(60, 40) + 6, abs=1
        )
    if place == "cheek":
        check(aim, points, "left")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("joint", "above", "held"),
    [
        ("head", 43, False),
        ("head", 47, True),
        ("head", 83, True),
        ("head", 87, False),
        ("elbow", -2, True),
        ("elbow", 2, False),
    ],
)
def test_a_cheek_hand_holds_the_jaw_from_below(side, joint, above, held):
    """The head is `above` the palm, or the elbow is `above` the shoulder."""
    hand = Hand("cheek")
    stance = arrange(Intent(STAND, **two(side, hand)))
    points = solve(stance)
    name, base = "head", palm(points, side)
    if joint == "elbow":
        name, base = f"{side}.elbow", points[f"{side}.shoulder"]
    x, _, z = points[name]
    points[name] = (x, base[1] + above, z)
    assert intent.fits(stance, points, side, hand, FLAT) == held


def test_the_module_knows_no_figure():
    source = Path(intent.__file__).read_text()
    assert not re.search("|".join(SIX), source)


def test_nothing_is_solved_at_import():
    code = """
import sys
import formless.mannequin as m
calls, solve = [], m.solve
def count(*args, **kwargs):
    calls.append(1)
    return solve(*args, **kwargs)
m.solve = count
import formless.intent, formless.poses
assert formless.intent.solve is count
assert "formless.space" not in sys.modules
print(len(calls))
"""
    run = [sys.executable, "-c", code]
    assert subprocess.check_output(run, text=True).strip() == "0"


def test_a_side_for_a_place_that_takes_none_is_refused():
    with pytest.raises(ValueError, match="左手 brow 不用 of"):
        arrange(Intent(STAND, Hand("brow", "left")))


def test_a_head_turned_too_far_from_the_shoulders_is_refused():
    with pytest.raises(ValueError, match="头相对肩的转动超过 90°"):
        arrange(Intent(STAND, look=170))
    arrange(Intent(STAND, look=120))


@pytest.mark.parametrize("side", SIDES)
def test_a_cheek_hand_follows_a_lifted_and_a_lowered_head(side):
    body = replace(STAND, spine=(4, -2, -14, -32))
    low, level, high = (
        solved(Intent(replace(body, pitch=pitch), **two(side, Hand("cheek"))))
        for pitch in (-25, 0, 25)
    )
    ahead = [palm(p, side)[0] - p["head"][0] for p in (low, level, high)]
    assert ahead[0] > ahead[1] + 5 > ahead[2] + 10


def lengths(points):
    pairs = [("pelvis", "waist"), ("waist", "chest"), ("chest", "neck")]
    for side in SIDES:
        pairs += [
            (f"{side}.{a}", f"{side}.{b}")
            for a, b in (("hip", "knee"), ("knee", "ankle"))
        ]
        pairs += [(f"{side}.{a}", f"{side}.{b}") for a, b in itertools.pairwise(ARM)]
    return [dist(points[a], points[b]) for a, b in pairs]


def feet(points):
    return [points[f"{side}.ankle"] for side in SIDES]


@pytest.mark.parametrize("move", [-30, 30])
def test_the_pelvis_moves_sideways_over_feet_that_stay(move):
    still = solve(arrange(Intent(STAND)))
    moved = solve(arrange(Intent(STAND, sway=move)))
    for a, b in zip(feet(still), feet(moved), strict=True):
        assert abs(a[0] - b[0]) <= 0.5
        assert (
            abs((b[2] - moved["pelvis"][2]) - (a[2] - still["pelvis"][2]) + move) <= 0.5
        )
    assert still["pelvis"][1] - 10 <= moved["pelvis"][1] <= still["pelvis"][1]
    assert lengths(moved) == pytest.approx(lengths(still), abs=0.01)
    assert audit(moved) == cross(moved) == []


@pytest.mark.parametrize("bend", [-15, 15])
def test_the_spine_bends_sideways(bend):
    still = solve(arrange(Intent(STAND)))
    bent = solve(arrange(Intent(STAND, bend=bend)))
    side = 1 if bend > 0 else -1
    lift = [still[k][1] - bent[k][1] for k in ("waist", "chest", "neck")]
    out = [side * (bent[k][2] - bent["pelvis"][2]) for k in ("waist", "chest", "neck")]
    assert 0 < out[0] < out[1] < out[2]
    assert all(d >= 0 for d in lift)
    low, high = ("right", "left") if bend > 0 else ("left", "right")
    assert bent[f"{low}.shoulder"][1] < bent[f"{high}.shoulder"][1]
    assert feet(bent) == feet(still) and bent["pelvis"] == still["pelvis"]
    assert lengths(bent) == pytest.approx(lengths(still), abs=0.01)
    assert audit(bent) == cross(bent) == []


def test_sway_and_bend_stand_with_both_hands_at_the_chin():
    body = Stance(
        500, ((-8, 6), (-18, 14)), (4, 7, 8, 2), -5, 5, ((0, -40, -40),) * 2, None
    )
    hands = Hand("cup"), Hand("cup")
    aim = Intent(body, *hands, look=5, view=80, twist=0, tilt=12, sway=-25, bend=8)
    points = solve(stand(aim))
    assert audit(points) == cross(points) == []
    assert margin(points) >= 15


@pytest.mark.parametrize(
    ("field", "value", "words"), [("sway", 60, "sway"), ("bend", 31, "bend")]
)
def test_sway_and_bend_have_limits(field, value, words):
    with pytest.raises(ValueError, match=words):
        arrange(Intent(STAND, **{field: value}))
