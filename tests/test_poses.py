from functools import cache
from math import cos, dist, radians, sin

import pytest

from formless.figure import figure
from formless.intent import arrange, pose, stand
from formless.mannequin import solve
from formless.poses import LABELS, POSES
from formless.sound import WRIST, audit, bend, centre, cross, gap, margin, mix, reach
from formless.stances import build
from formless.standing import checked_pose

NAMES = ("akimbo", "chin", "wave", "laces")
SIDES = ("left", "right")
HEAD_TOP = 97
"""From the centre of the head to the top of the drawn skull."""


@cache
def stood(name):
    return stand(POSES[name])


@cache
def working(name):
    """The joints in the frame where the front is -X and `right` is +Z."""
    return solve(arrange(POSES[name]))


def palm(points, side):
    return mix(points[f"{side}.wrist"], points[f"{side}.hand"], 0.5)


def to_spine(points, p):
    return min(
        reach(p, points["pelvis"], points["waist"]),
        reach(p, points["waist"], points["chest"]),
    )


def test_the_four_figures_have_names():
    assert tuple(POSES) == tuple(LABELS) == NAMES
    assert list(LABELS.values()) == ["叉腰", "托腮", "挥手", "系鞋带"]


@pytest.mark.parametrize("name", NAMES)
def test_the_figure_is_plausible_and_steady(name):
    points = solve(stood(name))
    assert audit(points) == []
    assert cross(points) == []
    assert margin(points) >= 15 - 0.2


@pytest.mark.parametrize("name", NAMES)
def test_the_figure_needs_no_balance_step(name):
    """A balance step moves the trunk over still feet and can break a contact."""
    assert stood(name) == pose(POSES[name])


@pytest.mark.parametrize("name", NAMES)
def test_the_figure_draws(name):
    stance = stood(name)
    checked_pose(stance)
    mask, recording = figure(build(stance), stance)
    assert mask.getextrema() == (0, 255)
    assert recording.strokes
    left, top, right, bottom = mask.getbbox()
    assert left > 0 and top > 0
    assert right < mask.width and bottom < mask.height


@pytest.mark.parametrize("side", SIDES)
def test_akimbo_hands_rest_on_the_hips(side):
    points = working("akimbo")
    hand = palm(points, side)
    skin, part = gap(points, hand)
    assert part == "躯干" and 4 <= skin <= 8
    assert points["pelvis"][1] <= hand[1] <= points["waist"][1]
    elbow, wrist = points[f"{side}.elbow"], points[f"{side}.wrist"]
    assert to_spine(points, elbow) > to_spine(points, wrist) + 40
    assert (elbow[2] > 0) == (side == "right")


def test_akimbo_weight_is_on_the_right_leg():
    points = working("akimbo")
    x, _, z = centre(points)
    left, right = (
        dist((x, 0, z), mix(points[f"{side}.heel"], points[f"{side}.toe"], 0.5))
        for side in SIDES
    )
    assert right < left - 20
    assert points["right.hip"][1] > points["left.hip"][1] + 5
    assert points["right.shoulder"][1] < points["left.shoulder"][1] - 5


def test_chin_rests_on_the_left_hand():
    """The palm is at the drawn jaw, and the fingertips stay below the eyes."""
    points, aim = working("chin"), POSES["chin"]
    hand, head = palm(points, "left"), points["head"]
    x, y, z = (a - b for a, b in zip(hand, head, strict=True))
    turn = radians(aim.look + aim.view)
    assert 45 <= -y <= 85 and dist(hand, head) <= 90
    assert points["left.hand"][1] < head[1] - 40
    arm = (points[f"left.{k}"] for k in ("elbow", "wrist", "hand"))
    assert bend(*arm) <= WRIST
    assert -x * sin(turn) + z * cos(turn) > 0
    assert -x * cos(turn) - z * sin(turn) > 0


def test_chin_right_hand_holds_a_low_left_elbow():
    points = working("chin")
    assert 22 <= dist(palm(points, "right"), points["left.elbow"]) <= 30
    for side in SIDES:
        assert points[f"{side}.elbow"][1] < points[f"{side}.shoulder"][1] - 60


def test_chin_head_is_low():
    points = working("chin")
    assert points["head"][1] < working("akimbo")["head"][1] - 10
    assert points["head"][0] < points["neck"][0] - 40


def test_wave_one_hand_is_above_the_head_and_one_hangs():
    points = working("wave")
    top = points["head"][1] + HEAD_TOP
    assert palm(points, "left")[1] > top
    assert points["left.elbow"][1] > points["left.shoulder"][1]
    assert palm(points, "right")[1] < points["pelvis"][1]
    assert gap(points, palm(points, "right"))[0] > 0


def test_wave_arms_stay_as_the_body_gives_them():
    stance = arrange(POSES["wave"])
    assert stance.arms == POSES["wave"].body.arms


def test_wave_looks_up_and_laces_looks_down():
    assert POSES["wave"].body.pitch > 0 > POSES["laces"].body.pitch


def test_laces_is_a_crouch_with_one_foot_ahead():
    points = working("laces")
    assert points["pelvis"][1] < 0.6 * working("akimbo")["pelvis"][1]
    assert points["left.toe"][0] < points["right.toe"][0] - 100
    assert points["left.ankle"][0] < points["pelvis"][0]
    assert points["head"][1] < points["left.knee"][1] + 100


@pytest.mark.parametrize("side", SIDES)
def test_laces_hands_are_over_the_front_foot(side):
    points = working("laces")
    hand = palm(points, side)
    ankle, toe = points["left.ankle"], points["left.toe"]
    assert 14 <= reach(hand, ankle, toe) <= 30
    nearest = min(
        (mix(ankle, toe, i / 100) for i in range(101)),
        key=lambda spot: dist(hand, spot),
    )
    assert hand[1] > nearest[1] + 10
    assert points[f"{side}.hand"][1] >= 0
