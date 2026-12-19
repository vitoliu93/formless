from dataclasses import replace
from math import cos, dist, hypot, radians, sin

import pytest

from formless.intent import pose
from formless.mannequin import FLAT, Depth, solve
from formless.sound import audit, cross, margin
from formless.space import INTENTS, SPACE
from formless.stances import Stance
from formless.steady import shift, steady

SIDES = ("left", "right")
TURNED = {k: pose(v) for k, v in INTENTS.items()}
FIGURES = {f"turned {k}": s for k, s in TURNED.items()} | {
    f"space {k}": s for k, s in SPACE.items()
}
BONES = [
    (f"{side}.{a}", f"{side}.{b}")
    for side in SIDES
    for a, b in (
        ("hip", "knee"),
        ("knee", "ankle"),
        ("ankle", "heel"),
        ("ankle", "toe"),
        ("shoulder", "elbow"),
        ("elbow", "wrist"),
        ("wrist", "hand"),
    )
] + [
    ("pelvis", "waist"),
    ("waist", "chest"),
    ("chest", "neck"),
    ("neck", "head"),
    ("left.hip", "right.hip"),
    ("left.shoulder", "right.shoulder"),
]


def side_on(crouch, lean, shin=None):
    """A figure in profile with level feet, bent knees and a straight lean."""
    shin = crouch * 0.9 if shin is None else shin
    return Stance(
        hip_x=500,
        legs=((-crouch, shin),) * 2,
        spine=(-lean,) * 4,
        shoulders=0,
        pitch=0,
        arms=((-40, -40, -40),) * 2,
        lead=None,
        depth=Depth(turn=(90, 90)),
    )


def travel(old, new):
    """How far the pelvis moved over the feet, as (x, z)."""
    a, b = solve(old), solve(new)
    return (
        b["pelvis"][0] - a["pelvis"][0],
        a["left.ankle"][2] - b["left.ankle"][2],
    )


def check(old, new, least):
    """Every `must` of the contract."""
    a, b = solve(old), solve(new)
    assert margin(b) >= least - 0.2
    for end in ("ankle", "heel", "toe"):
        left, right = (f"{side}.{end}" for side in SIDES)
        for name in (left, right):
            assert abs(b[name][0] - a[name][0]) <= 0.5
        before, after = (
            [q - p for p, q in zip(points[left], points[right], strict=True)]
            for points in (a, b)
        )
        assert dist(before, after) <= 0.5
    for p, q in BONES:
        assert dist(b[p], b[q]) == pytest.approx(dist(a[p], a[q]), abs=1e-6)
    assert (new.spine, new.arms) == (old.spine, old.arms)
    assert replace(new.depth, legs=()) == replace(old.depth or Depth(), legs=())
    assert replace(new, hip_x=0, legs=(), depth=None) == replace(
        old, hip_x=0, legs=(), depth=None
    )
    dx, _ = travel(old, new)
    for name in ("pelvis", "chest", "head", "left.hand", "right.hand"):
        moved = [q - p for p, q in zip(a[name], b[name], strict=True)]
        assert moved == pytest.approx([dx, 0, 0], abs=1e-6)
    assert set(audit(b)) <= set(audit(a))
    assert set(cross(b)) <= set(cross(a))


@pytest.mark.parametrize("name", FIGURES)
def test_a_steady_figure_is_returned_as_it_is(name):
    stance = FIGURES[name]
    result = steady(stance)
    check(stance, result, 15)
    assert audit(solve(result)) == []
    if margin(solve(stance)) >= 15:
        assert result is stance
    assert steady(result) is result
    exact = margin(solve(stance))
    assert steady(stance, exact) is stance


def test_wind_becomes_steady_with_a_move_that_is_just_enough():
    wind = TURNED["wind"]
    result = steady(wind)
    check(wind, result, 15)
    assert hypot(*travel(wind, result)) <= 15 - margin(solve(wind)) + 3


@pytest.mark.parametrize(
    ("name", "least"),
    [
        ("turned wind", 15),
        ("turned wind", 19.4),
        ("space wind", 36),
        ("turned quiet", 42),
    ],
)
def test_no_shorter_move_is_enough(name, least):
    stance = FIGURES[name]
    far = hypot(*travel(stance, steady(stance, least)))
    for angle in range(360):
        a = radians(angle)
        for part in (0.5, 0.8, 0.99):
            x, z = far * part * cos(a), far * part * sin(a)
            try:
                tried = solve(shift(stance, x, z))
            except ValueError:
                continue
            assert margin(tried) < least or audit(tried) + cross(tried) != []


@pytest.mark.parametrize("extra", [2, 5])
@pytest.mark.parametrize("name", FIGURES)
def test_a_higher_demand_is_met_or_refused(name, extra):
    stance = FIGURES[name]
    least = margin(solve(stance)) + extra
    try:
        result = steady(stance, least)
    except ValueError as error:
        assert "站不稳" in str(error)
        # The refusal is honest: no move on a fine grid meets the demand.
        for x in range(-20, 21, 2):
            for z in range(-20, 21, 2):
                try:
                    tried = solve(shift(stance, x, z))
                except ValueError:
                    continue
                assert margin(tried) < least or audit(tried) + cross(tried) != []
    else:
        check(stance, result, least)


def test_wind_reaches_almost_the_most_its_feet_allow():
    wind = TURNED["wind"]
    check(wind, steady(wind, 19.3), 19.3)
    with pytest.raises(ValueError, match="最多到 19.5，要求 30"):
        steady(wind, 30)


def test_a_small_region_that_holds_is_found():
    late = TURNED["late"]
    check(late, steady(late, 56.68), 56.68)
    with pytest.raises(ValueError, match="最多到 56.7"):
        steady(late, 57)


@pytest.mark.parametrize("crouch", [30, 50, 70])
def test_a_figure_that_falls_forward_is_brought_back(crouch):
    stance = side_on(crouch, 40)
    assert "重心在双脚之外" in audit(solve(stance))
    result = steady(stance)
    check(stance, result, 15)
    assert audit(solve(result)) == []


def test_a_figure_that_falls_too_far_is_refused():
    stance = side_on(5, 80)
    assert margin(solve(stance)) < -50
    with pytest.raises(ValueError, match="站不稳"):
        steady(stance)


def test_feet_on_one_line_are_refused():
    with pytest.raises(ValueError, match="站不稳"):
        steady(replace(TURNED["wind"], depth=None))


def test_a_straight_leg_bends_toward_the_toe():
    stance = side_on(-9, 22, shin=9)
    result = steady(stance, margin(solve(stance)) + 5)
    check(stance, result, margin(solve(stance)) + 5)
    points = solve(result)
    for side in SIDES:
        hip, knee, ankle = (points[f"{side}.{k}"][0] for k in ("hip", "knee", "ankle"))
        assert knee < hip + (ankle - hip) * FLAT.leg[0] / sum(FLAT.leg)


def test_the_move_goes_around_a_new_fault():
    stance = side_on(78, -28, shin=71.6)
    assert audit(solve(stance)) == ["重心在双脚之外"]
    straight = solve(shift(stance, -37.5, 0))
    assert margin(straight) >= 15
    assert audit(straight) == ["左膝弯过头", "右膝弯过头"]
    result = steady(stance)
    check(stance, result, 15)
    assert audit(solve(result)) == []


@pytest.mark.parametrize(
    ("legs", "spine", "arms"),
    [
        (
            ((-112, 22), (-67, 78)),
            (-71, -76, -85, -52),
            ((-13, -71, -69), (-9, -2, -11)),
        ),
        (
            ((-117, 14), (-69, 79)),
            (-81, -88, -71, -50),
            ((-72, -47, -2), (7, -6, -72)),
        ),
    ],
    ids=["forearm", "upper arm"],
)
def test_the_move_takes_no_arm_through_a_leg(legs, spine, arms):
    """The shortest move that only minds the trunk takes the right arm into a thigh."""
    stance = Stance(520, legs, spine, 0, -20, arms, None, depth=Depth(turn=(90, 78)))
    assert audit(solve(stance)) == cross(solve(stance)) == []
    result = steady(stance)
    check(stance, result, 15)
    assert cross(solve(result)) == []


def test_a_knee_that_bends_back_is_put_right():
    stance = side_on(30, 40, shin=30)
    stance = replace(stance, legs=((30, -30),) * 2)
    assert "左膝反折" in audit(solve(stance))
    result = steady(stance)
    check(stance, result, 15)
    assert audit(solve(result)) == []


def test_a_trailing_leg_never_stays_bent_back():
    stance = replace(side_on(0, 30), legs=((20, 20), (-40, -5)))
    assert audit(solve(stance)) == ["左膝反折"]
    least = margin(solve(stance)) + 0.3
    result = steady(stance, least)
    check(stance, result, least)
    assert audit(solve(result)) == []


def test_a_fault_that_was_there_does_not_stop_the_move():
    wind = TURNED["wind"]
    stance = replace(wind, spine=tuple(a - 45 for a in wind.spine))
    assert audit(solve(stance)) == ["左前臂穿过头", "右上臂穿过躯干"]
    check(stance, steady(stance), 15)
