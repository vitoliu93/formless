"""The upper arm stays out of the trunk, but for the third next to the shoulder."""

import re
from dataclasses import replace
from functools import cache
from itertools import pairwise, product
from pathlib import Path

import pytest

from formless import hands, intent
from formless.builds import BUILDS
from formless.intent import Intent, arrange, spread, stand
from formless.mannequin import FLAT, Depth, heading, solve
from formless.motion import Key, check, play
from formless.moves import MOVES
from formless.poses import POSES
from formless.sound import audit, cross, mix, reach
from formless.space import INTENTS, SPACE, TURNED
from formless.stances import Stance
from formless.standing import checked_pose

SIDES = ("left", "right")
LABELS = {"left": "左", "right": "右"}
SPINE = ("pelvis", "waist", "chest")
LEFT = Intent(
    Stance(
        505,
        ((-5, 10),) * 2,
        (4, -5, -11, -8),
        1,
        -2,
        ((-5, -130, -130), (0, 0, 0)),
        None,
        0.12,
    ),
    look=63,
    view=27,
    twist=9,
    spread=((-30, -30, 0), 0),
)
TWISTED = replace(LEFT, twist=15, body=replace(LEFT.body, shoulders=20))


def mirrored(aim):
    body = replace(aim.body, arms=aim.body.arms[::-1], shoulders=-aim.body.shoulders)
    return replace(aim, body=body, spread=aim.spread[::-1], twist=-aim.twist)


INTO = {
    "left": LEFT,
    "left twisted": TWISTED,
    "right": mirrored(LEFT),
    "right twisted": mirrored(TWISTED),
}
CASES = list(product(INTO, BUILDS))


def fault(side):
    return f"{LABELS[side]}上臂穿过躯干"


def room(points, side, build=FLAT):
    """The least distance from the trunk, over many points of the upper arm."""
    ends = points[f"{side}.shoulder"], points[f"{side}.elbow"]
    spine = [points[k] for k in SPINE]
    return (
        min(
            reach(mix(*ends, 1 / 3 + 2 / 3 * i / 50), a, b)
            for i in range(51)
            for a, b in pairwise(spine)
        )
        - build.trunk
    )


def as_given(aim, build):
    """The figure before the solver moves an arm."""
    turn = (90, 90 - aim.twist)
    depth = Depth(arms=spread(aim), turn=turn, head=aim.look + aim.view)
    return solve(replace(aim.body, depth=depth), build)


@pytest.mark.parametrize(("name", "build"), CASES)
def test_an_upper_arm_inside_the_trunk_is_reported(name, build):
    side, sizes = name.split()[0], BUILDS[build]
    other = "right" if side == "left" else "left"
    points = as_given(INTO[name], sizes)
    assert room(points, side, sizes) < -7 and room(points, other, sizes) > 0
    found = audit(points, sizes)
    assert fault(side) in found and fault(other) not in found


@pytest.mark.parametrize(("name", "build"), CASES)
def test_the_solver_takes_the_upper_arm_out_of_the_trunk(name, build):
    sizes = BUILDS[build]
    for make in (arrange, stand):
        points = solve(make(INTO[name], build=sizes), sizes)
        assert audit(points, sizes) == cross(points, sizes) == []
        assert all(room(points, side, sizes) >= 0 for side in SIDES)


def test_a_movement_keeps_the_upper_arm_out_of_the_trunk():
    keys = (Key(TWISTED, 0), Key(replace(TWISTED, look=50), 1))
    frames = play(keys)
    assert all(room(solve(s), side) >= 0 for s in frames for side in SIDES)


def beside(bone, side, inside):
    """An upper arm that goes straight out of the trunk with this share inside."""
    points = solve(TURNED["waiting"])
    x, y, z = mix(*(points[k] for k in bone), 0.5)
    s = 1 if side == "right" else -1
    size = FLAT.arm[0]
    start = FLAT.trunk - inside * size
    points[f"{side}.shoulder"] = (x, y, z + s * start)
    points[f"{side}.elbow"] = (x, y, z + s * (start + size))
    return points


@pytest.fixture
def upright(monkeypatch):
    """A spine along Y, so that Z is square to it."""
    up = replace(TURNED["waiting"], spine=(0,) * 4)
    up = replace(up, depth=replace(up.depth, spine=(0,) * 4))
    monkeypatch.setitem(TURNED, "waiting", up)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("bone", list(pairwise(SPINE)))
@pytest.mark.parametrize(("inside", "bad"), [(0.0, 0), (0.32, 0), (0.35, 1), (0.6, 1)])
def test_only_the_third_at_the_shoulder_may_be_inside(upright, inside, bad, bone, side):
    points = beside(bone, side, inside)
    assert (fault(side) in audit(points)) == bool(bad)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("bone", list(pairwise(SPINE)))
@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize(("off", "bad"), [(0.5, False), (-0.5, True)])
def test_the_middle_of_the_arm_counts_and_the_trunk_is_that_of_the_build(
    upright, off, bad, build, bone, side
):
    """The arm passes the trunk at a tangent. Both its ends are far outside."""
    sizes = BUILDS[build]
    points = solve(TURNED["waiting"], sizes)
    x, y, z = mix(*(points[k] for k in bone), 0.5)
    away = z + (1 if side == "right" else -1) * (sizes.trunk + off)
    points[f"{side}.shoulder"] = (x - 120, y, away)
    points[f"{side}.elbow"] = (x + 60, y, away)
    assert (fault(side) in audit(points, sizes)) == bad


@cache
def bad_arm():
    """A figure that stands, with its left upper arm turned into the trunk."""
    good = stand(POSES["arms_out"])
    waist, shoulder = (solve(good)[k] for k in ("waist", "left.shoulder"))
    limb, lean = heading(shoulder, waist)
    arms = ((limb, *good.arms[0][1:]), good.arms[1])
    leans = ((lean, *good.depth.arms[0][1:]), good.depth.arms[1])
    return replace(good, arms=arms, depth=replace(good.depth, arms=leans))


def test_a_drawing_with_the_upper_arm_in_the_trunk_is_refused():
    checked_pose(stand(POSES["arms_out"]))
    with pytest.raises(ValueError, match=fault("left")):
        checked_pose(bad_arm())


def test_a_movement_with_the_upper_arm_in_the_trunk_is_refused():
    key = (Key(POSES["arms_out"], 0),)
    assert check([stand(POSES["arms_out"])], key) == []
    assert any(fault("left") in f for f in check([bad_arm()], key))


@pytest.mark.parametrize("build", BUILDS)
def test_the_figures_that_exist_are_clear_of_the_trunk(build):
    sizes = BUILDS[build]
    for aim in (INTENTS | POSES).values():
        points = solve(stand(aim, build=sizes), sizes)
        assert all(room(points, side, sizes) > 20 for side in SIDES)


def test_the_front_figures_are_clear_of_the_trunk():
    for stance in SPACE.values():
        assert all(room(solve(stance), side) >= 0 for side in SIDES)


def test_the_solver_uses_no_name_of_a_movement():
    for module in (intent, hands):
        source = Path(module.__file__).read_text()
        assert not re.search(rf"\b(?:{'|'.join(MOVES)})\b", source)
