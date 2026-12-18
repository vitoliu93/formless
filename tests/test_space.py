import json
from dataclasses import asdict, replace
from math import dist, hypot

import pytest

from formless.mannequin import Depth, aim, solve, spin
from formless.mannequin_views import camera
from formless.sound import audit, gap, margin
from formless.space import SPACE, TURNED
from formless.stances import STANCES, WAITING
from formless.standing import load_stance

FLAT_FAULTS = {
    "waiting": [],
    "looking": ["左前臂穿过躯干"],
    "wind": [],
    "quiet": ["右前臂穿过躯干"],
    "hope": [],
    "late": ["左前臂穿过躯干", "左手穿过躯干", "右前臂穿过躯干"],
}


@pytest.mark.parametrize("name", FLAT_FAULTS)
def test_flat_figures_are_not_plausible_in_space(name):
    found = audit(solve((STANCES | WAITING)[name]))
    assert found == [*FLAT_FAULTS[name], "重心在双脚之外"]


@pytest.mark.parametrize("name", SPACE)
def test_settled_figures_are_plausible(name):
    points = solve(SPACE[name])
    assert audit(points) == []
    assert margin(points) > 20


def test_contacts_touch_in_space():
    wind = solve(SPACE["wind"])
    assert gap(wind, wind["left.hand"]) == (pytest.approx(6), "头")
    quiet = solve(SPACE["quiet"])
    assert dist(quiet["right.hand"], quiet["left.wrist"]) == pytest.approx(20)
    late = solve(SPACE["late"])
    for side in ("left", "right"):
        assert late[f"{side}.wrist"][2] > 30
        assert gap(late, late[f"{side}.hand"])[0] > 0


def test_aim_reaches_the_target_with_fixed_bones():
    s = STANCES["waiting"]
    target = (430, 1000, 90)
    points = solve(aim(s, "left", target, push=(0, 0, 50)))
    assert points["left.hand"] == pytest.approx(target)
    assert dist(points["left.shoulder"], points["left.elbow"]) == pytest.approx(160)
    assert dist(points["left.elbow"], points["left.wrist"]) == pytest.approx(145)
    assert points["right.hand"] == solve(s)["right.hand"]
    with pytest.raises(ValueError, match="够不到"):
        aim(s, "left", (430, 1000, 900))


@pytest.mark.parametrize("name", SPACE)
def test_depth_survives_the_stance_file(tmp_path, name):
    path = tmp_path / "stance.json"
    path.write_text(json.dumps(asdict(SPACE[name])))
    assert load_stance(path) == SPACE[name]


def test_the_front_view_stays_close_to_the_flat_drawing():
    for name, stance in SPACE.items():
        flat, deep = solve((STANCES | WAITING)[name]), solve(stance)
        for key in ("head", "pelvis", "left.knee", "right.ankle", "left.shoulder"):
            shift = hypot(deep[key][0] - flat[key][0], deep[key][1] - flat[key][1])
            assert shift < 30, (name, key)


def test_spin_is_the_same_as_moving_the_camera():
    stance = SPACE["late"]
    before = solve(stance)
    after = solve(spin(stance, 35))
    front, moved = camera(before, 0, 0), camera(before, 35, 0)
    for key, point in before.items():
        assert front.project(after[key])[:2] == pytest.approx(moved.project(point)[:2])
    back = solve(spin(spin(stance, 35), -35))
    for key, point in before.items():
        assert back[key] == pytest.approx(point, abs=1e-9)


def test_turn_narrows_the_front_view_only():
    s = STANCES["waiting"]
    turned = solve(replace(s, depth=Depth(turn=(60, 60))))
    for a, b, full in (
        ("left.hip", "right.hip", 114),
        ("left.shoulder", "right.shoulder", 168),
    ):
        assert dist(turned[a], turned[b]) == pytest.approx(full)
        assert dist(turned[a][:2], turned[b][:2]) < 0.56 * full
    assert turned["right.hip"][2] > 0 > turned["left.hip"][2]


def test_turned_wind_is_a_solid_figure():
    def thick(points):
        return max(p[2] for p in points.values()) - min(p[2] for p in points.values())

    flat, settled, turned = (
        solve(s) for s in (STANCES["wind"], SPACE["wind"], TURNED["wind"])
    )
    assert audit(turned) == []
    assert gap(turned, turned["left.hand"]) == (pytest.approx(6), "头")
    assert thick(flat) == 0
    assert thick(turned) > 190 > 100 > thick(settled)
    for key in ("head", "pelvis", "left.knee", "right.ankle"):
        shift = hypot(turned[key][0] - flat[key][0], turned[key][1] - flat[key][1])
        assert shift < 80, key
