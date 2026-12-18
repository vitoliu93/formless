import json
from dataclasses import asdict
from math import dist, hypot

import pytest

from formless.mannequin import aim, solve
from formless.sound import audit, gap, margin
from formless.space import SPACE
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
