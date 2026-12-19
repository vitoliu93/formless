import json
from dataclasses import asdict, replace
from math import dist, hypot

import pytest
from PIL import ImageFilter

from formless.figure import figure
from formless.hands import apart
from formless.mannequin import Depth, aim, solve, spin
from formless.mannequin_views import camera
from formless.sound import audit, bend, gap, margin, mix, reach
from formless.space import SPACE, TURNED
from formless.stances import STANCES, WAITING, build
from formless.standing import checked_pose, load_stance, solve_contact

FLAT_FAULTS = {
    "waiting": [],
    "looking": ["左上臂穿过躯干", "左前臂穿过躯干"],
    "wind": [],
    "quiet": ["右上臂穿过躯干", "右前臂穿过躯干"],
    "hope": ["右上臂穿过躯干"],
    "late": ["左前臂穿过躯干", "左手穿过躯干", "右上臂穿过躯干", "右前臂穿过躯干"],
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


def palm(points, side):
    return mix(points[f"{side}.wrist"], points[f"{side}.hand"], 0.5)


def test_wrists_stay_within_reach_of_a_real_wrist():
    for stance in TURNED.values():
        points = solve(stance)
        for side in ("left", "right"):
            arm = [points[f"{side}.{k}"] for k in ("elbow", "wrist", "hand")]
            assert bend(*arm) <= 80
    bent = replace(TURNED["waiting"], arms=((0, 0, 120), (0, 0, 0)))
    assert "左腕弯过头" in audit(solve(bent))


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
    assert gap(turned, palm(turned, "left")) == (pytest.approx(6), "头")
    assert thick(flat) == 0
    assert thick(turned) > 180
    assert thick(settled) < 100
    for key in ("head", "pelvis", "left.knee", "right.ankle"):
        shift = hypot(turned[key][0] - flat[key][0], turned[key][1] - flat[key][1])
        assert shift < 80, key


@pytest.mark.parametrize("name", TURNED)
def test_every_turned_figure_is_plausible_and_draws(name):
    stance = TURNED[name]
    pose = checked_pose(stance)
    assert audit(solve(stance)) == []
    mask, recording = figure(pose, stance)
    assert mask.getextrema() == (0, 255)
    assert recording.strokes
    near = mask.filter(ImageFilter.MaxFilter(9)).load()
    assert all(near[int(q.x), int(q.y)] for s in recording.strokes for q in s.samples)


def test_turned_body_is_drawn_narrower():
    def width(stance):
        pose = build(stance)
        box = figure(pose, stance)[0].crop((0, 600, 2000, 1100)).getbbox()
        return box[2] - box[0]

    assert width(TURNED["waiting"]) < 0.85 * width(STANCES["waiting"])


def test_hands_behind_the_back_are_drawn_behind_the_body():
    stance = TURNED["looking"]
    points = solve(stance)
    assert points["left.hand"][2] < points["pelvis"][2]
    assert points["right.hand"][2] < points["pelvis"][2]


def test_a_stance_with_depth_is_checked_in_space():
    through = replace(WAITING["late"], depth=Depth())
    with pytest.raises(ValueError, match="穿过躯干"):
        checked_pose(through)


def test_long_hair_shows_behind_a_body_that_faces_us():
    for name, stance in TURNED.items():
        pose = build(stance)
        mask = figure(pose, stance)[0]
        shoulders = max(pose.left.shoulder[0], pose.right.shoulder[0])
        low = mask.crop((0, int(2 * pose.neck[1]) + 80, 2000, int(2 * pose.waist[1])))
        assert low.getbbox()[2] > 2 * shoulders + 20, name


def test_figures_draw_from_the_front_and_from_behind():
    for stance in (SPACE["waiting"], spin(TURNED["waiting"], 90)):
        mask, recording = figure(build(stance), stance)
        assert mask.getbbox() and recording.strokes


def test_head_turns_with_the_figure_and_narrows_toward_the_viewer():
    stance = TURNED["quiet"]
    assert stance.depth.head == pytest.approx(60)
    assert spin(stance, 20).depth.head == pytest.approx(80)
    side = replace(stance, depth=replace(stance.depth, head=90))
    pose = build(stance)

    def face(s):
        top = int(2 * pose.head[1])
        return figure(pose, s)[0].crop((0, top, 2000, top + 60)).getbbox()[0]

    assert face(stance) > face(side) + 10
    too_far = replace(stance, depth=replace(stance.depth, head=-60))
    with pytest.raises(ValueError, match="头相对肩"):
        checked_pose(too_far)


def test_hand_still_shades_the_eyes_after_the_head_turns():
    points = solve(TURNED["wind"])
    distance, part = gap(points, palm(points, "left"))
    assert part == "头" and 0 <= distance <= 8


@pytest.mark.parametrize(
    ("name", "side", "target"),
    [
        ("waiting", "left", "temple"),
        ("looking", "right", "wrist"),
        ("hope", "left", "elbow"),
    ],
)
def test_contact_in_space(name, side, target, tmp_path):
    solved = solve_contact(TURNED[name], side, target)
    points = solve(solved)
    assert audit(points) == []
    hand = palm(points, side)
    arm = [points[f"{side}.{k}"] for k in ("elbow", "wrist", "hand")]
    assert bend(*arm) < 40
    if target == "temple":
        assert gap(points, hand)[0] == pytest.approx(6)
    else:
        other = "right" if side == "left" else "left"
        assert dist(hand, points[f"{other}.{target}"]) == pytest.approx(22)
    path = tmp_path / "stance.json"
    path.write_text(json.dumps(asdict(solved)))
    again = solve(load_stance(path))
    assert max(dist(points[k], again[k]) for k in points) < 1e-9


def test_contact_that_cannot_be_made_is_refused():
    with pytest.raises(ValueError, match="够不到或会穿过身体"):
        solve_contact(TURNED["wind"], "left", "wrist")


def test_every_contact_of_the_turned_figures_touches():
    def palm_to(points, side, a, b):
        return reach(palm(points, side), points[a], points[b])

    quiet, looking, late = (solve(TURNED[k]) for k in ("quiet", "looking", "late"))
    assert dist(palm(quiet, "right"), quiet["left.wrist"]) == pytest.approx(
        29.5, abs=0.5
    )
    assert dist(palm(looking, "left"), looking["right.wrist"]) == pytest.approx(
        29.5, abs=0.5
    )
    assert 20 <= palm_to(late, "right", "left.shoulder", "left.elbow") <= 24
    assert 20 <= palm_to(late, "left", "right.shoulder", "right.elbow") <= 24
    for side in ("left", "right"):
        assert apart(late, side)[1] >= 16


def test_contact_falls_back_to_the_fingertips():
    solved = solve(solve_contact(TURNED["waiting"], "right", "wrist"))
    assert audit(solved) == []
    assert dist(solved["right.hand"], solved["left.wrist"]) == pytest.approx(26)
