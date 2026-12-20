"""Every `must` of docs/motion.md."""

import ast
import itertools
import json
import re
from dataclasses import asdict, replace
from functools import cache
from math import cos, dist, hypot, radians, sin
from pathlib import Path

import pytest
from PIL import Image

from formless import motion, moves
from formless.builds import BUILDS
from formless.intent import Hand, fits, stand
from formless.mannequin import FLAT, Depth, heading, solve, spin
from formless.motion import Key, check, play
from formless.moves import LABELS, MOVES
from formless.poses import POSES
from formless.sound import audit, centre, cross, margin, planted
from formless.space import INTENTS, TURNED
from formless.steady import steady

SIDES = ("left", "right")
CASES = list(itertools.product(MOVES, BUILDS))
QUICK = [(name, "standard") for name in MOVES]
HANG, BROW, CROSSED = moves.HANG, moves.BROW, moves.CROSSED


@cache
def played(name, build="standard"):
    return play(MOVES[name], build=BUILDS[build])


@cache
def joints(name, build="standard"):
    return [solve(s, BUILDS[build]) for s in played(name, build)]


def spans(name):
    """Each key with the first and the last frame in which it stands."""
    return [(k, round(k.at * 30), round((k.at + k.hold) * 30)) for k in MOVES[name]]


def ways(name):
    return itertools.pairwise(spans(name))


def altered(name, i, **changes):
    """A good movement with one frame changed."""
    frames = list(played(name))
    depth = changes.pop("depth", {})
    old = frames[i]
    frames[i] = replace(old, **changes, depth=replace(old.depth, **depth))
    return frames


def refused(frames, name, *words):
    found = check(frames, MOVES[name])
    assert any(all(w in f for w in words) for f in found), found[:5]


# What play must do


@pytest.mark.parametrize(("name", "build"), CASES)
def test_the_movement_is_made_on_every_build(name, build):
    frames = played(name, build)
    assert len(frames) == spans(name)[-1][2] + 1
    assert check(frames, MOVES[name], build=BUILDS[build]) == []


@pytest.mark.parametrize(("name", "build"), CASES)
def test_the_key_frames_are_the_figures_of_stand(name, build):
    keys = MOVES[name]
    size = sum(BUILDS[build].leg) / sum(FLAT.leg)
    start_x = keys[0].intent.body.hip_x
    for key, start, _ in spans(name):
        want = solve(stand(key.intent, build=BUILDS[build]), BUILDS[build])
        travel = size * (key.intent.body.hip_x - start_x)
        turn = radians(key.intent.view)
        dx = start_x + travel * cos(turn) - key.intent.body.hip_x
        dz = -travel * sin(turn)
        want = {k: (p[0] + dx, p[1], p[2] + dz) for k, p in want.items()}
        got = joints(name, build)[start]
        assert max(dist(want[k], got[k]) for k in want) <= 0.5


@pytest.mark.parametrize(("name", "build"), CASES)
def test_the_bones_keep_their_length(name, build):
    row = joints(name, build)
    for a, b in motion.LINKS:
        sizes = [dist(p[a], p[b]) for p in row]
        assert max(abs(s - sizes[0]) for s in sizes) <= 0.01
    assert {k for pair in motion.LINKS for k in pair} == set(row[0])


@pytest.mark.parametrize(("name", "build"), CASES)
def test_no_joint_jumps(name, build):
    row = joints(name, build)
    for k in row[0]:
        moves_ = [
            tuple(b - a for a, b in zip(p[k], q[k], strict=True))
            for p, q in itertools.pairwise(row)
        ]
        assert max(hypot(*m) for m in moves_) <= 40
        assert max(dist(m, n) for m, n in itertools.pairwise(moves_)) <= 20


@pytest.mark.parametrize(("name", "build"), CASES)
def test_every_frame_is_sound(name, build):
    for points in joints(name, build):
        assert audit(points, BUILDS[build]) == cross(points, BUILDS[build]) == []
        for side, k in itertools.product(SIDES, ("elbow", "wrist", "hand")):
            assert points[f"{side}.{k}"][1] >= 0


@pytest.mark.parametrize(("name", "build"), CASES)
def test_nothing_moves_during_a_hold(name, build):
    for _, start, end in spans(name):
        first = joints(name, build)[start]
        assert all(p == first for p in joints(name, build)[start : end + 1])


@pytest.mark.parametrize("build", BUILDS)
def test_a_hand_that_keeps_its_place_never_leaves_it(build):
    seen = 0
    for name in MOVES:
        for (a, _, start), (b, end, _) in ways(name):
            for side in SIDES:
                old, new = getattr(a.intent, side), getattr(b.intent, side)
                if old != new or old.place == "free":
                    continue
                for stance in played(name, build)[start : end + 1]:
                    body = spin(stance, a.intent.view, BUILDS[build])
                    points = solve(body, BUILDS[build])
                    assert fits(body, points, side, old, BUILDS[build])
                    seen += 1
    assert seen >= 100


def bowed(intent, by, **changes):
    body = replace(
        intent.body,
        spine=tuple(a - by for a in intent.body.spine),
        pitch=intent.body.pitch - by,
    )
    return replace(intent, body=body, **changes)


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize(
    ("first", "last"),
    [
        (BROW, bowed(BROW, 8, look=40)),
        (POSES["akimbo"], bowed(POSES["akimbo"], 8)),
        (POSES["akimbo"], replace(POSES["akimbo"], twist=0)),
        (CROSSED, bowed(CROSSED, 8)),
    ],
    ids=["head", "waist", "twist", "arms"],
)
def test_a_hand_follows_its_place_when_the_body_moves(first, last, build):
    keys = [Key(first, 0), Key(last, 1.5)]
    assert check(play(keys, build=BUILDS[build]), keys, build=BUILDS[build]) == []


@pytest.mark.parametrize(("name", "build"), CASES)
def test_a_foot_without_a_step_stays(name, build):
    row = joints(name, build)
    for (_, _, start), (key, end, _) in ways(name):
        for side, k in itertools.product(SIDES, ("ankle", "heel", "toe")):
            if side != key.step:
                spot = row[start][f"{side}.{k}"]
                for p in row[start : end + 1]:
                    assert dist(p[f"{side}.{k}"], spot) <= 0.5


@pytest.mark.parametrize(
    ("name", "build"),
    [c for c in CASES if any(k.step for k in MOVES[c[0]])],
)
def test_a_step_lifts_one_foot_while_the_other_one_carries(name, build):
    row = joints(name, build)
    for (_, _, start), (key, end, _) in ways(name):
        if not key.step:
            continue
        other = "left" if key.step == "right" else "right"
        way = row[start : end + 1]
        up = [p for p in way if key.step not in planted(p)]
        assert planted(way[0]) == planted(way[-1]) == list(SIDES)
        high = max(p[f"{key.step}.ankle"][1] for p in way)
        assert high >= BUILDS[build].ankle + 10
        assert len(up) > 10
        for p in up:
            mass = centre(p)
            assert planted(p) == [other]
            for i in (0, 2):
                ends = sorted(p[f"{other}.{k}"][i] for k in ("heel", "toe"))
                assert ends[0] - 1e-6 <= mass[i] <= ends[1] + 1e-6


def test_the_weight_changes_from_one_foot_to_the_other():
    steps = [k.step for k in MOVES["stride"]]
    assert {"left", "right"} <= set(steps)


@pytest.mark.parametrize("build", BUILDS)
def test_the_pelvis_travels_in_the_size_of_the_legs(build):
    size = sum(BUILDS[build].leg) / sum(FLAT.leg)
    keys = MOVES["walk"]
    frames = played("walk", build)
    assert len({k.intent.body.hip_x for k in keys}) == 5
    assert frames[0].hip_x == keys[0].intent.body.hip_x
    for key, start, _ in spans("walk"):
        far = key.intent.body.hip_x - keys[0].intent.body.hip_x
        assert frames[start].hip_x - frames[0].hip_x == pytest.approx(size * far)
    # The check measures with the same keys. Frames of another size do not pass.
    row = [replace(s, hip_x=s.hip_x - 0.6 * (i > 60)) for i, s in enumerate(frames)]
    assert any("姿态相差 0.6" in f for f in check(row, keys, build=BUILDS[build]))


@pytest.mark.parametrize("build", BUILDS)
def test_the_walk_takes_both_feet_forward(build):
    row, leg = joints("walk", build), sum(BUILDS[build].leg)
    first, last = row[0], row[-1]
    toe, heel = first["left.toe"], first["left.heel"]
    ahead = [(a - b) / dist(toe, heel) for a, b in zip(toe, heel, strict=True)]

    def far(p):
        return sum(a * c for a, c in zip(p, ahead, strict=True))

    front = max(far(first[f"{side}.ankle"]) for side in SIDES)
    for side in SIDES:
        assert far(last[f"{side}.ankle"]) - front >= 0.3 * leg
    assert far(last["pelvis"]) - far(first["pelvis"]) >= 0.3 * leg
    assert [k.step for k in MOVES["walk"]] == [None, "left", "right", "left", "right"]
    # The body never goes back by more than a sway.
    best = far(first["head"])
    for p in row:
        best = max(best, far(p["head"]))
        assert far(p["head"]) >= best - 0.02 * leg


# Keys that are refused


def test_feet_that_move_without_a_step_are_refused():
    near, far = moves.GATHER, moves.AHEAD
    with pytest.raises(ValueError, match="左脚.*step"):
        play([Key(near, 0), Key(far, 2)])
    with pytest.raises(ValueError, match="左脚.*step"):
        play([Key(near, 0), Key(far, 2, step="right")])
    play([Key(near, 0), Key(far, 2, step="left")])


def test_another_view_is_refused():
    with pytest.raises(ValueError, match="view"):
        play([Key(HANG, 0), Key(replace(HANG, view=40), 2)])


@pytest.mark.parametrize(
    ("keys", "word"),
    [
        ([], "至少"),
        ([Key(HANG, 1), Key(BROW, 1)], "递增"),
        ([Key(HANG, 2), Key(BROW, 1)], "递增"),
        ([Key(HANG, 0, 2), Key(BROW, 1.5)], "hold"),
        ([Key(HANG, 0, -1), Key(BROW, 1.5)], "hold"),
        ([Key(HANG, float("nan")), Key(BROW, 1.5)], "at"),
        ([Key(HANG, -1), Key(BROW, 1.5)], "at"),
        ([Key(HANG, 0, step="left"), Key(BROW, 1.5)], "step"),
        ([Key(HANG, 0), Key(BROW, 1.5, step="both")], "step"),
        ([Key(HANG, 0), Key(BROW, 0.001)], "同一帧"),
    ],
)
def test_keys_that_make_no_sequence_are_refused(keys, word):
    with pytest.raises(ValueError, match=word):
        play(keys)
    with pytest.raises(ValueError, match=word):
        check([], keys)


def test_a_rate_of_zero_is_refused():
    with pytest.raises(ValueError, match="fps"):
        play([Key(HANG, 0)], 0)


def test_a_hold_may_end_when_the_next_figure_is_due_a_frame_later():
    assert len(play([Key(HANG, 0, 0.5), Key(HANG, 1)])) == 31


def test_a_movement_that_is_too_fast_is_refused_with_its_frame():
    with pytest.raises(ValueError, match=r"第 \d+ 帧：.*(移动|速度)"):
        play([Key(HANG, 0), Key(BROW, 0.3)])


def test_a_figure_that_cannot_stand_is_named():
    far = replace(HANG, left=Hand("foot", "left"))
    with pytest.raises(ValueError, match="第 2 个姿态：左手摆不到 foot"):
        play([Key(HANG, 0), Key(far, 2)])


def test_play_asks_check_before_it_returns(monkeypatch):
    monkeypatch.setattr(motion, "check", lambda *a: ["第 3 帧：坏了"])
    with pytest.raises(ValueError, match="第 3 帧：坏了"):
        play([Key(HANG, 0, 0.2)])


def test_the_first_figure_waits_for_its_time():
    frames = play([Key(HANG, 0.5, 0.5)])
    assert len(frames) == 31
    assert frames[0] == frames[-1] == stand(HANG)


@pytest.mark.parametrize("fps", [12, 24, 60])
def test_other_rates(fps):
    keys = [Key(HANG, 0), Key(replace(HANG, look=50), 1, 0.5)]
    assert len(play(keys, fps)) == round(1.5 * fps) + 1


# What check must find


def test_check_counts_the_frames():
    assert check(played("fold")[:-1], MOVES["fold"]) == ["共 78 帧，应为 79 帧"]


def test_check_finds_a_key_frame_that_is_off():
    key = spans("touch")[1][1]
    frames = list(played("touch"))
    frames[key:] = [
        replace(s, spine=(*s.spine[:3], s.spine[3] + 2)) for s in frames[key:]
    ]
    refused(frames, "touch", f"第 {key} 帧", "第 2 个姿态")


def test_check_finds_a_bone_that_grows():
    frames = played("fold")
    row = [solve(s) for s in frames]
    long = replace(FLAT, arm=(160.02, 145, 62))
    real = solve

    def other(stance, build=FLAT, depth=None):
        return real(stance, long if stance is frames[30] else build, depth)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(motion, "solve", other)
        refused(frames, "fold", "第 30 帧", "shoulder 到 left.elbow 的长度")
    assert row[30] == solve(frames[30])


def test_check_finds_a_joint_that_jumps():
    s = played("fold")[30]
    frames = altered("fold", 30, hip_x=s.hip_x + 45)
    refused(frames, "fold", "第 30 帧", "一帧移动")
    frames = altered("fold", 30, hip_x=s.hip_x + 25)
    found = check(frames, MOVES["fold"])
    assert any("速度变化" in f for f in found)
    assert not any("一帧移动" in f for f in found)


def test_check_finds_an_arm_in_the_body():
    s = played("touch")[30]
    arms = ((0, 90, 90), s.arms[1])
    depth = {"arms": ((0, 40, 40), s.depth.arms[1])}
    refused(altered("touch", 30, arms=arms, depth=depth), "touch", "第 30 帧", "躯干")


def test_check_finds_a_crossing_of_the_arms(monkeypatch):
    monkeypatch.setattr(motion, "cross", lambda *a: ["左前臂穿过右上臂"])
    refused(played("touch"), "touch", "第 7 帧", "左前臂穿过右上臂")


def test_check_finds_an_upper_arm_in_the_head():
    s = played("touch")[30]
    points = solve(s)
    limb, lean = heading(points["right.shoulder"], points["head"])
    arms, leans = (s.arms[0], (limb,) * 3), (s.depth.arms[0], (lean,) * 3)
    frames = altered("touch", 30, arms=arms, depth={"arms": leans})
    refused(frames, "touch", "第 30 帧", "右上臂穿过头")


def test_check_finds_a_hand_under_the_ground():
    lace = POSES["laces"]
    low = stand(lace)
    arms = ((0, 0, 0), low.arms[1])
    low = replace(low, arms=arms, depth=replace(low.depth, arms=((0, 0, 0),) * 2))
    assert solve(low)["left.hand"][1] < 0
    found = check([low], [Key(lace, 0)])
    assert "第 0 帧：左手低于地面" in found


def test_check_finds_a_move_during_a_hold():
    _, start, end = spans("touch")[1]
    s = played("touch")[start + 3]
    assert start + 3 < end
    frames = altered("touch", start + 3, hip_x=s.hip_x + 0.2)
    refused(frames, "touch", f"第 {start + 3} 帧", "保持期间")


def test_check_finds_a_hand_that_leaves_its_place():
    (_, _, start), (_, end, _) = list(ways("mull"))[1]
    i = (start + end) // 2
    s = played("mull")[i]
    arms = ((s.arms[0][0], s.arms[0][1] - 8, s.arms[0][2]), s.arms[1])
    refused(altered("mull", i, arms=arms), "mull", f"第 {i} 帧", "左手离开了 cheek")


def test_check_finds_a_foot_that_slides():
    s = played("touch")[30]
    frames = altered("touch", 30, hip_x=s.hip_x + 0.8)
    refused(frames, "touch", "第 30 帧", "左脚动了 0.8")
    frames = altered("touch", 30, hip_x=s.hip_x + 0.3)
    assert check(frames, MOVES["touch"]) == []


def test_check_finds_the_mass_outside_the_foot_that_carries():
    i = next(i for i, p in enumerate(joints("stride")) if "left" not in planted(p))
    s = played("stride")[i]
    spine = tuple(a - 25 for a in s.spine)
    refused(
        altered("stride", i, spine=spine),
        "stride",
        f"第 {i} 帧",
        "左脚离地时重心不在另一只脚上",
    )


def test_check_finds_a_foot_that_hardly_leaves_the_ground():
    frames = [
        replace(s, depth=replace(s.depth, lift=(0, 0), droop=(0, 0)))
        for s in played("stride")
    ]
    refused(frames, "stride", "左脚只抬高")


def test_check_finds_legs_that_pass_through_each_other(monkeypatch):
    s = next(s for s in played("stride") if s.depth.lift[0] > 30)
    points = solve(s)
    assert motion.tangled(points, FLAT) == []
    right = {k: points[k.replace("left", "right")] for k in points if "left" in k}
    assert "左大腿穿过右大腿" in motion.tangled(points | right, FLAT)
    monkeypatch.setattr(motion, "tangled", lambda *a: ["左小腿穿过右小腿"])
    refused(played("stride"), "stride", "左小腿穿过右小腿")


# A raised foot


def raised(**depth):
    s = TURNED["waiting"]
    return replace(s, depth=replace(s.depth, **depth))


def test_the_new_fields_change_nothing_by_default():
    names = ("lift", "droop", "hip_z")
    assert [getattr(Depth(), k) for k in names] == [(0, 0), (0, 0), 0]
    for s in TURNED.values():
        assert solve(s) == solve(replace(s, depth=replace(s.depth, lift=(0.0, 0.0))))


def test_a_raised_foot_is_one_stiff_piece():
    low = solve(raised())
    high = solve(raised(lift=(40, 0), droop=(15, 0)))
    for a, b in (("ankle", "heel"), ("ankle", "toe"), ("heel", "toe")):
        a, b = f"left.{a}", f"left.{b}"
        assert dist(high[a], high[b]) == pytest.approx(dist(low[a], low[b]))
    assert high["left.toe"][1] < high["left.heel"][1]
    # The leg has the same angles, so a raised ankle takes its hip up.
    assert high["left.ankle"][1] == pytest.approx(FLAT.ankle + 40)
    assert high["right.ankle"] == pytest.approx(low["right.ankle"], abs=12)
    assert high["right.toe"][1] == 0


def test_the_pelvis_can_stand_nearer_the_viewer():
    a, b = solve(raised()), solve(raised(hip_z=30))
    for k in a:
        assert b[k] == pytest.approx((a[k][0], a[k][1], a[k][2] + 30))


def test_a_turned_figure_keeps_its_raised_foot():
    s = next(s for s in played("stride") if s.depth.lift[0] > 30)
    a, b = solve(s), solve(spin(s, 70))
    assert s.depth.hip_z
    for j, k in itertools.combinations(a, 2):
        assert dist(a[j], a[k]) == pytest.approx(dist(b[j], b[k]), abs=1e-6)
    for k in a:
        assert a[k][1] == pytest.approx(b[k][1])
    assert b["pelvis"] == pytest.approx(a["pelvis"])


def test_the_space_check_knows_a_raised_foot():
    good = next(s for s in played("stride") if s.depth.lift[0] > 30)
    points = solve(good)
    assert planted(points) == ["right"]
    assert audit(points) == []
    assert margin(points) >= 0
    far = solve(replace(good, spine=tuple(a - 25 for a in good.spine)))
    assert "重心在支撑脚之外" in audit(far)
    assert margin(far) < 0
    # The mass is between the feet, but the foot that stands does not carry it.
    between = solve(raised(lift=(20, 0)))
    assert margin(between) < 0
    assert "重心在支撑脚之外" in audit(between)
    both = solve(raised(lift=(20, 20)))
    assert "双脚都离地" in audit(both)
    assert margin(both) < 0
    assert "左脚伸进地面" in audit(solve(raised(lift=(5, 0), droop=(30, 0))))


def test_steady_puts_the_mass_over_the_one_foot_that_stands():
    good = next(s for s in played("stride") if s.depth.lift[0] > 30)
    off = replace(good, spine=tuple(a - 8 for a in good.spine))
    assert margin(solve(off)) < 15
    result = steady(off, 15)
    points, before = solve(result), solve(off)
    assert margin(points) >= 15 - 1e-3
    assert audit(points) == []
    assert result.depth.lift == off.depth.lift
    for k in ("ankle", "heel", "toe"):
        assert points[f"left.{k}"][1] == pytest.approx(before[f"left.{k}"][1])
        for side in SIDES:
            gone = points[f"{side}.{k}"][0] - before[f"{side}.{k}"][0]
            assert abs(gone) <= 0.5


# The data and the pictures


def test_the_movements_that_must_exist():
    assert {"touch", "fold", "stride", "walk"} <= set(MOVES)
    assert len(MOVES) >= 6
    assert LABELS.keys() == MOVES.keys() and all(LABELS.values())
    own = [
        k.intent
        for n in set(MOVES) - {"touch", "fold", "stride", "walk"}
        for k in MOVES[n]
    ]
    assert any(i.tilt or i.spread != (0, 0) for i in own)
    assert [k.intent.left.place for k in MOVES["touch"]] == ["free", "brow", "free"]
    assert MOVES["touch"][1].hold > 0
    last = MOVES["fold"][-1].intent
    assert last.left.place == last.right.place == "upper_arm"


def test_the_movements_are_data_only():
    tree = ast.parse(Path(moves.__file__).read_text())
    allowed = (ast.Expr, ast.ImportFrom, ast.Assign, ast.AnnAssign)
    assert all(isinstance(node, allowed) for node in tree.body)


def test_no_name_of_a_movement_or_a_pose_in_the_module():
    text = Path(motion.__file__).read_text()
    names = [*MOVES, *INTENTS, *POSES]
    assert not [n for n in names if re.search(rf"\b{n}\b", text)]


def test_the_ground_stays_in_the_five_pictures():
    from formless.views import body, stage

    frames = played("stride")
    set_up = stage([body(s) for s in frames])
    cams = set_up.cameras()
    start = solve(frames[0])
    first = spans("stride")[1][1]
    for s in frames[: first + 1 : 6]:
        shown = body(s)
        assert {k: shown.points[k] for k in start} == solve(s)
        for k in ("ankle", "heel", "toe"):
            for cam in cams:
                here = cam.project(shown.points[f"right.{k}"])
                assert dist(here, cam.project(start[f"right.{k}"])) < 1


def test_the_command_writes_four_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(motion, "OUT", tmp_path)
    short = (Key(HANG, 0), Key(replace(HANG, look=58), 0.2, 0.1))
    monkeypatch.setitem(MOVES, "nod", short)
    motion.main(["nod"])
    motion.main(["nod", "--build", "child"])
    for name in ("nod", "nod-child"):
        for end in (".gif", ".png", "-views.gif", "-frames.json"):
            assert (tmp_path / f"{name}{end}").stat().st_size > 0
    data = json.loads((tmp_path / "nod-frames.json").read_text())
    want = [solve(s) for s in play(short)]
    assert data["fps"] == 30
    assert [{k: tuple(p) for k, p in f.items()} for f in data["frames"]] == want
    with Image.open(tmp_path / "nod.gif") as im:
        total = 0
        for i in range(im.n_frames):
            im.seek(i)
            total += im.info["duration"]
    assert total == pytest.approx(1000 * len(want) / 30, abs=10)
    for yaw in ("nan", "inf"):
        with pytest.raises(SystemExit):
            motion.main(["nod", "--yaw", yaw])
        assert "yaw" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        motion.main(["nobody"])


def test_a_refused_movement_is_named_by_the_command(monkeypatch, capsys):
    monkeypatch.setitem(MOVES, "dash", (Key(HANG, 0), Key(BROW, 0.3)))
    with pytest.raises(SystemExit):
        motion.main(["dash"])
    assert "dash（standard）：第" in capsys.readouterr().err


def test_a_stance_with_a_raised_foot_can_be_written():
    s = next(s for s in played("stride") if s.depth.lift[0] > 30)
    assert Depth(**asdict(s.depth)).lift == s.depth.lift
