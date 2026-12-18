import json
import sys
from dataclasses import asdict, replace
from math import dist

import pytest

from formless.stances import STANCES, WAITING, build
from formless.standing import checked_pose, load_stance, solve_contact
from formless.triptych import main


@pytest.mark.parametrize("s", (STANCES | WAITING).values())
def test_edit_roundtrip(tmp_path, s):
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(asdict(s)))
    loaded = load_stance(path)
    assert loaded == s
    assert checked_pose(loaded) == build(s)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"legs": ((20, -10), (2, 5))}, "膝"),
        ({"pitch": float("nan")}, "pitch"),
        ({"lead": "both"}, "lead"),
        ({"hip_x": True}, "hip_x"),
        ({"arms": ((0, 170, 160), (0, 0, 0))}, "肘"),
        ({"breeze": 1.1}, "breeze"),
        ({"hip_x": 15}, "画布"),
        ({"legs": ((23, 23), (23, 23))}, "支撑"),
        ({"legs": ((14, 16), (-16, -14))}, "交叉"),
    ],
)
def test_bad_pose(change, message):
    with pytest.raises(ValueError, match=message):
        checked_pose(replace(STANCES["waiting"], **change))


@pytest.mark.parametrize(
    ("s", "side", "target"),
    [
        (WAITING["quiet"], "right", "wrist"),
        (WAITING["late"], "right", "elbow"),
        (STANCES["looking"], "left", "wrist"),
    ],
)
def test_contact(s, side, target):
    p = checked_pose(solve_contact(s, side, target))
    arm = p.side(side)
    other = p.right if side == "left" else p.left
    assert arm.hand == pytest.approx(getattr(other, target))
    assert dist(arm.shoulder, arm.elbow) == pytest.approx(160)
    assert dist(arm.elbow, arm.wrist) == pytest.approx(145)
    assert dist(arm.wrist, arm.hand) == pytest.approx(62)
    assert p.contact() == build(s).contact()


def test_head_follows_pitch():
    s = replace(STANCES["wind"], pitch=0)
    p = build(solve_contact(s, "left", "temple"))
    assert p.left.hand == pytest.approx((p.head[0] - 57, p.head[1] - 38))
    with pytest.raises(ValueError, match="够不到"):
        solve_contact(STANCES["wind"], "right", "temple")
    with pytest.raises(ValueError, match="关节约束"):
        solve_contact(STANCES["waiting"], "left", "temple")


def test_edit_cli(tmp_path, monkeypatch):
    path = tmp_path / "input.json"
    out = tmp_path / "result"
    s = WAITING["late"]
    path.write_text(json.dumps(asdict(s)))
    args = [
        "formless-stances",
        "--stance",
        str(path),
        "--out",
        str(out),
        "--reach",
        "right:elbow",
    ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    edited = out / "custom-stance.json"
    assert load_stance(edited) == solve_contact(s, "right", "elbow")
    initial = edited.read_bytes()
    args[2] = str(edited)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert edited.read_bytes() == initial
    args[2] = str(path)
    path.write_text('{"legs": []}')
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert edited.read_bytes() == initial


def test_a_figure_in_space_with_crossing_limbs_is_refused(monkeypatch):
    from formless import standing
    from formless.space import TURNED

    checked_pose(TURNED["waiting"])
    monkeypatch.setattr(standing, "cross", lambda points: ["左手穿过左大腿"])
    with pytest.raises(ValueError, match="左手穿过左大腿"):
        checked_pose(TURNED["waiting"])
