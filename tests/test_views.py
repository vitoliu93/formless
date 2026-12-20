"""Five cameras on the one skeleton."""

import json
from math import dist

import pytest

from formless import views
from formless.builds import BUILDS
from formless.detail import INFERRED, UPRIGHT
from formless.intent import stand
from formless.mannequin import solve, spin
from formless.poses import POSES
from formless.space import INTENTS, TURNED
from formless.views import VIEWS, H, W, body, facing, render, stage


def test_the_front_camera_stands_where_the_figure_looks():
    assert facing(solve(UPRIGHT)) == pytest.approx(0)
    for name, stance in TURNED.items():
        here = facing(solve(stance))
        for angle in (-70, 25, 160):
            there = facing(solve(spin(stance, angle)))
            assert (there - here + angle + 180) % 360 - 180 == pytest.approx(0), name


def test_a_figure_with_no_level_line_has_no_front():
    points = solve(UPRIGHT)
    upright = {
        k: (0, p[1], 0) if "shoulder" in k or "hip" in k else p
        for k, p in points.items()
    }
    with pytest.raises(ValueError, match="判断不出人朝哪"):
        facing(upright)


@pytest.mark.parametrize("angle", [0, 90, -140])
def test_left_is_picture_left_in_the_front_view_however_the_figure_stands(angle):
    shown = body(spin(TURNED["waiting"], angle))
    front, side, *_ = stage([shown]).cameras()
    spot = {k: front.project(p) for k, p in shown.points.items()}
    for key in ("shoulder", "hip", "ac", "medial"):
        assert spot[f"left.{key}"][0] < spot[f"right.{key}"][0]
    assert spot["T6"][2] > spot["sternum"][2]
    seen = {k: side.project(p) for k, p in shown.points.items()}
    assert seen["right.shoulder"][2] < seen["left.shoulder"][2]
    assert seen["sternum"][0] < seen["T6"][0]


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("name", ["late", "laces", "arms_out"])
def test_every_camera_sees_the_whole_figure(name, build):
    sizes = BUILDS[build]
    shown = body(stand((INTENTS | POSES)[name], build=sizes), sizes)
    cams = stage([shown]).cameras()
    assert len(cams) == len(VIEWS)
    for cam in cams:
        for u, v, depth in map(cam.project, shown.points.values()):
            assert 12 < u < W - 12 and 12 < v < H - 12 and depth > 0


def test_a_far_figure_moves_the_cameras_back():
    near = body(TURNED["waiting"])
    far = body(spin(TURNED["wind"], 0))
    assert stage([near]).away == views.AWAY
    away = body(replace_x(TURNED["waiting"], 900))
    wide = stage([near, away])
    assert wide.away > views.AWAY
    assert stage([far]).yaw == pytest.approx(facing(far.points))


def replace_x(stance, by):
    from dataclasses import replace

    return replace(stance, hip_x=stance.hip_x + by)


def test_the_picture_shows_the_shells_and_the_fine_points():
    shown = body(TURNED["wind"])
    set_up = stage([shown])
    cam = set_up.cameras()[2]
    im = render(cam, shown, set_up, scale=1)
    assert im.size == (W, H)
    colors = {c for _, c in im.getcolors(W * H)}
    for ink in (views.PINK, views.BLUE, views.GOLD, views.GUESS):
        rgb = tuple(int(ink[i : i + 2], 16) for i in (1, 3, 5))
        assert rgb in colors, ink
    other = render(cam, body(TURNED["late"]), set_up, scale=1)
    assert other.tobytes() != im.tobytes()


def test_the_shells_follow_the_build():
    for name, sizes in BUILDS.items():
        shown = body(stand(INTENTS["waiting"], build=sizes), sizes)
        p = shown.points
        across = dist(p["left.shoulder"], p["right.shoulder"])
        assert across == pytest.approx(2 * sizes.shoulder), name
        for axes in (shown.torso, shown.hips, shown.head):
            for a in axes:
                assert sum(c * c for c in a) == pytest.approx(1)
            assert sum(a * b for a, b in zip(axes[0], axes[1])) == pytest.approx(
                0, abs=1e-9
            )


def test_the_command_draws_a_pose_of_a_build(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(views, "OUT", tmp_path)
    views.main(["wave"])
    views.main(["late", "--build", "child"])
    for name in ("wave", "late-child"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
    report = json.loads((tmp_path / "late-child.json").read_text())
    assert report["build"] == "child"
    assert set(report["inferred"]) == INFERRED
    want = solve(stand(INTENTS["late"], build=BUILDS["child"]), BUILDS["child"])
    assert {k: tuple(report["points"][k]) for k in want} == want
    assert "T6" in report["points"] and "left.index.tip" in report["points"]
    with pytest.raises(SystemExit):
        views.main(["nobody"])
    capsys.readouterr()
