"""Five cameras on the one skeleton."""

import json
from dataclasses import replace
from math import dist, hypot, pi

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


GROUND = {(16, 25, 35), (34, 49, 65)}
"""The colours that may touch the edge of a picture: the paper and the ground."""


def edge(im):
    w, h = im.size
    px = im.load()
    rim = {px[x, y] for x in range(w) for y in (0, 1, h - 2, h - 1)}
    return rim | {px[x, y] for y in range(h) for x in (0, 1, w - 2, w - 1)}


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("name", INTENTS | POSES)
def test_every_camera_sees_all_that_is_drawn(name, build):
    sizes = BUILDS[build]
    shown = body(stand((INTENTS | POSES)[name], build=sizes), sizes)
    set_up = stage([shown])
    cams = set_up.cameras()
    assert len(cams) == len(VIEWS)
    marks = list(views.drawn(shown))
    assert len(marks) == len(shown.points) + 8 * 32 + 21 * 32 + 1 + 2
    for cam in cams:
        for q, r in marks:
            u, v, depth = cam.project(q)
            pad = cam.focal * r / depth
            assert depth > 0
            assert pad < u < W - pad and pad < v < H - pad, name
        assert edge(render(cam, shown, set_up, scale=1)) <= GROUND, name


def test_a_mark_past_the_edge_is_seen_by_the_check():
    shown = body(stand(POSES["laces"], build=BUILDS["child"]), BUILDS["child"])
    near = replace(stage([shown]), away=1300)
    assert not edge(render(near.cameras()[1], shown, near, scale=1)) <= GROUND


def test_the_cameras_of_a_movement_hold_every_frame():
    from formless.motion import play
    from formless.moves import MOVES

    sizes = BUILDS["child"]
    bodies = [body(s, sizes) for s in play(MOVES["touch"], build=sizes)]
    set_up = stage(bodies)
    for shown in bodies[::8]:
        for cam in set_up.cameras():
            assert edge(render(cam, shown, set_up, scale=1)) <= GROUND


def test_a_far_figure_moves_the_cameras_back():
    near = body(TURNED["waiting"])
    far = body(spin(TURNED["wind"], 0))
    assert stage([near]).away == views.AWAY
    away = body(replace_x(TURNED["waiting"], 900))
    wide = stage([near, away])
    assert wide.away > views.AWAY
    assert stage([far]).yaw == pytest.approx(facing(far.points))


def replace_x(stance, by):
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


def test_the_drawn_head_and_trunk_have_the_sizes_of_the_build():
    for name, sizes in BUILDS.items():
        stance = stand(INTENTS["waiting"], build=sizes)
        shown = body(stance, sizes)
        p = shown.points
        chest, hips = views.rings(shown)
        assert (len(chest), len(hips)) == (5, 3)
        tall = dist(p["waist"], p["chest"])
        for ring, (t, rx, rz) in zip(chest, views.RIBS, strict=True):
            assert len(ring) == 32
            assert dist(ring[0], ring[16]) == pytest.approx(2 * rx * sizes.shoulder)
            assert dist(ring[8], ring[24]) == pytest.approx(2 * rz * sizes.shoulder)
            middle = tuple((a + b) / 2 for a, b in zip(ring[0], ring[16]))
            assert dist(middle, p["waist"]) == pytest.approx(abs(t) * tall)
        widest = max(dist(ring[0], ring[16]) for ring in chest)
        assert 1.5 * sizes.shoulder < widest < 2 * sizes.shoulder, name
        for ring, (_, rx, rz) in zip(hips, views.HIPS, strict=True):
            assert dist(ring[0], ring[16]) == pytest.approx(2 * rx * sizes.pelvis)
            assert dist(ring[8], ring[24]) == pytest.approx(2 * rz * sizes.pelvis)
        assert max(dist(r[0], r[16]) for r in hips) > 1.4 * sizes.pelvis
        surface, head = views.skull(shown)
        temple = hypot(*sizes.temple)
        assert dist(surface(0, 0), p["head"]) == pytest.approx(1.024 * temple)
        assert dist(surface(pi / 2, 0), p["head"]) == pytest.approx(1.177 * temple)
        assert dist(surface(0, pi / 2), p["head"]) == pytest.approx(0.819 * temple)
        assert dist(head(views.NOSE), p["head"]) > dist(surface(0, 0), p["head"])
        # The shells go with the figure.
        depth = replace(stance.depth, hip_z=stance.depth.hip_z + 70)
        there = body(replace(stance, hip_x=stance.hip_x - 40, depth=depth), sizes)
        for here, moved in zip(views.drawn(shown), views.drawn(there), strict=True):
            assert moved[1] == here[1]
            assert moved[0] == pytest.approx(
                (here[0][0] - 40, here[0][1], here[0][2] + 70), abs=1e-6
            )
        across = dist(p["left.shoulder"], p["right.shoulder"])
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
