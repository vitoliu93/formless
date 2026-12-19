"""The camera options of formless-stances."""

import json
import sys
from itertools import product

import pytest
from PIL import Image

from formless import triptych
from formless.intent import stand
from formless.lens import shot
from formless.mannequin import solve
from formless.poses import POSES
from formless.space import TURNED
from formless.stances import build
from formless.standing import checked_pose, load_stance
from formless.triptych import FAR, INK, RED, frame


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["formless-stances", *map(str, argv)])
    triptych.main()


def rgb(color):
    return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))


def test_yaw_turns_every_figure(monkeypatch, tmp_path):
    run(monkeypatch, "--poses", "--yaw", 120, "--out", tmp_path)
    assert len(POSES) > 3
    for name, intent in POSES.items():
        seen = solve(load_stance(tmp_path / f"{name}-stance.json"))
        wanted = solve(shot(stand(intent), 120))
        assert all(seen[k] == pytest.approx(wanted[k]) for k in wanted)
        drawn = json.loads((tmp_path / f"{name}.json").read_text())
        assert drawn["head"] == pytest.approx(
            checked_pose(shot(stand(intent), 120)).head
        )


def test_no_yaw_is_the_same_as_the_front(monkeypatch, tmp_path):
    run(monkeypatch, "--out", tmp_path / "a")
    run(monkeypatch, "--yaw", 0, "--out", tmp_path / "b")
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert files == sorted(p.name for p in (tmp_path / "b").iterdir())
    for name in files:
        a, b = ((tmp_path / d / name).read_bytes() for d in "ab")
        assert a == b, name


def test_yaw_reaches_the_drawings(monkeypatch, tmp_path):
    source = tmp_path / "in.json"
    source.write_text(json.dumps(triptych.asdict(TURNED["late"])))
    for yaw in (0, 180):
        argv = ("--stance", source, "--figures", "--yaw", yaw)
        run(monkeypatch, *argv, "--out", tmp_path / str(yaw))
    for name in ("custom.png", "custom-silhouette.png", "custom-2b.png"):
        a, b = (Image.open(tmp_path / d / name).convert("RGB") for d in ("0", "180"))
        assert a.tobytes() != b.tobytes(), name


def test_around_is_one_page_with_eight_cameras(monkeypatch, tmp_path):
    asked = []

    def spy(stance, yaw, *rest):
        asked.append(yaw)
        return shot(stance, yaw, *rest)

    monkeypatch.setattr(triptych, "shot", spy)
    run(monkeypatch, "--around", "late", "--out", tmp_path)
    assert asked == [0, 45, 90, 135, 180, 225, 270, 315]
    assert [p.name for p in tmp_path.iterdir()] == ["around-late.png"]
    page = Image.open(tmp_path / "around-late.png").convert("L")
    wide = page.width // 8
    cells = [page.crop((wide * i, 80, wide * (i + 1), page.height)) for i in range(8)]
    assert all(cell.getextrema()[0] < 100 for cell in cells)
    assert len({cell.tobytes() for cell in cells}) == 8


def test_around_adds_the_pencil_drawings(monkeypatch, tmp_path):
    run(monkeypatch, "--around", "akimbo", "--out", tmp_path / "a")
    run(monkeypatch, "--around", "akimbo", "--figures", "--out", tmp_path / "b")
    a, b = (Image.open(tmp_path / d / "around-akimbo.png") for d in "ab")
    assert b.width == a.width and b.height > 1.4 * a.height


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (("--around", "nobody"), "没有姿态 nobody"),
        (("--around", "late", "--yaw", "10"), "不能再加 --yaw"),
        (("--flat", "--yaw", "10"), "没有深度"),
        (("--flat", "--around", "late"), "没有深度"),
        (("--yaw", "nan"), "yaw"),
    ],
)
def test_options_that_do_not_fit_are_refused(
    monkeypatch, tmp_path, capsys, argv, message
):
    with pytest.raises(SystemExit):
        run(monkeypatch, *argv, "--out", tmp_path / "out")
    assert message in capsys.readouterr().err


def test_a_flat_stance_file_is_refused(monkeypatch, tmp_path, capsys):
    source = tmp_path / "in.json"
    source.write_text(json.dumps(triptych.asdict(triptych.WAITING["late"])))
    with pytest.raises(SystemExit):
        run(monkeypatch, "--stance", source, "--yaw", 30, "--out", tmp_path / "out")
    assert "depth" in capsys.readouterr().err


# The skeleton


def pixel(image, q):
    return image.getpixel((round(2 * q[0]), round(2 * q[1])))


def near(stance, angle):
    return shot(stance, angle - stance.depth.turn[1])


def test_the_chest_of_a_skeleton_hides_folded_arms_from_behind():
    def tones(angle):
        s = near(TURNED["late"], angle)
        p = build(s)
        x, y = p.shoulders
        box = (2 * x - 60, 2 * y + 60, 2 * x + 60, 2 * p.waist[1] - 60)
        seen = frame(p, s)[0].crop([round(v) for v in box]).getcolors(1 << 20)
        return {color for count, color in seen if count > 60}

    assert tones(0) & {rgb(INK), rgb(FAR)}
    assert not tones(180) & {rgb(INK)}


def test_the_nearer_shin_of_a_skeleton_is_on_top():
    tones = {"left": rgb(FAR), "right": rgb(INK)}
    found = set()
    for name, yaw in product(("wind", "waiting", "late"), range(0, 360, 10)):
        s = shot(TURNED[name], yaw)
        points, image = solve(s), None
        for t in (i / 40 for i in range(8, 33)):
            at = {}
            for k in tones:
                a, b = points[f"{k}.knee"], points[f"{k}.ankle"]
                at[k] = [m + (n - m) * t for m, n in zip(a, b, strict=True)]
            if abs(at["left"][0] - at["right"][0]) > 2:
                continue
            image = image or frame(build(s), s, True)[0]
            top = max(at, key=lambda k: at[k][2])
            seen = pixel(image, (at[top][0], 1319 - at[top][1]))
            if seen != rgb(RED):
                assert seen == tones[top], (name, yaw)
                found.add(top)
    assert found == set(tones)


def test_a_skeleton_shows_face_lines_from_the_front_only():
    from math import radians

    for pitch in (-32, 0, 25):
        front, back = (
            list(triptych.face_marks(radians(a), radians(pitch), 79, 97))
            for a in (0, 180)
        )
        assert len(front) == 2
        assert sum(map(len, back)) < 6
