"""The commands of docs/loose.md."""

import json
from collections import Counter
from dataclasses import replace
from itertools import product

import pytest
from PIL import Image, ImageChops, ImageDraw

from formless import figure as figure_module
from formless import loose_study, mypaint
from formless.builds import BUILDS
from formless.figure import Line, figure, gust, lines
from formless.lens import shot
from formless.loose import loose, plan
from formless.loose_study import JOINTS, NAMES, TITLES, nudge
from formless.mannequin import FLAT, solve
from formless.poses import POSES
from formless.replay import Recording
from formless.sound import bend
from formless.space import TURNED
from formless.standing import checked_pose
from formless.stroke import Sample, Stroke
from formless.triptych import posed

SIZE = (2000, 2920)


def stroke(points):
    return Stroke(tuple(Sample(x, y, 0.5, i / 100) for i, (x, y) in enumerate(points)))


def loosely(p, s, build=FLAT):
    return loose(lines(p, s, build=build), p, s, build=build)


def quick(recording):
    image = Image.new("RGB", recording.size, recording.paper)
    pen = ImageDraw.Draw(image)
    for k in recording.strokes:
        pen.line([(q.x, q.y) for q in k.samples], recording.ink, 8)
    return image


@pytest.fixture
def run(monkeypatch, tmp_path):
    """The command with a quick pencil."""
    monkeypatch.setattr(loose_study, "render", quick)

    def command(*argv, out=tmp_path):
        loose_study.main([*map(str, argv), "--out", str(out)])

    return command


@pytest.fixture
def drawn(monkeypatch):
    """The pose and the stance of every loose drawing."""
    seen = []
    plain = loose_study.drawings

    def spy(p, s, build):
        seen.append((p, s))
        return plain(p, s, build)

    monkeypatch.setattr(loose_study, "drawings", spy)
    return seen


def loose_image(name, yaw=0, build=FLAT):
    s = shot(posed(name, build), yaw, build)
    p = checked_pose(s, build)
    return quick(loosely(p, s, build))


def same(a, b):
    return ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None


def files(folder):
    return sorted(p.name for p in folder.iterdir())


# One figure


def test_every_figure_of_the_stances_command_has_a_name_and_a_title():
    assert set(NAMES) == set(TURNED) | set(POSES) == set(TITLES)


def test_a_pair_is_four_files_and_the_picture_is_the_replay(
    run, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(loose_study, "render", mypaint.render)
    run("late")
    wanted = [
        f"late-{k}" for k in ("count.json", "loose.json", "loose.png", "pair.png")
    ]
    assert files(tmp_path) == wanted
    assert all(name in capsys.readouterr().out for name in wanted[:1])
    again = mypaint.render(Recording.load(tmp_path / "late-loose.json"))
    assert same(Image.open(tmp_path / "late-loose.png"), again)


def test_the_picture_comes_from_the_saved_file(run, monkeypatch, tmp_path):
    other = Recording(SIZE, (stroke([(500, 500), (900, 900)]),), 16, 1)
    monkeypatch.setattr(Recording, "load", classmethod(lambda cls, path: other))
    run("late")
    assert same(Image.open(tmp_path / "late-loose.png"), quick(other))


def test_a_pair_has_the_sketch_at_the_left_and_the_loose_drawing_at_the_right(
    run, tmp_path
):
    run("late")
    s = posed("late")
    sketch = figure(checked_pose(s), s)[1]
    page = Image.open(tmp_path / "late-pair.png")
    assert page.width == 2000
    for i, image in enumerate((quick(sketch), loose_image("late"))):
        small = image.resize((1000, 1460), Image.Resampling.LANCZOS)
        # The titles are below the feet.
        seen = page.crop((1000 * i + 10, 100, 1000 * i + 990, 1350))
        assert same(seen, small.crop((10, 95, 990, 1345)))
        title = page.crop((1000 * i + 300, 1400, 1000 * i + 700, 1500))
        assert title.convert("L").getextrema()[0] < 100


@pytest.mark.parametrize(
    ("argv", "figures"),
    [
        (["late"], 1),
        (["--board", "late", "wind"], 2),
        (["--blind", "late", "wind"], 2),
        (["late", "--nudge", "head=5"], 2),
    ],
)
def test_the_geometry_of_a_figure_is_computed_once(run, monkeypatch, argv, figures):
    calls, plain = [], figure_module.drawn
    monkeypatch.setattr(
        figure_module, "drawn", lambda *args: calls.append(args) or plain(*args)
    )
    run(*argv)
    assert len(calls) == figures


def test_the_count_has_both_drawings(run, tmp_path):
    run("wind")
    s = posed("wind")
    p = checked_pose(s)
    marks = lines(p, s)
    rows = plan(marks, p, s)
    data = json.loads((tmp_path / "wind-count.json").read_text())
    sketch, drawing = data["sketch"], data["loose"]
    assert sketch["lines"] == len(marks)
    assert sketch["strokes"] == len(figure(p, s)[1].strokes)
    assert drawing["strokes"] == len(loose(marks, p, s).strokes)
    for found, labels in (
        (sketch, [(m.part, m.kind) for m in marks]),
        (drawing, [(part, kind) for part, kind, _ in rows]),
    ):
        assert +Counter(found["kinds"]) == Counter(kind for _, kind in labels)
        pairs = {(a, b): n for a, row in found["parts"].items() for b, n in row.items()}
        assert pairs == Counter(labels)


def test_the_name_of_a_file_has_the_build_and_the_yaw(run, drawn, tmp_path):
    run("late", "--build", "child", "--yaw", 45)
    assert "late-child-yaw45-pair.png" in files(tmp_path)
    assert all(name.startswith("late-child-yaw45-") for name in files(tmp_path))
    child = BUILDS["child"]
    s = shot(posed("late", child), 45, child)
    assert drawn == [(checked_pose(s, child), s)]
    run("late", "--build", "standard", "--yaw", 0)
    assert "late-yaw0-pair.png" in files(tmp_path)


@pytest.mark.parametrize("size", ["standard", "tall", "child"])
@pytest.mark.parametrize(
    ("argv", "drawings", "plans"),
    [
        (["laces"], 1, 1),
        (["--board", "laces", "wind"], 2, 0),
        (["--blind", "laces", "wind"], 2, 0),
        (["wind", "--nudge", "left_elbow=-20"], 2, 0),
    ],
)
def test_every_loose_drawing_and_count_gets_the_build(
    run, monkeypatch, size, argv, drawings, plans
):
    seen = {"loose": [], "plan": []}
    for name, plain in (("loose", loose), ("plan", plan)):

        def spy(*args, name=name, plain=plain, **options):
            seen[name].append(options.get("build"))
            return plain(*args, **options)

        monkeypatch.setattr(loose_study, name, spy)
    run(*argv, "--build", size)
    build = BUILDS[size]
    assert seen == {"loose": [build] * drawings, "plan": [build] * plans}


def test_the_loose_drawing_is_made_for_the_build(run, tmp_path):
    run("laces", "--build", "tall")
    tall = BUILDS["tall"]
    s = posed("laces", tall)
    p = checked_pose(s, tall)
    marks = lines(p, s, build=tall)
    saved = []
    for build in (tall, FLAT):
        loose(marks, p, s, build=build).save(tmp_path / "wanted.json")
        saved.append((tmp_path / "wanted.json").read_bytes())
    assert (tmp_path / "laces-tall-loose.json").read_bytes() == saved[0] != saved[1]


def test_the_files_go_to_the_output_folder(run, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    loose_study.main(["late"])
    assert "late-pair.png" in files(tmp_path / "output" / "loose")


def test_a_stroke_keeps_the_label_of_the_plan_wherever_it_lies():
    hatch = [(300 + 5 * i, 300 + 9 * i) for i in range(12)]
    marks = [Line("skirt", "hatch", tuple(hatch), 1.0)]
    over_it = stroke([(2 * x, 2 * y) for x, y in hatch])
    sketch = Recording(SIZE, (over_it, over_it), 16, 1)
    rows = [("skirt", "fold", over_it), ("hair", "strand", over_it)]
    assert loose_study.count(marks, sketch, rows) == {
        "sketch": {
            "kinds": {"hatch": 1},
            "parts": {"skirt": {"hatch": 1}},
            "lines": 1,
            "strokes": 2,
        },
        "loose": {
            "kinds": {"hatch": 0, "fold": 1, "strand": 1},
            "parts": {"skirt": {"fold": 1}, "hair": {"strand": 1}},
            "strokes": 2,
        },
    }


# Many figures


def test_a_board_has_both_drawings_of_every_figure(run, tmp_path):
    names = ["wind", "late"]
    run("--board", *names, "--yaw", 30)
    assert files(tmp_path) == ["board-yaw30.png"]
    page = Image.open(tmp_path / "board-yaw30.png")
    wide, tall = 700, 1022
    side, top = page.width - 2 * wide, page.height - 2 * tall
    for i, name in enumerate(names):
        s = shot(posed(name), 30)
        sketch = quick(figure(checked_pose(s), s)[1])
        for row, image in enumerate((sketch, loose_image(name, 30))):
            x, y = side + wide * i, top + tall * row
            small = image.resize((wide, tall), Image.Resampling.LANCZOS)
            assert same(page.crop((x, y, x + wide, y + tall)), small)
        title = page.crop((side + wide * i, 0, side + wide * (i + 1), top))
        assert title.convert("L").getextrema()[0] < 100


def test_a_blind_test_gives_no_names_away(run, tmp_path, capsys):
    names = ["waiting", "looking", "wind", "late"]
    run("--blind", *names, "--seed", 7)
    assert files(tmp_path) == ["01.png", "02.png", "03.png", "04.png", "key.json"]
    key = json.loads((tmp_path / "key.json").read_text())
    assert key["seed"] == 7
    assert sorted(key["figures"].values()) == sorted(names)
    assert list(key["figures"].values()) != names
    said = capsys.readouterr().out
    for number, name in key["figures"].items():
        path = tmp_path / f"{number}.png"
        image = Image.open(path)
        # Nothing is on the page but the drawing.
        assert same(image, loose_image(name))
        assert not image.info
        for word in (*names, *(TITLES[n] for n in names)):
            assert word.encode() not in path.read_bytes()
            assert word not in said


def test_a_seed_gives_the_same_order_again(run, monkeypatch, tmp_path):
    monkeypatch.setattr(loose_study, "drawings", lambda p, s, build: (None, None, None))
    blank = Image.new("RGB", (4, 4))
    monkeypatch.setattr(loose_study, "render", lambda recording: blank)

    def order(folder, *seed):
        run("--blind", *NAMES, *seed, out=tmp_path / folder)
        return json.loads((tmp_path / folder / "key.json").read_text())["figures"]

    first = order("a", "--seed", 5)
    assert first == order("b", "--seed", 5) != order("c", "--seed", 6)
    assert order("d") == order("d")


def test_a_blind_test_does_not_mix_with_an_older_one(run, tmp_path, capsys):
    (tmp_path / "03.png").write_bytes(b"old")
    with pytest.raises(SystemExit):
        run("--blind", "wind", "late")
    assert "03.png" in capsys.readouterr().err
    assert files(tmp_path) == ["03.png"]


# One joint


MOVES = {
    "elbow": ("wrist", "hand"),
    "knee": ("ankle", "heel", "toe"),
}


def moved_joints(before, after):
    return {
        k for k in before if max(abs(a - b) for a, b in zip(before[k], after[k])) > 1e-6
    }


@pytest.mark.parametrize("name", ["waiting", "wind", "akimbo", "chin"])
@pytest.mark.parametrize("size", ["standard", "child"])
def test_a_turn_moves_one_joint_only(name, size):
    build = BUILDS[size]
    s = posed(name, build)
    before = solve(s, build)
    for side, (kind, after) in product(("left", "right"), MOVES.items()):
        new = nudge(s, f"{side}_{kind}", 30, build)
        assert moved_joints(before, solve(new, build)) == {f"{side}.{k}" for k in after}
        i = ("left", "right").index(side)
        for field, limb in (("arms", "elbow"), ("legs", "knee")):
            old_rows, rows = getattr(s, field), getattr(new, field)
            assert rows[1 - i] == old_rows[1 - i]
            assert rows[i][0] == old_rows[i][0]
            assert (rows[i] == old_rows[i]) == (limb != kind)
        assert (new.pitch, new.spine, new.hip_x) == (s.pitch, s.spine, s.hip_x)
        assert gust(new) == gust(s)


@pytest.mark.parametrize(
    ("name", "joint", "deg"),
    [
        ("wind", "left_elbow", -40),
        ("chin", "right_elbow", 25),
        ("waiting", "right_elbow", -10),
        ("arms_out", "left_elbow", 50),
        ("wind", "left_knee", 30),
        ("laces", "right_knee", -5),
        ("akimbo", "right_knee", 20),
    ],
)
def test_a_joint_turns_by_the_given_angle(name, joint, deg):
    s = posed(name)
    side, kind = joint.split("_")
    names = (
        ("shoulder", "elbow", "wrist") if kind == "elbow" else ("hip", "knee", "ankle")
    )
    if name == "laces":
        s = replace(s, depth=replace(s.depth, lift=(0, 100)))
    a, b = (
        bend(*(solve(q)[f"{side}.{k}"] for k in names))
        for q in (s, nudge(s, joint, deg))
    )
    assert b - a == pytest.approx(deg, abs=0.01)


def test_the_hand_keeps_its_angle_to_the_forearm():
    s = posed("chin")
    names = [f"right.{k}" for k in ("elbow", "wrist", "hand")]
    a, b = (
        bend(*(solve(q)[k] for k in names)) for q in (s, nudge(s, "right_elbow", -30))
    )
    assert a > 5 and b == pytest.approx(a)


def test_an_arm_that_hangs_bends_to_the_front():
    for name in ("waiting", "hope"):
        s = posed(name)
        before, after = solve(s), solve(nudge(s, "left_elbow", 40))
        assert after["left.wrist"][0] < before["left.wrist"][0] - 50


def test_the_head_nods_and_the_body_stays():
    s = posed("late")
    new = nudge(s, "head", 12)
    assert new == replace(s, pitch=s.pitch + 12)


@pytest.mark.parametrize("deg", [2, 10, 45, 100])
def test_a_foot_turns_with_the_shin_and_stays_above_the_ground(deg):
    s = posed("waiting")
    new = nudge(s, "right_knee", deg)
    points = solve(new)
    low = min(points[f"right.{k}"][1] for k in ("heel", "toe"))
    assert -1e-6 < low
    if deg <= 10:
        assert low == pytest.approx(0, abs=1e-6) and new.depth.droop[1] > 0
    else:
        assert new.depth.droop[1] > 0.8 * deg


def test_a_turn_draws_before_after_and_both(run, drawn, tmp_path):
    run("waiting", "--nudge", "left_elbow=40", "--yaw", 30)
    stem = "waiting-yaw30-left_elbow+40"
    ends = ("after.json", "after.png", "before.json", "before.png", "overlay.png")
    assert files(tmp_path) == [f"{stem}-{end}" for end in ends]
    (p, s), (q, t) = drawn
    assert s == shot(posed("waiting"), 30)
    for k in ("head", "neck", "waist", "right"):
        a, b = getattr(p, k), getattr(q, k)
        a, b = (v if k != "right" else sum(vars(v).values(), ()) for v in (a, b))
        assert a == pytest.approx(b)
    assert p.left.elbow == pytest.approx(q.left.elbow)
    assert abs(p.left.wrist[0] - q.left.wrist[0]) > 30
    images = {}
    for when, (pose, stance) in (("before", (p, s)), ("after", (q, t))):
        images[when] = Image.open(tmp_path / f"{stem}-{when}.png").convert("RGB")
        assert same(images[when], quick(loosely(pose, stance)))
    page = Image.open(tmp_path / f"{stem}-overlay.png").convert("RGB")
    ink = {"before": (196, 70, 49), "after": (25, 125, 126)}
    found = dict.fromkeys(("before", "after", "both"), 0)
    box = (600, 200, 1300, 2700)
    rows = [im.crop(box) for im in (images["before"], images["after"], page)]
    paper = images["before"].getpixel((5, 5))
    for a, b, c in zip(*(im.get_flattened_data() for im in rows), strict=True):
        if a != paper and b != paper:
            found["both"] += 1
            assert max(c) < 80
        elif a != paper or b != paper:
            when = "before" if a != paper else "after"
            found[when] += 1
            assert c == pytest.approx(ink[when], abs=3)
        else:
            assert c == (255, 255, 255)
    assert min(found.values()) > 500


def test_a_knee_may_take_the_figure_off_its_balance(run, tmp_path):
    with pytest.raises(ValueError, match="重心"):
        checked_pose(nudge(posed("wave"), "right_knee", 35))
    run("wave", "--nudge", "right_knee=35")
    assert "wave-right_knee+35-overlay.png" in files(tmp_path)


# Errors


@pytest.mark.parametrize(
    ("argv", "word"),
    [
        (["nobody"], "没有姿态 nobody"),
        (["--board", "late", "nobody"], "没有姿态 nobody"),
        (["--blind", "nobody"], "没有姿态 nobody"),
        ([], "需要一个姿态名"),
        (["--nudge", "head=5"], "需要一个姿态名"),
        (["late", "--nudge", "left_toe=5"], "没有关节 left_toe"),
        (["late", "--nudge", "head"], "需要写成 JOINT=DEG，不能是 head"),
        (["late", "--nudge", "head=up"], "需要一个角度（数字），不能是 up"),
        (["late", "--yaw", "abc"], "需要一个角度（数字），不能是 abc"),
        (["late", "--yaw", "nan"], "需要一个角度（数字），不能是 nan"),
        (["late", "--board", "wind"], "不能再写 NAME"),
        (["late", "--seed", "3"], "--seed 只用于 --blind"),
        (["late", "--nudge", "head=95"], "late 的头的俯仰转 95°：pitch"),
        (["late", "--nudge", "left_elbow=-150"], "左肘现在弯"),
        (["looking", "--nudge", "left_knee=10"], "脚低于地面"),
        (["wind", "--nudge", "right_elbow=150"], "右肘弯过头"),
        (["wave", "--nudge", "left_elbow=-57", "--build", "nobody"], "--build"),
    ],
)
def test_a_wrong_command_says_what_is_wrong(run, tmp_path, capsys, argv, word):
    with pytest.raises(SystemExit) as stop:
        run(*argv, out=tmp_path / "out")
    assert stop.value.code == 2
    assert word in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_hand_outside_the_canvas_is_refused():
    s = nudge(posed("wave"), "right_knee", 35)
    loose_study.nudged_pose(s)
    with pytest.raises(ValueError, match="画布"):
        loose_study.nudged_pose(replace(s, hip_x=950))


def test_the_help_lists_the_joints(capsys):
    with pytest.raises(SystemExit):
        loose_study.main(["--help"])
    said = capsys.readouterr().out
    assert all(k in said and v in said for k, v in JOINTS.items())


# The whole way, with the real pencil


def test_the_real_loose_drawing_goes_through_the_command(tmp_path):
    loose_study.main(["late", "--out", str(tmp_path)])
    data = json.loads((tmp_path / "late-count.json").read_text())
    assert sum(data["loose"]["kinds"].values()) == data["loose"]["strokes"] > 0
    assert data["loose"]["kinds"].get("hatch", 0) == 0
