"""The drawing reads the build, the tilt, the lifted foot and one camera axis."""

import json
import sys
from dataclasses import asdict, replace
from functools import cache
from itertools import groupby, pairwise, product
from math import atan2, cos, degrees, dist, hypot, inf, radians, sin, tan

import pytest
from PIL import Image, ImageDraw, ImageFilter

import formless.figure
from formless import motion, standing, triptych
from formless.anatomy import arm, forward, grip, hand, unit
from formless.builds import BUILDS
from formless.figure import S, figure, resample, scaled
from formless.lens import pivot, shot
from formless.mannequin import FLAT, solve
from formless.motion import axis, pencil, play
from formless.moves import MOVES
from formless.mypaint import render
from formless.pose import between
from formless.poses import POSES
from formless.replay import Recording
from formless.space import TURNED
from formless.stances import GROUND, build
from formless.standing import checked_pose, load_stance
from formless.stroke import Sample, Stroke
from formless.triptych import frame, posed

HEAD = replace(FLAT, head=1.3)
THICK = replace(FLAT, limb=1.4)


@cache
def played(name, size="standard"):
    return play(MOVES[name], build=BUILDS[size])


@cache
def drawn(name, i, size="standard", yaw=None):
    sizes, stances = BUILDS[size], played(name, size)
    s = stances[i]
    if yaw is not None:
        about = axis([solve(q, sizes) for q in stances])
        s = shot(s, yaw, sizes, about=about)
    return s, *figure(checked_pose(s, sizes), s, build=sizes, sort=True)


def ink(recording):
    return [(q.x / S, q.y / S) for k in recording.strokes for q in k.samples]


def run_at(mask, x, y):
    """The unbroken run of the silhouette through a point."""
    wide = mask.width
    row = mask.crop((0, int(y * S), wide, int(y * S) + 1)).tobytes()
    a = b = int(x * S)
    assert row[a], (x, y)
    while row[a - 1]:
        a -= 1
    while row[b + 1]:
        b += 1
    return a / S, b / S


def width(mask, x, y):
    a, b = run_at(mask, x, y)
    return b - a


def cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["formless-stances", *map(str, argv)])
    triptych.main()


# Builds


@pytest.mark.parametrize("sort", [None, True])
def test_the_drawing_has_the_head_and_the_limbs_of_the_build(sort):
    s = TURNED["waiting"]
    sizes = {}
    for name, size in (("flat", FLAT), ("head", HEAD), ("thick", THICK)):
        p = build(s, size)
        mask = figure(p, s, build=size, sort=sort)[0]
        (x0, y0), (x1, y1) = p.right.knee, p.right.ankle
        calf = width(mask, x0 + 0.4 * (x1 - x0), y0 + 0.4 * (y1 - y0))
        sizes[name] = width(mask, p.head[0], p.head[1] - 20 * size.head), calf
    flat, head, thick = sizes.values()
    assert head[0] == pytest.approx(1.3 * flat[0], rel=0.04)
    assert thick[0] == pytest.approx(flat[0], rel=0.02)
    assert thick[1] > 1.2 * flat[1]


def test_the_skeleton_frame_has_the_head_and_the_limbs_of_the_build():
    s = TURNED["waiting"]
    amount = {}
    for name, size in (("flat", FLAT), ("head", HEAD), ("thick", THICK)):
        picture = frame(build(s, size), s, None, size)[0].convert("L")
        head = picture.crop((0, 0, picture.width, 330 * picture.height // 1460))
        legs = picture.crop((0, 900 * picture.height // 1460, *picture.size))
        amount[name] = [sum(v < 200 for v in q.tobytes()) for q in (head, legs)]
    assert amount["head"][0] > 1.1 * amount["flat"][0]
    assert amount["thick"][1] > 1.1 * amount["flat"][1]


def test_the_flat_build_is_the_default():
    s = TURNED["late"]
    p = build(s)
    assert figure(p, s) == figure(build(s, FLAT), s, build=FLAT)


def test_an_elbow_is_not_closed_when_the_upper_arm_is_behind_the_body():
    sizes = BUILDS["broad"]
    s = posed("wave", sizes)
    p = build(s, sizes)
    joints = solve(s, sizes)
    assert joints["left.shoulder"][2] + joints["left.elbow"][2] < 2 * joints["neck"][2]
    (x0, y0), (x1, y1) = p.left.elbow, p.left.shoulder
    by = dist((x0, y0), (x1, y1))
    along, across = ((x1 - x0) / by, (y1 - y0) / by), ((y0 - y1) / by, (x1 - x0) / by)
    crossing = [
        (x, y)
        for x, y in ink(figure(p, s, build=sizes)[1])
        if 5 < (x - x0) * along[0] + (y - y0) * along[1] < 45
        and abs((x - x0) * across[0] + (y - y0) * across[1]) < 12
    ]
    assert not crossing


def test_there_is_one_front_view():
    s = posed("akimbo", BUILDS["tall"])
    assert standing.front is build
    assert checked_pose(s, BUILDS["tall"]) == build(s, BUILDS["tall"])
    assert checked_pose(s, BUILDS["tall"]) != build(s)


def test_build_reaches_every_page(monkeypatch, tmp_path):
    child = BUILDS["child"]
    for part in (("--poses",), ("--around", "akimbo")):
        asked = []

        def spy(p, s, sort=None, build=FLAT, asked=asked):
            asked.append(build)
            return frame(p, s, sort, build)

        monkeypatch.setattr(triptych, "frame", spy)
        cli(monkeypatch, *part, "--build", "child", "--out", tmp_path)
        assert asked and all(b == child for b in asked)
    saved = load_stance(tmp_path / "akimbo-stance.json")
    assert saved == posed("akimbo", child) != posed("akimbo")


def test_cast_has_a_row_for_each_build(monkeypatch, tmp_path):
    names = ("akimbo", "wave")
    labels = dict.fromkeys(names, "x")
    triptych.cast(tmp_path, names, labels, None)
    page = Image.open(tmp_path / "cast.png").convert("L")
    top, side = 60, 120
    tall, wide = (page.height - top) // len(BUILDS), (page.width - side) // len(names)
    boxes = {}
    for row, key in enumerate(BUILDS):
        for i, name in enumerate(names):
            x, y = side + wide * i, top + tall * row
            cell = page.crop((x, y, x + wide, y + tall)).point(
                lambda v: 255 * (v < 200)
            )
            boxes[key, name] = cell.getbbox()
    feet = {box[3] for box in boxes.values()}
    assert max(feet) - min(feet) <= 3
    head = {key: boxes[key, "akimbo"][1] for key in BUILDS}
    assert head["child"] > head["broad"] > head["tall"]


def test_cast_names_a_figure_that_cannot_stand(monkeypatch, tmp_path, capsys):
    def fails(name, size=FLAT):
        if size == BUILDS["child"]:
            raise ValueError("够不到")
        return posed(name, size)

    monkeypatch.setattr(triptych, "posed", fails)
    triptych.cast(tmp_path, ("akimbo",), {"akimbo": "x"}, None)
    assert "akimbo（child）：够不到" in capsys.readouterr().out
    assert (tmp_path / "cast.png").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ("--cast", "--build", "child"),
        ("--cast", "--flat"),
        ("--build", "tall", "--flat"),
        ("--cast", "--around", "akimbo"),
        ("--build", "giant"),
    ],
)
def test_build_options_that_do_not_fit_are_refused(monkeypatch, tmp_path, argv):
    with pytest.raises(SystemExit):
        cli(monkeypatch, *argv, "--out", tmp_path / "out")
    assert not (tmp_path / "out").exists()


# Tilt


def leaned(tilt, angle=20):
    s = posed("akimbo")
    s = shot(s, angle - s.depth.head)
    return replace(s, depth=replace(s.depth, tilt=tilt))


def axis_of(points):
    n = len(points)
    mx, my = (sum(q[k] for q in points) / n for k in (0, 1))
    xx = sum((x - mx) ** 2 for x, _ in points)
    yy = sum((y - my) ** 2 for _, y in points)
    xy = sum((x - mx) * (y - my) for x, y in points)
    return degrees(atan2(2 * xy, xx - yy) / 2) % 180


def test_the_outline_and_the_hair_tilt_with_the_head():
    outline, hair = {}, {}
    for tilt in (-18, 0, 18):
        s = leaned(tilt)
        p = build(s)
        x0, y0 = p.head
        strokes = figure(p, s)[1].strokes
        spots = [
            (q.x / S - x0, q.y / S - y0, q.pressure) for k in strokes for q in k.samples
        ]
        around = [(x, y) for x, y, w in spots if hypot(x, y) < 102 and w > 0.5]
        outline[tilt] = axis_of(around)
        cap = [(x, y) for x, y, w in spots if hypot(x, y) < 70 and w < 0.45]
        hair[tilt] = degrees(atan2(sum(x for x, _ in cap), -sum(y for _, y in cap)))
    way = cos(radians(20))
    for tilt in (-18, 18):
        assert hair[tilt] - hair[0] == pytest.approx(tilt * way, abs=12)
        turned = (outline[tilt] - outline[0] + 90) % 180 - 90
        assert 4 < turned * (1 if tilt > 0 else -1) < 26


def test_a_head_that_faces_picture_right_tilts_to_the_same_side():
    slope = {}
    for tilt in (-18, 0, 18):
        s = leaned(tilt, -45)
        x0, y0 = build(s).head
        across = along = 0.0
        for k in figure(build(s), s)[1].strokes:
            if max(q.pressure for q in k.samples) > 0.45:
                continue
            spots = [(q.x / S - x0, q.y / S - y0) for q in k.samples]
            if all(hypot(x, y) < 80 for x, y in spots):
                for (x, y), (u, v) in pairwise(spots):
                    twice = 2 * atan2(v - y, u - x)
                    along += cos(twice)
                    across += sin(twice)
        slope[tilt] = degrees(atan2(across, along)) / 2
    for tilt in (-18, 18):
        turned = (slope[tilt] - slope[0] + 90) % 180 - 90
        assert turned == pytest.approx(tilt * cos(radians(45)), abs=5)


def test_the_skeleton_head_tilts():
    pictures = [frame(build(s), s)[0].tobytes() for s in (leaned(0), leaned(18))]
    assert pictures[0] != pictures[1]


# A lifted foot


@pytest.mark.parametrize("size", BUILDS)
@pytest.mark.parametrize(("name", "i"), [("stride", 33), ("stride", 84), ("walk", 64)])
def test_the_sole_follows_the_heel_and_the_toe(name, i, size):
    s, mask, recording = drawn(name, i, size)
    side = max(("left", "right"), key=lambda k: s.depth.lift[k == "right"])
    foot = checked_pose(s, BUILDS[size]).side(side)
    (x0, y0), (x1, y1) = foot.heel, foot.toe
    assert min(GROUND - y0, GROUND - y1) > 4
    rows = []
    for k in range(2, 9):
        x = x0 + (x1 - x0) * k / 10
        y = y0 + (y1 - y0) * k / 10
        column = mask.crop((int(x * S), 0, int(x * S) + 1, mask.height))
        rows.append(column.getbbox()[3] / S - y)
    assert max(map(abs, rows)) < 14
    rest = checked_pose(s, BUILDS[size]).side("left" if side == "right" else "right")
    (u0, _), (u1, _) = rest.heel, rest.toe
    below = [
        (x, y)
        for x, y in ink(recording)
        if min(x0, x1) < x < max(x0, x1)
        and not min(u0, u1) - 12 < x < max(u0, u1) + 12
        and y > y0 + (y1 - y0) * (x - x0) / (x1 - x0) + 14
    ]
    assert not below


# The order of the arms


def palm_shown(s, recording, side, size):
    p = build(s, size)
    this = p.side(side)
    other = p.side("left" if side == "right" else "right")
    ahead = forward(p.left)
    rests = grip(this, other)
    palm = hand(this, ahead, rests)[0]
    heavy = [
        (q.x / S, q.y / S)
        for k in recording.strokes
        for q in k.samples
        if q.pressure > 0.4
    ]
    return sum(any(dist(q, n) < 5 for n in heavy) for q in palm) / len(palm)


def test_the_hand_stays_before_the_face_at_the_brow():
    for i in range(40, 93, 2):
        s, _, recording = drawn("touch", i)
        assert palm_shown(s, recording, "left", FLAT) > 0.6, i


def test_a_hand_laid_on_the_other_arm_is_on_top():
    for i in range(28, 57, 2):
        s, _, recording = drawn("fold", i)
        assert palm_shown(s, recording, "left", FLAT) > 0.6, i


def test_every_frame_is_drawn_in_the_same_way(monkeypatch):
    asked = []

    def spy(p, s, **options):
        asked.append(options)
        return figure(p, s, **options)

    monkeypatch.setattr(formless.figure, "figure", spy)
    pencil(played("touch", "child")[0], BUILDS["child"])
    assert asked == [{"build": BUILDS["child"], "sort": True}]


# The side view


@pytest.mark.parametrize("size", BUILDS)
@pytest.mark.parametrize("i", [0, 28, 34, 57])
def test_the_body_keeps_its_depth_from_the_side(i, size):
    s, mask, _ = drawn("walk", i, size)
    p, sizes = build(s, BUILDS[size]), BUILDS[size]
    by = sizes.pelvis / FLAT.pelvis
    (x0, y0), (x1, y1) = p.waist, p.pelvis
    assert width(mask, x0, y0) > 50 * by
    for k in (0.4, 0.8, 1.2):
        x, y = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
        assert width(mask, x, y) > 62 * by, k


def test_the_chest_is_not_pinched_under_a_raised_arm():
    for yaw in range(225, 320, 15):
        s = shot(posed("wave_side"), yaw)
        p = build(s)
        mask = figure(p, s)[0]
        x0, y0 = between(p.left.shoulder, p.right.shoulder, 0.5)
        x1, y1 = p.waist
        for k in (0.2, 0.35, 0.5):
            x, y = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
            assert width(mask, x, y) > 72, (yaw, k)


def test_the_skirt_has_no_step_at_the_hip_from_the_side():
    s, mask, _ = drawn("walk", 0)
    p = build(s)
    (x, y0), (_, y1) = p.waist, p.pelvis
    back = [run_at(mask, x, y)[1] for y in range(int(y0) + 8, int(y1) + 90, 4)]
    steps = [b - a for a, b in pairwise(back)]
    assert max(map(abs, steps)) < 6


def test_the_belt_is_no_steeper_than_the_pelvis():
    for yaw in (0, 40, 120, 150):
        for i in (28, 57):
            s, _, recording = drawn("walk", i, yaw=yaw)
            p, joints = build(s), solve(s)
            a, b = joints["left.hip"], joints["right.hip"]
            roll = abs(b[1] - a[1]) / hypot(b[0] - a[0], b[2] - a[2])
            x, y = p.waist
            slopes = []
            for k in recording.strokes:
                q = [(v.x / S, v.y / S) for v in k.samples]
                if all(abs(u - x) < 60 and abs(v - y) < 22 for u, v in q):
                    run = q[-1][0] - q[0][0]
                    if abs(run) > 22 and all(v.pressure < 0.75 for v in k.samples):
                        slopes.append(abs(q[-1][1] - q[0][1]) / abs(run))
            assert all(v < roll + tan(radians(9)) for v in slopes), (yaw, i, slopes)


# One axis for a movement


@pytest.mark.parametrize("yaw", [40, 150, 270])
@pytest.mark.parametrize("size", ["standard", "child"])
def test_planted_feet_do_not_slide_under_one_axis(yaw, size):
    sizes, stances = BUILDS[size], played("walk", size)
    before = [solve(s, sizes) for s in stances]
    about = axis(before)
    still = moved = 0
    turns = {
        "one": [solve(shot(s, yaw, sizes, about=about), sizes) for s in stances],
        "own": [solve(shot(s, yaw, sizes), sizes) for s in stances],
    }
    slide = dict.fromkeys(turns, 0)
    for i in range(1, len(stances)):
        for k in ("left.heel", "left.toe", "right.heel", "right.toe"):
            if before[i][k][1] < 1 and dist(before[i - 1][k], before[i][k]) < 0.05:
                still += 1
                for way, row in turns.items():
                    slide[way] = max(slide[way], dist(row[i - 1][k], row[i][k]))
            else:
                moved += 1
    assert still > 100 and moved > 20
    assert slide["one"] <= 0.5 < slide["own"]


def test_the_axis_stays_where_it_is():
    s = played("walk")[40]
    before, after = solve(s), solve(shot(s, 70, about=(430, 25)))
    a = radians(70)
    for k, (x, y, z) in before.items():
        x, z = x - 430, z - 25
        want = (430 + x * cos(a) - z * sin(a), y, 25 + x * sin(a) + z * cos(a))
        assert after[k] == pytest.approx(want, abs=0.01), k


def test_no_axis_is_the_middle_of_the_figure():
    s = posed("akimbo")
    centre = {yaw: solve(shot(s, yaw))["pelvis"][0] for yaw in (0, 90, 180)}
    far = {yaw: solve(shot(s, yaw, about=(0, 0)))["pelvis"][0] for yaw in (0, 90, 180)}
    assert max(centre.values()) - min(centre.values()) < 60
    assert max(far.values()) - min(far.values()) > 300


@pytest.mark.parametrize("about", [(inf, 0), (0, float("nan"))])
def test_an_axis_that_is_no_place_is_refused(about):
    with pytest.raises(ValueError, match="about"):
        shot(posed("akimbo"), 10, about=about)


def test_yaw_turns_the_pencil_and_not_the_five_views(monkeypatch, tmp_path):
    seen = []

    def blank(s, build):
        seen.append(s)
        return Image.new("RGB", (500, 730), "white")

    class Pool:
        def __init__(self, *_, **__): ...
        def __enter__(self):
            return self

        def __exit__(self, *_): ...

        map = staticmethod(map)

    monkeypatch.setattr(motion, "OUT", tmp_path)
    monkeypatch.setattr(motion, "pencil", blank)
    monkeypatch.setattr(motion, "ProcessPoolExecutor", Pool)
    monkeypatch.setitem(MOVES, "nod", MOVES["walk"])
    motion.main(["nod"])
    plain = list(seen)
    seen.clear()
    motion.main(["nod", "--yaw", "150"])
    about = axis([solve(s) for s in plain])
    assert seen == [shot(s, 150, about=about) for s in plain]
    for end in ("-views.gif", "-frames.json"):
        one, two = (tmp_path / f"nod{k}{end}" for k in ("", "-yaw150"))
        assert one.read_bytes() == two.read_bytes()


# Files and the pencil


def test_a_stance_file_keeps_every_part_of_the_depth(tmp_path):
    frames = [*played("stride"), *map(posed, POSES)]
    s = max(frames, key=lambda q: q.depth.lift[0])
    s = replace(s, depth=replace(s.depth, tilt=7.5, hip_z=12.25))
    assert s.depth.lift[0] and s.depth.droop[0]
    path = tmp_path / "s.json"
    path.write_text(json.dumps(asdict(s)))
    assert load_stance(path) == s
    data = asdict(s)
    data["depth"]["tail"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="depth"):
        load_stance(path)


def test_a_message_of_the_library_does_not_enter_the_picture(capfd):
    def line(backwards):
        times = [0.005 * (k if not backwards else 20 - k) for k in range(21)]
        points = tuple(
            Sample(20 + 5 * k, 40 + 3 * sin(k), 0.8, t) for k, t in enumerate(times)
        )
        return object.__new__(Stroke), points

    stroke, points = line(True)
    object.__setattr__(stroke, "samples", points)
    picture = render(Recording((160, 80), (stroke,), 4, 1))
    assert picture.size == (160, 80)
    dark = picture.convert("L").point(lambda v: 255 * (v < 200)).getbbox()
    assert dark and 10 < dark[0] < 30 and 30 < dark[1] < 45
    assert "backwards" not in capfd.readouterr().out


def test_hair_left_out_of_a_gap_leaves_no_line():
    s = shot(posed("akimbo_tilt"), 7)
    p = build(s)
    # The hair of an upright head falls into the gap between the arm and the body.
    upright = replace(s, depth=replace(s.depth, tilt=0))
    mask, recording = figure(p, upright)
    near = mask.filter(ImageFilter.MaxFilter(9)).load()
    for stroke in recording.strokes:
        assert sum(not near[int(q.x), int(q.y)] for q in stroke.samples) < 3


def test_the_jaw_leaves_no_dash_beside_the_hair():
    for name, i in (("mull", 15), ("touch", 0), ("fold", 30)):
        s, _, recording = drawn(name, i, yaw=150)
        x0, y0 = build(s).head
        for k in recording.strokes:
            spots = [(q.x / S - x0, q.y / S - y0) for q in k.samples]
            beside = all(30 < abs(x) < 75 and 25 < y < 75 for x, y in spots)
            dash = len(spots) < 11 and max(q.pressure for q in k.samples) > 0.6
            assert not (beside and dash), (name, i, spots)


def test_a_hand_at_the_face_is_behind_the_head_from_behind():
    s, _, recording = drawn("mull", 60, yaw=150)
    x0, y0 = build(s).head
    cap = [x - x0 for x, y in ink(recording) if 10 < y - y0 < 50]
    assert sum(0 <= x < 15 for x in cap) > 0.6 * sum(-30 <= x < -15 for x in cap)


def test_the_mirror_image_keeps_the_tilt_and_the_lifted_foot():
    for s in (shot(posed("akimbo_tilt"), 20), played("stride")[33]):
        p = build(s)
        twin = formless.figure.mirrored(p, s)
        one, two = (figure(*pair, sort=True)[0] for pair in ((p, s), twin))
        assert one.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes() == two.tobytes()


def low_hand(sizes, flat=False):
    """Squat and let one arm hang until the hand, or the flat hand, is at the ground."""
    squat = posed("laces", sizes)
    if flat:
        squat = replace(
            squat,
            spine=tuple(a - 35 for a in squat.spine),
            arms=((90, 90, 90), squat.arms[1]),
            depth=replace(squat.depth, arms=((0, 0, 0), (0, 0, 0))),
        )
    found = []
    for upper, fore in product(range(-90, 91, 5), range(-40, 41, 5)):
        arms = squat.arms[0], (upper, fore, 90 if flat else fore)
        leans = squat.depth.arms[0], (0, 0, 0)
        s = replace(squat, arms=arms, depth=replace(squat.depth, arms=leans))
        height = solve(s, sizes)["right.hand"][1]
        if 0 <= height < (6 if flat else 12):
            found.append((height, upper, fore, s))
    return min(found, key=lambda each: each[:3])[3]


@pytest.mark.parametrize("name", BUILDS)
@pytest.mark.parametrize("pose", ["laces", "low", "flat"])
def test_a_drawn_hand_does_not_go_into_the_ground(pose, name):
    sizes = BUILDS[name]
    s = posed(pose, sizes) if pose == "laces" else low_hand(sizes, pose == "flat")
    for yaw in range(0, 360, 45):
        seen = shot(s, yaw, sizes)
        hands = [solve(seen, sizes)[f"{side}.hand"][1] for side in ("left", "right")]
        assert min(hands) >= 0
        mask, drawing = figure(build(seen, sizes), seen, build=sizes)
        assert mask.getbbox()[3] / S <= GROUND + 2, yaw
        lowest = max(q.y for k in drawing.strokes for q in k.samples) / S
        assert lowest <= GROUND + 2, yaw


def arm_gaps(s, sizes, near_by):
    """The longest gap in the line of each visible piece of edge, in steps of 4."""
    p = build(s, sizes)
    mask, drawing = figure(p, s, sort=True, build=sizes)
    inked = Image.new("L", mask.size, 0)
    pen = ImageDraw.Draw(inked)
    for x, y in ink(drawing):
        x, y, r = x * S, y * S, near_by * S
        pen.ellipse([x - r, y - r, x + r, y + r], fill=255)
    pixels, near = mask.load(), inked.load()

    def filled(x, y):
        x, y = int(x * S), int(y * S)
        return 0 <= x < mask.width and 0 <= y < mask.height and pixels[x, y] > 0

    thick = sizes.limb
    for side in ("left", "right"):
        bones = scaled(p.side(side), 1 / thick)
        for part in arm(bones, bones.shoulder, forward(p.left))[0][:2]:
            points = resample([(x * thick, y * thick) for x, y in part], 4.0, True)
            lines = []
            for i, (x, y) in enumerate(points):
                a, b = points[i - 1], points[(i + 1) % len(points)]
                dx, dy = unit(a, b)
                # The figure is on one side only: this is an edge that nothing covers.
                edge = filled(x + 4 * dy, y - 4 * dx) != filled(x - 4 * dy, y + 4 * dx)
                lines.append(near[int(x * S), int(y * S)] > 0 if edge else None)
            start = lines.index(None) if None in lines else 0
            for edge, piece in groupby(
                lines[start:] + lines[:start], lambda q: q is None
            ):
                if not edge:
                    gaps = [len(list(q)) for drawn, q in groupby(piece) if not drawn]
                    yield side, max(gaps, default=0)


@pytest.mark.parametrize("name", BUILDS)
@pytest.mark.parametrize("pose", POSES)
def test_an_arm_in_the_silhouette_has_its_lines(pose, name):
    sizes = BUILDS[name]
    s = posed(pose, sizes)
    for yaw in range(0, 360, 15):
        for side, gap in arm_gaps(shot(s, yaw, sizes), sizes, near_by=6):
            assert gap <= 4, (yaw, side, gap)


@pytest.mark.parametrize("name", BUILDS)
def test_a_hand_held_out_does_not_hang_in_the_air(name):
    """No other line is near these arms, so a short gap counts too."""
    sizes = BUILDS[name]
    s = posed("arms_out", sizes)
    for yaw in range(0, 360, 15):
        for side, gap in arm_gaps(shot(s, yaw, sizes), sizes, near_by=4):
            assert gap <= 2, (yaw, side, gap)


@pytest.mark.parametrize("name", BUILDS)
@pytest.mark.parametrize("pose", POSES)
def test_the_default_axis_is_the_centre_passed_by_hand(pose, name):
    sizes = BUILDS[name]
    s = posed(pose, sizes)
    centre = pivot(solve(s, sizes))
    for yaw in (-120, 37, 90, 180):
        default = solve(shot(s, yaw, sizes), sizes)
        given = solve(shot(s, yaw, sizes, about=centre), sizes)
        a = radians(yaw)
        for joint, (x, y, z) in solve(s, sizes).items():
            assert default[joint] == pytest.approx(given[joint], abs=1e-9)
            x, z = x - centre[0], z - centre[1]
            turned = (
                centre[0] + x * cos(a) - z * sin(a),
                y,
                centre[1] + x * sin(a) + z * cos(a),
            )
            assert default[joint] == pytest.approx(turned, abs=1e-6)
