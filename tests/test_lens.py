"""The camera goes around a figure that was posed once."""

import re
from dataclasses import replace
from itertools import combinations, pairwise
from math import cos, dist, hypot, radians, sin
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from formless import lens
from formless.anatomy import arm, forward, grip
from formless.figure import SIZE, S, figure, gust, mirrored
from formless.intent import stand
from formless.lens import shot
from formless.mannequin import solve
from formless.pose import between
from formless.poses import POSES
from formless.space import INTENTS, TURNED
from formless.stances import build
from formless.standing import checked_pose

FIGURES = TURNED | {name: stand(intent) for name, intent in POSES.items()}
YAWS = (-180, -135, -90, -61.5, -45, -7, 0, 7, 33, 45, 90, 135, 180)
FOLDED = FIGURES["late"]
SIDES = ("left", "right")


def facing(stance, angle):
    """The shot in which the shoulders are turned by this angle."""
    return shot(stance, angle - stance.depth.turn[1])


def looking(stance, angle):
    """The shot in which the head is turned by this angle."""
    return shot(stance, angle - stance.depth.head)


def draw(stance):
    return figure(build(stance), stance)


def dots(recording):
    return [(q.x / S, q.y / S) for stroke in recording.strokes for q in stroke.samples]


def area(*polygons, grow=0):
    image = Image.new("L", SIZE, 0)
    pen = ImageDraw.Draw(image)
    for polygon in polygons:
        pen.polygon(polygon, 255)
    if grow:
        kind = ImageFilter.MaxFilter if grow > 0 else ImageFilter.MinFilter
        image = image.filter(kind(2 * abs(grow) + 1))
    return image


# shot


@pytest.mark.parametrize("name", FIGURES)
def test_a_shot_from_the_front_is_the_same_figure(name):
    s = FIGURES[name]
    assert solve(shot(s, 0)) == solve(s)
    again = solve(shot(s, 360))
    assert max(dist(again[k], q) for k, q in solve(s).items()) < 0.01


@pytest.mark.parametrize("yaw", YAWS)
@pytest.mark.parametrize("name", FIGURES)
def test_a_shot_is_a_rigid_turn_to_picture_right(name, yaw):
    before, after = solve(FIGURES[name]), solve(shot(FIGURES[name], yaw))
    assert before.keys() == after.keys()
    c, s = cos(radians(yaw)), sin(radians(yaw))
    for a, b in combinations(before, 2):
        assert dist(after[a], after[b]) == pytest.approx(
            dist(before[a], before[b]), abs=0.01
        )
        x, y, z = (q - p for p, q in zip(before[a], before[b], strict=True))
        seen = [q - p for p, q in zip(after[a], after[b], strict=True)]
        assert seen == pytest.approx([x * c - z * s, y, x * s + z * c], abs=0.01)
    assert all(after[k][1] == pytest.approx(before[k][1], abs=0.01) for k in before)


def test_a_camera_at_the_right_is_nearer_to_the_right_of_the_picture():
    s = FIGURES["akimbo"]
    before, after = solve(s), solve(shot(s, 40))
    assert before["right.elbow"][0] > before["left.elbow"][0]
    gain = {k: after[k][2] - before[k][2] for k in before}
    assert gain["right.elbow"] > gain["left.elbow"] + 100


def test_shots_add_up():
    for s in FIGURES.values():
        once, twice = solve(shot(s, 130)), solve(shot(shot(s, 70), 60))
        assert max(dist(once[k], twice[k]) for k in once) < 0.01


def test_the_figure_is_posed_once(monkeypatch):
    def fail(*_, **__):
        raise AssertionError("a shot must not pose the figure again")

    for name in ("arrange", "pose", "stand", "settle"):
        monkeypatch.setattr(f"formless.intent.{name}", fail)
    shot(FOLDED, 75)


def test_a_shot_keeps_the_wind():
    for s in FIGURES.values():
        assert {gust(shot(s, yaw)) for yaw in YAWS} == {gust(s)}


def test_a_shot_reads_the_build():
    long = replace(lens.FLAT, arm=(200, 190, 62))
    seen = solve(shot(FOLDED, 50, long), long)
    before = solve(FOLDED, long)
    for a, b in combinations(before, 2):
        assert dist(seen[a], seen[b]) == pytest.approx(dist(before[a], before[b]))


@pytest.mark.parametrize("yaw", [float("nan"), float("inf")])
def test_a_yaw_that_is_not_an_angle_is_refused(yaw):
    with pytest.raises(ValueError, match="yaw"):
        shot(FOLDED, yaw)


# Every camera draws


@pytest.mark.parametrize("name", FIGURES)
def test_every_camera_draws_the_whole_figure(name):
    for yaw in YAWS:
        s = shot(FIGURES[name], yaw)
        mask, recording = figure(checked_pose(s), s)
        x0, y0, x1, y1 = mask.getbbox()
        assert 2 < x0 < x1 < mask.width - 2 and y0 > 2, yaw
        assert abs(y1 - 2 * 1319) <= 2, yaw
        near = mask.filter(ImageFilter.MaxFilter(9)).load()
        samples = [q for stroke in recording.strokes for q in stroke.samples]
        outside = [q for q in samples if not near[int(q.x), int(q.y)]]
        assert len(outside) < 3, yaw
        assert sum(q.y > 2 * 1250 for q in outside) < 2, yaw


def test_a_small_step_of_the_camera_makes_a_small_change():
    """No view has an outline of its own."""
    for name in ("akimbo", "wind"):
        turn = FIGURES[name].depth.turn[0]
        for angle in (-180, -90, -40, 0, 40, 56, 90):
            a, b = (
                draw(shot(FIGURES[name], angle - turn + d))[0].resize((500, 730))
                for d in (-1, 1)
            )
            both = sum(v > 0 for v in ImageChops.darker(a, b).tobytes())
            either = sum(v > 0 for v in ImageChops.lighter(a, b).tobytes())
            assert both > 0.88 * either, (name, angle)


def test_the_mirror_image_is_drawn_as_a_mirror_image():
    s = shot(FIGURES["wind"], 20)
    p = build(s)
    q, t = mirrored(p, s)
    joints, flipped = solve(s), solve(t)
    other = {"left": "right", "right": "left"}
    for name, (x, y, z) in joints.items():
        side, _, joint = name.rpartition(".")
        twin = f"{other[side]}.{joint}" if side else name
        assert flipped[twin] == pytest.approx((1000 - x, y, z), abs=1e-6)
    assert build(t).head == pytest.approx(q.head)
    one, two = figure(p, s)[0], figure(q, t)[0]
    assert one.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes() == two.tobytes()


# Behind


def skin_of_the_head(stance):
    """How much of the middle of the head has no hair line near it."""
    p = build(stance)
    box = [(dx, dy) for dx in range(-36, 37, 6) for dy in range(-48, 49, 6)]
    ink = dots(draw(stance)[1])
    near = [(x - p.head[0], y - p.head[1]) for x, y in ink]
    near = [(x, y) for x, y in near if abs(x) < 50 and abs(y) < 62]
    bare = [q for q in box if not any(dist(q, n) < 9 for n in near)]
    return len(bare) / len(box)


@pytest.mark.parametrize("name", [n for n in FIGURES if n != "laces"])
def test_the_back_of_the_head_is_hair_and_the_front_is_a_face(name):
    stance = FIGURES[name]
    arms = ((0, 5, 5), (0, -5, -5))
    bare = replace(
        stance, arms=arms, depth=replace(stance.depth, arms=((0, 0, 0),) * 2)
    )
    assert skin_of_the_head(looking(bare, 0)) > 0.35
    for angle in (160, 180, -160):
        assert skin_of_the_head(looking(bare, angle)) < 0.06, angle


def test_the_nose_shows_from_the_side_only():
    def nose(angle):
        s = looking(FIGURES["akimbo"], angle)
        p = build(s)
        top = int(2 * (p.head[1] + 12))
        box = draw(s)[0].crop((0, top, 2000, top + 24)).getbbox()
        ahead = 2 * p.head[0] - box[0] if angle > 0 else box[2] - 2 * p.head[0]
        return ahead / 2

    assert nose(90) == pytest.approx(nose(-90), abs=1.5)
    assert nose(90) > 74
    assert max(nose(a) for a in (1, 179, -179)) < 72


def test_long_hair_covers_the_back_but_not_the_chest():
    def inked(angle):
        s = facing(FIGURES["akimbo"], angle)
        p = build(s)
        x, y = p.shoulders
        return sum(
            abs(a - x) < 25 and y + 45 < b < y + 100 for a, b in dots(draw(s)[1])
        )

    assert inked(0) == 0
    assert inked(180) > 100


# What is in front


def limbs(stance):
    p = build(stance)
    ahead = forward(p.left)
    return {
        "left": arm(p.left, p.left.shoulder, ahead, grip(p.left, p.right))[0],
        "right": arm(p.right, p.right.shoulder, ahead, grip(p.right, p.left))[0],
    }


def ink_along(stance, outline, where):
    """The share of an outline that is drawn, inside an area."""
    ink = dots(draw(stance)[1])
    spots = [q for q in outline if where.getpixel((int(q[0]), int(q[1])))]
    assert len(spots) >= 5
    drawn = [any(hypot(a - x, b - y) < 4 for a, b in ink) for x, y in spots]
    return sum(drawn) / len(drawn)


def chest(stance):
    """The middle of the chest, clear of the hair and of the edges of the body."""
    p = build(stance)
    (x, y), (_, low) = p.shoulders, p.waist
    return area([(x - 45, y + 20), (x + 45, y + 20), (x + 45, low), (x - 45, low)])


def test_the_body_hides_folded_arms_from_behind():
    front, back = facing(FOLDED, 0), facing(FOLDED, 180)
    points = solve(back)
    for side in SIDES:
        assert points[f"{side}.wrist"][2] < points["chest"][2]
    ink = dots(draw(back)[1])
    p = build(back)
    beside_hair = [
        (a, b)
        for a, b in ink
        if 48 < abs(a - p.shoulders[0]) < 60
        and p.shoulders[1] + 60 < b < p.waist[1] - 60
    ]
    assert len(beside_hair) < 12
    shapes = limbs(front)
    nearer = max(
        SIDES,
        key=lambda k: sum(solve(front)[f"{k}.{j}"][2] for j in ("elbow", "wrist")),
    )
    assert ink_along(front, shapes[nearer][1], chest(front)) > 0.9


@pytest.mark.parametrize("angle", [-30, -15, 0, 15, 100, -100])
def test_the_nearer_forearm_hides_the_other(angle):
    s = facing(FOLDED, angle)
    points, shapes = solve(s), limbs(s)
    shared = ImageChops.darker(
        area(shapes["left"][1], grow=-4), area(shapes["right"][1], grow=1)
    )
    box = shared.getbbox()
    assert box
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    def z(side):
        a, b = points[f"{side}.elbow"], points[f"{side}.wrist"]
        run, rise = b[0] - a[0], b[1] - a[1]
        t = ((x - a[0]) * run + (1319 - y - a[1]) * rise) / (run**2 + rise**2)
        return a[2] + (b[2] - a[2]) * min(1, max(0, t))

    near, far = sorted(SIDES, key=z, reverse=True)
    assert z(near) - z(far) > 5
    hands = area(
        shapes[near][2], shapes[far][2], shapes[near][0], shapes[far][0], grow=5
    )
    inside = ImageChops.subtract(area(shapes[near][1], grow=-5), hands)
    spots = [q for q in shapes[far][1] if inside.getpixel((int(q[0]), int(q[1])))]
    ink = dots(draw(s)[1])
    assert not any(hypot(a - x, b - y) < 3 for x, y in spots for a, b in ink)


def test_hands_behind_the_back_show_from_behind_only():
    """The hatching of the skirt runs over a hand that the body hides."""
    seen = {}
    for angle in (0, 180):
        view = facing(FIGURES["looking"], angle)
        p = build(view)
        assert (solve(view)["left.hand"][2] > solve(view)["pelvis"][2]) == (
            angle == 180
        )
        palm = area(limbs(view)["left"][2], grow=-5)
        x, y = p.left.hand
        ink = [q for q in dots(draw(view)[1]) if hypot(q[0] - x, q[1] - y) < 40]
        seen[angle] = sum(palm.getpixel((int(a), int(b))) > 0 for a, b in ink)
    assert seen[0] > 2 * seen[180]


@pytest.mark.parametrize("name", ["wind", "waiting", "late"])
def test_the_nearer_shin_hides_the_other(name):
    from formless.anatomy import limb

    checked = 0
    for yaw in range(0, 360, 15):
        s = shot(FIGURES[name], yaw)
        p, points = build(s), solve(s)
        thin = {
            k: limb(p.side(k).knee, p.side(k).ankle, [4] * 7, [4] * 7, 1) for k in SIDES
        }
        box = ImageChops.darker(area(thin["left"]), area(thin["right"])).getbbox()
        if not box or box[3] - box[1] < 40:
            continue
        q = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]

        def z(side, q=q, points=points):
            a, b = points[f"{side}.knee"], points[f"{side}.ankle"]
            return a[2] + (b[2] - a[2]) * (1319 - q[1] - a[1]) / (b[1] - a[1])

        near = max(SIDES, key=z)
        middle = area(thin[near])
        band = [
            (a, b)
            for a, b in dots(draw(s)[1])
            if abs(b - q[1]) < 15 and middle.getpixel((int(a), int(b)))
        ]
        assert not band, yaw
        checked += 1
    assert checked


def test_a_bowed_head_is_behind_the_shoulders_from_behind():
    s = facing(FIGURES["laces"], 180)
    points = solve(s)
    assert points["head"][2] < points["chest"][2] - 60
    p = build(s)
    ink = dots(draw(s)[1])
    low = [
        (x, y)
        for x, y in ink
        if abs(x - p.shoulders[0]) < 30 and p.shoulders[1] + 10 < y < p.waist[1] - 15
    ]
    assert len(low) < 25


def test_the_forearm_gets_shorter_with_the_camera():
    full = lens.FLAT.arm[1]
    seen = []
    for yaw in range(0, 360, 15):
        p = build(shot(FIGURES["wind"], yaw))
        seen.append(dist(p.left.elbow, p.left.wrist))
    assert max(seen) > 0.95 * full
    assert min(seen) < 0.8 * full


def test_folded_arms_from_the_side_leave_no_twisted_body():
    """The shoulders pass the side view before or after the hips."""
    for angle in (86, 90, 94, 98, -86, -94):
        s = facing(FOLDED, angle)
        p = build(s)
        mask = draw(s)[0]
        y = int(p.waist[1] + p.shoulders[1])
        row = mask.crop((0, y - 8, 2000, y + 8))
        box = row.crop((int(2 * p.waist[0]) - 130, 0, int(2 * p.waist[0]) + 130, 16))
        wide = min(
            sum(v > 0 for v in box.crop((0, k, 260, k + 1)).tobytes())
            for k in range(16)
        )
        assert wide > 110, angle


def test_an_arm_behind_a_thigh_is_behind_the_skirt_on_it():
    s = shot(FIGURES["laces"], 90)
    p, points = build(s), solve(s)
    assert points["right.knee"][2] > points["right.wrist"][2]
    fore = area(limbs(s)["right"][1], grow=-3)
    # The skirt hangs from the waist to the hem. Look at the forearm just above it.
    y = p.right.wrist[1]
    ink = [(a, b) for a, b in dots(draw(s)[1]) if y - 60 < b < y - 25]
    assert sum(fore.getpixel((int(a), int(b))) > 0 for a, b in ink) > 8


def test_a_bent_knee_is_closed():
    s = shot(FIGURES["laces"], 45)
    x, y = build(s).right.knee
    ink = dots(draw(s)[1])
    for angle in (150, 180, 210):
        a, b = x + 25 * cos(radians(angle)), y + 25 * sin(radians(angle))
        assert any(hypot(a - m, b - n) < 5 for m, n in ink), angle


def test_hair_does_not_fill_the_gap_under_an_arm():
    s = shot(FIGURES["akimbo"], 315)
    mask = draw(s)[0]
    p = build(s)
    for side in (p.left, p.right):
        joints = (side.shoulder, side.elbow, side.wrist)
        x, y = (sum(q[k] for q in joints) / 3 for k in (0, 1))
        assert not mask.getpixel((round(2 * x), round(2 * y)))


def test_a_foot_that_points_at_the_camera_has_its_width():
    stance = FIGURES["akimbo"]
    for angle, low, high in ((90, 44, 60), (-90, 44, 60), (0, 120, 240)):
        s = shot(stance, stance.depth.feet[0] - angle)
        assert s.depth.feet[0] == pytest.approx(angle)
        foot = build(s).left
        x = round(2 * foot.ankle[0])
        row = draw(s)[0].crop((x - 400, 2 * 1319 - 28, x + 400, 2 * 1319 - 27))
        line = row.tobytes()
        a = b = 400
        while line[a - 1]:
            a -= 1
        while line[b + 1]:
            b += 1
        assert low < (b - a) / 2 < high, angle


def test_hair_grows_inside_the_outline_of_the_head():
    for angle in (0, 30, 150, 180):
        s = looking(FOLDED, angle)
        p = build(s)
        y = int(2 * (p.head[1] - 60))
        x0, _, x1, _ = draw(s)[0].crop((0, y, 2000, y + 2)).getbbox()
        assert (x1 - x0) / 2 < 130, angle
        assert abs((x0 + x1) / 2 - 2 * p.head[0]) < 45, angle


@pytest.mark.parametrize("angle", [80, 92, -80, -92])
def test_hair_stays_along_the_back_of_a_side_view(monkeypatch, angle):
    from formless import figure as drawing

    s, paths, tress = facing(FOLDED, angle), [], drawing.tress

    def spy(*args):
        paths.append(tress(*args))
        return paths[-1]

    monkeypatch.setattr(drawing, "tress", spy)
    draw(s)
    p = build(s)
    back = p.shoulders[0] if angle > 0 else 1000 - p.shoulders[0]
    assert all(path[-1][0] > back for path in paths)


def test_the_wind_blows_from_the_face_to_the_back():
    def reach(angle):
        s = shot(FIGURES["wind"], angle - FIGURES["wind"].depth.turn[0])
        p = build(s)
        top, low = int(2 * p.neck[1]), int(2 * p.waist[1])
        box = draw(s)[0].crop((0, top, 2000, low)).getbbox()
        return 2 * p.head[0] - box[0], box[2] - 2 * p.head[0]

    left, right = reach(90)
    assert right > left + 100
    left, right = reach(-90)
    assert left > right + 100


def test_the_shoulder_has_a_line_against_the_hair():
    s = shot(FOLDED, 90)
    ink = heavy(s)
    joint = build(s).right.shoulder
    cap = [q for q in limbs(s)["right"][0] if dist(q, joint) < 34]
    drawn = [any(dist(q, n) < 4 for n in ink) for q in cap]
    assert sum(drawn) > 0.8 * len(drawn)


def heavy(stance):
    """The lines of the outlines, without hatching and strands."""
    strokes = draw(stance)[1].strokes
    return [
        (q.x / S, q.y / S) for k in strokes for q in k.samples if q.pressure > 0.465
    ]


def test_the_light_comes_from_picture_left_for_both_views():
    for yaw in (0, 180):
        s = shot(FIGURES["akimbo"], yaw)
        samples = [q for k in draw(s)[1].strokes for q in k.samples]
        for side in (build(s).left, build(s).right):
            (x0, y0), (x1, y1) = side.knee, side.ankle
            press = {True: [], False: []}
            for q in samples:
                off = q.x / S - x0 - (x1 - x0) * (q.y / S - y0) / (y1 - y0)
                if y0 + 20 < q.y / S < y1 - 30 and abs(off) < 38:
                    press[off > 0].append(q.pressure)
            light, dark = (sum(press[k]) / len(press[k]) for k in (False, True))
            assert dark > light, yaw


def test_the_hatching_keeps_its_slope():
    for yaw in (0, 180):
        s = shot(FIGURES["akimbo"], yaw)
        p = build(s)
        top, low = p.pelvis[1] + 30, p.left.knee[1] - 60
        ways = [
            (b.x - a.x) * (b.y - a.y) < 0
            for k in draw(s)[1].strokes
            for a, b in pairwise(k.samples)
            if top < a.y / S < low and abs(b.x - a.x) > 2
        ]
        assert sum(ways) > 0.9 * len(ways), yaw


@pytest.mark.parametrize("yaw", [60, 240])
def test_a_body_twisted_past_the_side_view_keeps_its_width(yaw):
    s = shot(FIGURES["akimbo"], yaw)
    a, b = s.depth.turn
    assert cos(radians(a)) * cos(radians(b)) < 0
    p = build(s)
    mask = draw(s)[0]
    for k in range(50, 98, 4):
        x, y = (int(2 * (m + (n - m) * k / 100)) for m, n in zip(p.shoulders, p.waist))
        row = mask.crop((x - 120, y, x + 120, y + 1)).tobytes()
        assert sum(v > 0 for v in row) > 130, k


def test_the_skirt_from_behind_is_one_piece():
    s = facing(FIGURES["akimbo"], 180)
    p = build(s)
    ink = dots(draw(s)[1])
    for k in (0.2, 0.35, 0.5):
        y = p.pelvis[1] + (p.left.knee[1] - 60 - p.pelvis[1]) * k
        xs = sorted(a for a, b in ink if abs(b - y) < 4 and abs(a - p.pelvis[0]) < 110)
        assert xs[-1] - xs[0] > 180
        assert max(b - a for a, b in pairwise(xs)) < 25


@pytest.mark.parametrize("name", ["late", "wind"])
def test_hair_covers_the_head_down_to_the_nape(name):
    stance = replace(FIGURES[name], arms=((0, 5, 5), (0, -5, -5)))
    s = looking(
        replace(stance, depth=replace(stance.depth, arms=((0, 0, 0),) * 2)), 145
    )
    p = build(s)
    mask, recording = draw(s)
    ink = [(x - p.head[0], y - p.head[1]) for x, y in dots(recording)]
    spots = [
        (x, y)
        for x in range(-54, 55, 6)
        for y in range(-40, 73, 6)
        if mask.getpixel((int(2 * (x + p.head[0])), int(2 * (y + p.head[1]))))
    ]
    bare = [q for q in spots if not any(dist(q, n) < 9 for n in ink)]
    assert len(bare) < 0.03 * len(spots)


def test_hair_is_combed_to_both_sides_from_behind():
    extra = 0
    for name in ("akimbo", "wave", "wind"):
        s = looking(FIGURES[name], 180)
        x0, y0 = build(s).head
        for stroke in draw(s)[1].strokes:
            xs = [q.x / S - x0 for q in stroke.samples]
            ys = [q.y / S - y0 for q in stroke.samples]
            if max(map(abs, xs)) < 70 and -95 < min(ys) and max(ys) < 75:
                middle = sum(xs) / len(xs)
                # A strand on the parting belongs to neither side.
                extra += (middle > 6) - (middle < -6)
    assert abs(extra) < 5


@pytest.mark.parametrize(
    ("name", "yaw"), [("late", 90), ("late", 135), ("laces", 90), ("laces", 270)]
)
def test_the_outline_of_the_head_has_no_steps(name, yaw):
    s = shot(FIGURES[name], yaw)
    x, y = (int(2 * v) for v in build(s).head)
    head = draw(s)[0].crop((x - 260, y - 200, x + 260, y + 30))
    rows = [head.crop((0, k, 520, k + 1)).getbbox() for k in range(0, 230, 3)]
    rows = [row for row in rows if row]
    for a, b in pairwise(rows[12:]):
        assert max(a[0] - b[0], b[2] - a[2]) < 8
    for a, b in pairwise(rows[:60]):
        assert max(b[0] - a[0], a[2] - b[2]) < 4


@pytest.mark.parametrize("angle", [150, 180])
def test_both_shoulders_show_from_behind(angle):
    s = facing(FIGURES["akimbo"], angle)
    p = build(s)
    mask = draw(s)[0]
    for joint in (p.left.shoulder, p.right.shoulder):
        way = -1 if joint[0] < p.shoulders[0] else 1
        x, y = int(2 * joint[0]), int(2 * joint[1]) + 20
        assert all(mask.getpixel((x + way * k, y)) for k in range(40))


def test_the_neckline_is_flatter_from_behind(monkeypatch):
    from formless import figure as drawing

    smooth = drawing.smooth

    def drop(angle):
        s, found = facing(FIGURES["akimbo"], angle), []
        x, y = build(s).shoulders
        # A figure that faces picture right is drawn as its mirror image.
        x = 1000 - x if sum(sin(radians(a)) for a in s.depth.turn) < 0 else x

        def spy(points, *args, **kwargs):
            if len(points) == 4 and all(hypot(a - x, b - y) < 50 for a, b in points):
                found.append(max(q[1] for q in points) - min(q[1] for q in points))
            return smooth(points, *args, **kwargs)

        monkeypatch.setattr(drawing, "smooth", spy)
        draw(s)
        assert len(found) == 1
        return found[0]

    assert drop(180) < 0.75 * drop(0)


@pytest.mark.parametrize("yaw", [45, 210])
def test_hair_is_behind_a_neck_seen_from_the_side(yaw):
    s = shot(FOLDED, yaw)
    p = build(s)
    ink = dots(draw(s)[1])
    x, y = ((a + b) / 2 for a, b in zip(p.neck, between(p.neck, p.head, 0.25)))
    assert sum(hypot(a - x, b - y) < 18 for a, b in ink) < 20


@pytest.mark.parametrize("yaw", [30, 180])
def test_hair_that_hangs_down_leaves_the_jaw_closed(yaw):
    s = shot(FIGURES["laces"], yaw)
    x, y = build(s).head
    ink = [(a - x, b - y) for a, b in heavy(s)]
    for angle in range(20, 165, 12):
        way = cos(radians(angle)), sin(radians(angle))
        near = [
            (a, b)
            for a, b in ink
            if 55 < hypot(a, b) < 100 and a * way[0] + b * way[1] > 0.994 * hypot(a, b)
        ]
        assert near, angle


@pytest.mark.parametrize("name", ["akimbo", "wave", "hope"])
def test_no_line_parts_the_hair_on_the_back_from_the_cap(name):
    s = looking(FIGURES[name], 180)
    x, y = build(s).head
    across = {
        int((a.x / S - x) // 5)
        for k in draw(s)[1].strokes
        for a, b in pairwise(k.samples)
        if abs(a.x / S - x) < 40
        and 55 < a.y / S - y < 105
        and abs(b.x - a.x) > 2 * abs(b.y - a.y)
        and a.pressure > 0.5
    }
    assert len(across) < 5


def test_a_long_build_keeps_its_place_too():
    long = replace(lens.FLAT, arm=(330, 320, 62))
    before = lens.pivot(solve(FIGURES["wave"], long))
    after = lens.pivot(solve(shot(FIGURES["wave"], 70, long), long))
    assert after[0] == pytest.approx(before[0], abs=0.01)


# No names, no chosen angles


@pytest.mark.parametrize("module", ["lens", "figure"])
def test_the_module_knows_no_figure(module):
    text = (Path(lens.__file__).parent / f"{module}.py").read_text()
    names = "|".join([*INTENTS, *POSES])
    assert not re.search(names, text)


# The first drawings stay as they were: strokes, then the sums of x, y and pressure.
FIRST = {
    "waiting": (262, 6200861, 7437376, 2340),
    "looking": (319, 7849327, 8656080, 2610),
    "wind": (331, 10380475, 11127379, 3337),
    "quiet": (291, 7153946, 8028832, 2674),
    "hope": (313, 7719813, 8828878, 2708),
    "late": (277, 6479009, 7710230, 2444),
    "akimbo": (281, 7136354, 8249349, 2513),
    "chin": (307, 7539547, 8598000, 2730),
    "wave": (303, 7956681, 8531380, 2762),
    "laces": (297, 6659075, 15389071, 2612),
}


@pytest.mark.parametrize("name", FIRST)
def test_a_figure_without_a_shot_is_drawn_as_before(name):
    recording = draw(FIGURES[name])[1]
    samples = [q for stroke in recording.strokes for q in stroke.samples]
    found = [
        len(recording.strokes),
        *(round(sum(getattr(q, k) for q in samples)) for k in ("x", "y", "pressure")),
    ]
    assert found == pytest.approx(list(FIRST[name]), abs=2)
