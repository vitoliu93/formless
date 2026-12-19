from collections import Counter
from dataclasses import fields
from itertools import combinations, pairwise
from math import dist, hypot, isfinite

import pytest
from PIL import Image, ImageChops, ImageDraw

from formless import volume
from formless.builds import BUILDS
from formless.figure import figure, lines
from formless.lens import shot
from formless.mannequin import FLAT, solve
from formless.poses import POSES
from formless.sound import ARM_BONES, LEG_BONES, mix
from formless.space import INTENTS
from formless.stances import GROUND, STANCES
from formless.stances import build as front
from formless.triptych import posed

YAWS = (0, 90, 180, 270)
SIDES = ("left", "right")
UNITS = {"head": "head", "face": "head", "hair": "head"}
UNITS |= {"torso": "trunk", "pelvis": "trunk", "skirt": "trunk"}


def unit_of(name):
    """An arm or a leg is one unit: its own parts join and do not overlap."""
    first, _, rest = name.partition(".")
    if first in SIDES:
        return f"{first}.{'arm' if rest in ('upper_arm', 'forearm', 'hand') else 'leg'}"
    return f"{rest}.{'leg' if first == 'shoe' else first}" if rest else UNITS[first]


def areas_of(body, s, build, breeze):
    """The whole area of every unit of a volume, also where another unit hides it."""
    size = body.size
    canvas = volume.Canvas((0, 0, *size))
    found = {"trunk": Image.new("L", size, 0)}
    skirt = volume.skirt_outline(solve(s, build), s, build, breeze)
    ImageDraw.Draw(found["trunk"]).polygon([spot(q) for q in skirt], 255)
    for item in body.parts:
        surface = (
            volume.rod_surface if isinstance(item, volume.Rod) else volume.egg_surface
        )
        window = canvas.window(*volume.reach_of(item))
        if window is None:
            continue
        hit = surface(item, canvas.x.crop(window), canvas.y.crop(window))[0]
        page = Image.new("L", size, 0)
        page.paste(volume.chosen(hit), window[:2])
        unit = "head" if item.part == "tail" else unit_of(item.part)
        found[unit] = ImageChops.lighter(found.get(unit, page), page)
    return found


def number_is(*names):
    return [255 * (v in {volume.PARTS[n] for n in names}) for v in range(256)]


MARGIN = 8
"""The outlines of the drawing and of the solids differ by about this much."""
COARSE = 4
"""Pixels of the picture in one step of the maps on which overlaps are counted."""


CLEAR = 0.7
"""An overlap has an answer when this share of the outlines in it agrees."""


def pieces(area):
    """The connected pieces of a mask."""
    rest = area.copy()
    while box := rest.getbbox():
        x = rest.crop((box[0], box[1], box[2], box[1] + 1)).getbbox()[0]
        before = rest.copy()
        ImageDraw.floodfill(rest, (box[0] + x, box[1]), 0)
        yield ImageChops.subtract(before, rest)


def upper_places(found, whole):
    """(unit, place): just inside of a visible outline its own unit is on top.

    A line of `figure.lines` is cut where another part hides it.
    """
    wide, high = next(iter(whole.values())).size
    maps = {unit: area.load() for unit, area in whole.items()}

    def units_at(x, y, own):
        at = round(2 * x / COARSE), round(2 * y / COARSE)
        if 0 <= at[0] < wide and 0 <= at[1] < high:
            return at, [u for u in own if maps[u][at]]
        return at, []

    for line in found:
        if line.kind != "contour":
            continue
        own = ["left.arm", "right.arm"] if line.part == "hand" else [unit_of(line.part)]
        for (x0, y0), (x, y), (x1, y1) in zip(
            line.points[1:-3], line.points[2:-2], line.points[3:-1], strict=True
        ):
            run = hypot(x1 - x0, y1 - y0) or 1
            dx, dy = (y0 - y1) / run, (x1 - x0) / run
            # The inside is the side on which the unit goes on.
            deep = [
                sum(
                    bool(units_at(x + side * k * dx, y + side * k * dy, own)[1])
                    for k in range(4, 33, 4)
                )
                for side in (1, -1)
            ]
            if abs(deep[0] - deep[1]) < 3:
                continue
            step = MARGIN if deep[0] > deep[1] else -MARGIN
            at, here = units_at(x + step * dx, y + step * dy, own)
            if len(here) == 1:
                yield here[0], at


def agreement(stance, build, yaw):
    """Overlap pixels, those with the same part on top, and the disputes.

    The visible outlines vote on which unit is on top in each piece of an overlap.
    The last number is the overlap without a clear vote. It does not count.
    """
    seen = shot(stance, yaw, build)
    body = volume.solid(stance, build, yaw)
    small = body.size[0] // COARSE, body.size[1] // COARSE
    nearest = Image.Resampling.NEAREST
    areas = areas_of(body, seen, build, shot(stance, 180, build).breeze)
    whole = {u: a.resize(small, nearest) for u, a in areas.items()}
    part = body.part.resize(small, nearest)
    shown = {
        u: part.point(number_is(*(n for n in volume.PARTS if unit_of(n) == u)))
        for u in whole
    }
    places = list(upper_places(lines(front(seen, build), seen, build=build), whole))
    total = agreed = open_ = 0
    disputes = {}
    for a, b in combinations(whole, 2):
        for piece in pieces(ImageChops.darker(whole[a], whole[b])):
            area = {u: count(ImageChops.darker(piece, shown[u])) for u in (a, b)}
            if sum(area.values()) < 12:
                continue
            votes = [u for u, at in places if u in (a, b) and piece.getpixel(at)]
            if len(votes) < 3:
                open_ += sum(area.values())
                continue
            [(upper, most)] = Counter(votes).most_common(1)
            if most < CLEAR * len(votes):
                open_ += sum(area.values())
                continue
            total += sum(area.values())
            agreed += area[upper]
            other = b if upper == a else a
            if area[other]:
                disputes[upper, other] = disputes.get((upper, other), 0) + area[other]
    return total, agreed, disputes, open_


def count(area):
    return area.histogram()[255]


def spot(point):
    return round(2 * point[0]), round(2 * (GROUND - point[1]))


def normal_at(body, pixel):
    return tuple(c / 127.5 - 1 for c in body.normal.getpixel(pixel))


def pixels(body, *parts):
    """Every fifth pixel of these parts."""
    wanted = {volume.PARTS[name] for name in parts}
    wide = body.size[0]
    found = [i for i, v in enumerate(body.part.tobytes()) if v in wanted]
    return [(i % wide, i // wide) for i in found[::5]]


@pytest.fixture(scope="module")
def arms_out():
    s = posed("arms_out")
    return solve(s), volume.solid(s)


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize(("name", "yaw"), [("wind", 0), ("late", 130), ("laces", -70)])
def test_mask_is_the_silhouette_of_the_drawing(name, yaw, build):
    sizes = BUILDS[build]
    s = posed(name, sizes)
    seen = shot(s, yaw, sizes)
    mask = figure(front(seen, sizes), seen, build=sizes)[0]
    body = volume.solid(s, sizes, yaw)
    assert body.size == mask.size
    assert body.mask.tobytes() == mask.tobytes()


@pytest.mark.parametrize(("name", "yaw"), [("wind", 0), ("late", 180), ("laces", 0)])
def test_every_pixel_of_the_figure_has_a_part_a_depth_and_a_unit_normal(name, yaw):
    body = volume.solid(posed(name), yaw=yaw)
    assert [f.name for f in fields(volume.Solid)] == [
        "size",
        "mask",
        "depth",
        "normal",
        "part",
    ]
    modes = [im.mode for im in (body.mask, body.depth, body.normal, body.part)]
    assert modes == ["L", "F", "RGB", "L"]
    inside = body.mask.tobytes()
    assert all((m > 0) == (p > 0) for m, p in zip(inside, body.part.tobytes()))
    assert set(body.part.tobytes()) <= {0, *volume.PARTS.values()}
    wide = body.size[0]
    for i in range(0, len(inside), 97):
        if inside[i]:
            at = i % wide, i // wide
            assert isfinite(body.depth.getpixel(at))
            assert abs(body.depth.getpixel(at)) < 1000
            assert hypot(*normal_at(body, at)) == pytest.approx(1, abs=0.02)
            assert normal_at(body, at)[2] > -0.01


@pytest.mark.parametrize("name", [*INTENTS, *POSES])
def test_the_mask_has_no_pixel_without_a_value(name):
    for yaw in YAWS:
        body = volume.solid(posed(name), yaw=yaw)
        inside = body.mask.point(lambda v: 255 if v else 0)
        for image in (body.part, body.normal.getchannel("B")):
            filled = image.point(lambda v: 255 if v else 0)
            assert ImageChops.difference(filled, inside).getbbox() is None
        low, high = body.depth.getextrema()
        assert -1000 < low < high < 1000


@pytest.mark.parametrize("build", BUILDS)
def test_solids_lie_on_the_joints_with_the_check_radii(build):
    sizes = BUILDS[build]
    points = solve(posed("akimbo", sizes), sizes)
    rods = {rod.part: rod for rod in volume.limbs(points, sizes)}
    names = ("upper_arm", "forearm", "hand", "thigh", "shin")
    for side in SIDES:
        for name, (_, a, b, radius) in zip(
            names, (*ARM_BONES, *LEG_BONES), strict=True
        ):
            rod = rods[f"{side}.{name}"]
            assert (rod.a, rod.b) == (points[f"{side}.{a}"], points[f"{side}.{b}"])
            assert rod.radius == pytest.approx(radius * sizes.limb)
        assert f"{side}.foot" in rods
    assert len(rods) == 12
    head, torso, pelvis = volume.masses(points, sizes)
    assert head.centre == points["head"]
    assert head.sizes == pytest.approx([hypot(*sizes.temple)] * 3)
    assert torso.centre == pytest.approx(mix(points["waist"], points["chest"], 0.5))
    assert pelvis.centre == points["pelvis"]
    assert torso.sizes[2] == pelvis.sizes[2] == sizes.trunk


def test_the_surface_is_one_check_radius_in_front_of_the_bone(arms_out):
    points, body = arms_out
    for side in SIDES:
        for part, a, b, radius in (
            ("upper_arm", "shoulder", "elbow", 12),
            ("forearm", "elbow", "wrist", 9),
            ("shin", "knee", "ankle", 16),
        ):
            ends = points[f"{side}.{a}"], points[f"{side}.{b}"]
            middle = mix(*ends, 0.8)
            at = spot(middle)
            assert body.part.getpixel(at) == volume.PARTS[f"{side}.{part}"]
            # A bone that leans toward the viewer turns its thickness with it.
            lean = hypot(ends[0][0] - ends[1][0], ends[0][1] - ends[1][1]) / dist(*ends)
            ahead = body.depth.getpixel(at) - middle[2]
            assert ahead == pytest.approx(radius / lean, rel=0.1)
    at = spot(points["head"])
    assert body.depth.getpixel(at) - points["head"][2] == pytest.approx(68.5, abs=4)


def test_a_limb_is_round_across_and_the_head_is_round_in_every_direction(arms_out):
    points, body = arms_out
    for side in SIDES:
        x, y = spot(mix(points[f"{side}.knee"], points[f"{side}.ankle"], 0.4))
        shin = volume.PARTS[f"{side}.shin"]
        row = [k for k in range(x - 80, x + 80) if body.part.getpixel((k, y)) == shin]
        turns = [normal_at(body, (k, y))[0] for k in row]
        assert turns[0] < -0.6 and turns[-1] > 0.6
        assert all(b >= a - 0.01 for a, b in pairwise(turns))
        depths = [body.depth.getpixel((k, y)) for k in row]
        top = depths.index(max(depths))
        assert 0.25 < top / len(row) < 0.75
        assert depths[top] - min(depths) > 10
    cx, cy = spot(points["head"])
    for at in pixels(body, "head")[::40]:
        out = (at[0] - cx) / 137, (cy - at[1]) / 137
        if hypot(*out) < 0.98:
            assert normal_at(body, at)[:2] == pytest.approx(out, abs=0.03)


@pytest.mark.parametrize("order", (1, -1))
def test_the_nearer_of_two_solids_covers_the_farther_one(order):
    s = posed("arms_out")
    far = volume.Rod("left.forearm", (10, 1300, 0), (90, 1300, 0), 9, (12, 12))
    near = volume.Rod("right.forearm", (50, 1260, 60), (50, 1340, 60), 9, (12, 12))
    canvas = volume.Canvas((0, 0, 200, 200))
    for rod in (far, near)[::order]:
        canvas.show(rod, volume.rooms(rod.part, s))
    at = spot((50, 1300))
    assert canvas.part.getpixel(at) == volume.PARTS["right.forearm"]
    assert canvas.layers[0].getpixel(at) == pytest.approx(69, abs=0.5)
    assert canvas.part.getpixel(spot((20, 1300))) == volume.PARTS["left.forearm"]


def test_folded_arms_are_in_front_of_the_chest():
    s = posed("late")
    points, body = solve(s), volume.solid(s)
    middle = mix(points["left.elbow"], points["left.wrist"], 0.6)
    at = spot(middle)
    assert body.part.getpixel(at) == volume.PARTS["left.forearm"]
    chest = [body.depth.getpixel(q) for q in pixels(body, "torso")]
    assert body.depth.getpixel(at) > max(chest)


@pytest.mark.parametrize("name", ["waiting", "arms_out", "late"])
def test_the_tail_is_behind_the_body_in_front_and_before_it_at_the_back(name):
    s = posed(name)
    shares = []
    for turn in (0, 180):
        body = volume.solid(s, yaw=turn - s.depth.turn[1])
        points = solve(shot(s, turn - s.depth.turn[1]))
        x, y = spot(mix(points["waist"], points["chest"], 0.75))
        box = body.part.crop((x - 40, y - 40, x + 40, y + 40)).histogram()
        shares.append(box[volume.PARTS["hair"]] / 6400)
    assert shares[0] == 0
    assert shares[1] > 0.4


@pytest.mark.parametrize("name", ["arms_out", "akimbo", "wave"])
def test_locks_beside_the_body_have_the_number_of_the_hair(name):
    s = posed(name)
    part = volume.solid(s).part
    strands = [
        at
        for line in lines(front(s), s)
        if (line.part, line.kind) == ("hair", "strand")
        for at in ((round(2 * x), round(2 * y)) for x, y in line.points)
        if part.getpixel(at)
    ]
    assert len(strands) > 300
    share = sum(part.getpixel(at) == volume.PARTS["hair"] for at in strands)
    assert share / len(strands) > 0.75


def least_for(name):
    """In the crouch a thigh comes out from under the skirt. That overlap has two
    answers, and an outline does not tell where one ends."""
    return 0.9 if name == "laces" else 0.95


@pytest.mark.parametrize("name", [*INTENTS, *POSES])
def test_order_of_the_parts_is_the_order_in_the_drawing(name):
    s = posed(name)
    results = [agreement(s, FLAT, yaw) for yaw in YAWS]
    total, agreed, open_ = (sum(r[i] for r in results) for i in (0, 1, 3))
    assert total > 10000
    assert open_ < total
    assert agreed / total >= least_for(name), [r[2] for r in results]


@pytest.mark.parametrize("build", [b for b in BUILDS if b != "standard"])
@pytest.mark.parametrize("name", ["wind", "late", "akimbo", "laces"])
def test_order_holds_for_other_builds(name, build):
    s = posed(name, BUILDS[build])
    results = [agreement(s, BUILDS[build], yaw) for yaw in YAWS]
    total, agreed, open_ = (sum(r[i] for r in results) for i in (0, 1, 3))
    assert total > 10000
    assert open_ < total
    assert agreed / total >= least_for(name), [r[2] for r in results]


@pytest.mark.parametrize(("name", "yaw"), [("wind", 0), ("akimbo", 0), ("hope", 180)])
def test_hair_and_skirt_have_their_own_numbers_and_follow_head_and_pelvis(name, yaw):
    s = posed(name)
    points, body = solve(shot(s, yaw)), volume.solid(s, yaw=yaw)
    assert len(set(volume.PARTS.values())) == len(volume.PARTS) == 17
    skull = hypot(*FLAT.temple)
    hair, skirt = pixels(body, "hair"), pixels(body, "skirt")
    assert len(hair) > 4000 and len(skirt) > 10000
    cx, cy = spot(points["head"])
    crown = [q for q in hair if q[1] < cy and hypot(q[0] - cx, q[1] - cy) < 1.6 * skull]
    assert len(crown) > 1000
    for at in crown[::20]:
        x, y = (at[0] - cx) / 2, (cy - at[1]) / 2
        ball = points["head"][2] + (skull**2 - x * x - y * y) ** 0.5
        assert body.depth.getpixel(at) == pytest.approx(ball, abs=40)
        out = x / skull, y / skull
        assert normal_at(body, at)[:2] == pytest.approx(out, abs=0.5)
    pelvis = points["pelvis"][2]
    cloth = [body.depth.getpixel(q) for q in skirt]
    assert max(abs(z - pelvis) for z in cloth) < 140
    level = [q for q in skirt if abs(q[1] - spot(points["pelvis"])[1]) < 20]
    xs = [q[0] for q in level]
    middle = (min(xs) + max(xs)) / 2
    for at in level[::10]:
        if abs(at[0] - middle) > 0.2 * (max(xs) - min(xs)):
            assert normal_at(body, at)[0] * (at[0] - middle) > 0


@pytest.mark.parametrize("name", ["wind", "looking"])
def test_the_skirt_has_no_bump_where_the_hem_has_waves(name):
    body = volume.solid(posed(name))
    skirt = body.part.point(number_is("skirt"))
    x0, y0, x1, y1 = skirt.getbbox()
    side, low = (x1 - x0) // 5, (y1 - y0) // 5
    steps = [
        abs(body.depth.getpixel((x, y)) - body.depth.getpixel((x, y - 8)))
        for x in range(x0 + side, x1 - side, 3)
        for y in range(y1 - low, y1, 2)
        if skirt.getpixel((x, y)) and skirt.getpixel((x, y - 8))
    ]
    assert len(steps) > 1000
    limit = {"wind": 0.1, "looking": 0.015}[name]
    assert sum(step > 6 for step in steps) < limit * len(steps)


def test_a_new_camera_turns_the_volume_and_leaves_the_joints():
    s = posed("arms_out")
    before = solve(s)
    flat = volume.solid(s)
    turned = volume.solid(s, yaw=-40)
    assert solve(s) == before
    points = solve(shot(s, -40))
    for a, b in combinations(before, 2):
        assert dist(points[a], points[b]) == pytest.approx(
            dist(before[a], before[b]), abs=0.01
        )
    assert turned.normal.tobytes() != flat.normal.tobytes()
    for body, joints in ((flat, before), (turned, points)):
        at = spot(mix(joints["right.elbow"], joints["right.wrist"], 0.5))
        assert body.part.getpixel(at) == volume.PARTS["right.forearm"]
        z = mix(joints["right.elbow"], joints["right.wrist"], 0.5)[2]
        assert body.depth.getpixel(at) == pytest.approx(z, abs=12)
    shift = points["right.wrist"][2] - before["right.wrist"][2]
    assert abs(shift) > 40


def test_the_back_of_the_body_still_faces_the_viewer():
    s = posed("akimbo")
    body = volume.solid(s, yaw=180 - s.depth.turn[1])
    back = pixels(body, "torso")
    assert len(back) > 3000
    out = [normal_at(body, q)[2] for q in back]
    assert min(out) > -0.01
    assert sum(z > 0 for z in out) / len(out) > 0.95
    assert sum(out) / len(out) > 0.5


def test_a_figure_without_depth_has_a_volume_too():
    body = volume.solid(STANCES["waiting"])
    assert body.part.getextrema()[1] > 0
    assert isinstance(body.depth, Image.Image)
