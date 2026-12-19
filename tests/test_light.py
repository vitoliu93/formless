from dataclasses import replace
from functools import cache
from itertools import pairwise
from math import hypot

import pytest
from PIL import Image, ImageChops, ImageFilter

from formless import light, volume, volume_study
from formless.stances import GROUND
from formless.triptych import posed

LEFT, RIGHT = (-0.75, 0.3, 0.59), (0.75, 0.3, 0.59)
ARMS = [f"{s}.{p}" for s in ("left", "right") for p in ("upper_arm", "forearm", "hand")]


@cache
def figure(name):
    return volume.solid(posed(name))


def listed(body, parts, step=7):
    """(x, y, unit normal) of every few pixels of these parts."""
    wanted = {volume.PARTS[p] for p in parts}
    wide = body.size[0]
    found = [i for i, v in enumerate(body.part.tobytes()) if v in wanted]
    out = []
    for i in found[::step]:
        at = i % wide, i // wide
        n = [c / 127.5 - 1 for c in body.normal.getpixel(at)]
        out.append((*at, [c / hypot(*n) for c in n]))
    return out


def toward(normal, sun):
    return sum(a * b for a, b in zip(normal, sun)) / hypot(*sun)


def slab(*boxes, size=(400, 400)):
    """A solid from flat boxes that face the viewer: (box, z, part)."""
    mask, part = Image.new("L", size), Image.new("L", size)
    depth, normal = Image.new("F", size), Image.new("RGB", size)
    for box, z, name in boxes:
        mask.paste(255, box)
        depth.paste(z, box)
        part.paste(volume.PARTS[name], box)
        normal.paste((128, 128, 255), box)
    return volume.Solid(size, mask, depth, normal, part)


def test_brightness_follows_the_angle_to_the_sun():
    body = figure("arms_out")
    sun = (-0.6, 0.0, 0.8)
    image = light.shade(body, sun, ambient=0.2)
    assert (image.mode, image.size) == ("L", body.size)
    outside = ImageChops.darker(image, body.mask.point(lambda v: 0 if v else 255))
    assert outside.getbbox() is None
    seen = {"lit": 0, "edge": 0, "dark": 0}
    for x, y, n in listed(body, ["head", "hair"], 11):
        direct, value = toward(n, sun), image.getpixel((x, y))
        if direct < -0.02:
            seen["dark"] += 1
            assert value == pytest.approx(51, abs=1)
        elif abs(direct) < 0.02:
            seen["edge"] += 1
            assert value <= 51 + 6
        elif y < 2 * (GROUND - 1150):
            seen["lit"] += 1
            assert value == pytest.approx(51 + 204 * direct, abs=3)
    assert min(seen.values()) > 20


def test_light_from_the_other_side_moves_the_bright_side():
    body = figure("arms_out")
    left, right = light.shade(body, LEFT), light.shade(body, RIGHT)
    groups = {
        "head": ["head"],
        "torso": ["torso"],
        "left leg": ["left.shin"],
        "right leg": ["right.shin"],
    }
    for name, parts in groups.items():
        check_sides(body, parts, left, right, name)
    # These two arms have no other part between them and either sun.
    for name, arm in (("wave_side", "left.forearm"), ("waiting", "right.upper_arm")):
        other = figure(name)
        left, right = light.shade(other, LEFT), light.shade(other, RIGHT)
        check_sides(other, [arm], left, right, arm)


def check_sides(body, parts, left, right, name):
    spots = listed(body, parts)
    west = [(x, y) for x, y, n in spots if n[0] < -0.4]
    east = [(x, y) for x, y, n in spots if n[0] > 0.4]
    assert len(west) > 20 and len(east) > 20, name

    def mean(image, group):
        return sum(image.getpixel(q) for q in group) / len(group)

    assert mean(left, west) > mean(left, east) + 25, name
    assert mean(right, east) > mean(right, west) + 25, name


def test_a_bar_throws_its_shadow_on_the_wall_away_from_the_sun():
    wall = ((20, 20, 380, 380), 0.0, "torso")
    bar = ((180, 100, 220, 300), 40.0, "left.forearm")
    bare, both = slab(wall), slab(wall, bar)
    sun = (-1, 0, 1)
    plain, shaded = light.shade(bare, sun), light.shade(both, sun)
    # The front of the bar is 40 units, or 80 pixels, before the wall.
    assert shaded.getpixel((280, 200)) == 64
    assert plain.getpixel((280, 200)) > 180
    assert shaded.getpixel((120, 200)) == plain.getpixel((120, 200))
    assert shaded.getpixel((280, 60)) == plain.getpixel((280, 60))
    other = light.shade(both, (1, 0, 1))
    assert other.getpixel((120, 200)) == 64
    assert other.getpixel((280, 200)) > 180


def test_the_light_passes_behind_a_bar_that_is_far_from_the_wall():
    wall = ((20, 20, 380, 380), 0.0, "torso")
    bar = ((180, 100, 220, 300), 200.0, "left.forearm")
    image = light.shade(slab(wall, bar), (-1, 0, 1))
    assert image.getpixel((280, 200)) > 180


def test_parts_of_one_mass_throw_no_shadow_on_each_other():
    torso = ((20, 20, 380, 380), 0.0, "torso")
    skirt = ((180, 100, 220, 300), 40.0, "skirt")
    image = light.shade(slab(torso, skirt), (-1, 0, 1))
    assert image.getpixel((280, 200)) > 180


def test_a_farther_part_throws_no_shadow_on_a_nearer_one():
    wall = ((200, 20, 380, 380), 100.0, "torso")
    back = ((20, 20, 190, 380), 0.0, "left.forearm")
    sun = (-1, 0, 0.2)
    image = light.shade(slab(wall, back), sun)
    assert image.getpixel((300, 200)) == light.shade(slab(wall), sun).getpixel(
        (300, 200)
    )


def number_is(*names):
    return [255 * (v in {volume.PARTS[n] for n in names}) for v in range(256)]


def count(area):
    return area.histogram()[255]


def without_arms(body):
    """The volume with the arms taken away, as if the light went through them."""
    arms = {volume.PARTS[p] for p in ARMS}
    part = body.part.point([0 if v in arms else v for v in range(256)])
    rest = tuple(item for item in body.parts if item.part not in ARMS)
    mask = part.point(lambda v: 255 if v else 0)
    return replace(body, part=part, mask=mask, parts=rest)


def in_the_way(body, x, y, sun):
    """How far the ray from this pixel to the sun goes into an arm, below 0 outside."""
    start = x / volume.S, GROUND - y / volume.S, body.depth.getpixel((x, y))
    size = hypot(*sun)
    best = -1e6
    for rod in (item for item in body.parts if item.part in ARMS):
        for step in range(1, 160):
            q = [c + 3 * step * d / size for c, d in zip(start, sun, strict=True)]
            along = [b - a for a, b in zip(rod.a, rod.b, strict=True)]
            off = [c - a for c, a in zip(q, rod.a, strict=True)]
            t = sum(c * d for c, d in zip(off, along, strict=True))
            t = min(1, max(0, t / sum(c * c for c in along)))
            gap = [c - t * d for c, d in zip(off, along, strict=True)]
            best = max(best, rod.radius - hypot(*gap))
    return best


def test_the_shadow_of_an_arm_has_the_shape_of_the_whole_arm():
    body = figure("late")
    sun = (-0.5, 0.78, 0.38)
    image, bare = light.shade(body, sun), light.shade(without_arms(body), sun)
    inside = shaded = 0
    for x, y, n in listed(body, ["torso", "skirt"], 199):
        if toward(n, sun) < 0.25 or bare.getpixel((x, y)) < 100:
            continue
        # The middle of the arm, also where the other arm hides it from the viewer.
        if in_the_way(body, x, y, sun) > 2:
            inside += 1
            shaded += image.getpixel((x, y)) <= 66
    assert inside > 40
    assert shaded > 0.97 * inside


@pytest.mark.parametrize("name", ["late", "wind", "waiting"])
def test_a_shadow_on_the_body_has_no_crumbs(name):
    body = figure(name)
    sun = (-0.5, 0.78, 0.38)
    box = body.mask.getbbox()
    deep = light.shadowed(body, box, light.sunlight(sun))
    dark = deep.point(lambda v: v).convert("F")
    shadow = Image.new("L", deep.size)
    shadow.putdata([255 * (v > 0) for v in dark.get_flattened_data()])
    part = body.part.resize(deep.size, Image.Resampling.NEAREST, box)
    cloth = {volume.PARTS["skirt"], volume.PARTS["torso"]}
    on = part.point([255 * (v in cloth) for v in range(256)])
    inner = on.filter(ImageFilter.MinFilter(9))
    for image in (shadow, ImageChops.invert(shadow)):
        # What a small brush cannot paint is a crumb or a tooth.
        kept = image.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
        lost = ImageChops.darker(ImageChops.subtract(image, kept), inner)
        assert lost.histogram()[255] < 0.004 * inner.histogram()[255]


def on_the_sheet(body, sun):
    """The light on the figure as the sheet shows it, 0 to 255."""
    x, size = volume_study.ROOM[0], body.size
    page = volume_study.lit_view(body, sun).crop((x, 0, x + size[0], size[1]))
    low, high = 0x14, 0xFB
    return page.getchannel("R").point(lambda v: (v - low) * 255 / (high - low))


def crossings(area, shadow):
    """Steps between shadow and light along rows and columns, inside of an area.

    A clean edge in any direction has as many steps as its box. Teeth add steps.
    """
    found = 0
    for dx, dy in ((1, 0), (0, 1)):
        moved = [ImageChops.offset(im, dx, dy) for im in (area, shadow)]
        both = ImageChops.darker(area, moved[0])
        found += count(ImageChops.darker(both, ImageChops.difference(shadow, moved[1])))
    return found


def roughness(body, sun, *names):
    """(length of the edges of the shadows on these parts, its ratio to smooth ones)"""
    sx, sy, sz = light.sunlight(sun)
    channels = dict(zip("xyz", body.normal.split(), strict=True))
    free = volume.calc(
        lambda i: (
            64
            + 191.25 * (i.x * sx + i.y * sy + i.z * sz - 127.5 * (sx + sy + sz)) / 127.5
        ),
        **channels,
    )
    seen = on_the_sheet(body, sun)
    shadow = volume.calc(
        lambda i: (i.free - i.seen) * 2 > i.free - 64, free=free, seen=seen
    )
    shadow = shadow.point(lambda v: 255 * v).convert("L")
    bright = volume.calc(lambda i: i.free > 84, free=free).point(lambda v: 255 * v)
    part = body.part.point(number_is(*names))
    area = ImageChops.darker(part, bright.convert("L")).filter(ImageFilter.MinFilter(9))
    smooth = shadow.filter(ImageFilter.BoxBlur(5)).point(lambda v: 255 * (v > 127))
    length = crossings(area, shadow)
    return length, length / max(crossings(area, smooth), 1)


@pytest.mark.parametrize(
    ("name", "side", "parts"),
    [
        ("late", "左上", ["skirt"]),
        ("late", "左上", ["torso"]),
        ("late", "左上", ["left.thigh"]),
        ("late", "正上", ["skirt"]),
        ("looking", "正上", ["left.thigh", "right.thigh"]),
        ("quiet", "正上", ["left.thigh", "right.thigh"]),
    ],
)
def test_the_edge_of_a_shadow_on_the_sheet_is_a_clean_line(name, side, parts):
    length, ratio = roughness(figure(name), volume_study.SUNS[side], *parts)
    assert length > 60
    assert ratio < 1.05


def test_the_shadow_of_the_skirt_crosses_the_thigh_in_a_straight_line():
    body = figure("late")
    image = light.shade(body, volume_study.SUNS["左上"])
    thigh = body.part.point(number_is("left.thigh"))
    ends = []
    for y in range(1725, 1800):
        xs = [x for x in range(905, 1030) if thigh.getpixel((x, y))]
        row = [image.getpixel((x, y)) for x in xs]
        dark = (i for i in range(8, len(row)) if max(row[i : i + 6]) <= 66)
        i = next(dark, None)
        if i is None or row[i - 6] < 90:
            continue
        # Where the light falls below the middle, between two pixels.
        middle = (64 + row[i - 6]) / 2
        j = next(j for j in range(i, -1, -1) if row[j] > middle)
        ends.append(xs[j] + (row[j] - middle) / (row[j] - row[j + 1]))
    assert len(ends) > 40
    for k in range(7, len(ends) - 7):
        assert ends[k] == pytest.approx(sum(ends[k - 7 : k + 8]) / 15, abs=0.3)


def test_the_rim_of_the_skirt_throws_no_stripe_on_the_thigh_before_it():
    body = figure("wind")
    sun = volume_study.SUNS["左上"]
    image = light.shade(body, sun)
    spots = [
        (image.getpixel((x, y)), 64 + 191 * toward(n, sun))
        for x, y, n in listed(body, ["left.thigh"], 5)
        if y < 1690 and toward(n, sun) > 0.2
    ]
    assert len(spots) > 500
    assert sum(seen < (64 + free) / 2 for seen, free in spots) < 0.01 * len(spots)


def test_no_light_leaks_along_the_edge_of_a_part_in_the_shadow():
    body = figure("waiting")
    image = light.shade(body, (0.5, 0.78, 0.38))
    arm = body.part.point(number_is("left.upper_arm", "left.forearm"))
    box = arm.getbbox()
    low = box[1] + (box[3] - box[1]) // 3
    arm = arm.crop((box[0], low, box[2], box[3]))
    lit = image.crop((box[0], low, box[2], box[3])).point(lambda v: 255 * (v > 90))
    assert count(ImageChops.darker(arm, lit)) < 0.001 * count(arm)


def test_the_torso_throws_no_shadow_on_the_skirt_that_hangs_from_it():
    body = figure("looking")
    sun = (0, 0.95, 0.31)
    image = light.shade(body, sun)
    rest = tuple(p for p in body.parts if p.part != "torso")
    bare = light.shade(replace(body, parts=rest), sun)
    spots = [q[:2] for q in listed(body, ["skirt", "torso"], 31)]
    changed = [q for q in spots if abs(image.getpixel(q) - bare.getpixel(q)) > 4]
    # Only the last pixel beside an arm may differ.
    assert len(changed) < 0.01 * len(spots)


def test_the_shadow_of_the_hem_has_no_teeth():
    body = figure("late")
    image = light.shade(body, (-0.5, 0.78, 0.38))
    thigh = body.part.point(
        [255 * (v == volume.PARTS["left.thigh"]) for v in range(256)]
    )
    rows = range(*thigh.getbbox()[1::2])
    wide = thigh.width
    hem = next(y for y in rows if count(thigh.crop((0, y, wide, y + 1))) > 100)
    x0, _, x1, _ = thigh.crop((0, hem, wide, hem + 1)).getbbox()
    ends = []
    for x in range(x0 + 12, x1 - 50, 2):
        column = [y for y in range(hem, hem + 160) if thigh.getpixel((x, y))]
        dark = [image.getpixel((x, y)) <= 66 for y in column[6:]]
        # The hem shades the top of the thigh, and each column has one edge.
        assert dark[0]
        assert sum(a != b for a, b in pairwise(dark)) <= 1
        ends.append(dark.index(False) if False in dark else len(dark))
    assert max(abs(a - b) for a, b in pairwise(ends)) < 8


def test_the_legs_under_the_skirt_throw_no_shadow_on_it():
    body = figure("waiting")
    sun = (0.5, 0.78, 0.38)
    image = light.shade(body, sun)
    legs = tuple(p for p in body.parts if not p.part.endswith("thigh"))
    bare = light.shade(replace(body, parts=legs), sun)
    for x, y, _ in listed(body, ["skirt"], 31):
        assert image.getpixel((x, y)) == bare.getpixel((x, y))


def test_folded_arms_throw_a_shadow_on_the_chest():
    body = figure("late")
    sun = (-0.5, 0.6, 0.62)
    image = light.shade(body, sun)
    bare = light.shade(without_arms(body), sun)
    shaded = [
        (x, y, n)
        for x, y, n in listed(body, ["torso"])
        if toward(n, sun) > 0.3 and bare.getpixel((x, y)) > image.getpixel((x, y)) + 40
    ]
    assert len(shaded) > 150
    open_to_sun = [
        image.getpixel((x, y))
        for x, y, n in listed(body, ["torso"])
        if toward(n, sun) > 0.3 and image.getpixel((x, y)) > 110
    ]
    assert len(open_to_sun) > 150
    # The shadow is full, apart from its soft edge.
    dark = [q for q in shaded if image.getpixel(q[:2]) <= 66]
    assert len(dark) > 0.8 * len(shaded)


def test_light_from_the_viewer_throws_no_shadow_in_the_picture():
    body = figure("late")
    image = light.shade(body, (0, 0, 1))
    for x, y, n in listed(body, ["torso", "skirt", *ARMS], 301):
        assert image.getpixel((x, y)) == pytest.approx(64 + 191 * n[2], abs=3)


def test_shade_reads_the_surface_and_is_no_gradient():
    body = figure("arms_out")
    image = light.shade(body, LEFT)
    # Each leg is bright on its left and dark on its right, so the light starts again.
    y = 2 * (GROUND - 250)
    levels = {}
    for side in ("left", "right"):
        number = volume.PARTS[f"{side}.shin"]
        row = [x for x in range(body.size[0]) if body.part.getpixel((x, y)) == number]
        fifth = len(row) // 5
        levels[side] = [
            sum(image.getpixel((x, y)) for x in group) / fifth
            for group in (row[:fifth], row[-fifth:])
        ]
    assert levels["left"][0] > levels["left"][1] + 40
    assert levels["right"][0] > levels["left"][1] + 40
    assert levels["right"][0] > levels["right"][1] + 40
    flat = Image.new("RGB", body.size, (128, 128, 255))
    plain = light.shade(replace(body, normal=flat), (0, 0, 1))
    assert set(plain.tobytes()) <= {0, 255}


def test_the_ground_shadow_goes_away_from_the_sun():
    body = figure("waiting")
    ground = 2 * GROUND
    x0, _, x1, _ = body.mask.getbbox()
    west = light.cast(body, (-0.35, 0.9, 0.2)).getbbox()
    east = light.cast(body, (0.35, 0.9, 0.2)).getbbox()
    front = light.cast(body, (0, 0.8, 0.6)).getbbox()
    back = light.cast(body, (0, 0.8, -0.6)).getbbox()
    assert west[2] > x1 + 250 and west[0] > x0 - 40
    assert east[0] < x0 - 250 and east[2] < x1 + 40
    assert front[1] < ground - 200 and front[3] < ground + 40
    assert back[3] > ground + 200


@pytest.mark.parametrize("name", ["waiting", "wind", "arms_out"])
@pytest.mark.parametrize("sun", [(-0.5, 0.8, 0.3), (0.5, 0.8, 0.3), (0, 0.8, -0.6)])
def test_the_ground_shadow_touches_both_feet(name, sun):
    body = figure(name)
    shadow = light.cast(body, sun)
    assert (shadow.mode, shadow.size) == ("L", body.size)
    for side in ("left", "right"):
        foot = body.part.point(
            [255 * (v == volume.PARTS[f"{side}.foot"]) for v in range(256)]
        )
        x0, _, x1, y1 = foot.getbbox()
        sole = shadow.crop((x0 - 4, y1 - 12, x1 + 4, y1 + 6))
        assert sole.histogram()[255] > 0.25 * sole.width * 6


def test_a_lower_sun_makes_a_longer_shadow():
    body = figure("waiting")
    heights = 0.99, 0.975, 0.955
    slopes = [(1 - up * up) ** 0.5 / up for up in heights]
    ends = [light.cast(body, (-slope, 1, 0)).getbbox()[2] / 2 for slope in slopes]
    assert ends[0] + 50 < ends[1] and ends[1] + 50 < ends[2]
    assert light.cast(body, (0.5, -0.5, 0.5)).getbbox() is None


def test_the_shadow_of_a_pole_has_the_length_that_the_sun_gives():
    ground = 2 * GROUND
    pole = ((490, ground - 1000, 510, ground), 0.0, "left.shin")
    body = slab(pole, size=(2000, 2920))
    for slope in (0.3, 0.6, 1.2):
        end = light.cast(body, (-slope, 1, 0)).getbbox()[2]
        assert end == pytest.approx(510 + 1000 * slope, abs=25)


@pytest.mark.parametrize("sun", [(0, 0, 0), (float("nan"), 1, 0), (1, 0)])
def test_a_sun_without_a_direction_is_an_error(sun):
    body = slab(((20, 20, 380, 380), 0.0, "torso"))
    for call in (light.shade, light.cast):
        with pytest.raises(ValueError):
            call(body, sun)
    with pytest.raises(ValueError):
        light.shade(body, (0, 1, 0), ambient=1.5)


def test_the_study_writes_the_sheets(tmp_path, monkeypatch):
    def run(*words):
        args = ["volume_study", *words, "--out", str(tmp_path)]
        monkeypatch.setattr("sys.argv", args)
        volume_study.main()

    run("akimbo", "--build", "child", "--yaw", "30")
    run("--board", "waiting", "late")
    made = {path.name for path in tmp_path.iterdir()}
    assert made == {"akimbo-maps.png", "akimbo-light.png", "board.png"}
    with Image.open(tmp_path / "akimbo-light.png") as page:
        assert page.width > 3 * page.height / 2
    with pytest.raises(SystemExit):
        run()
