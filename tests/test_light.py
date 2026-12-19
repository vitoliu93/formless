from dataclasses import replace
from functools import cache
from math import hypot

import pytest
from PIL import Image, ImageChops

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


def test_folded_arms_throw_a_shadow_on_the_chest():
    body = figure("late")
    sun = (-0.5, 0.6, 0.62)
    image = light.shade(body, sun)
    arms = {volume.PARTS[p] for p in ARMS}
    bare_part = body.part.point([0 if v in arms else v for v in range(256)])
    bare_mask = bare_part.point(lambda v: 255 if v else 0)
    bare = light.shade(replace(body, part=bare_part, mask=bare_mask), sun)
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
