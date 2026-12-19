import sys
from dataclasses import fields
from itertools import combinations, pairwise
from math import dist, hypot, isfinite

import pytest
from PIL import Image, ImageChops, ImageDraw

from formless import figure as drawing
from formless import volume
from formless.builds import BUILDS
from formless.figure import figure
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
NEAREST = Image.Resampling.NEAREST
LIMB_OF = ("upper_arm", "forearm", "hand"), ("thigh", "shin", "foot")


def locals_of_figure(run, *args):
    """Call `run` and keep the variables of the `figure` in it.

    So no test repeats the rules of the drawing.
    """
    kept = {}

    def watch(*_):
        kept.update(sys._getframe(1).f_locals)

    monitor, code = sys.monitoring, drawing.figure.__code__
    event = monitor.events.PY_RETURN
    tool = next(i for i in range(6) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, "order")
    monitor.register_callback(tool, event, watch)
    monitor.set_local_events(tool, code, event)
    try:
        kept["result"] = run(*args)
    finally:
        monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, event, None)
        monitor.free_tool_id(tool)
    return kept


def visible(kept):
    """(name, whole area, area that shows) of every part of the drawing."""
    cover, sort = kept["cover"], kept["sort"]
    sides = ("right", "left") if kept["flip"] else ("left", "right")
    names = {}
    for side, arm, leg in zip(
        sides,
        (kept["far"], kept["near"]),
        (kept["left_leg"], kept["right_leg"]),
        strict=True,
    ):
        for shapes, limbs in zip((arm, leg), LIMB_OF, strict=True):
            for shape, limb in zip(shapes, limbs, strict=True):
                names[id(shape)] = f"{side}.{limb}"
    names |= {id(kept[k]): "trunk" for k in ("torso", "neck", "skirt")}
    names |= {id(q): "head" for q in (kept["profile"], *kept["hair"])}
    found = []
    groups = [parts for _, parts, _ in kept["groups"]]
    tail = kept["tail"]
    for g, parts in enumerate(groups):
        for part in parts:
            area = cover([part])
            if sort:
                key = id(tail) if any(part is q for q in tail) else id(part)
                hidden = kept["hides"][key]
            else:
                above = [q for later in groups[g + 1 :] for q in later]
                if names[id(part)] == "trunk":
                    above = [q for q in above if id(q) not in kept["ducked"]]
                above = kept["nearer"].get(id(part), above)
                above = [*above, *kept["ducked"].get(id(part), [])]
                if id(part) in kept["doubled"]:
                    above.append(kept["doubled"][id(part)])
                hidden = cover(above)
            found.append((names[id(part)], area, ImageChops.subtract(area, hidden)))
    if kept["flip"]:
        way = Image.Transpose.FLIP_LEFT_RIGHT
        found = [(n, a.transpose(way), b.transpose(way)) for n, a, b in found]
    return found


def union(areas):
    out = Image.new("L", drawing.SIZE, 0)
    for area in filter(None, areas):
        out = ImageChops.lighter(out, area)
    return out


def count(area):
    return area.histogram()[255]


def unit_of(name):
    """An arm or a leg is one unit: its own parts join and do not overlap."""
    side, _, limb = name.partition(".")
    if not limb:
        return {"torso": "trunk", "pelvis": "trunk", "skirt": "trunk"}.get(
            name, "head" if name in ("hair", "tail") else name
        )
    return f"{side}.{'arm' if limb in LIMB_OF[0] else 'leg'}"


def bodies(stance, build, yaw):
    """The area of every solid of `volume`, by unit, before any covers another."""
    breeze = shot(stance, 180, build).breeze
    s = shot(stance, yaw, build)
    under, skirt, over = volume.solids(solve(s, build), s, build, breeze)
    size = drawing.SIZE
    canvas = volume.Canvas((0, 0, 2 * size[0], 2 * size[1]))
    found = {"trunk": Image.new("L", size, 0)}
    ImageDraw.Draw(found["trunk"]).polygon([(x, GROUND - y) for x, y in skirt], 255)
    for item in (*under, *over):
        surface = (
            volume.rod_surface if isinstance(item, volume.Rod) else volume.egg_surface
        )
        window = canvas.window(*volume.reach_of(item))
        if window is None:
            continue
        hit = surface(item, canvas.x.crop(window), canvas.y.crop(window))[0]
        page = Image.new("L", canvas.size, 0)
        page.paste(volume.chosen(hit), window[:2])
        unit = unit_of(item.part)
        found[unit] = union([found.get(unit), page.resize(size, NEAREST)])
    return found


def agreement(stance, build, yaw):
    """Overlap pixels, those on which both agree, and the disputes between units.

    A pixel counts when the part that the drawing shows there is also one of the
    solids there, over or under a solid of another unit. The last two numbers count
    every overlap of the drawing, also where the two outlines differ.
    """
    kept = locals_of_figure(volume.solid, stance, build, yaw)
    parts = visible(kept)
    units = sorted({unit_of(name) for name, *_ in parts})
    whole = {u: union(a for n, a, _ in parts if unit_of(n) == u) for u in units}
    shows = {u: union(b for n, _, b in parts if unit_of(n) == u) for u in units}
    part = kept["result"].part.resize(drawing.SIZE, NEAREST)
    body = bodies(stance, build, yaw)
    mine = {
        u: part.point(
            [
                255
                if i in {k for n, k in volume.PARTS.items() if unit_of(n) == u}
                else 0
                for i in range(256)
            ]
        )
        for u in units
    }
    total = agreed = wide_total = wide_agreed = 0
    disputes = {}
    for a in units:
        rest = union(whole[b] for b in units if b != a)
        others = union(shows[b] for b in units if b != a)
        only = ImageChops.subtract(ImageChops.darker(shows[a], rest), others)
        wide_total += count(only)
        wide_agreed += count(ImageChops.darker(only, mine[a]))
        beside = union(body[b] for b in units if b != a)
        only = ImageChops.darker(only, ImageChops.darker(body[a], beside))
        total += count(only)
        agreed += count(ImageChops.darker(only, mine[a]))
        for b in units:
            wrong = count(ImageChops.darker(only, mine[b])) if b != a else 0
            if wrong:
                disputes[a, b] = wrong
    return total, agreed, disputes, wide_total, wide_agreed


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
    assert [f.name for f in fields(body)] == ["size", "mask", "depth", "normal", "part"]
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
    kept = locals_of_figure(volume.solid, posed(name), FLAT, 0)
    drawn = [part for _, parts, _ in kept["groups"] for part in parts]
    locks = union(
        shows
        for part, (_, _, shows) in zip(drawn, visible(kept), strict=True)
        if any(part is lock for lock in kept["tail"])
    )
    part = kept["result"].part.resize(drawing.SIZE, NEAREST)
    locks = ImageChops.darker(locks, part.point(lambda v: 255 if v else 0))
    hair = part.point([255 * (v == volume.PARTS["hair"]) for v in range(256)])
    assert count(locks) > 4000
    assert count(ImageChops.darker(locks, hair)) / count(locks) > 0.8


@pytest.mark.parametrize("name", [*INTENTS, *POSES])
def test_order_of_the_parts_is_the_order_in_the_drawing(name):
    s = posed(name)
    results = [agreement(s, FLAT, yaw) for yaw in YAWS]
    total, agreed = (sum(r[i] for r in results) for i in (0, 1))
    assert total > 40000
    assert agreed / total >= 0.95, [r[2] for r in results]


@pytest.mark.parametrize("build", [b for b in BUILDS if b != "standard"])
@pytest.mark.parametrize("name", ["wind", "late", "akimbo"])
def test_order_holds_for_other_builds(name, build):
    s = posed(name, BUILDS[build])
    results = [agreement(s, BUILDS[build], yaw) for yaw in YAWS]
    total, agreed = (sum(r[i] for r in results) for i in (0, 1))
    assert agreed / total >= 0.95, [r[2] for r in results]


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
