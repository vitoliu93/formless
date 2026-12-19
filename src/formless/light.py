"""Light on a solid: shade and cast shadows from its depth and its normals."""

from array import array
from math import atan2, ceil, hypot, isfinite

from PIL import Image as Pictures
from PIL import ImageChops, ImageDraw, ImageFilter
from PIL.Image import Image

from .stances import GROUND
from .volume import PARTS, UP, Rod, S, Solid, add, calc, dot, kind_of, reach_of, square

Sun = tuple[float, float, float]
THICK = {
    "head": 130,
    "hair": 50,
    "torso": 100,
    "pelvis": 100,
    "skirt": 100,
    "upper_arm": 40,
    "forearm": 28,
    "hand": 22,
    "thigh": 60,
    "shin": 44,
    "foot": 44,
}
"""How far each part goes back from its front. The depth image holds only the front."""
JOINT = 45
"""Two parts of one limb throw no shadow on each other nearer than this."""
SOFT = 2
"""Pixels on each side of the edge of a part that throws a shadow."""
EDGE = 4.0
"""Beyond this depth a ray is fully in or out of the shadow."""
SLOPE = 0.25
"""How much of its depth the ground shows. The camera is level with the ground, so a
true view would show the shadow as a line."""
CELL = 4


def sunlight(sun: Sun) -> Sun:
    size = hypot(*sun) if len(sun) == 3 else 0
    if not isfinite(size) or size < 1e-9:
        raise ValueError("sun 需要三个有限的数，不能全为 0")
    return tuple(c / size for c in sun)


def table(of, missing=0) -> list[int]:
    """A lookup table from the number of a part to a value."""
    found = {number: of(part) for part, number in PARTS.items()}
    return [found.get(v, missing) for v in range(256)]


def mass(part: str) -> int:
    """Parts of one round mass have one number. They throw no shadow on each other."""
    kind = kind_of(part)
    if kind == "body":
        return 1
    return 2 if kind in ("head", "hair") else 2 + PARTS[part]


def limb(part: str) -> int:
    return sorted({kind_of(p) for p in PARTS}).index(kind_of(part))


def behind(solid: Solid, size, box=None, tube=0.2) -> Image:
    """Z of the back of each part. Its edge, where the front turns away, is thin.

    `tube` is the thickness of the edge of the skirt, as a share of its full one.
    """

    def small(image):
        return image.resize(size, Pictures.Resampling.NEAREST, box)

    return calc(
        lambda i: i.z - i.thick * i.max(i.out / 127.5 - 1, i.least),
        least=calc(
            lambda i: 0.2 + (tube - 0.2) * (i.part == PARTS["skirt"]),
            part=small(solid.part),
        ),
        z=small(solid.depth),
        thick=small(solid.part).point(table(lambda p: THICK[p.partition(".")[2] or p])),
        out=small(solid.normal.getchannel("B")),
    )


def ray_to_rod(rod: Rod, sun: Sun):
    """How deep a ray to the sun goes into a rod, from `start` on, as a formula."""
    along = add(rod.b, (-1, rod.a))
    size = hypot(*along) or 1.0
    axis = tuple(c / size for c in along)
    # The rod is flat toward the viewer. Stretch that direction until it is round.
    flat = square((0.0, 0.0, 1.0), axis) if abs(axis[2]) < 0.99 else UP
    more = sum(rod.wide) / 2 / rod.radius - 1 if abs(axis[2]) < 0.99 else 0.0
    ray = add(sun, (more * dot(sun, flat), flat))
    a, b, e = dot(ray, ray), dot(ray, along), dot(along, along)
    apart = max(a * e - b * b, 1e-6)

    def formula(i):
        r = i.x - rod.a[0], i.y - rod.a[1], i.z - rod.a[2]
        out = more * dot(r, flat)
        r = tuple(p + out * q for p, q in zip(r, flat, strict=True))
        c, f = dot(ray, r), dot(along, r)
        share = i.max(i.min((a * f - b * c) / apart, 1), 0)
        t = i.max((share * b - c) / a, i.start)
        share = i.max(i.min((f + t * b) / max(e, 1e-6), 1), 0)
        gap = [p + t * q - share * v for p, q, v in zip(r, ray, along, strict=True)]
        wide = rod.wide[0] + (rod.wide[1] - rod.wide[0]) * share
        return wide - dot(gap, gap) ** 0.5

    return formula


def ray_to_egg(egg, sun: Sun):
    """The same for an ellipsoid. In its own axes and sizes it is a ball."""
    rows = [tuple(c / n for c in v) for v, n in zip(egg.axes, egg.sizes, strict=True)]
    ray = [dot(row, sun) for row in rows]
    a = dot(ray, ray)

    def formula(i):
        r = i.x - egg.centre[0], i.y - egg.centre[1], i.z - egg.centre[2]
        r = [dot(row, r) for row in rows]
        t = i.max(dot(ray, r) * (-1 / a), i.start)
        gap = [p + t * q for p, q in zip(r, ray, strict=True)]
        return (1 - dot(gap, gap) ** 0.5) * min(egg.sizes)

    return formula


def shadowed(solid: Solid, box, sun: Sun) -> Image:
    """How deep a ray to the sun goes into another part, at half the size.

    It is above 0 in the shadow. The whole round parts throw the shadow, also where
    another part hides them from the viewer. Other surfaces are read from the images.
    """
    size = w, h = tuple(ceil((box[i + 2] - box[i]) / S) for i in (0, 1))
    z, part = (
        im.resize(size, Pictures.Resampling.NEAREST, box)
        for im in (solid.depth, solid.part)
    )
    own, joined = part.point(table(mass)), part.point(table(limb))
    round_parts = getattr(solid, "parts", ())
    deep = seen_shadow(solid, box, sun, z, own, joined, {p.part for p in round_parts})
    row = array("f", (box[0] / S + k + 0.5 for k in range(w))).tobytes()
    column = array("f", (GROUND - box[1] / S - k - 0.5 for k in range(h))).tobytes()
    x = Pictures.frombytes("F", (w, 1), row).resize(size)
    y = Pictures.frombytes("F", (1, h), column).resize(size)
    for item in round_parts:
        name = "hair" if item.part == "tail" else item.part
        window = shaded_window(item, sun, box, size)
        if window is None:
            continue
        # The skirt lies on the thighs.
        bare = mass("torso") if name.endswith("thigh") else 0
        free = own.point([v not in (0, mass(name), bare) for v in range(256)])
        ray = ray_to_rod if isinstance(item, Rod) else ray_to_egg
        # The drawing may put a part over this one although its bone is farther back.
        # The part on top gets no shadow from what is under it.
        over = shaded_window(item, (0.0, 0.0, 1.0), box, size)
        if over:
            places = {k: im.crop(over) for k, im in (("x", x), ("y", y), ("z", z))}
            ahead = calc(ray(item, (0.0, 0.0, 1.0)), start=1, **places)
            under = calc(lambda i: i.ahead > 0, ahead=ahead).point(lambda v: v * 255)
            free.paste(0, over[:2], under.convert("L"))
        free = free.crop(window)
        if not free.getbbox():
            continue
        start = [JOINT if v == limb(name) else 1 for v in range(256)]
        into = ray(item, sun)
        shade = calc(
            lambda i, into=into: i.max(i.deep, i.free * into(i) - (1 - i.free) * EDGE),
            start=joined.crop(window).point(start),
            free=free,
            **{k: im.crop(window) for k, im in (("x", x), ("y", y), ("z", z))},
            deep=deep.crop(window),
        )
        deep.paste(shade, window[:2])
    return calc(lambda i: i.max(i.min(i.deep, EDGE), -EDGE), deep=deep)


def shaded_window(item, sun: Sun, box, size):
    """The part of the picture that the shadow of this solid can reach."""
    low_x, high_x, low_y, high_y = reach_of(item)
    x0, x1 = (int(v - box[0] / S) for v in (low_x - EDGE, high_x + EDGE + 1))
    y0, y1 = (int(GROUND - box[1] / S - v) for v in (high_y + EDGE, low_y - EDGE - 1))
    window = (
        0 if sun[0] > 0 else max(0, x0),
        0 if sun[1] < 0 else max(0, y0),
        size[0] if sun[0] < 0 else max(0, min(size[0], x1)),
        size[1] if sun[1] > 0 else max(0, min(size[1], y1)),
    )
    return window if window[0] < window[2] and window[1] < window[3] else None


def seen_shadow(solid, box, sun: Sun, z, own, joined, skip) -> Image:
    """The same for what the images show, without the parts in `skip`."""
    sx, sy, sz = sun
    size = w, h = z.size
    dark = Pictures.new("F", size, -EDGE)
    if hypot(sx, sy) < 1e-3:
        return dark
    throws = table(lambda p: 0 if p in skip or p == "hair" and skip else mass(p))
    part = solid.part.resize(size, Pictures.Resampling.NEAREST, box)
    thrower = part.point(throws)
    # A thin rim at the edge of another part throws a shadow with teeth.
    body = thrower.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    thrower = ImageChops.darker(thrower, body)
    if not thrower.getbbox():
        return dark
    # The skirt is a tube around the legs, so no light comes past its edge.
    back = behind(solid, size, box, 1.0)
    low, high = solid.depth.crop(box).getextrema()
    reach = high - low + max(THICK.values())
    # How far a pixel is inside of the throwers, so that their edge is a clean line.
    inside = thrower.point(lambda v: 255 * (v > 0))
    inside = calc(
        lambda i: (i.share / 255 - 0.5) * (2 * SOFT + 1),
        share=inside.filter(ImageFilter.BoxBlur(SOFT)).convert("F"),
    )
    # Just outside of its edge a thrower goes on with the same depth.
    grow = ImageFilter.MaxFilter(2 * SOFT + 1)
    far = calc(lambda i: i.z - (i.part == 0) * 1e6, z=z, part=thrower).filter(grow)
    front = calc(
        lambda i: i.z * (i.part > 0) + i.far * (i.part == 0),
        z=z,
        far=far,
        part=thrower,
    )
    rear = calc(lambda i: -i.z - (i.part == 0) * 1e6, z=back, part=thrower).filter(grow)
    back = calc(
        lambda i: i.z * (i.part > 0) - i.far * (i.part == 0),
        z=back,
        far=rear,
        part=thrower,
    )
    other = calc(
        lambda i: i.part + (i.part == 0) * i.grown,
        part=thrower,
        grown=thrower.filter(grow),
    )
    most = max(abs(sx), abs(sy))
    for k in range(1, max(size)):
        t = k / most
        across, down = t * sx, -t * sy
        dx, dy = round(across), round(down)
        if abs(dx) >= w or abs(dy) >= h or abs(t * sz) > reach:
            break
        here = max(0, -dx), max(0, -dy), min(w, w - dx), min(h, h - dy)
        there = here[0] + dx, here[1] + dy, here[2] + dx, here[3] + dy
        part_size = here[2] - here[0], here[3] - here[1]
        move = 1, 0, here[0] + across, 0, 1, here[1] + down
        edge = inside.transform(
            part_size,
            Pictures.Transform.AFFINE,
            move,
            Pictures.Resampling.BILINEAR,
            fillcolor=-EDGE,
        )

        def formula(i, near=t < JOINT, rise=t * sz):
            met = (i.other > 0) * (i.other != i.own)
            if near:
                met = met * (i.limb != i.joined)
            deep = i.min(i.front - i.z - rise - 2, i.z + rise - i.back)
            return i.max(i.dark, met * i.min(deep, i.edge) - (1 - met) * EDGE)

        lit = calc(
            formula,
            dark=dark.crop(here),
            z=z.crop(here),
            own=own.crop(here),
            joined=joined.crop(here),
            edge=edge,
            other=other.crop(there),
            limb=joined.crop(there),
            front=front.crop(there),
            back=back.crop(there),
        )
        dark.paste(lit, here[:2])
    return dark


def shade(solid: Solid, sun: Sun, ambient: float = 0.25) -> Image:
    """Light from the sun on the figure, 0 dark to 255 bright."""
    sx, sy, sz = sun = sunlight(sun)
    if not 0 <= ambient <= 1:
        raise ValueError("ambient 需要 0 至 1 之间的数")
    page = Pictures.new("L", solid.size, 0)
    box = solid.mask.getbbox()
    if box is None:
        return page
    size = box[2] - box[0], box[3] - box[1]
    deep = shadowed(solid, box, sun)
    # At the edge of a part a small pixel may belong to the part beside it.
    nearest = Pictures.Resampling.NEAREST
    part = solid.part.crop(box)
    coarse = solid.part.resize(deep.size, nearest, box).resize(size, nearest)
    deep = calc(
        lambda i: i.max(i.deep, (i.part != i.coarse) * (i.wide + EDGE) - EDGE),
        deep=deep.resize(size, Pictures.Resampling.BILINEAR),
        wide=deep.filter(ImageFilter.MaxFilter(3)).resize(size, nearest),
        part=part,
        coarse=coarse,
    )
    dark = calc(lambda i: i.max(i.min(i.deep, 1), 0), deep=deep)

    def formula(i):
        x, y, z = (n / 127.5 - 1 for n in (i.x, i.y, i.z))
        direct = i.max((x * sx + y * sy + z * sz) / (x * x + y * y + z * z) ** 0.5, 0)
        return 255 * (ambient + (1 - ambient) * direct * (1 - i.dark)) + 0.5

    channels = dict(zip("xyz", solid.normal.crop(box).split(), strict=True))
    lit = calc(formula, dark=dark, **channels).convert("L")
    page.paste(lit, box[:2], solid.mask.crop(box))
    return page


def cast(solid: Solid, sun: Sun) -> Image:
    """The shadow on the ground, 255 in the shadow. It has the size of the figure."""
    sx, sy, sz = sunlight(sun)
    page = Pictures.new("L", solid.size, 0)
    box = solid.mask.getbbox()
    # From below the ground the sun throws no shadow on it.
    if box is None or sy < 1e-3:
        return page
    pen = ImageDraw.Draw(page)
    small = tuple(n // CELL for n in solid.size)
    z, part = (
        im.resize(small, Pictures.Resampling.NEAREST)
        for im in (solid.depth, solid.part)
    )
    depths, parts = z.get_flattened_data(), part.get_flattened_data()
    backs = behind(solid, small).get_flattened_data()
    feet = {PARTS[f"{side}.foot"] for side in ("left", "right")}
    soles = [d for d, p in zip(depths, parts, strict=True) if p in feet]
    floor = sum(soles) / len(soles) if soles else 0.0
    ground = S * GROUND
    away = -sx / sy, -SLOPE * sz / sy
    for k, number in enumerate(parts):
        if not number:
            continue
        row, column = divmod(k, small[0])
        rise = max(0, ground - CELL * (row + 1))
        # Both feet are drawn on one line. Depth counts only above them.
        share = min(1.0, rise / (S * 60))
        x = CELL * column + rise * away[0]
        y = ground + rise * away[1] + S * SLOPE * (depths[k] - floor) * share
        deep = S * SLOPE * (depths[k] - backs[k]) * max(share, 0.3)
        up = CELL * away[0], CELL * away[1]
        pen.polygon(box_shadow(x, y, (CELL, 0), up, (0, -deep)), 255)
    return page


def box_shadow(x: float, y: float, *sides):
    """The outline of a flat box: a corner, and the three sides that leave it."""
    up = []
    for dx, dy in sides:
        if dy < 0 or dy == 0 and dx < 0:
            x, y, dx, dy = x + dx, y + dy, -dx, -dy
        up.append((dx, dy))
    up.sort(key=lambda side: atan2(side[1], side[0]))
    outline = []
    for sign in (1, -1):
        for dx, dy in up:
            outline.append((x, y))
            x, y = x + sign * dx, y + sign * dy
    return outline
