"""Light on a solid: shade and cast shadows from its depth and its normals."""

from math import atan2, ceil, hypot, isfinite

from PIL import Image as Pictures
from PIL import ImageDraw
from PIL.Image import Image

from .stances import GROUND
from .volume import PARTS, S, Solid, calc, kind_of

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
STEP = 2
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


def behind(solid: Solid, size, box=None) -> Image:
    """Z of the back of each part. Its edge, where the front turns away, is thin."""

    def small(image):
        return image.resize(size, Pictures.Resampling.NEAREST, box)

    return calc(
        lambda i: i.z - i.thick * i.max(i.out / 127.5 - 1, 0.2),
        z=small(solid.depth),
        thick=small(solid.part).point(table(lambda p: THICK[p.partition(".")[2] or p])),
        out=small(solid.normal.getchannel("B")),
    )


def shadowed(solid: Solid, box, sun: Sun) -> Image:
    """1 where a ray to the sun meets another part, at half the size of the picture."""
    sx, sy, sz = sun
    size = w, h = tuple(ceil((box[i + 2] - box[i]) / S) for i in (0, 1))
    z, part = (
        im.resize(size, Pictures.Resampling.NEAREST, box)
        for im in (solid.depth, solid.part)
    )
    own, joined = part.point(table(mass)), part.point(table(limb))
    back = behind(solid, size, box)
    dark = Pictures.new("F", size, 0)
    level = hypot(sx, sy)
    if level < 1e-3:
        return dark
    low, high = solid.depth.crop(box).getextrema()
    deep = high - low + max(THICK.values())
    for k in range(1, int(hypot(*size) / STEP)):
        dx, dy = round(k * STEP * sx / level), round(-k * STEP * sy / level)
        # The length of the ray up to the pixel itself, so that steps leave no teeth.
        t = (dx * sx - dy * sy) / level**2
        if abs(dx) >= w or abs(dy) >= h or abs(t * sz) > deep:
            break
        here = max(0, -dx), max(0, -dy), min(w, w - dx), min(h, h - dy)
        there = here[0] + dx, here[1] + dy, here[2] + dx, here[3] + dy
        lit = calc(
            lambda i, near=t < JOINT, rise=t * sz: i.max(
                i.dark,
                (i.other > 0)
                * (i.other != i.own)
                * ((i.limb != i.joined) if near else 1)
                * (i.front > i.z + rise + 2)
                * (i.back < i.z + rise),
            ),
            dark=dark.crop(here),
            z=z.crop(here),
            own=own.crop(here),
            joined=joined.crop(here),
            other=own.crop(there),
            limb=joined.crop(there),
            front=z.crop(there),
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
    dark = shadowed(solid, box, sun).resize(size, Pictures.Resampling.BILINEAR)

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
