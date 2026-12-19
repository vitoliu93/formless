"""Depth, surface normal and body part of every pixel of a posed figure.

Each part is a round solid on its bones. Toward the viewer it is as thick as the
check radius in `sound`. Across the picture it is as wide as the drawn limb, because
the mask is the silhouette of the drawing and that is wider than the check radius.
"""

from array import array
from dataclasses import dataclass
from itertools import pairwise
from math import acos, ceil, cos, degrees, floor, hypot, radians, sin
from types import SimpleNamespace

from PIL import Image as Pictures
from PIL import ImageChops, ImageMath
from PIL.Image import Image

from .anatomy import smooth
from .figure import figure
from .lens import shot
from .mannequin import FLAT, Build, Depth, Point, solve
from .sound import ARM_BONES, LEG_BONES, mix
from .stances import GROUND, Stance
from .stances import build as front

SIDES = ("left", "right")
LIMBS = ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")
PARTS: dict[str, int] = {
    name: i
    for i, name in enumerate(
        (
            "head",
            "torso",
            "pelvis",
            *(f"{side}.{limb}" for side in SIDES for limb in LIMBS),
            "hair",
            "skirt",
        ),
        1,
    )
}
NUMBERS = PARTS | {"tail": len(PARTS) + 1}
"""The tail of the hair has its own number only while the solids are drawn."""
S = 2
FAR = -1e6
UP = (0.0, 1.0, 0.0)
NEVER, BY_SURFACE, ALWAYS = "never", "by surface", "always"
TAIL_OFF = 70
"""How far the tail lies from the spine of the standard build."""
FLATTENING = 0.62
"""The drawn body seen from the side is this share of its width from the front."""
HAIRLINE = -0.1
"""The face is where the skull looks away from its crown and its back by this much."""
WIDE = {
    "upper_arm": (27, 19),
    "forearm": (18, 11),
    "hand": (10, 15),
    "thigh": (38, 25),
    "shin": (29, 13),
    "foot": (22, 12),
}
"""Half the drawn width of each limb at its two ends, for the standard build."""


@dataclass(frozen=True)
class Solid:
    size: tuple[int, int]
    mask: Image
    depth: Image
    normal: Image
    part: Image


@dataclass(frozen=True)
class Figure(Solid):
    """A solid that also keeps its round parts, with those that others hide."""

    parts: tuple


@dataclass(frozen=True)
class Rod:
    """A round rod. `radius` is its thickness in depth, `wide` its drawn width."""

    part: str
    a: Point
    b: Point
    radius: float
    wide: tuple[float, float]


@dataclass(frozen=True)
class Egg:
    """An ellipsoid: its centre, the bone in it, and three square axes, each with a size."""

    part: str
    centre: Point
    core: tuple[Point, Point]
    axes: tuple[Point, Point, Point]
    sizes: tuple[float, float, float]


def calc(formula, **images):
    """Run a formula on whole images. It returns one image or a tuple of images."""
    out = ImageMath.lambda_eval(lambda args: formula(SimpleNamespace(**args)), **images)
    return tuple(o.im for o in out) if isinstance(out, tuple) else out


def add(p: Point, *terms) -> Point:
    return tuple(c + sum(k * v[i] for k, v in terms) for i, c in enumerate(p))


def dot(a: Point, b: Point) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def square(v: Point, *others: Point) -> Point:
    """The unit vector of v after its share along each other unit vector is removed."""
    for other in others:
        v = add(v, (-dot(v, other), other))
    size = hypot(*v)
    return tuple(c / size for c in v)


def cross(a: Point, b: Point) -> Point:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def facing(angle: float) -> Point:
    """Where a part that is turned by this angle looks. 90 is picture left."""
    return -sin(radians(angle)), 0.0, cos(radians(angle))


def head_axes(s: Stance) -> tuple[Point, Point]:
    """Where the face points and where the crown points."""
    depth = s.depth or Depth()
    level = facing(depth.head)
    pitch, roll = radians(s.pitch), radians(depth.tilt)
    face = add((0.0, 0.0, 0.0), (cos(pitch), level), (sin(pitch), UP))
    crown = square(UP, level)
    crown = add((0.0, 0.0, 0.0), (cos(pitch), crown), (-sin(pitch), level))
    return face, add(
        (0.0, 0.0, 0.0), (cos(roll), crown), (sin(roll), cross(crown, face))
    )


def limbs(points: dict[str, Point], build: Build) -> list[Rod]:
    """The arms and the legs. The check radii come from `sound`."""
    found = []
    for side in SIDES:
        rows = zip(LIMBS[:5], (*ARM_BONES, *LEG_BONES), strict=True)
        for limb, (_, a, b, radius) in rows:
            by = build.arm[2] / FLAT.arm[2] if limb == "hand" else build.limb
            found.append(
                Rod(
                    f"{side}.{limb}",
                    points[f"{side}.{a}"],
                    points[f"{side}.{b}"],
                    radius * build.limb,
                    tuple(w * by for w in WIDE[limb]),
                )
            )
        heel, toe, ankle = (points[f"{side}.{k}"] for k in ("heel", "toe", "ankle"))
        along = square(add(toe, (-1, heel)))
        off_sole = square(add(ankle, (-1, heel)), along)
        w0, w1 = (w * build.ankle / FLAT.ankle for w in WIDE["foot"])
        found.append(
            Rod(
                f"{side}.foot",
                add(heel, (w0, off_sole), (w0 / 2, along)),
                add(toe, (w1, off_sole), (-w1 / 2, along)),
                LEG_BONES[1][3] * build.limb,
                (w0, w1),
            )
        )
    return found


def masses(points: dict[str, Point], build: Build) -> list[Egg]:
    """The head, the torso and the pelvis."""
    skull = hypot(*build.temple)
    chest, waist = points["chest"], points["waist"]
    spine = square(add(chest, (-1, waist)))
    across = square(add(points["right.shoulder"], (-1, points["left.shoulder"])), spine)
    hips = square(add(points["right.hip"], (-1, points["left.hip"])))
    rise = square(UP, hips)
    by = build.pelvis / FLAT.pelvis
    return [
        Egg(
            "head",
            points["head"],
            (points["head"], points["head"]),
            ((1.0, 0.0, 0.0), UP, (0.0, 0.0, 1.0)),
            (skull, skull, skull),
        ),
        Egg(
            "torso",
            mix(waist, chest, 0.5),
            (waist, chest),
            (across, spine, cross(across, spine)),
            (0.95 * build.shoulder, 0.8 * build.spine[1], build.trunk),
        ),
        Egg(
            "pelvis",
            points["pelvis"],
            (points["pelvis"], waist),
            (hips, rise, cross(hips, rise)),
            (93 * by, 80 * by, build.trunk),
        ),
    ]


def rooms(part: str, stance: Stance) -> dict[str, float | str]:
    """How far a part may be behind each other part and still cover it.

    These are the rules of the pencil drawing. Without an entry, the nearer bone wins.
    """
    away = max(0.0, -cos(radians(stance.depth.head))) if stance.depth else 0.0
    face = 25 - 90 * away
    room = {
        "body": {"left.leg": 60, "right.leg": 60, "body": BY_SURFACE},
        "tail": {"body": -25, "tail": BY_SURFACE},
        "head": {"body": 60, "tail": ALWAYS},
        "hair": {"body": 60, "tail": ALWAYS, "hair": ALWAYS, "head": NEVER},
        "arm": {"body": 10, "head": face, "hair": face},
        "leg": {},
    }
    side, _, limb = part.partition(".")
    if not limb:
        return room["body" if kind_of(part) == "body" else part]
    other = "right" if side == "left" else "left"
    hand = 25 if limb == "hand" else 0
    return room[kind_of(part).partition(".")[2]] | {
        kind_of(part): BY_SURFACE,
        f"{other}.upper_arm": hand,
        f"{other}.forearm": hand,
        f"{other}.hand": hand - 25,
    }


def fixed_order(s: Stance) -> bool:
    """Is this view near the first drawings? Then the pencil layers do not move."""
    if not s.depth:
        return True
    way = -1 if sum(sin(radians(a)) for a in s.depth.turn) < 0 else 1
    hips, chest, head = (way * a for a in (*s.depth.turn, s.depth.head))
    return 39 <= hips <= 56 and 24 <= chest <= 56 and 39 <= head <= 86


def fixed_rooms(part: str, points, hangs: bool) -> dict[str, str]:
    """The fixed layers: a far arm, the legs, the tail, the body, the head, a near arm."""
    side, _, limb = part.partition(".")
    if part == "tail":
        return {"body": ALWAYS if hangs else NEVER}
    if limb not in LIMBS[:3]:
        return {}

    def ahead(a, b):
        _, y, z = mix(points[f"{side}.{a}"], points[f"{side}.{b}"], 0.5)
        spine = (points[k] for k in ("pelvis", "waist", "chest", "neck"))
        return z > min(spine, key=lambda q: abs(q[1] - y))[2]

    _, a, b, _ = ARM_BONES[LIMBS.index(limb)]
    over = ahead(a, b)
    # A forearm whose hand is behind the back goes behind the body with it.
    body = over and (limb != "forearm" or ahead("wrist", "hand"))
    kinds = ("left.leg", "right.leg", "head", "hair", "tail")
    return {
        **dict.fromkeys(kinds, ALWAYS if over else NEVER),
        "body": ALWAYS if body else NEVER,
        **({"tail": NEVER} if hangs else {}),
    }


def slack(points) -> float:
    """How far hair leaves the back to hang straight down, 0 to 1, by torso lean."""
    lean = add(points["chest"], (-1, points["pelvis"]))
    t = (degrees(acos(lean[1] / hypot(*lean))) - 35) / 30
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def neck(points: dict[str, Point], build: Build) -> Rod:
    top = mix(points["neck"], points["head"], 0.48)
    wide = 29 * build.limb, 26 * build.limb
    return Rod("torso", points["chest"], top, 26 * build.limb, wide)


def hair(points, s: Stance, build: Build, breeze: float) -> tuple[Egg, list[Rod]]:
    """The cap on the skull, and the tail that the wind moves away from the face."""
    face, crown = head_axes(s)
    size = build.head
    centre = add(points["head"], (-14 * size, face), (20 * size, crown))
    cap = Egg(
        "hair",
        centre,
        (points["head"], points["head"]),
        (face, crown, cross(face, crown)),
        (73 * size, 76 * size, 68 * size),
    )
    body = facing(s.depth.turn[1]) if s.depth else square((face[0], 0.0, face[2]))
    back = tuple(-c for c in body)
    spine = [points[k] for k in ("pelvis", "waist", "chest", "neck")]
    loose = slack(points)
    blow = breeze * (1 - loose)
    length = 330 * (1 + 0.3 * blow) * build.spine[1] / FLAT.spine[1]
    root = add(points["head"], (-34 * size, face), (6 * size, crown))
    # Seen from the side the hair rests on the back. From behind it falls straight.
    if body[2] < 0:
        pinned = max(0.0, 1 + 2.5 * body[2])
    else:
        pinned = max(0.0, min(1.0, 4.7 * abs(body[0]) - 1))
    by = build.trunk / FLAT.trunk
    wide = build.shoulder / FLAT.shoulder
    side = 1 if back[0] > 0 else -1
    chest = 75 * wide * abs(body[2]) + 28 * by * abs(body[0])
    knots = [root]
    for i in range(1, 5):
        t = i / 4
        swing = radians(74 * blow * min(1.0, 1.6 * t) - 20 * blow * t * t)
        x, y, z = add(
            knots[-1],
            (length / 4 * cos(swing), (0.0, -1.0, 0.0)),
            (length / 4 * sin(swing), back),
        )
        if loose <= 0.8:
            rest = at_height(spine, y)
            low, high = points["waist"][1], points["chest"][1]
            rise = max(0.0, min(1.0, (y - low) / (high - low)))
            edge = rest[0] + side * (48 * by + (chest - 48 * by) * rise)
            x += side * pinned * max(0.0, (edge - x) * side)
            z = rest[2] + TAIL_OFF * by * back[2]
        knots.append((x, max(y, 20.0), z))
    widths = [(w + 14 * blow) * size for w in (48, 41, 35, 27, 9)]
    tail = [
        Rod("tail", a, b, 16 * size, (widths[i], widths[i + 1]))
        for i, (a, b) in enumerate(pairwise(knots))
    ]
    return cap, tail


def at_height(chain, y: float) -> Point:
    """The point of a chain of bones, from low to high, at this height."""
    for a, b in pairwise(chain):
        if y < b[1]:
            return mix(a, b, max(0.0, (y - a[1]) / (b[1] - a[1])))
    return chain[-1]


def skirt_outline(points, s: Stance, build: Build, breeze: float):
    """The skirt in the picture, from the waist over the hips to the hem."""
    turn = radians(s.depth.turn[0]) if s.depth else 0.0
    wide, thick = build.pelvis / FLAT.pelvis, build.trunk / FLAT.trunk
    leg = build.leg[0] / FLAT.leg[0]
    share = hypot(wide * cos(turn), FLATTENING * thick * sin(turn))
    blow = sin(turn)
    if cos(turn) >= 0:
        blow = max(-1.0, min(1.0, blow / sin(radians(40))))
    blow *= breeze
    way = 1 if blow >= 0 else -1
    blow = abs(blow)
    pelvis, waist = points["pelvis"], points["waist"]
    hips = sorted((points[f"{side}.hip"] for side in SIDES), key=lambda q: way * q[0])
    hem = pelvis[1] - 178 * leg
    thighs = []
    for side in SIDES:
        a, b = points[f"{side}.hip"], points[f"{side}.knee"]
        t = (a[1] - hem) / (a[1] - b[1]) if a[1] - b[1] > 1 else 1.0
        thighs.append(way * mix(a, b, min(1.0, max(0.0, t)))[0])
    near = min(thighs) - 50 * share + 14 * wide * blow
    far = max(thighs) + 46 * share + 105 * wide * blow
    out = max(41 * share, 38 * build.limb)
    low = [
        (near + (far - near) * t, hem + 58 * leg * blow * t**1.6)
        for t in (i / 10 for i in range(11))
    ]
    outline = [
        (waist[0] - way * 44 * share, waist[1]),
        (hips[0][0] - way * out, hips[0][1]),
        *((way * x, y) for x, y in low),
        (hips[1][0] + way * (out + 22 * wide * blow), hips[1][1]),
        (waist[0] + way * 44 * share, waist[1]),
    ]
    return smooth(outline)


class Canvas:
    """The pixels of the silhouette, filled solid by solid."""

    def __init__(self, box):
        self.box = box
        self.size = w, h = box[2] - box[0], box[3] - box[1]
        row = array("f", (x / S for x in range(box[0], box[2]))).tobytes()
        column = array("f", (GROUND - y / S for y in range(box[1], box[3]))).tobytes()
        self.x = Pictures.frombytes("F", (w, 1), row).resize((w, h))
        self.y = Pictures.frombytes("F", (1, h), column).resize((w, h))
        self.layers = [Pictures.new("F", self.size, FAR) for _ in range(2)]
        self.layers += [Pictures.new("F", self.size, 0) for _ in range(3)]
        self.part = Pictures.new("L", self.size, 0)

    def window(self, low_x, high_x, low_y, high_y):
        x0, y0, x1, y1 = self.box
        a = max(0, floor(S * low_x) - x0), max(0, floor(S * (GROUND - high_y)) - y0)
        b = (
            min(x1 - x0, ceil(S * high_x) + 1 - x0),
            min(y1 - y0, ceil(S * (GROUND - low_y)) + 1 - y0),
        )
        return (*a, *b) if a[0] < b[0] and a[1] < b[1] else None

    def put(self, window, part, won, *surface):
        for layer, new in zip(self.layers, surface, strict=True):
            layer.paste(new, window[:2], won)
        self.part.paste(NUMBERS[part], window[:2], won)

    def behind_thigh(self, solid) -> bool:
        """Does this arm part go behind a thigh, also where the skirt covers it?"""
        window = self.window(*reach_of(solid))
        if window is None:
            return False
        hit, _, bone, *_ = rod_surface(solid, self.x.crop(window), self.y.crop(window))
        under = self.legs[0].crop(window)
        return any(
            on_it.getbbox() and mean_gap(bone, self.legs[1].crop(window), on_it) < 0
            for side in SIDES
            for on_it in [only(chosen(hit), under, PARTS[f"{side}.thigh"])]
        )

    def show(self, solid, room):
        """Draw one solid where it covers what is there.

        `room` says by part how far the bone of this solid may be behind the other
        bone and still cover it. One answer holds for a whole overlap, as in the
        pencil drawing. The surface then lies on the one that it covers.
        """
        surface = rod_surface if isinstance(solid, Rod) else egg_surface
        window = self.window(*reach_of(solid))
        if window is None:
            return
        hit, z, bone, *normal = surface(solid, self.x.crop(window), self.y.crop(window))
        hit, under = chosen(hit), self.part.crop(window)
        old_z, old_bone = (layer.crop(window) for layer in self.layers[:2])
        nearer = chosen(calc(lambda i: i.z > i.old, z=z, old=old_z))
        lifted = calc(lambda i: i.max(i.z, i.old + 1), z=z, old=old_z)
        won = Pictures.new("L", hit.size, 0)
        for name, number in NUMBERS.items():
            on_it = only(hit, under, number)
            if not on_it.getbbox():
                continue
            least = room.get(name, room.get(kind_of(name), 0))
            if least == BY_SURFACE:
                won = ImageChops.lighter(won, ImageChops.darker(on_it, nearer))
            elif least != NEVER and (
                least == ALWAYS or mean_gap(bone, old_bone, on_it) + least > 0
            ):
                won = ImageChops.lighter(won, on_it)
                z.paste(lifted, (0, 0), on_it)
        won = ImageChops.lighter(won, only(hit, under, 0))
        self.put(window, solid.part, won, z, bone, *normal)

    def drape(self, outline, points, radius):
        """Lay the skirt on the legs and the pelvis, the only solids drawn before it."""
        (_, y0, _, y1), (w, h) = self.box, self.size
        edges = list(pairwise([*outline, outline[0]]))
        rows = []
        for row in range(y0, y1):
            y = GROUND - row / S
            xs = [
                a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
                for a, b in edges
                if (a[1] > y) != (b[1] > y)
            ]
            rows.append((min(xs), max(xs)) if xs else None)
        inside = [i for i, row in enumerate(rows) if row]
        if not inside:
            return
        # Rows above and below the skirt take its first and last width, for the rims.
        rows = [rows[min(max(i, inside[0]), inside[-1])] for i in range(h)]
        # The waves of the hem make the last rows narrow. The cloth there is as wide
        # as above, so its surface has no bumps.
        full = list(rows)
        low = range(inside[0] + 3 * len(inside) // 4, inside[-1] + 1)
        widest = max(low, key=lambda i: rows[i][1] - rows[i][0])
        for i in range(widest + 1, h):
            full[i] = min(full[i - 1][0], rows[i][0]), max(full[i - 1][1], rows[i][1])
        left, right, first, last = (
            Pictures.frombytes("F", (1, h), array("f", side).tobytes()).resize((w, h))
            for side in (*zip(*rows, strict=True), *zip(*full, strict=True))
        )
        high, low = (GROUND - (y0 + i) / S for i in (inside[0], inside[-1]))
        pelvis = points["pelvis"]
        knees = mix(points["left.knee"], points["right.knee"], 0.5)
        run, rise, _ = add(knees, (-1, pelvis))
        long = run * run + rise * rise or 1.0

        def formula(i):
            half = i.max((i.last - i.first) / 2, 1)
            side = i.max(i.min((i.x - i.first) / half - 1, 1), -1)
            beyond = i.max(i.max(i.left - i.x, i.x - i.right), 0)
            lift = i.max(i.max(i.y - high, low - i.y), 0)
            out = i.max(1 - side * side, 0) ** 0.5
            size = (side * side + out * out + 0.16**2) ** 0.5
            down = ((i.x - pelvis[0]) * run + (i.y - pelvis[1]) * rise) / long
            down = i.max(i.min(down, 1), 0)
            middle = pelvis[2] + (knees[2] - pelvis[2]) * down
            z = i.max(middle + radius * out, i.old + 2)
            gap = (beyond * beyond + lift * lift) ** 0.5
            return gap <= 0, z, middle, side / size, 0.16 / size, out / size, gap

        hit, *surface, gap = calc(
            formula,
            x=self.x,
            y=self.y,
            left=left,
            right=right,
            first=first,
            last=last,
            old=self.layers[0],
        )
        self.put((0, 0), "skirt", chosen(hit), *surface)
        self.skirt_rim = gap, *surface[1:]

    def part_hair(self, s: Stance):
        """Split the skull along the hairline into the face and the hair."""
        face, crown = head_axes(s)
        way = add((0.0, 0.0, 0.0), (-1, face), (1, crown))
        hairy = calc(
            lambda i: (
                (i.part == PARTS["head"])
                * (i.x * way[0] + i.y * way[1] + i.z * way[2] > HAIRLINE)
            ),
            part=self.part,
            **dict(zip("xyz", self.layers[2:], strict=True)),
        )
        self.part.paste(PARTS["hair"], (0, 0), chosen(hairy))

    def fill_rims(self, mask: Image, solids):
        """Give pixels of the drawing beside every solid the rim of the nearest one."""
        empty = self.part.point(lambda v: 0 if v else 255)
        empty = ImageChops.darker(empty, mask)
        window = empty.getbbox()
        if window is None:
            return
        x, y = self.x.crop(window), self.y.crop(window)
        size = x.size
        nearest = Pictures.new("F", size, -FAR)
        rims = [(solid.part, rim_of(solid, x, y)) for solid in solids]
        rims.append(("skirt", [im.crop(window) for im in self.skirt_rim]))
        empty = empty.crop(window)
        for part, (gap, z, nx, ny, nz) in rims:
            if part == "torso":
                # Far from the body, a stray pixel is more likely a lock of hair.
                gap = calc(lambda i: i.gap * 3, gap=gap)
            elif part == "skirt":
                # The drawn hem has waves that the outline of the skirt does not have.
                gap = calc(lambda i: i.gap - 12, gap=gap)
            closer = calc(lambda i: i.gap < i.best, gap=gap, best=nearest)
            closer = ImageChops.darker(chosen(closer), empty)
            nearest.paste(gap, (0, 0), closer)
            self.put(window, part, closer, z, z, nx, ny, nz)

    def picture(self, mask: Image, size):
        """The depth, the coded normals and the part numbers on the whole page."""
        z, _, *normal = self.layers
        hair, tail = NUMBERS["hair"], NUMBERS["tail"]
        depth, colour, number = (Pictures.new(m, size, 0) for m in ("F", "RGB", "L"))
        coded = [calc(lambda i: i.n * 127.5 + 128, n=n).convert("L") for n in normal]
        for page, layer in (
            (depth, z),
            (colour, Pictures.merge("RGB", coded)),
            (number, self.part.point([hair if v == tail else v for v in range(256)])),
        ):
            page.paste(layer, self.box[:2], mask)
        return depth, colour, number


def reach_of(solid) -> tuple[float, float, float, float]:
    if isinstance(solid, Rod):
        ends = list(zip((solid.a, solid.b), solid.wide, strict=True))
        return tuple(
            pick(q[i] + sign * w for q, w in ends)
            for i in (0, 1)
            for pick, sign in ((min, -1), (max, 1))
        )
    out = [
        hypot(*(r * axis[i] for axis, r in zip(solid.axes, solid.sizes, strict=True)))
        for i in (0, 1)
    ]
    return tuple(solid.centre[i] + sign * out[i] for i in (0, 1) for sign in (-1, 1))


def rod_surface(rod: Rod, x: Image, y: Image):
    """Cast rays along Z on the hull of two balls, then press it to its thickness."""
    (ax, ay, az), (ra, rb) = rod.a, rod.wide
    bx, by, bz = add(rod.b, (-1, rod.a))
    long, taper = bx * bx + by * by + bz * bz, ra - rb
    slant = long - taper * taper
    steep = slant - bz * bz
    flat = bx * bx + by * by or 1.0

    def formula(i):
        dx, dy = i.x - ax, i.y - ay
        off = dx * dx + dy * dy
        ball_a = ra * ra - off
        ex, ey = dx - bx, dy - by
        ball_b = rb * rb - ex * ex - ey * ey
        on_a, on_b = ball_a >= 0, ball_b >= 0
        za = on_a * i.max(ball_a, 0) ** 0.5 + (1 - on_a) * FAR
        zb = on_b * (bz + i.max(ball_b, 0) ** 0.5) + (1 - on_b) * FAR
        hit = i.max(on_a, on_b)
        share = (zb > za) * 1.0
        z = i.max(za, zb)
        if steep > 1e-6:
            m = dx * bx + dy * by
            k1 = bz * (taper * ra - m)
            k0 = slant * off - m * m + 2 * taper * ra * m - long * ra * ra
            root = k1 * k1 - steep * k0
            zc = (i.max(root, 0) ** 0.5 - k1) / steep
            t = (m - ra * taper + zc * bz) / slant
            on = (root >= 0) * (t >= 0) * (t <= 1)
            better = on * (zc > z)
            hit = i.max(hit, on)
            share = better * t + (1 - better) * share
            z = better * zc + (1 - better) * z
        wide = ra - taper * share
        nx, ny = (dx - bx * share) / wide, (dy - by * share) / wide
        nz = i.max((z - bz * share) / wide, 0)
        bone = az + bz * i.max(i.min((dx * bx + dy * by) / flat, 1), 0)
        return hit, bone + (az + z - bone) * rod.radius / wide, bone, nx, ny, nz

    return calc(formula, x=x, y=y)


def egg_surface(egg: Egg, x: Image, y: Image):
    cx, cy, cz = egg.centre
    ax, ay, az = egg.core[0]
    bx, by, bz = add(egg.core[1], (-1, egg.core[0]))
    long = bx * bx + by * by or 1.0
    xx, yy, zz, xy, xz, yz = (
        sum(e[i] * e[j] / (r * r) for e, r in zip(egg.axes, egg.sizes, strict=True))
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    )

    def formula(i):
        dx, dy = i.x - cx, i.y - cy
        b = xz * dx + yz * dy
        root = b * b - zz * (xx * dx * dx + 2 * xy * dx * dy + yy * dy * dy - 1)
        nz = i.max(root, 0) ** 0.5
        z = (nz - b) / zz
        nx, ny = xx * dx + xy * dy + xz * z, xy * dx + yy * dy + yz * z
        size = (nx * nx + ny * ny + nz * nz) ** 0.5
        along = i.max(i.min(((i.x - ax) * bx + (i.y - ay) * by) / long, 1), 0)
        bone = az + bz * along
        return root >= 0, cz + z, bone, nx / size, ny / size, nz / size

    return calc(formula, x=x, y=y)


def chosen(truth: Image) -> Image:
    """A paste mask from the result of a comparison."""
    return truth.convert("L").point(lambda v: 255 if v else 0)


def only(area: Image, under: Image, number: int) -> Image:
    """The share of the area that lies on one part."""
    there = under.point([255 if v == number else 0 for v in range(256)])
    return ImageChops.darker(area, there)


def mean_gap(a: Image, b: Image, area: Image) -> float:
    """How much more a is than b, as the mean over an area."""
    box = area.getbbox()
    gap = calc(
        lambda i: (i.a - i.b) * (i.area > 0),
        a=a.crop(box),
        b=b.crop(box),
        area=area.crop(box),
    )
    total = gap.resize((1, 1), Pictures.Resampling.BOX).getpixel((0, 0))
    share = area.crop(box).histogram()[255] / (gap.width * gap.height)
    return total / share


def kind_of(part: str) -> str:
    """An arm or a leg of one side, the body, or the part itself."""
    side, _, limb = part.partition(".")
    if limb:
        return f"{side}.{'arm' if limb in LIMBS[:3] else 'leg'}"
    return "body" if part in ("torso", "pelvis", "skirt") else part


def rim_of(solid, x: Image, y: Image):
    """How far each pixel is outside the solid, and the surface at its edge there."""
    if isinstance(solid, Rod):
        (ax, ay, az), (wa, wb) = solid.a, solid.wide
        bx, by, bz = add(solid.b, (-1, solid.a))
        long = bx * bx + by * by or 1.0

        def formula(i):
            dx, dy = i.x - ax, i.y - ay
            t = i.max(i.min((dx * bx + dy * by) / long, 1), 0)
            ex, ey = dx - bx * t, dy - by * t
            off = i.max((ex * ex + ey * ey) ** 0.5, 0.01)
            return off - wa + (wa - wb) * t, az + bz * t, ex / off, ey / off, 0 * off

    else:
        cx, cy, cz = solid.centre
        xx, yy, xy = (
            sum(
                r * r * e[i] * e[j]
                for e, r in zip(solid.axes, solid.sizes, strict=True)
            )
            for i, j in ((0, 0), (1, 1), (0, 1))
        )
        whole = xx * yy - xy * xy

        def formula(i):
            dx, dy = i.x - cx, i.y - cy
            gx, gy = (yy * dx - xy * dy) / whole, (xx * dy - xy * dx) / whole
            share = i.max(gx * dx + gy * dy, 0.01) ** 0.5
            off = (dx * dx + dy * dy) ** 0.5
            size = i.max((gx * gx + gy * gy) ** 0.5, 1e-6)
            return off - off / share, 0 * off + cz, gx / size, gy / size, 0 * off

    return calc(formula, x=x, y=y)


def solids(points, s: Stance, build: Build, breeze: float):
    """What is under the skirt, the outline of the skirt, and the other solids."""
    head, torso, pelvis = masses(points, build)
    cap, tail = hair(points, s, build, breeze)
    rods = limbs(points, build)
    legs = [rod for rod in rods if kind_of(rod.part).endswith("leg")]
    arms = [rod for rod in rods if rod not in legs]
    skirt = skirt_outline(points, s, build, breeze)
    over = [torso, neck(points, build), *tail, head, cap, *arms]
    return [*legs, pelvis], skirt, over


def solid(s: Stance, build: Build = FLAT, yaw: float = 0) -> Solid:
    """The figure from a camera that went `yaw` degrees toward picture right."""
    # A shot fixes the breeze, so every camera sees the same wind.
    breeze = shot(s, 180, build).breeze
    s = shot(s, yaw, build)
    mask = figure(front(s, build), s, build=build)[0]
    points = solve(s, build)
    under, skirt, over = solids(points, s, build, breeze)
    canvas = Canvas(mask.getbbox())
    inside = mask.crop(canvas.box)
    for item in under:
        if item.part == "pelvis":
            canvas.legs = canvas.part.copy(), canvas.layers[1].copy()
        canvas.show(item, rooms(item.part, s))
    canvas.drape(skirt, points, build.trunk + 4)
    fixed, hangs = fixed_order(s), slack(points) > 0.8
    for item in over:
        room = rooms(item.part, s)
        if fixed:
            room |= fixed_rooms(item.part, points, hangs)
        elif item.part == "tail" and not hangs:
            # All of the tail lies on the back, so it has one answer.
            near = -TAIL_OFF * cos(radians(s.depth.turn[1])) * build.trunk / FLAT.trunk
            room["body"] = ALWAYS if near + room["body"] > 0 else NEVER
        elif kind_of(item.part).endswith("arm") and canvas.behind_thigh(item):
            room["skirt"] = NEVER
        canvas.show(item, room)
        if item.part == "head":
            canvas.part_hair(s)
    canvas.fill_rims(inside, [*under, *over])
    parts = tuple(item for item in (*under, *over) if item.part != "pelvis")
    return Figure(mask.size, mask, *canvas.picture(inside, mask.size), parts)
