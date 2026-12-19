"""One set of outlines feeds both the silhouette and the pencil strokes."""

from dataclasses import dataclass, replace
from itertools import combinations, pairwise, product
from math import atan2, cos, degrees, hypot, inf, pi, radians, sin, sqrt
from random import Random

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .anatomy import add, arm, forward, grip, hand, leg, limb, normals, smooth, unit
from .mannequin import FLAT, Build, solve
from .pose import Pose, Side, between
from .replay import Recording
from .stances import GROUND, Stance
from .stroke import Sample, Stroke

S = 2
SIZE = (1000, 1460)
SPINE = ("head", "neck", "waist")
# The least turn from a front view at which each outline is a full side view.
CHEST, HIPS, HEAD, FOOT = 25, 40, 40, 40


@dataclass(frozen=True)
class Line:
    """One continuous visible piece of a line, in the coordinates of the pose."""

    part: str
    kind: str
    points: tuple[tuple[float, float], ...]
    weight: float


def gust(s: Stance) -> float:
    """Wind strength from the width of the step and forward lean, 0.1 to 1."""
    if s.breeze is not None:
        return s.breeze
    spread = abs(s.legs[0][0] - s.legs[1][0])
    lean = max(0.0, -(s.spine[0] + s.spine[1]) / 2)
    return min(1.0, max(0.1, 0.1 + (spread - 10) / 45 + lean / 120))


def mirrored(p: Pose, s: Stance) -> tuple[Pose, Stance]:
    """The mirror image. The sides are exchanged, so `right` is picture right again."""

    def flip(side):
        return Side(*((p.size[0] - x, y) for x, y in vars(side).values()))

    def swap(pair, sign=-1):
        return tuple(tuple(sign * a for a in row) for row in pair[::-1])

    other = {"left": "right", "right": "left"}
    d = s.depth
    depth = replace(
        d,
        legs=swap(d.legs, 1),
        arms=swap(d.arms, 1),
        feet=tuple(180 - a for a in d.feet[::-1]),
        turn=tuple(-a for a in d.turn),
        head=-d.head,
        tilt=-d.tilt,
        lift=d.lift[::-1],
        droop=d.droop[::-1],
    )
    stance = replace(
        s,
        hip_x=p.size[0] - s.hip_x,
        legs=swap(s.legs),
        spine=tuple(-a for a in s.spine),
        shoulders=-s.shoulders,
        arms=swap(s.arms),
        lead=other.get(s.lead),
        depth=depth,
    )
    pose = replace(
        p,
        **{k: (p.size[0] - getattr(p, k)[0], getattr(p, k)[1]) for k in SPINE},
        left=flip(p.right),
        right=flip(p.left),
        support=other.get(p.support, p.support),
        lead=other.get(p.lead),
    )
    return pose, stance


def scaled(side: Side, by: float) -> Side:
    return Side(*((x * by, y * by) for x, y in vars(side).values()))


def sized(outline, by: float):
    return [(x * by, y * by) for x, y in outline]


def side_on(angle: float, full: float) -> float:
    """How much of a side view shows: 1 from `full` to 90 degrees, 0 at 0 and 180.

    The outlines for a slight turn are those of a side view. They lose their depth
    only when the figure comes closer to a front view than `full`.
    """
    t = sin(radians(angle))
    return t if cos(radians(angle)) < 0 else min(1.0, t / sin(radians(full)))


def slack(joints) -> float:
    """How far hair leaves the back to hang straight down, 0 to 1, by torso lean."""
    a, b = joints["pelvis"], joints["chest"]
    lean = degrees(atan2(hypot(b[0] - a[0], b[2] - a[2]), b[1] - a[1]))
    t = min(1.0, max(0.0, (lean - 35) / 30))
    return t * t * (3 - 2 * t)


def tress(root, steps, aim, phase, blow, push=None):
    """Centre line of one lock: it turns to the breeze, and push keeps it off the back."""
    q = root
    path = [q]
    for k in range(steps):
        t = k / steps
        ease = min(1.0, t / 0.4)
        a = radians(
            aim * ease * ease * (3 - 2 * ease)
            - 20 * blow * t * t
            + (7 + 17 * blow) * t * sin(2 * pi * 1.25 * t + phase)
        )
        q = (q[0] + 10 * sin(a), q[1] + 10 * cos(a))
        if push:
            q = push(q)
        path.append(q)
    return path


def capsule(a, b, r0, r1, bulge=0.0, bow=0.0):
    """Tapered segment with round ends; bow bends it toward its left normal."""
    length = hypot(b[0] - a[0], b[1] - a[1]) or 1
    d = unit(a, b)
    n = (-d[1], d[0])
    left, right = [], []
    for i in range(13):
        t = i / 12
        k = sin(pi * t)
        c = add(a, (length * t, d), (bow * length * k, n))
        r = r0 + (r1 - r0) * t + bulge * k
        left.append(add(c, (r, n)))
        right.append(add(c, (-r, n)))
    phi = atan2(d[1], d[0])

    def cap(o, r, start):
        return [
            (o[0] + r * cos(start - pi * j / 6), o[1] + r * sin(start - pi * j / 6))
            for j in range(1, 6)
        ]

    return left + cap(b, r1, phi + pi / 2) + right[::-1] + cap(a, r0, phi - pi / 2)


def resample(pts, step=5.0, closed=True):
    out = []
    carry = 0.0
    for a, b in zip(pts, pts[1:] + pts[:1] if closed else pts[1:]):
        d = hypot(b[0] - a[0], b[1] - a[1])
        while carry < d:
            out.append(between(a, b, carry / d))
            carry += step
        carry -= d
    return out


def tuck_in(thigh, hip, clothed):
    """Keep the round end of a thigh under the clothes when it sticks out of them."""
    end = len(thigh) - 3
    if clothed(thigh[end]) or not clothed(hip):
        return thigh
    out = list(thigh)
    for way in (1, -1):
        k = end if way > 0 else end - 1
        while not clothed(thigh[k % len(thigh)]) and abs(k - end) < len(thigh) // 4:
            q = thigh[k % len(thigh)]
            t = next(
                i / 20 for i in range(19, -1, -1) if clothed(between(hip, q, i / 20))
            )
            out[k % len(thigh)] = between(hip, q, t)
            k += way
    return out


def resized(area, by):
    """Grow a mask by this many points, or shrink it when the number is negative."""
    box = area.getbbox()
    if box is None:
        return area
    size = 2 * abs(by) + 1
    kind = ImageFilter.MaxFilter(size) if by > 0 else ImageFilter.MinFilter(size)
    box = (box[0] - size, box[1] - size, box[2] + size, box[3] + size)
    out = Image.new("L", area.size, 0)
    out.paste(area.crop(box).filter(kind), box[:2])
    return out


def pieces(area):
    """The connected parts of a mask."""
    area = area.copy()
    while box := area.getbbox():
        x = next(x for x in range(box[0], box[2]) if area.getpixel((x, box[1])))
        before = area.copy()
        ImageDraw.floodfill(area, (x, box[1]), 0)
        yield ImageChops.subtract(before, area)


def scraps(hair, solid):
    """Hair that shows only inside a gap closed by the arms and the body, or None.

    A sliver thinner than a pencil line only thickens the outline beside it.
    """
    x0, y0, x1, y1 = solid.getbbox()
    box = (x0 - 1, y0 - 1, x1 + 1, y1 + 1)
    inside = ImageChops.invert(solid.crop(box))
    ImageDraw.floodfill(inside, (0, 0), 0)
    gaps = Image.new("L", solid.size, 0)
    gaps.paste(inside, box[:2])
    found = None
    if ImageChops.darker(hair, gaps).getbbox():
        for piece in pieces(hair):
            wide = piece.filter(ImageFilter.MinFilter(7)).getbbox()
            if wide and ImageChops.subtract(piece, gaps).getbbox() is None:
                found = ImageChops.lighter(found, piece) if found else piece
    # The lines of the hair end where the silhouette does, so both use this area.
    return found and found.filter(ImageFilter.MaxFilter(5))


def figure(
    p: Pose,
    s: Stance,
    seed: int = 42,
    build: Build = FLAT,
    sort: bool | None = None,
) -> tuple[Image.Image, Recording]:
    """The silhouette and the strokes of a figure.

    One fixed order of the parts fits a figure turned as in the first drawings. Any
    other view sorts the parts by their depth, one overlap at a time. `sort` chooses
    for the caller: all frames of a movement need the same way.
    """
    return drawn(p, s, seed, build, sort)[:2]


def lines(
    p: Pose,
    s: Stance,
    seed: int = 42,
    build: Build = FLAT,
    sort: bool | None = None,
) -> tuple[Line, ...]:
    """The visible lines that `figure` draws, each with its part and its kind."""
    return drawn(p, s, seed, build, sort)[2]


def both(
    p: Pose,
    s: Stance,
    seed: int = 42,
    build: Build = FLAT,
    sort: bool | None = None,
) -> tuple[tuple[Image.Image, Recording], tuple[Line, ...]]:
    """What `figure` and `lines` return, from one computation."""
    mask, recording, found = drawn(p, s, seed, build, sort)
    return (mask, recording), found


def drawn(p, s, seed, build, sort):
    """The silhouette, the strokes and the labelled lines of one figure."""
    rng = Random(seed)
    # Sizes of this build as shares of the standard one.
    head_by, thick = build.head, build.limb
    chest_by, hip_by = build.shoulder / FLAT.shoulder, build.pelvis / FLAT.pelvis
    deep_by = build.trunk / FLAT.trunk
    back_by, leg_by = build.spine[1] / FLAT.spine[1], build.leg[0] / FLAT.leg[0]
    palm_by = build.arm[2] / FLAT.arm[2]
    foot_by, sole_by = build.toe[0] / FLAT.toe[0], build.ankle / FLAT.ankle
    gale = gust(s)
    # Draw a figure that faces picture right as its mirror image, then turn it back.
    flip = bool(s.depth) and sum(sin(radians(a)) for a in s.depth.turn) < -1e-9
    if flip:
        p, s = mirrored(p, s)
    # The breeze goes from the front of the figure to its back.
    blow = gale * max(0.0, side_on(s.depth.turn[0], HIPS)) if s.depth else gale

    def ahead_by(side):
        """How far the foot points to picture left: 1 is a side view, 0 is end-on."""
        if not s.depth:
            return 1
        i = 0 if side is p.left else 1
        if s.depth.droop[i]:
            return cos(radians(s.depth.feet[i]))
        return (side.ankle[0] - side.toe[0]) / abs(build.toe[0])

    def flat_shoe(a, heel, toe, r):
        """The outline of a shoe on the ground, from the ankle and the sole."""
        k, h = foot_by, sole_by
        foot = [
            (a[0] + 13 * k, a[1] - 8 * h),
            (a[0] + 19 * k, GROUND - 37 * h),
            (heel - 6 * k * r, GROUND - 22 * h),
            (heel - 6 * k * r, GROUND),
            (a[0] - 4 * k * r, GROUND),
            (a[0] - 22 * k * r, GROUND - 5 * h),
            (a[0] - 49 * k * r, GROUND),
            (toe + 8 * k * r, GROUND),
            (toe, GROUND - 9 * h),
            (toe + 8 * k * r, GROUND - 19 * h),
            (toe + 35 * k * r, GROUND - 22 * h),
            (toe + 53 * k * r, GROUND - 30 * h),
            (a[0] - 12 * k, a[1] + 2 * h),
        ]
        blunt = max(0.0, 1 - abs(r) / cos(radians(90 - FOOT)))
        if blunt or r < 0:
            q = 1 if r >= 0 else -1
            ends = (13, 16, 23, 23, 8, 0, -8, -23, -25, -23, -19, -15, -13)
            foot = [
                (a[0] + q * (q * (x - a[0]) * (1 - blunt) + k * e * blunt), y)
                if i not in (0, 1, 12) or r >= 0
                else (a[0] - (x - a[0]) * (1 - blunt) - k * e * blunt, y)
                for i, ((x, y), e) in enumerate(zip(foot, ends, strict=True))
            ]
        return foot

    def shoe(side):
        i = 0 if side is p.left else 1
        lift, droop = (s.depth.lift[i], s.depth.droop[i]) if s.depth else (0, 0)
        r = ahead_by(side)
        if not (lift or droop):
            foot = flat_shoe(side.ankle, side.heel[0], side.toe[0], r)
            return [(x, min(y, GROUND)) for x, y in smooth(foot, n=4)]
        # Draw the shoe on the ground, then turn it about the ankle with the foot.
        a = 0.0, GROUND - build.ankle
        heel, toe = build.heel[0], build.toe[0]
        seen_from_here = flat_shoe(a, heel * r, toe * r, r)
        from_its_side = flat_shoe(a, heel, toe, 1)
        down = radians(droop)
        foot = []
        for (x, y), (along_foot, _) in zip(seen_from_here, from_its_side, strict=True):
            rise = a[1] - y
            foot.append(
                (
                    side.ankle[0] + x * cos(down) - rise * sin(down) * r,
                    side.ankle[1] - along_foot * sin(down) - rise * cos(down),
                )
            )
        return [(x, min(y, GROUND)) for x, y in smooth(foot, n=4)]

    c, w, pe = p.shoulders, p.waist, p.pelvis
    u = unit(p.left.shoulder, p.right.shoulder)
    uh = unit(p.left.hip, p.right.hip)
    up = unit(w, c)
    v = unit(w, pe)

    if sort is None:
        sort = not (
            s.depth
            and HIPS - 1 <= s.depth.turn[0] <= 56
            and CHEST - 1 <= s.depth.turn[1] <= 56
            and HEAD - 1 <= s.depth.head <= 86
        )
    sort = bool(s.depth) and sort

    def level(line, rise, angle, full):
        """Keep the width of a body that is nearly side-on square to the spine."""
        away = cos(radians(angle))
        share = min(1.0, abs(away) / cos(radians(full)))
        if sort:
            # The rise of one side shows at the edge of an oval body, not at the joint.
            share = away**2 / (away**2 + 0.62**2 * (1 - away**2))
        if share == 1:
            return line
        way = 1 if cos(radians(angle)) >= 0 else -1
        square = (-rise[1] * way, rise[0] * way)
        return unit((0, 0), add((0, 0), (share, line), (1 - share, square)))

    if s.depth:
        u = level(u, up, s.depth.turn[1], 55)
        uh = level(uh, (-v[0], -v[1]), s.depth.turn[0], 55)
    rib = between(c, w, 0.55)
    deep = solve(s, build) if s.depth else None

    def seen(a, b, full, by):
        """Width left when the body turns: its depth is 0.62 of its width."""
        if not deep:
            return by
        r = min(1.0, hypot(b[0] - a[0], b[1] - a[1]) / full)
        return (r * r * by**2 + 0.62**2 * deep_by**2 * (1 - r * r)) ** 0.5

    def hip(k):
        """The hip below the shoulder on side k. A twisted body has both at one x."""
        return p.side("left" if k * twist < 0 else "right").hip

    twist = -1 if s.depth and u[0] * uh[0] < 0 else 1
    ux = (uh[0] * twist, uh[1] * twist)
    ks = seen(p.left.shoulder, p.right.shoulder, 2 * build.shoulder, chest_by)
    kh = seen(p.left.hip, p.right.hip, build.pelvis, hip_by)
    inward = 0 if sort else p.left.elbow[0] - p.left.shoulder[0]
    turn = max(0.0, min(1.0, inward / (100 * build.arm[0] / FLAT.arm[0])))
    front = between(p.left.shoulder, c, 0.57 * turn)

    def edge(o, k, out, lift):
        """A point beside the shoulder. From the side, the chest keeps its depth."""
        if sort:
            off = k * ((o[0] - c[0]) * u[0] + (o[1] - c[1]) * u[1])
            out = max(out, 58 * ks - off)
        return add(o, (out * k, u), (lift * back_by, up))

    half = [
        lambda k, o: add(
            c, (25 * ks * k * (1 - 0.6 * turn if k < 0 else 1), u), (46 * back_by, up)
        ),
        lambda k, o: add(between(c, o, 0.5), (3 * k, u), (23 * back_by, up)),
        lambda k, o: add(o, (2 * k, u), (17 * back_by, up)),
        lambda k, o: edge(o, k, 17 * ks, -5),
        lambda k, o: edge(o, k, 13 * ks, -34),
        lambda k, o: add(rib, (ks * (72 * k + (16 * turn if k < 0 else 0)), u)),
        lambda k, o: add(w, (59 * kh * k, ux)),
        lambda k, o: add(hip(k), (36 * kh * k, ux)),
        lambda k, o: add(hip(k), (22 * kh * k, ux), (45 * leg_by, v)),
    ]
    torso = smooth(
        [f(-1, front) for f in half]
        + [add(pe, (50 * leg_by, v))]
        + [f(1, p.right.shoulder) for f in half[::-1]]
    )
    neck = capsule(c, between(p.neck, p.head, 0.48), 29 * thick, 26 * thick)

    hem_y = pe[1] + 178 * leg_by

    def thigh_x(side):
        t = (hem_y - side.hip[1]) / (side.knee[1] - side.hip[1])
        return between(side.hip, side.knee, min(1.0, max(0.0, t)))[0]

    # From behind, the left hip is at picture right.
    hip_l, hip_r = p.left.hip, p.right.hip
    if uh[0] < 0:
        hip_l, hip_r, uh = hip_r, hip_l, (-uh[0], -uh[1])
    xs = [thigh_x(p.left), thigh_x(p.right)]
    xl, xr = (
        min(xs) - 50 * kh + 14 * hip_by * blow,
        max(xs) + 46 * kh + 105 * hip_by * blow,
    )
    phase = rng.uniform(0, 2 * pi)
    hem = [
        (
            xl + (xr - xl) * t,
            hem_y
            - 58 * leg_by * blow * t**1.6
            + leg_by * (5 + 9 * blow) * sin(4.2 * pi * t + phase) * (0.4 + 0.6 * t),
        )
        for t in (i / 10 for i in range(11))
    ]
    # Seen from the side, the skirt goes around the round end of the thigh.
    round_hip = 38 * thick if sort else 0
    right_hip = add(hip_r, (max(40 * kh, round_hip) + 22 * hip_by * blow, uh))
    skirt = smooth(
        [add(w, (-44 * kh, uh)), add(hip_l, (-max(41 * kh, round_hip), uh))]
        + hem
        + [add(between(right_hip, hem[-1]), (26 * hip_by * blow, (1, 0))), right_hip]
        + [add(w, (44 * kh, uh))]
    )
    pleats = [
        smooth(
            [
                between(top, h, 0.32),
                add(between(top, h, 0.68), (9 * hip_by * blow, (1, 0))),
                h,
            ],
            False,
        )
        for i, h in enumerate(hem)
        if i % 3 == 1
        for top in [add(w, (44 * kh * (i / 5 - 1), uh))]
    ]

    tilt = radians(s.pitch)
    # Seen from the front the head is narrower and the nose no longer stands out.
    facing = radians(s.depth.head) if s.depth else pi / 2
    look = -1 if sin(facing) < 0 else 1
    facing = atan2(abs(sin(facing)), cos(facing)) if s.depth else facing
    across = side_on(degrees(facing), HEAD) if s.depth else 1.0
    deeper = sqrt(1 - across * across) * (1 if cos(facing) >= 0 else -1)
    behind_head = max(0.0, -cos(facing)) if s.depth else 0.0

    # From behind, the hair falls over the nape however far the head is bowed.
    nod = tilt * (1 - behind_head)

    roll = radians(s.depth.tilt) * cos(radians(s.depth.head)) if s.depth else 0.0

    def rolled(x, y):
        """Tilt a point of the head about its centre, as the neck already is."""
        if not roll:
            return x, y
        x, y = x - p.head[0], y - p.head[1]
        return (
            p.head[0] + x * cos(roll) - y * sin(roll),
            p.head[1] + x * sin(roll) + y * cos(roll),
        )

    def loc(a, b, out=0.0):
        """A point of the head: a to its back, b down, out to its near side."""
        b += 0.17 * behind_head * (b + 90)
        a, b, out = a * head_by, b * head_by, out * head_by
        return rolled(
            p.head[0]
            + look * across * a * cos(nod)
            - look * across * b * sin(nod)
            + look * deeper * out,
            p.head[1] + b * cos(nod) + a * sin(nod),
        )

    def rim(a, b):
        """A point on the outline of the head, which tips only as far as it shows."""
        t = tilt * across
        squash = 1 - (1 - cos(tilt)) * abs(deeper)
        a, b = a * head_by, b * head_by
        return rolled(
            p.head[0] + look * a * cos(t) - look * b * sin(t),
            p.head[1] + b * squash * cos(t) + a * sin(t),
        )

    def oval(a, b, rx, ry):
        return [
            rim(a + rx * cos(i * pi / 24), b + ry * sin(i * pi / 24)) for i in range(48)
        ]

    def round_head(a, b):
        """Half the width of the head at this point of its side view."""
        return 64 * sqrt(max(0, 1 - ((a - 18) / 72) ** 2 - ((b + 19) / 79) ** 2))

    def combed(knots, way, t):
        """The visible pieces of a hair line on the near or the far side of the head.

        t goes from 0 at the hairline to 1 in the middle of the crown.
        """
        spots = []
        for i, (a, b) in enumerate(knots):
            # Every line starts in the middle of the brow.
            out = way * (1 - t * t) * round_head(a, b) if i else 0.0
            x, y = loc(a, b, out)
            back = (a - 18) * cos(nod) - (b + 19) * sin(nod)
            spots.append((x, y, out * across - back * deeper))
        line = smooth([q[:2] for q in spots], False)
        nearer = [
            between((m[2], 0), (n[2], 0), j / 6)[0]
            for m, n in pairwise(spots)
            for j in range(6)
        ] + [spots[-1][2]]
        runs, run = [], []
        for q, z in zip(line, nearer, strict=True):
            if z > 0 or (z == 0 and way > 0):
                run.append(q)
            elif run:
                runs.append(run)
                run = []
        return [r for r in (*runs, run) if len(r) > 2]

    side = min(1.0, max(0.0, (78 * sin(facing) - 60) / 18))
    full = [
        (-44, -56),
        (-58, -28),
        (-60, 0),
        (-59, 19),
        (-57, 26),
        (-50, 47),
        (-30, 68),
        (-6, 76),
        (34, 60),
        (59, 8),
        (42, -58),
        (0, -77),
    ]
    profile = smooth(
        [
            rim(a * side + f[0] * (1 - side), b * side + f[1] * (1 - side))
            for f, (a, b) in zip(
                full,
                [
                    (-48, -54),
                    (-68, -28),
                    (-69, 0),
                    (-78, 19),
                    (-72, 26),
                    (-67, 47),
                    (-58, 69),
                    (-41, 71),
                    (9, 55),
                    (55, 10),
                    (38, -60),
                    (0, -77),
                ],
                strict=True,
            )
        ]
    )
    away = sin(facing)
    cap_middle = (18 * away, -19 - 9 * (1 - away) + 18 * behind_head)
    wide, tall = 64 + 8 * away + 4 * behind_head, 70 + 9 * away + 20 * behind_head
    hair, locks = [oval(*cap_middle, wide, tall)], []
    for j, way in product(range(4), (1, -1)):
        knots = [
            (-62 + 6 * j, -31 - 9 * j),
            (-41 + 11 * j, -46 - 5 * j),
            (-12 + 10 * j, -6 - 8 * j),
            (24 + 8 * j, 24 - 8 * j),
            (44 + 6 * j, 53 - 5 * j),
        ]
        if way > 0 or abs(deeper) > 0.5:
            locks += combed(knots, way, j / 5)
    capped = len(locks)
    # Hair hangs from the back of the head. It is behind a body that faces us.
    faces_us = bool(deep) and cos(radians(s.depth.turn[1])) > 1e-9
    pinned = 0.0
    if deep:
        slant = cos(radians(s.depth.turn[1]))
        broad = side_on(s.depth.turn[1], CHEST)
        pinned = max(0.0, 2 * broad - 1 if slant > 0 else 1 + 2.5 * slant)

    def edges(outline, y):
        """Where a closed outline passes this height."""
        return [
            a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
            for a, b in zip(outline, outline[1:] + outline[:1], strict=True)
            if (a[1] > y) != (b[1] > y)
        ]

    def back(y):
        """The edge of the torso on the side of the back, at this height."""
        xs = [q[0] for q in torso if abs(q[1] - y) < 12]
        return max(xs) if xs else None

    loose = slack(deep) if deep else 0.0
    breeze = blow * (1 - loose)
    # Hair stays along the back until it is nearly straight down, then comes forward.
    hangs = loose > 0.8

    def off_back(i):
        def push(q):
            edge = back(q[1])
            if edge is not None and q[0] < edge + 5 * (i - 3):
                pull = 0.0 if hangs else 0.3 * pinned
                return q[0] + pull * (edge + 5 * (i - 3) - q[0]), q[1]
            return q

        return push

    strands = []
    for i in range(9):
        phi = radians(-53 + 93 * i / 8) - nod * loose
        b = 72 * sin(phi)
        a = 58 * cos(phi)
        q = loc(a, b, (4 * i % 9 - 4) / 4 * max(0.0, round_head(a, b) - 17))
        if deeper:
            # Keep the root inside the hair cap. It is 19 wide on each side.
            middle, level_y = rim(*cap_middle)
            top = min(y for _, y in hair[0])
            y = max(q[1], level_y - 0.75 * (level_y - top))
            xs = edges(hair[0], y) or [middle]
            low, high = min(xs) + 22 * head_by, max(xs) - 22 * head_by
            x = min(high, max(low, q[0])) if low < high else middle
            q = (x, y)
        length = (215 + 95 * rng.random()) * (1 + 0.3 * breeze) * back_by
        length += (72 - b) * 0.75 * head_by
        aim = 74 * breeze + rng.uniform(-9, 9)
        ph = rng.uniform(0, 2 * pi)
        steps = int(length / 10)
        if loose:
            steps = max(2, min(steps, int((GROUND - 20 - q[1]) / 10)))
        path = tress(q, steps, aim, ph, breeze, off_back(i) if pinned else None)
        left, right = [], []
        for k, q in enumerate(path):
            d = unit(path[max(k - 1, 0)], path[min(k + 1, steps)])
            r = 19 * head_by * (1 - k / steps) ** 0.75 + 0.8
            left.append((q[0] - d[1] * r, q[1] + d[0] * r))
            right.append((q[0] + d[1] * r, q[1] - d[0] * r))
        hair.append(left + right[::-1])
        locks.append(path[steps // 4 : -2])
        for fraction in (0.15, 0.36, 0.68, 0.84):
            strands.append([between(l, r, fraction) for l, r in zip(left, right)][1:-2])

    def raised(side):
        return side.hand[1] < p.neck[1]

    def calf(side):
        """Thigh and shin. End-on, the calf shows the same on both sides."""
        front = forward(side)
        share = min(1.0, abs(ahead_by(side)) / cos(radians(90 - FOOT)))
        side = scaled(side, 1 / thick)
        if share == 1:
            return [sized(part, thick) for part in leg(side, front)]

        def both(fore, back):
            mean = [(a + b) / 2 for a, b in zip(fore, back, strict=True)]
            return [
                [m + (a - m) * share for a, m in zip(edge, mean, strict=True)]
                for edge in (fore, back)
            ]

        parts = [
            limb(
                side.hip,
                side.knee,
                *both([35, 38, 35, 27, 25], [35, 34, 29, 23, 21]),
                front,
            ),
            limb(
                side.knee,
                side.ankle,
                *both([25, 21, 19, 16, 13, 11, 11], [21, 27, 31, 27, 18, 12, 12]),
                front,
                -0.015 * share,
            ),
        ]
        return [sized(part, thick) for part in parts]

    def whole_arm(side, origin, rests):
        """The arm with the thickness and the length of hand of this build."""
        root = origin[0] / thick, origin[1] / thick
        parts, _ = arm(scaled(side, 1 / thick), root, ahead, rests)
        palm, seams = hand(scaled(side, 1 / palm_by), ahead, rests)
        palm, seams = sized(palm, palm_by), [sized(line, palm_by) for line in seams]
        # A hand may reach the ground, but the fingers do not go into it.
        low, wrist_y = max(y for _, y in palm), side.wrist[1]
        if low > GROUND > wrist_y:
            by = (GROUND - wrist_y) / (low - wrist_y)
            palm, *seams = (
                [
                    (x, wrist_y + (y - wrist_y) * (by if y > wrist_y else 1))
                    for x, y in o
                ]
                for o in (palm, *seams)
            )
        outlines = [*(sized(part, thick) for part in parts[:2]), palm]
        return [[(x, min(y, GROUND)) for x, y in o] for o in outlines], seams

    ahead = forward(p.left)
    slim = scaled(p.left, 1 / thick), scaled(p.right, 1 / thick)
    clasp, hold = grip(*slim), grip(*slim[::-1])
    far, far_seams = whole_arm(p.left, front, clasp)
    near, near_seams = whole_arm(p.right, p.right.shoulder, hold)
    crossed = hold > 0.5 or (p.left.wrist[0] > c[0] and p.left.elbow[0] < c[0])
    clasped = clasp > 0.5 and not crossed
    up_far, up_near = raised(p.left), raised(p.right)
    left_leg, right_leg = ([*calf(side), shoe(side)] for side in (p.left, p.right))
    split = 1 if crossed else 2 if clasped else 3
    behind, over = ([], far) if up_far else (far[:split], far[split:])
    near_top = up_near or crossed
    groups = [
        (0.5, behind, far_seams if len(behind) == 3 else []),
        (0.55, left_leg, []),
        (0.9, right_leg, []),
        (0.8, [torso, neck, skirt], pleats),
        (0.85, [] if near_top else near, [] if near_top else near_seams),
        (0.68, [profile, *hair], locks),
        (0.7, over, far_seams if over else []),
        (0.85, near if near_top else [], near_seams if near_top else []),
    ]

    if deep:

        def ahead_of_body(side, a, b):
            """Is this arm part nearer the viewer than the spine beside it?"""
            _x, y, z = (
                (m + n) / 2 for m, n in zip(deep[f"{side}.{a}"], deep[f"{side}.{b}"])
            )
            spine = min(
                (deep[k] for k in ("pelvis", "waist", "chest", "neck")),
                key=lambda q: abs(q[1] - y),
            )
            return z > spine[2]

        parts_of_arm = (("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "hand"))
        split = {
            side: [ahead_of_body(side, a, b) for a, b in parts_of_arm]
            for side in ("left", "right")
        }
        layers = {}
        for side, outlines, seams in (
            ("left", far, far_seams),
            ("right", near, near_seams),
        ):
            back = [
                o for o, front in zip(outlines, split[side], strict=True) if not front
            ]
            fore = [o for o, front in zip(outlines, split[side], strict=True) if front]
            layers[side] = (back, fore, seams if split[side][2] else [])
        cap_locks, tail_locks = locks[:capped], locks[capped:]
        tail = hair[1:]
        groups = [
            (0.5, layers["left"][0] + layers["right"][0], []),
            (0.55, left_leg, []),
            (0.9, right_leg, []),
            *([(0.68, tail, tail_locks)] if faces_us and not hangs else []),
            (0.8, [torso, neck, skirt], pleats),
            (0.68, [profile, hair[0]], cap_locks)
            if faces_us or hangs
            else (0.68, [profile, *hair], locks),
            (0.7, layers["left"][1], layers["left"][2]),
            (0.85, layers["right"][1], layers["right"][2]),
        ]

    else:
        cap_locks = tail_locks = None

    def cover(parts):
        im = Image.new("L", SIZE, 0)
        d = ImageDraw.Draw(im)
        for part in parts:
            d.polygon(part, 255)
        return im

    # Each front arm part, with the parts of the other arm that are nearer the viewer.
    nearer = {}
    # A forearm that reaches behind the body, with the parts that cover it.
    ducked = {}
    # The part of a bent arm that lies on the other part of the same arm.
    doubled = {}
    # The inside of an elbow between an upper arm behind the body and its forearm.
    bends = {}
    if deep:
        trunk = cover([torso, neck, skirt])

        def within(q, area):
            x, y = int(q[0]), int(q[1])
            return 0 <= x < SIZE[0] and 0 <= y < SIZE[1] and area.getpixel((x, y)) > 0

        for limbs, hip in ((left_leg, p.left.hip), (right_leg, p.right.hip)):
            limbs[0] = tuck_in(limbs[0], hip, lambda q: within(q, trunk))

        outlines_of = {"left": far, "right": near}
        for side, other in (("left", "right"), ("right", "left")):
            _, fore, palm = outlines_of[side]
            if split[side] == [split[side][0], True, False] and within(
                p.side(side).wrist, trunk
            ):
                fronts = [
                    o
                    for o, front in zip(outlines_of[other], split[other], strict=True)
                    if front
                ]
                ducked[id(fore)] = [torso, neck, skirt, palm, *fronts]

        def nearness(side, i, q):
            """Z of the bone where it passes the picture point q."""
            m, n = (deep[f"{side}.{k}"] for k in parts_of_arm[i])
            run, rise = n[0] - m[0], n[1] - m[1]
            t = (q[0] - m[0]) * run + (GROUND - q[1] - m[1]) * rise
            t = min(1.0, max(0.0, t / (run * run + rise * rise or 1)))
            return m[2] + (n[2] - m[2]) * t

        fronts = {
            side: [
                (i, o)
                for i, o in enumerate(outlines)
                if split[side][i] and id(o) not in ducked
            ]
            for side, outlines in outlines_of.items()
        }
        nearer = {id(o): [] for pairs in fronts.values() for _, o in pairs}
        lead = 0
        for (i, a), (j, b) in product(fronts["left"], fronts["right"]):
            shared = ImageChops.darker(cover([a]), cover([b]))
            box = shared.getbbox()
            if box is None:
                continue
            wide = box[2] - box[0]
            dots = [
                divmod(n, wide) for n, v in enumerate(shared.crop(box).tobytes()) if v
            ]
            q = (
                box[0] + sum(x for _, x in dots) / len(dots),
                box[1] + sum(y for y, _ in dots) / len(dots),
            )
            if nearness("left", i, q) > nearness("right", j, q):
                nearer[id(b)].append(a)
                lead += len(dots)
            else:
                nearer[id(a)].append(b)
                lead -= len(dots)
        if lead > 0:
            groups[-2:] = groups[:-3:-1]

        for side, (upper, fore, _) in outlines_of.items():
            bones = p.side(side)
            x, y = bones.elbow
            open_by = sum(
                (a - o) * (b - o)
                for a, b, o in zip(
                    bones.shoulder, bones.wrist, bones.elbow, strict=True
                )
            )
            rest = cover(outlines_of["left" if side == "right" else "right"])
            free = ImageChops.darker(cover([fore]), rest).getbbox() is None
            if split[side][:2] == [False, True] and open_by < 0 and free:
                # An open elbow that the other arm leaves free has no line across it.
                r = 45 * thick
                bend = Image.new("L", SIZE, 0)
                pen = ImageDraw.Draw(bend)
                pen.ellipse((x - r, y - r, x + r, y + r), fill=255)
                bends[id(fore)] = ImageChops.darker(bend, resized(cover([upper]), -2))
            middle = between(bones.elbow, bones.wrist, 0.5)
            if split[side][0] == split[side][1] and within(middle, cover([upper])):
                if nearness(side, 1, middle) > nearness(side, 0, middle):
                    doubled[id(fore)] = upper
                else:
                    doubled[id(upper)] = fore

    if sort:
        near_by = max(0.0, side_on(s.depth.turn[0], HIPS))
        tail_group = (0.68, tail, tail_locks)
        head_group = (0.68, [profile, hair[0]], cap_locks)
        from_behind = cos(facing) < 0
        # Hair on the back goes on from the cap with no line between them.
        on_back = from_behind and not hangs
        legs = [
            (0.725 - 0.175 * near_by, left_leg, [], "left.knee"),
            (0.725 + 0.175 * near_by, right_leg, [], "right.knee"),
        ]
        arms = [
            (0.775 - 0.075 * near_by, far, far_seams, "left.wrist"),
            (0.775 + 0.075 * near_by, near, near_seams, "right.wrist"),
        ]
        for pair in (legs, arms):
            pair.sort(key=lambda group: deep[group[3]][2])
        groups = [
            *(group[:3] for group in legs),
            *([] if from_behind else [tail_group]),
            (0.8, [torso, neck, skirt], pleats),
            *([tail_group] if from_behind else []),
            head_group,
            *(group[:3] for group in arms),
        ]
        joints = deep | {
            "knees": tuple(
                (a + b) / 2
                for a, b in zip(deep["left.knee"], deep["right.knee"], strict=True)
            )
        }

        def along(*chain):
            """Z of a chain of bones where it passes nearest to a picture point."""

            def z(q):
                found = []
                for a, b in pairwise(chain):
                    m, n = joints[a], joints[b]
                    run, rise = n[0] - m[0], n[1] - m[1]
                    x, y = q[0] - m[0], GROUND - q[1] - m[1]
                    t = (x * run + y * rise) / (run * run + rise * rise or 1)
                    t = min(1.0, max(0.0, t))
                    off = hypot(x - run * t, y - rise * t)
                    found.append((off, m[2] + (n[2] - m[2]) * t))
                return min(found)[1]

            return z

        body = along("pelvis", "waist", "chest")

        root = deep["head"][2] - 58 * head_by * cos(facing)

        def fall(q):
            """Hair lies on the back, or hangs straight down from the head."""
            return (
                root
                if hangs
                else body(q) - 70 * deep_by * cos(radians(s.depth.turn[1]))
            )

        # Each part: the unit it belongs to, its kind, its outline and its depth.
        solids = [
            ("trunk", "torso", torso, body),
            ("trunk", "neck", neck, along("chest", "neck", "head")),
            ("trunk", "skirt", skirt, along("pelvis", "knees")),
            ("head", "head", profile, along("head", "head")),
            ("head", "head", hair[0], along("head", "head")),
            ("tail", "tail", tail, fall),
        ]
        bones_of_leg = (("hip", "knee"), ("knee", "ankle"), ("heel", "toe"))
        for name, outlines, shapes in (
            ("left", far, left_leg),
            ("right", near, right_leg),
        ):
            solids += [
                (f"{name} {kind}", kind, part, along(f"{name}.{a}", f"{name}.{b}"))
                for kind, parts, bones in (
                    ("arm", outlines, parts_of_arm),
                    ("leg", shapes, bones_of_leg),
                )
                for part, (a, b) in zip(parts, bones, strict=True)
            ]
        under = {
            ("leg", "skirt"): inf,
            ("leg", "torso"): 60,
            ("neck", "head"): 60,
            ("torso", "head"): 60,
            # A hand at the face is on the far side when the head is seen from behind.
            ("head", "arm"): 25 - 90 * behind_head,
            ("torso", "arm"): 10,
            ("skirt", "arm"): 10,
            ("tail", "head"): inf,
            ("tail", "torso"): 25,
            ("tail", "neck"): 25,
        }

        palms = {id(far[2]), id(near[2])}

        def favour(a, b):
            """How far part a may be nearer than part b and still go under it."""
            if a[0] == b[0]:
                return {"trunk": 60, "head": inf}.get(a[0], 15)
            if on_back and {a[0], b[0]} == {"head", "tail"}:
                return inf
            kinds = (a[1], b[1])
            if kinds == ("arm", "arm"):
                # A hand laid on the other arm is on top of it.
                return 25 * ((id(b[2]) in palms) - (id(a[2]) in palms))
            return under.get(kinds, -under.get(kinds[::-1], 0))

        areas = [cover(o if unit == "tail" else [o]) for unit, _, o, _ in solids]
        rims = [resized(area, 2) for area in areas]
        cores = [resized(area, -2) for area in areas]
        blank = Image.new("L", SIZE, 0)
        hides = {id(part): blank for _, _, part, _ in solids}
        hides_lines = dict(hides)
        # Arm parts that go behind a thigh. They go behind the skirt on it as well.
        tucked = set()
        hides_tail = blank
        joints_of = dict(hides)

        def bury(m, n, box, piece, gain, lift):
            """Hide this piece of part m behind part n."""
            nonlocal hides_tail
            (unit, kind, part, _), (other, _, cover_part, _) = solids[m], solids[n]
            key = id(part)
            if kind == "arm" and cover_part in (left_leg[0], right_leg[0]):
                tucked.add(key)
            # Round ends that meet at a joint are one line. The first part keeps it.
            joint_below = unit == other and kind in ("arm", "leg") and m < n
            spot = blank.copy()
            spot.paste(piece, box[:2])
            spot = ImageChops.darker(spot, (cores if joint_below else areas)[n])
            hides[key] = ImageChops.lighter(hides[key], spot)
            if unit == other and kind in ("arm", "leg"):
                joints_of[key] = ImageChops.lighter(joints_of[key], spot)
            if kind == "tail" and other in ("trunk", "head"):
                hides_tail = ImageChops.lighter(hides_tail, spot)
            if not one_mass(unit, other) or gain > lift:
                hides_lines[key] = ImageChops.lighter(hides_lines[key], spot)

        def one_mass(unit, other):
            return unit == other or on_back and {unit, other} == {"head", "tail"}

        pairs = sorted(
            combinations(range(len(solids)), 2),
            key=lambda pair: {solids[k][1] for k in pair} == {"skirt", "arm"},
        )
        for m, n in pairs:
            a, b = solids[m], solids[n]
            shared = ImageChops.darker(rims[m], rims[n])
            box = shared.getbbox()
            if box is None:
                continue
            under_b, under_a = favour(a, b), favour(b, a)
            if {a[1], b[1]} == {"skirt", "arm"} and {id(a[2]), id(b[2])} & tucked:
                under_b = inf if b[1] == "skirt" else -inf
                under_a = -under_b
            patch = shared.crop(box)
            whole = inf in (under_b, under_a) or "tail" in (a[0], b[0])
            for piece in [patch] if whole else pieces(patch):
                dots = [
                    divmod(k, piece.width) for k, v in enumerate(piece.tobytes()) if v
                ]
                q = (
                    box[0] + sum(x for _, x in dots) / len(dots),
                    box[1] + sum(y for y, _ in dots) / len(dots),
                )
                gain = b[3](q) - a[3](q)
                if gain + under_b > 0:
                    bury(m, n, box, piece, gain, under_b)
                if under_a - gain > 0:
                    bury(n, m, box, piece, -gain, under_a)

    # Hair that hangs free is beside the head: over the body, under the face.
    veil = None
    if deep and hangs and not sort:
        groups.append((0.68, tail, tail_locks))
        skull = cover([profile, hair[0]])
        veil = ImageChops.subtract(cover(tail), skull)

    mask = Image.new("L", (SIZE[0] * S, SIZE[1] * S), 0)
    pen = ImageDraw.Draw(mask)
    scrap = None
    if sort and not hangs:
        loose_hair = ImageChops.subtract(cover(tail), hides_lines[id(tail)])
        scrap = scraps(loose_hair, cover([torso, neck, skirt, *far, *near]))
        if scrap:
            for seen_hair in (hides, hides_lines):
                key = id(tail)
                seen_hair[key] = ImageChops.lighter(seen_hair[key], scrap)
    if deep and not hangs and not sort:
        g = next(
            g for g, (_, ps, _) in enumerate(groups) if any(q is tail[0] for q in ps)
        )
        loose_hair = ImageChops.subtract(
            cover(tail), cover([q for _, ps, _ in groups[g + 1 :] for q in ps])
        )
        scrap = scraps(loose_hair, cover([torso, neck, skirt, *far, *near]))
    if scrap:
        for part in tail:
            pen.polygon([(x * S, y * S) for x, y in part], 255)
        mask.paste(0, mask=scrap.resize(mask.size))
    for _, parts, _ in groups:
        for part in parts:
            if scrap and any(part is q for q in tail):
                continue
            pen.polygon([(x * S, y * S) for x, y in part], 255)

    def hidden(q, covers):
        x, y = int(q[0]), int(q[1])
        if not (2 <= x < SIZE[0] - 2 and 2 <= y < SIZE[1] - 2):
            return True
        return any(m.getpixel((x, y)) for m in covers)

    strokes = []
    found = []

    def emit(run, weight, label):
        if len(run) >= 4:
            found.append(Line(*label, tuple((x, y) for x, y, _ in run), weight))
        i = 0
        while len(run) - i >= 4:
            n = rng.randint(26, 54)
            if len(run) - i - n < 9:
                n = len(run) - i
            piece = run[i : i + n]
            i += n - 3
            m = len(piece) - 1
            k = 1.5 * weight * rng.uniform(0.78, 1.08)
            strokes.append(
                Stroke(
                    tuple(
                        Sample(
                            round(x * S + rng.uniform(-0.7, 0.7), 2),
                            round(y * S + rng.uniform(-0.7, 0.7), 2),
                            round(
                                min(
                                    1.0,
                                    k
                                    * g
                                    * (0.2 + 0.8 * max(0.0, sin(pi * j / m)) ** 0.55),
                                ),
                                4,
                            ),
                            round(j * 0.005, 4),
                        )
                        for j, (x, y, g) in enumerate(piece)
                    )
                )
            )

    def shown(lines, covers, clip=None):
        """Do at least half of these lines show for half of their length or more?"""

        def longest(line):
            best = run = 0
            for x, y in line:
                clear = not hidden((x, y), covers) and (
                    clip is None or clip.getpixel((round(x), round(y))) > 0
                )
                run = run + 1 if clear else 0
                best = max(best, run)
            return best

        whole = 0
        for line in lines:
            points = resample(line, 5.0, False)
            run = longest(points)
            whole += run >= 4 and 2 * run >= len(points)
        return 2 * whole >= len(lines)

    # The light stays at the same side of the picture when the figure is mirrored.
    light = -0.6 if flip else 0.6

    def trace(pts, closed, covers, weight, label, clip=None, joins=False, joint=None):
        # From behind, a short piece of the jaw under the hair reads as a dash too.
        least = 11 if behind_head and pts is profile else 7
        pts = resample(pts, 5.0, closed)
        # A hand that points straight at the viewer has no length in the picture.
        if not pts:
            return
        m = len(pts)
        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))
        turn = 1 if area > 0 else -1
        marks = []
        under = []
        for i, q in enumerate(pts):
            if hidden(q, covers) or (
                clip is not None and not clip.getpixel((round(q[0]), round(q[1])))
            ):
                marks.append(None)
                if joins and not hidden(q, (*covers[:1], *covers[2:])):
                    under.append(i)
                continue
            a = pts[(i - 1) % m if closed else max(i - 1, 0)]
            b = pts[(i + 1) % m if closed else min(i + 1, m - 1)]
            d = unit(a, b)
            shade = max(0.0, turn * (light * d[1] - 0.8 * d[0])) if closed else 0.3
            marks.append((q[0], q[1], 0.76 + 0.34 * shade))
        if under:
            # A short piece runs on to the line it joins, or it reads as a stray dash.
            plain = list(marks)
            for i in under:
                for way in (1, -1):
                    run = 0
                    near_end = next((j for j in (1, 2) if plain[(i + way * j) % m]), 0)
                    while (
                        near_end and run < 6 and plain[(i + way * (near_end + run)) % m]
                    ):
                        run += 1
                    if 4 <= run < 6:
                        marks[i] = (*pts[i], 0.76)
        if joint:
            # A short piece of an arm or a leg that runs on from its next part is no
            # stray dash. Without it the hand or the foot hangs in the air.
            ends = [
                not mark and hidden(q, (joint,))
                for mark, q in zip(marks, pts, strict=True)
            ]
        if closed:
            if None in marks:
                k = marks.index(None)
                marks = marks[k:] + marks[:k]
                if joint:
                    ends = ends[k:] + ends[:k]
            else:
                marks.append(marks[0])
        run = []
        for i, mark in enumerate(marks + [None]):
            if mark:
                run.append(mark)
            else:
                runs_on = joint and (ends[i % m] or ends[i - len(run) - 1])
                # A short piece of a covered outline reads as a stray dash.
                if runs_on or not (sort and closed and len(run) < least):
                    emit(run, weight, label)
                run = []

    skirt_pixels = cover([skirt])

    def hatch(parts, occlusion, spacing, pressure, slope, part):
        slope = -slope if flip else slope
        field = cover(parts)
        points = [q for part in parts for q in part]
        x0, x1 = min(q[0] for q in points), max(q[0] for q in points)
        offsets = [y - slope * x for x, y in points]
        for b in range(int(min(offsets)), int(max(offsets)), spacing):
            y = slope * x0 + b + rng.uniform(-1.2, 1.2)
            trace(
                [(x0, y), (x1, y + (x1 - x0) * slope + rng.uniform(-6, 6))],
                False,
                (occlusion,),
                pressure,
                (part, "hatch"),
                field,
            )

    joint = cover([torso])
    cap = cover(
        [
            capsule(
                side.shoulder,
                between(side.shoulder, side.elbow, 0.16),
                23 * thick,
                21 * thick,
            )
            for side in (p.left, p.right)
        ]
    )
    shoulder_mask = ImageChops.darker(joint, cap)
    if sort:
        # A shoulder needs its line where it stands out against the hair.
        beside_hair = ImageChops.subtract(cover(tail), hides_tail)
        # At the edge of the body the arm draws the line, for it covers the body there.
        inside = resized(cover([torso, neck]), -3)
        shoulder_mask = ImageChops.darker(ImageChops.darker(joint, inside), cap)
        shoulder_mask = ImageChops.subtract(shoulder_mask, beside_hair)
    part_of = {
        id(torso): "torso",
        id(neck): "torso",
        id(skirt): "skirt",
        id(profile): "face",
        id(hair[0]): "head",
        **{id(lock): "hair" for lock in hair[1:]},
    }
    for side, outlines, shapes in (("left", far, left_leg), ("right", near, right_leg)):
        names = f"arm.{side}", f"arm.{side}", "hand"
        part_of |= {id(o): n for o, n in zip(outlines, names, strict=True)}
        names = f"leg.{side}", f"leg.{side}", f"shoe.{side}"
        part_of |= {id(o): n for o, n in zip(shapes, names, strict=True)}
    strand, hand_line = ("hair", "strand"), ("hand", "inner")
    for g, (weight, parts, lines) in enumerate(groups):
        if veil:
            rest = cover([q for _, ps, _ in groups[g + 1 : -1] for q in ps])
            above_it = skull if parts is tail else ImageChops.lighter(rest, veil)
        else:
            above = [q for _, ps, _ in groups[g + 1 :] for q in ps]
            if any(part is torso for part in parts):
                above = [q for q in above if id(q) not in ducked]
            above_it = cover(above)
            if scrap and any(part is tail[0] for part in parts):
                above_it = ImageChops.lighter(above_it, scrap)
        for i, part in enumerate(parts):
            beside = parts[:i] + parts[i + 1 :]
            others = cover([q for q in beside if q is not doubled.get(id(part))])
            if id(part) not in ducked and any(id(q) in ducked for q in beside):
                others = ImageChops.subtract(others, trunk)
            if id(part) in nearer:
                # The hand comes last, so its finger lines use its cover too.
                above_it = cover(nearer[id(part)])
                if veil:
                    above_it = ImageChops.lighter(above_it, veil)
            covers = (above_it, others)
            if sort:
                covers = (
                    (hides[id(part)],)
                    if parts is not tail
                    else (hides[id(tail)], others)
                )
            if id(part) in ducked and not sort:
                covers += (cover(ducked[id(part)]),)
            if id(part) in bends and not sort:
                covers += (bends[id(part)],)
            if part is near[0] or part is far[0]:
                covers += (shoulder_mask,)
            if behind and parts is over and i == 0 and not sort:
                covers += (cover(behind[-1:]),)
            trace(
                part,
                True,
                covers,
                weight,
                (part_of[id(part)], "contour"),
                joins=id(part) in nearer and not sort,
                joint=joints_of.get(id(part)) if sort else None,
            )
            if part is near[0] or part is far[0]:
                origin, elbow = (
                    (p.right.shoulder, p.right.elbow)
                    if part is near[0]
                    else (front, p.left.elbow)
                )
                along, normal = normals(origin, elbow, ahead)
                mid = between(origin, elbow, 0.5)
                seam = smooth(
                    [
                        add(mid, (x * thick, normal), (y * thick, along))
                        for x, y in [(-28, -1), (-7, 5), (12, 4), (28, -1)]
                    ],
                    False,
                )
                if not deep or shown([seam], covers, cover([part])):
                    trace(
                        seam, False, covers, weight, ("sleeve", "inner"), cover([part])
                    )
        if sort:
            above_it = hides_lines[id(tail if parts is tail else parts[-1])]
        if lines is locks or lines is cap_locks:
            field = cover(hair)
            for i in range(25):
                t = i / 24
                knots = [
                    (-60 + 39 * t, -39 - 47 * t),
                    (-40 + 64 * t, -52 - 38 * t),
                    (1 + 63 * t, -11 - 52 * t),
                    (37 + 51 * t, 29 - 41 * t),
                    (50 + 33 * t, 51 - 14 * t),
                ]
                for middle in (0, t) if deeper else (0,):
                    arcs, others = combed(knots, 1, middle), combed(knots, -1, middle)
                    if (
                        arcs
                        and others
                        and hypot(*add(arcs[0][0], (-1, others[0][0]))) < 1
                    ):
                        # Both sides start in the middle of the brow: draw one line.
                        arcs[0] = others.pop(0)[:0:-1] + arcs[0]
                    for arc in arcs:
                        press = rng.uniform(0.32, 0.55)
                        trace(
                            arc,
                            False,
                            (above_it,),
                            press * (0.8 if deeper else 1),
                            strand,
                            field,
                        )
                    for arc in others:
                        press = deeper * deeper * rng.uniform(0.28, 0.48)
                        trace(arc, False, (above_it,), press, strand, field)
        if lines is locks or lines is tail_locks:
            field = cover(hair)
            for path in strands:
                press = rng.uniform(0.26, 0.46)
                trace(path, False, (above_it,), press, strand, field)
        if lines is pleats:
            chest = hides_lines[id(torso)] if sort else above_it
            # From behind, the neckline is nearly straight.
            facing_us = cos(radians(s.depth.turn[1])) if deep else 1
            dip = 1 if facing_us >= 0 else 0.4
            span = max(0.35, min(1.0, abs(facing_us) / cos(radians(56))))
            collar = smooth(
                [
                    add(c, (span * x * chest_by, u), (dip * y * chest_by, up))
                    for x, y in [(-35, -9), (-19, -22), (14, -9), (39, 20)]
                ],
                False,
            )
            trace(collar, False, (chest,), 0.7, ("torso", "inner"), joint)
            hatch([skirt], above_it, 7, 0.27, -1.85, "skirt")
            belt = [
                add(w, (k * hip_by, uh), (8 - 0.002 * k * k, v))
                for k in range(-58, 59, 4)
            ]
            for dy in (0, 9):
                edge_of_belt = [(x, y + dy) for x, y in belt]
                trace(edge_of_belt, False, (chest,), 0.58, ("torso", "inner"), joint)
        for side, leg_parts in [(p.left, left_leg), (p.right, right_leg)]:
            if parts is leg_parts:
                shoe_name = part_of[id(parts[-1])]
                hatch([parts[-1]], above_it, 4, 0.54, -0.8, shoe_name)
                a = side.ankle
                strap = 18 - 7 * max(0.0, 1 - abs(ahead_by(side)) / sin(radians(FOOT)))
                strap *= thick
                trace(
                    [
                        (a[0] - strap, a[1] + 6),
                        (a[0], a[1] + 12),
                        (a[0] + strap, a[1] + 4),
                    ],
                    False,
                    (above_it,),
                    0.68,
                    (shoe_name, "inner"),
                )
        if deep and lines in (far_seams, near_seams) and not shown(lines, (above_it,)):
            continue
        for line in lines:
            trace(
                line,
                False,
                (above_it,),
                weight * 0.62,
                ("skirt", "fold")
                if lines is pleats
                else hand_line
                if lines in (far_seams, near_seams)
                else strand,
                skirt_pixels if lines is pleats else None,
            )

    if flip:
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        strokes = [
            Stroke(
                tuple(replace(q, x=round(mask.width - q.x, 2)) for q in stroke.samples)
            )
            for stroke in strokes
        ]
        # The mirror image exchanged the sides. Give every name its side back.
        other = {"left": "right", "right": "left"}
        found = [
            replace(
                line,
                part=".".join(other.get(word, word) for word in line.part.split(".")),
                points=tuple((mask.width / S - x, y) for x, y in line.points),
            )
            for line in found
        ]
    return mask, Recording(mask.size, tuple(strokes), 16, seed), tuple(found)
