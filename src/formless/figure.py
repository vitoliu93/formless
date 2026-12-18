"""One set of outlines feeds both the silhouette and the pencil strokes."""

from itertools import product
from math import atan2, cos, degrees, hypot, pi, radians, sin
from random import Random

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .anatomy import add, arm, forward, grip, leg, normals, smooth, unit
from .mannequin import FLAT, solve
from .pose import Pose, between
from .replay import Recording
from .stances import GROUND, Stance
from .stroke import Sample, Stroke

S = 2
SIZE = (1000, 1460)


def gust(s: Stance) -> float:
    """Wind strength from stride width and forward lean, 0.1 to 1."""
    if s.breeze is not None:
        return s.breeze
    spread = abs(s.legs[0][0] - s.legs[1][0])
    lean = max(0.0, -(s.spine[0] + s.spine[1]) / 2)
    return min(1.0, max(0.1, 0.1 + (spread - 10) / 45 + lean / 120))


def slack(joints) -> float:
    """How far hair leaves the back to hang straight down, 0 to 1, by torso lean."""
    a, b = joints["pelvis"], joints["chest"]
    lean = degrees(atan2(hypot(b[0] - a[0], b[2] - a[2]), b[1] - a[1]))
    t = min(1.0, max(0.0, (lean - 35) / 30))
    return t * t * (3 - 2 * t)


def tress(root, steps, aim, phase, wind, push=None):
    """Centre line of one lock: it turns to the wind, and push keeps it off the back."""
    q = root
    path = [q]
    for k in range(steps):
        t = k / steps
        ease = min(1.0, t / 0.4)
        a = radians(
            aim * ease * ease * (3 - 2 * ease)
            - 20 * wind * t * t
            + (7 + 17 * wind) * t * sin(2 * pi * 1.25 * t + phase)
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
    return found


def figure(p: Pose, s: Stance, seed: int = 42) -> tuple[Image.Image, Recording]:
    rng = Random(seed)
    wind = gust(s)

    def shoe(side):
        a = side.ankle
        r = (a[0] - side.toe[0]) / abs(FLAT.toe[0]) if s.depth else 1
        foot = [
            (a[0] + 13, a[1] - 8),
            (a[0] + 19, GROUND - 37),
            (side.heel[0] - 6 * r, GROUND - 22),
            (side.heel[0] - 6 * r, GROUND),
            (a[0] - 4 * r, GROUND),
            (a[0] - 22 * r, GROUND - 5),
            (a[0] - 49 * r, GROUND),
            (side.toe[0] + 8 * r, GROUND),
            (side.toe[0], GROUND - 9),
            (side.toe[0] + 8 * r, GROUND - 19),
            (side.toe[0] + 35 * r, GROUND - 22),
            (side.toe[0] + 53 * r, GROUND - 30),
            (a[0] - 12, a[1] + 2),
        ]
        return [(x, min(y, GROUND)) for x, y in smooth(foot, n=4)]

    c, w, pe = p.shoulders, p.waist, p.pelvis
    u = unit(p.left.shoulder, p.right.shoulder)
    uh = unit(p.left.hip, p.right.hip)
    up = unit(w, c)
    v = unit(w, pe)
    rib = between(c, w, 0.55)
    deep = solve(s) if s.depth else None

    def seen(a, b, full):
        """Width left when the body turns: its depth is 0.62 of its width."""
        if not deep:
            return 1.0
        r = min(1.0, hypot(b[0] - a[0], b[1] - a[1]) / full)
        return (r * r + 0.62**2 * (1 - r * r)) ** 0.5

    ks = seen(p.left.shoulder, p.right.shoulder, 2 * FLAT.shoulder)
    kh = seen(p.left.hip, p.right.hip, FLAT.pelvis)
    turn = max(0.0, min(1.0, (p.left.elbow[0] - p.left.shoulder[0]) / 100))
    front = between(p.left.shoulder, c, 0.57 * turn)
    half = [
        lambda k, o: add(
            c, (25 * ks * k * (1 - 0.6 * turn if k < 0 else 1), u), (46, up)
        ),
        lambda k, o: add(between(c, o, 0.5), (3 * k, u), (23, up)),
        lambda k, o: add(o, (2 * k, u), (17, up)),
        lambda k, o: add(o, (17 * ks * k, u), (-5, up)),
        lambda k, o: add(o, (13 * ks * k, u), (-34, up)),
        lambda k, o: add(rib, (ks * (72 * k + (16 * turn if k < 0 else 0)), u)),
        lambda k, o: add(w, (59 * kh * k, uh)),
        lambda k, o: add(p.side("left" if k < 0 else "right").hip, (36 * kh * k, uh)),
        lambda k, o: add(
            p.side("left" if k < 0 else "right").hip, (22 * kh * k, uh), (45, v)
        ),
    ]
    torso = smooth(
        [f(-1, front) for f in half]
        + [add(pe, (50, v))]
        + [f(1, p.right.shoulder) for f in half[::-1]]
    )
    neck = capsule(c, between(p.neck, p.head, 0.48), 29, 26)

    hem_y = pe[1] + 178

    def thigh_x(side):
        t = (hem_y - side.hip[1]) / (side.knee[1] - side.hip[1])
        return between(side.hip, side.knee, min(1.0, max(0.0, t)))[0]

    xs = [thigh_x(p.left), thigh_x(p.right)]
    xl, xr = min(xs) - 50 * kh + 14 * wind, max(xs) + 46 * kh + 105 * wind
    phase = rng.uniform(0, 2 * pi)
    hem = [
        (
            xl + (xr - xl) * t,
            hem_y
            - 58 * wind * t**1.6
            + (5 + 9 * wind) * sin(4.2 * pi * t + phase) * (0.4 + 0.6 * t),
        )
        for t in (i / 10 for i in range(11))
    ]
    right_hip = add(p.right.hip, (40 * kh + 22 * wind, uh))
    skirt = smooth(
        [add(w, (-44 * kh, uh)), add(p.left.hip, (-41 * kh, uh))]
        + hem
        + [add(between(right_hip, hem[-1]), (26 * wind, (1, 0))), right_hip]
        + [add(w, (44 * kh, uh))]
    )
    folds = [
        smooth(
            [between(top, h, 0.32), add(between(top, h, 0.68), (9 * wind, (1, 0))), h],
            False,
        )
        for i, h in enumerate(hem)
        if i % 3 == 1
        for top in [add(w, (44 * kh * (i / 5 - 1), uh))]
    ]

    tilt = radians(s.pitch)

    def loc(a, b):
        return (
            p.head[0] + a * cos(tilt) - b * sin(tilt),
            p.head[1] + b * cos(tilt) + a * sin(tilt),
        )

    def oval(a, b, rx, ry):
        return [
            loc(a + rx * cos(i * pi / 24), b + ry * sin(i * pi / 24)) for i in range(48)
        ]

    # Seen from the front the head is narrower and the nose no longer stands out.
    facing = radians(s.depth.head) if s.depth else pi / 2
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
            loc(a * side + f[0] * (1 - side), b * side + f[1] * (1 - side))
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
    hair, locks = (
        [oval(18 * away, -19 - 9 * (1 - away), 64 + 8 * away, 70 + 9 * away)],
        [],
    )
    for j in range(4):
        locks.append(
            smooth(
                [
                    loc(a, b)
                    for a, b in [
                        (-62 + 6 * j, -31 - 9 * j),
                        (-41 + 11 * j, -46 - 5 * j),
                        (-12 + 10 * j, -6 - 8 * j),
                        (24 + 8 * j, 24 - 8 * j),
                        (44 + 6 * j, 53 - 5 * j),
                    ]
                ],
                False,
            )
        )
    # Hair hangs from the back of the head. It is behind a body that faces us.
    faces_us = bool(deep) and s.depth.turn[1] < 90

    def back(y):
        """The edge of the torso on the side of the back, at this height."""
        xs = [q[0] for q in torso if abs(q[1] - y) < 12]
        return max(xs) if xs else None

    loose = slack(deep) if deep else 0.0
    breeze = wind * (1 - loose)
    # Hair stays along the back until it is nearly straight down, then comes forward.
    hangs = loose > 0.8

    def off_back(i):
        def push(q):
            edge = back(q[1])
            if edge is not None and q[0] < edge + 5 * (i - 3):
                pull = 0.0 if hangs else 0.3
                return q[0] + pull * (edge + 5 * (i - 3) - q[0]), q[1]
            return q

        return push

    strands = []
    for i in range(9):
        phi = radians(-53 + 93 * i / 8) - tilt * loose
        b = 72 * sin(phi)
        q = loc(58 * cos(phi), b)
        length = (215 + 95 * rng.random()) * (1 + 0.3 * breeze) + (72 - b) * 0.75
        aim = 74 * breeze + rng.uniform(-9, 9)
        ph = rng.uniform(0, 2 * pi)
        steps = int(length / 10)
        if loose:
            steps = max(2, min(steps, int((GROUND - 20 - q[1]) / 10)))
        path = tress(q, steps, aim, ph, breeze, off_back(i) if faces_us else None)
        left, right = [], []
        for k, q in enumerate(path):
            d = unit(path[max(k - 1, 0)], path[min(k + 1, steps)])
            r = 19 * (1 - k / steps) ** 0.75 + 0.8
            left.append((q[0] - d[1] * r, q[1] + d[0] * r))
            right.append((q[0] + d[1] * r, q[1] - d[0] * r))
        hair.append(left + right[::-1])
        locks.append(path[steps // 4 : -2])
        for fraction in (0.15, 0.36, 0.68, 0.84):
            strands.append([between(l, r, fraction) for l, r in zip(left, right)][1:-2])

    def raised(side):
        return side.hand[1] < p.neck[1]

    ahead = forward(p.left)
    clasp, hold = grip(p.left, p.right), grip(p.right, p.left)
    far, far_seams = arm(p.left, front, ahead, clasp)
    near, near_seams = arm(p.right, p.right.shoulder, ahead, hold)
    crossed = hold > 0.5 or (p.left.wrist[0] > c[0] and p.left.elbow[0] < c[0])
    clasped = clasp > 0.5 and not crossed
    up_far, up_near = raised(p.left), raised(p.right)
    left_leg, right_leg = (
        [*leg(side, forward(side)), shoe(side)] for side in (p.left, p.right)
    )
    split = 1 if crossed else 2 if clasped else 3
    behind, over = ([], far) if up_far else (far[:split], far[split:])
    near_top = up_near or crossed
    groups = [
        (0.5, behind, far_seams if len(behind) == 3 else []),
        (0.55, left_leg, []),
        (0.9, right_leg, []),
        (0.8, [torso, neck, skirt], folds),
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
        cap_locks, tail_locks = locks[:4], locks[4:]
        tail = hair[1:]
        groups = [
            (0.5, layers["left"][0] + layers["right"][0], []),
            (0.55, left_leg, []),
            (0.9, right_leg, []),
            *([(0.68, tail, tail_locks)] if faces_us and not hangs else []),
            (0.8, [torso, neck, skirt], folds),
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
    # The part of a folded arm that lies on the other part of the same arm.
    folded = {}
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
            middle = between(bones.elbow, bones.wrist, 0.5)
            if split[side][0] == split[side][1] and within(middle, cover([upper])):
                if nearness(side, 1, middle) > nearness(side, 0, middle):
                    folded[id(fore)] = upper
                else:
                    folded[id(upper)] = fore

    # Hair that hangs free is beside the head: over the body, under the face.
    veil = None
    if deep and hangs:
        groups.append((0.68, tail, tail_locks))
        skull = cover([profile, hair[0]])
        veil = ImageChops.subtract(cover(tail), skull)

    mask = Image.new("L", (SIZE[0] * S, SIZE[1] * S), 0)
    pen = ImageDraw.Draw(mask)
    scrap = None
    if deep and not hangs:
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
        mask.paste(0, mask=scrap.filter(ImageFilter.MaxFilter(5)).resize(mask.size))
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

    def emit(run, weight):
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

    def trace(pts, closed, covers, weight, clip=None, joins=False):
        pts = resample(pts, 5.0, closed)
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
            shade = max(0.0, turn * (0.6 * d[1] - 0.8 * d[0])) if closed else 0.3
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
        if closed:
            if None in marks:
                k = marks.index(None)
                marks = marks[k:] + marks[:k]
            else:
                marks.append(marks[0])
        run = []
        for mark in marks + [None]:
            if mark:
                run.append(mark)
            else:
                emit(run, weight)
                run = []

    skirt_pixels = cover([skirt])

    def hatch(parts, occlusion, spacing, pressure, slope):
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
                field,
            )

    joint = cover([torso])
    cap = cover(
        [
            capsule(side.shoulder, between(side.shoulder, side.elbow, 0.16), 23, 21)
            for side in (p.left, p.right)
        ]
    )
    shoulder_mask = ImageChops.darker(joint, cap)
    for g, (weight, parts, lines) in enumerate(groups):
        if veil:
            rest = cover([q for _, ps, _ in groups[g + 1 : -1] for q in ps])
            later = skull if parts is tail else ImageChops.lighter(rest, veil)
        else:
            above = [q for _, ps, _ in groups[g + 1 :] for q in ps]
            if any(part is torso for part in parts):
                above = [q for q in above if id(q) not in ducked]
            later = cover(above)
            if scrap and any(part is tail[0] for part in parts):
                later = ImageChops.lighter(later, scrap)
        for i, part in enumerate(parts):
            beside = parts[:i] + parts[i + 1 :]
            others = cover([q for q in beside if q is not folded.get(id(part))])
            if id(part) not in ducked and any(id(q) in ducked for q in beside):
                others = ImageChops.subtract(others, trunk)
            if id(part) in nearer:
                # The hand comes last, so its finger lines use its cover too.
                later = cover(nearer[id(part)])
                if veil:
                    later = ImageChops.lighter(later, veil)
            covers = (later, others)
            if id(part) in ducked:
                covers += (cover(ducked[id(part)]),)
            if part is near[0] or part is far[0]:
                covers += (shoulder_mask,)
            if behind and parts is over and i == 0:
                covers += (cover(behind[-1:]),)
            trace(part, True, covers, weight, joins=id(part) in nearer)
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
                        add(mid, (x, normal), (y, along))
                        for x, y in [(-28, -1), (-7, 5), (12, 4), (28, -1)]
                    ],
                    False,
                )
                if not deep or shown([seam], covers, cover([part])):
                    trace(seam, False, covers, weight, cover([part]))
        if lines is locks or lines is cap_locks:
            field = cover(hair)
            for i in range(25):
                t = i / 24
                arc = smooth(
                    [
                        loc(-60 + 39 * t, -39 - 47 * t),
                        loc(-40 + 64 * t, -52 - 38 * t),
                        loc(1 + 63 * t, -11 - 52 * t),
                        loc(37 + 51 * t, 29 - 41 * t),
                        loc(50 + 33 * t, 51 - 14 * t),
                    ],
                    False,
                )
                trace(arc, False, (later,), rng.uniform(0.32, 0.55), field)
        if lines is locks or lines is tail_locks:
            field = cover(hair)
            for strand in strands:
                trace(strand, False, (later,), rng.uniform(0.26, 0.46), field)
        if lines is folds:
            collar = smooth(
                [
                    add(c, (x, u), (y, up))
                    for x, y in [(-35, -9), (-19, -22), (14, -9), (39, 20)]
                ],
                False,
            )
            trace(collar, False, (later,), 0.7, joint)
            hatch([skirt], later, 7, 0.27, -1.85)
            belt = [add(w, (k, uh), (8 - 0.002 * k * k, v)) for k in range(-58, 59, 4)]
            for dy in (0, 9):
                trace([(x, y + dy) for x, y in belt], False, (later,), 0.58, joint)
        for side, leg_parts in [(p.left, left_leg), (p.right, right_leg)]:
            if parts is leg_parts:
                hatch([parts[-1]], later, 4, 0.54, -0.8)
                a = side.ankle
                trace(
                    [(a[0] - 18, a[1] + 6), (a[0], a[1] + 12), (a[0] + 18, a[1] + 4)],
                    False,
                    (later,),
                    0.68,
                )
        if deep and lines in (far_seams, near_seams) and not shown(lines, (later,)):
            continue
        for line in lines:
            trace(
                line,
                False,
                (later,),
                weight * 0.62,
                skirt_pixels if lines is folds else None,
            )

    return mask, Recording(mask.size, tuple(strokes), 16, seed)
