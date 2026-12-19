"""A loose drawing: fewer and longer strokes from the labelled lines of one figure.

It reads the lines, the joints and the stance. docs/loose.md is the contract.
All sizes are in points of the canvas of the pencil drawing.
"""

from dataclasses import dataclass, replace
from itertools import pairwise
from math import acos, ceil, degrees, dist, exp, inf, pi, sin
from random import Random

from .figure import Line, S, resample
from .mannequin import FLAT, Build, solve
from .pose import Pose, between
from .replay import Recording
from .sound import centre
from .stances import Stance
from .stroke import Sample, Stroke

STEP = 6.0
DIAMETER = 22
SIDES = ("left", "right")
FORCE = {
    ("face", "contour"): 0.74,
    ("head", "contour"): 0.82,
    ("hair", "contour"): 0.7,
    ("hair", "strand"): 0.8,
    ("torso", "contour"): 0.82,
    ("torso", "inner"): 0.4,
    ("sleeve", "inner"): 0.36,
    ("arm", "contour"): 0.8,
    ("hand", "contour"): 0.86,
    ("hand", "inner"): 0.5,
    ("skirt", "contour"): 0.85,
    ("leg", "contour"): 0.92,
    ("shoe", "contour"): 0.85,
    ("shoe", "inner"): 0.75,
    ("ground", "contour"): 0.4,
}
PLEAT = 0.68
ORDER = (
    ("face", "head", "torso"),
    ("sleeve", "arm", "hand", "leg"),
    ("hair", "skirt"),
    ("shoe", "ground"),
)
FRONT = ("hand", "arm", "torso", "skirt", "face", "head", "leg", "hair", "shoe")
"""Of two lines that nearly coincide, the part named first keeps its line."""


@dataclass(frozen=True)
class Mark:
    """A stroke before it has pressure."""

    part: str
    kind: str
    points: list
    force: float = 1.0

    @property
    def body(self):
        return self.part.split(".")[0]


def size(path):
    return sum(dist(a, b) for a, b in pairwise(path))


def even(path, step=STEP):
    """The same path with points at equal distances, both ends included."""
    n = max(2, ceil(size(path) / step))
    out = resample(path, size(path) / n or 1, False)[:n]
    return [*out, path[-1]]


def calm(path, times):
    """Take the small bumps out of a path. The ends stay."""
    for _ in range(times):
        path = [
            path[0],
            *(
                ((a[0] + 2 * b[0] + c[0]) / 4, (a[1] + 2 * b[1] + c[1]) / 4)
                for a, b, c in zip(path, path[1:], path[2:], strict=False)
            ),
            path[-1],
        ]
    return path


def angle(a, b, c, d):
    """Degrees between the directions a to b and c to d."""
    u, v = (b[0] - a[0], b[1] - a[1]), (d[0] - c[0], d[1] - c[1])
    m = dist(a, b) * dist(c, d)
    if not m:
        return 0.0
    return degrees(acos(max(-1, min(1, (u[0] * v[0] + u[1] * v[1]) / m))))


def turns(path, reach=4):
    """Degrees the path turns around each point."""
    last = len(path) - 1
    out = []
    for i, q in enumerate(path):
        k = min(reach, i, last - i)
        out.append(angle(path[i - k], q, q, path[i + k]) if k else 0.0)
    return out


def inner_end(path, start, reach=36):
    """A point of the path a short way from one of its ends."""
    seq = path if start else path[::-1]
    return next((q for q in seq if dist(q, seq[0]) >= reach), seq[-1])


def near(q, path):
    return min((dist(q, r) for r in path), default=inf)


def project(q, a, b):
    """Where q lies beside the bone from a to b: along it, from 0 to 1, and its side."""
    u = (b[0] - a[0], b[1] - a[1])
    v = (q[0] - a[0], q[1] - a[1])
    m = u[0] ** 2 + u[1] ** 2 or 1
    return (u[0] * v[0] + u[1] * v[1]) / m, u[0] * v[1] - u[1] * v[0]


def off(q, a, b):
    t = min(1.0, max(0.0, project(q, a, b)[0]))
    return dist(q, between(a, b, t))


class Body:
    """The joints of the pose on the canvas, and the weight on each leg."""

    def __init__(self, p: Pose, s: Stance, build: Build = FLAT):
        self.p = p
        self.bones = {}
        for name in SIDES:
            side = {k: (x * S, y * S) for k, (x, y) in vars(p.side(name)).items()}
            for part, joints in (
                ("arm", ("shoulder", "elbow", "wrist")),
                ("leg", ("hip", "knee", "ankle")),
                ("hand", ("wrist", "hand")),
                ("shoe", ("heel", "toe")),
            ):
                self.bones[f"{part}.{name}"] = list(
                    pairwise(side[joint] for joint in joints)
                )
        head, neck, waist, pelvis, chest = (
            (x * S, y * S) for x, y in (p.head, p.neck, p.waist, p.pelvis, p.shoulders)
        )
        knees = between(
            self.bones["leg.left"][0][1], self.bones["leg.right"][0][1], 0.5
        )
        self.head = head
        self.up = (head[0] - neck[0], head[1] - neck[1])
        self.trunk = neck, pelvis
        self.bones |= {
            "torso": [(chest, waist), (waist, pelvis)],
            "skirt": [(waist, knees)],
            "face": [(head, neck)],
            "head": [(head, head)],
        }
        points = solve(s, build)
        mass = centre(points)
        gaps = []
        for name in SIDES:
            feet = [points[f"{name}.{end}"] for end in ("heel", "toe")]
            lifted = max(y for _, y, _ in feet) > 4
            x, z = ((feet[0][i] + feet[1][i]) / 2 for i in (0, 2))
            gaps.append(inf if lifted else dist((x, z), (mass[0], mass[2])))
        a, b = gaps
        share = 0.5 if a == b else 1.0 if b == inf else 0.0 if a == inf else b / (a + b)
        self.load = {"left": share, "right": 1 - share}

    def bone(self, part, q):
        """The bone of this part that q lies beside."""
        return min(self.bones[part], key=lambda ab: off(q, *ab))

    def name(self, line):
        """Give a hand the name of its side."""
        if line.part != "hand":
            return line.part
        return min(
            (f"hand.{name}" for name in SIDES),
            key=lambda part: sum(off(q, *self.bones[part][0]) for q in line.points),
        )


def mass_of(part):
    """The connected mass a part belongs to. Its own lines do not overlap it."""
    body, _, side = part.partition(".")
    if body in ("arm", "hand"):
        return f"arm.{side}"
    if body in ("leg", "shoe"):
        return f"leg.{side}"
    return "head" if body in ("face", "head", "hair") else "trunk"


def split(path, gone):
    """The pieces of a path that stay when the marked points go."""
    closed = dist(path[0], path[-1]) < 1
    if closed and any(gone):
        k = gone.index(True)
        path, gone = path[k:-1] + path[:k], gone[k:-1] + gone[:k]
    runs, run = [], []
    for q, cut in zip([*path, None], [*gone, True], strict=True):
        if not cut:
            run.append(q)
        elif run:
            if len(run) > 2:
                runs.append(run)
            run = []
    return runs


def opened(marks, body):
    """Take away the caps that close a forearm at the wrist, a hand and a shoe."""
    hands = {m.part: m.points for m in marks if m.body == "hand"}
    out = []
    for m in marks:
        pieces = [m.points]
        _, _, side = m.part.partition(".")
        if m.body == "arm":
            elbow, wrist = body.bones[m.part][1]
            palm = hands.get(f"hand.{side}")
            if palm and near(wrist, palm) < 60:
                gone = [
                    project(q, elbow, wrist)[0] > 0.985 and dist(q, wrist) < 60
                    for q in m.points
                ]
                pieces = split(m.points, gone)
        elif m.body == "hand":
            wrist, tip = body.bones[m.part][0]
            if dist(wrist, tip) > 40:
                gone = [
                    project(q, wrist, tip)[0] < 0 and dist(q, wrist) < 34
                    for q in m.points
                ]
                pieces = split(m.points, gone)
        elif m.body == "shoe":
            ankle = body.bones[f"leg.{side}"][1][1]
            pieces = split(m.points, [q[1] < ankle[1] + 4 for q in m.points])
        out += [replace(m, points=piece) for piece in pieces]
    return out


def joined(marks, body, reach=80):
    """Run the pieces of one line together where they meet and go on."""
    marks = [replace(m, points=even(m.points)) for m in marks]
    while True:
        best = None
        for i, m in enumerate(marks):
            for j in range(i + 1, len(marks)):
                n = marks[j]
                if m.part != n.part or m.kind != n.kind:
                    continue
                for back_m in (False, True):
                    for back_n in (False, True):
                        a = m.points[::-1] if back_m else m.points
                        b = n.points[::-1] if back_n else n.points
                        cost = meeting(a, b, m.part, body)
                        if dist(a[-1], b[0]) > reach:
                            continue
                        if cost is not None and (best is None or cost < best[0]):
                            best = cost, i, j, a, b
        if best is None:
            return marks
        _, i, j, a, b = best
        marks[i] = replace(marks[i], points=even(a + bridge(a, b) + b))
        del marks[j]


def meeting(a, b, part, body):
    """The cost of running from the end of a into the start of b, or None."""
    gap = dist(a[-1], b[0])
    if gap > 80:
        return None
    back, ahead = inner_end(a, False), inner_end(b, True)
    turn = angle(back, a[-1], b[0], ahead)
    if gap < 24 and turn < 60:
        return gap + turn / 2
    if gap > 24:
        turn = angle(back, a[-1], a[-1], b[0]) + angle(a[-1], b[0], b[0], ahead)
    limit, reach = 80 if gap < 24 else 60, 44
    if part.startswith(("arm", "leg")):
        bones = body.bones[part]
        one, two = (body.bone(part, q) for q in (back, ahead))
        sides = project(back, *one)[1] * project(ahead, *two)[1]
        if one != two and max(dist(q, bones[0][1]) for q in (a[-1], b[0])) < 110:
            if bones.index(one) > bones.index(two):
                return meeting(b[::-1], a[::-1], part, body)
            limit, reach = 165, 80
        if sides <= 0:
            return None
        if one == two and gap > 24:
            limit, reach = 85, 72
        if turn < 35:
            reach = max(reach, 72)
    if turn > limit or gap > reach:
        return None
    return gap + turn / 2


def bridge(a, b):
    """A curve over the gap between the end of a and the start of b."""
    gap = dist(a[-1], b[0])
    if gap < 2 * STEP:
        return []
    ends = []
    for path, start, way in ((a, False, 1), (b, True, -1)):
        q, r = inner_end(path, start), path[0] if start else path[-1]
        k = way * gap / (dist(q, r) or 1)
        ends.append(((r[0] - q[0]) * k, (r[1] - q[1]) * k))
    out = []
    n = ceil(gap / STEP)
    for i in range(1, n):
        t = i / n
        h = (2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, 3 * t**2 - 2 * t**3)
        k = t**3 - t**2
        out.append(
            tuple(
                h[0] * a[-1][c] + h[1] * ends[0][c] + h[2] * b[0][c] + k * ends[1][c]
                for c in (0, 1)
            )
        )
    return out


def cornered(m, limit=70):
    """Cut a line at its sharp corners: the ends of a hem, the tip of a lock."""
    bend = turns(m.points, 5)
    cuts = [
        i
        for i, t in enumerate(bend)
        if t > limit and t == max(bend[max(0, i - 8) : i + 9])
    ]
    out, start = [], 0
    for i in [*cuts, len(m.points) - 1]:
        if i - start > 1:
            out.append(replace(m, points=m.points[start : i + 1]))
            start = i
    return out


def apart(marks, close=13, lean=24):
    """Where two lines nearly coincide, keep one of them."""
    ranked = sorted(marks, key=lambda m: (FRONT.index(m.body), -size(m.points)))
    kept = []
    for m in ranked:
        path = m.points
        double = []
        for i, q in enumerate(path):
            a, b = path[max(0, i - 2)], path[min(len(path) - 1, i + 2)]
            double.append(
                any(
                    min(way := angle(a, b, c, d), 180 - way) < lean
                    for other in kept
                    for c, r, d in zip(
                        other.points, other.points[1:], other.points[2:], strict=False
                    )
                    if dist(q, r) < close
                )
            )
        runs, start = [], 0
        for i in range(1, len(path) + 1):
            if i == len(path) or double[i] != double[start]:
                runs.append((start, i, double[start]))
                start = i
        long = {k for a, b, d in runs if d and b - a >= 8 for k in range(a, b)}
        pieces = split(path, [k in long for k in range(len(path))]) if long else [path]
        if long and m.body != "torso":
            # What is left beside a longer line must be long too, or it is a scrap.
            pieces = [piece for piece in pieces if size(piece) > 130]
        kept += [replace(m, points=piece) for piece in pieces]
    return kept


def stubs(marks, body):
    """Drop the short pieces that hang free. One that links two lines may stay."""

    def least(m):
        if m.body == "torso":
            # The side of the body between two locks of hair reads as a dashed line.
            middle = m.points[len(m.points) // 2]
            bone = body.bone("torso", middle)
            return 130 if project(middle, *bone)[0] > 0.15 else 44
        return {"skirt": 90, "hand": 44}.get(m.body, 60)

    kept = [m for m in marks if size(m.points) > least(m)]
    for m in marks:
        ends = m.points[0], m.points[-1]
        if m not in kept and size(m.points) > 30:
            tips = [q for o in kept for q in (o.points[0], o.points[-1])]
            if all(near(q, tips) < 36 for q in ends):
                kept.append(m)
    return kept


def whole(kept, marks):
    """Give back a line to every visible part that lost all of its own."""
    kept = list(kept)
    for part in sorted({m.part for m in marks}):
        mine = [m for m in marks if m.part == part]
        limb = part.startswith(("arm", "leg", "hair"))
        if not limb and not any(m.part == part for m in kept):
            kept.append(max(mine, key=lambda m: size(m.points)))
    return kept


def banks(part, seen, body):
    """The visible outline along each bone of a limb, one list for each side of it."""
    bones = body.bones[part]
    out = [([], []) for _ in bones]
    for m in seen:
        if m.part != part:
            continue
        for a, b in pairwise(even(m.points, 4)):
            q = between(a, b, 0.5)
            i = min(range(len(bones)), key=lambda i: off(q, *bones[i]))
            t, side = project(q, *bones[i])
            if 0 <= t <= 1:
                out[i][side >= 0].append((q, dist(a, b)))
    return out


def along(path, bank):
    """How much of this outline a stroke follows."""
    cells = {}
    for q in even(path, 4):
        cells.setdefault((q[0] // 9, q[1] // 9), []).append(q)
    total = 0.0
    for q, n in bank:
        x, y = q[0] // 9, q[1] // 9
        close = [
            r
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for r in cells.get((x + i, y + j), ())
        ]
        total += n * (near(q, close) < 8)
    return total


def stretches(path, others, close=8):
    """The pieces of a path that no other line shows yet. They meet those lines."""
    bare = [all(near(q, o) > close for o in others) for q in path]
    wide = [any(bare[max(0, i - 1) : i + 2]) for i in range(len(path))]
    return split(path, [not b for b in wide])


def mended(kept, solid, seen, body):
    """Give every visible limb segment one stroke along most of its outline."""
    kept = list(kept)
    for part in [p for p in body.bones if p.startswith(("arm", "leg"))]:
        pool = [m for m in (*solid, *seen) if m.part == part]
        for sides in banks(part, seen, body):
            full = max(sum(n for _, n in bank) for bank in sides)
            if full < 1:
                continue

            def follows(path, sides=sides):
                return max(along(path, bank) for bank in sides)

            mine = [m for m in kept if m.part == part]
            if max((follows(m.points) for m in mine), default=0) >= 0.54 * full:
                continue
            best = max(pool, key=lambda m: follows(m.points))
            path = even(best.points)
            if follows(path) < 0.54 * full:
                path = max([path, *linked(pool)], key=follows)
            fresh = stretches(path, [m.points for m in mine])
            fresh = max(fresh, key=follows, default=[])
            if fresh and follows(fresh) >= 0.54 * full:
                kept.append(replace(best, points=fresh))
                continue
            kept = [m for m in kept if m.part != part]
            for m in mine:
                rest = stretches(m.points, [path])
                if len(rest) == 1 and size(rest[0]) > 0.9 * size(m.points):
                    rest = [m.points]
                kept += [replace(m, points=o) for o in rest if size(o) > 40]
            kept.append(replace(best, points=path))
    return kept


def linked(pool, reach=30):
    """Two pieces of one part that meet in the crook of a joint, as one path."""
    paths = [even(m.points) for m in pool]
    for i, one in enumerate(paths):
        for two in paths[i + 1 :]:
            for a in (one, one[::-1]):
                for b in (two, two[::-1]):
                    if 1 < dist(a[-1], b[0]) < reach:
                        yield even([*a, *b])


def uncovered(kept, seen, own=False):
    """Give back the outline of a limb where another limb goes under it.

    With `own`, do this for a hand over its own forearm.
    """
    kept = list(kept)
    limbs = [m for m in seen if m.body in ("arm", "leg", "hand")]
    for under in limbs:
        path = under.points
        if under.body == "hand" or dist(path[0], path[-1]) < 8:
            continue
        for end, inner in (
            (path[0], inner_end(path, True, 18)),
            (path[-1], inner_end(path, False, 18)),
        ):
            for top in limbs:
                if top.part == under.part or own != (
                    mass_of(top.part) == mass_of(under.part)
                ):
                    continue
                if near(end, top.points) > 12 or near(inner, top.points) < 10:
                    continue
                mine = [m.points for m in kept if m.part == top.part]
                if min((near(end, o) for o in mine), default=inf) < 14:
                    continue
                pieces = stretches(top.points, mine)
                piece = min(pieces, key=lambda o: near(end, o), default=[])
                if near(end, piece) < 14:
                    kept.append(replace(top, points=piece))
    return kept


def contours(lines, body):
    marks = [
        Mark(body.name(line), line.kind, list(line.points))
        for line in lines
        if line.kind == "contour"
    ]
    seen = [replace(m, points=even(m.points)) for m in marks]
    marks = joined(opened(marks, body), body)
    cut = []
    for m in marks:
        cut += cornered(m) if m.body in ("skirt", "hair") else [m]
    hair = [m for m in cut if m.body == "hair"]
    longest = max((size(m.points) for m in hair), default=0)
    skull = [q for m in marks if m.body == "head" for q in m.points]
    hair = [
        falling(m, skull, body)
        for m in hair
        if size(m.points) > max(190, 0.3 * longest)
    ]
    solid = [m for m in cut if m.body != "hair"]
    kept = whole(stubs(apart(solid + hair), body), solid)
    for _ in range(2):
        kept = uncovered(mended(kept, solid, seen, body), seen)
        limbs = [m for m in kept if m.body in ("arm", "leg")]
        kept = [m for m in kept if m not in limbs] + joined(limbs, body, 3 * STEP)
    return uncovered(fastened(kept), seen, own=True)


def falling(m, skull, body):
    """An edge of the hair from the head to its tip, without the turn at the tip."""
    path = m.points
    if dist(path[0], body.head) > dist(path[-1], body.head):
        path = path[::-1]
    tip = max(range(len(path)), key=lambda i: dist(path[i], body.head))
    path = path[: tip + 1] if tip > 0.6 * len(path) else path
    if skull:
        root = min(skull, key=lambda q: dist(q, path[0]))
        if 6 < dist(root, path[0]) < 90 and (
            angle(root, path[0], path[0], inner_end(path, True)) < 70
        ):
            path = [root, *path]
    return replace(m, points=even(path))


def fastened(marks):
    """Start the line of a hand or a shoe where the line of its limb stops."""
    out = []
    for m in marks:
        _, _, side = m.part.partition(".")
        limb = {"hand": f"arm.{side}", "shoe": f"leg.{side}"}.get(m.body)
        ends = [
            path for o in marks if o.part == limb for path in (o.points, o.points[::-1])
        ]
        path = m.points
        for _ in range(2):
            path = path[::-1]
            fits = [
                (dist(a[-1], path[0]), a)
                for a in ends
                if dist(a[-1], path[0]) < 54
                and angle(inner_end(a, False), a[-1], path[0], inner_end(path, True))
                < 75
            ]
            if fits:
                _, a = min(fits)
                path = even([a[-1], *bridge(a, path), *path])
        out.append(replace(m, points=path))
    return out


def fingers(lines, outline, body):
    """The middle finger line of a hand whose outline is one stroke."""
    kept = []
    for side in SIDES:
        part = f"hand.{side}"
        mine = [n.points for n in lines if n.kind == "inner" and body.name(n) == part]
        if mine and sum(m.part == part for m in outline) == 1:
            middle = min(mine, key=lambda a: sum(apartness(a, [b]) for b in mine))
            kept.append(Mark(part, "inner", even(list(middle))))
    return kept


def inners(lines):
    """One line for the neck, the belt, each cuff and each shoe."""
    kept = []
    for line in sorted(
        (n for n in lines if n.kind == "inner" and n.part != "hand"),
        key=lambda n: -size(n.points),
    ):
        path = even(list(line.points))
        if size(path) < 36 or any(
            sum(near(q, m.points) for q in path) / len(path) < 30 for m in kept
        ):
            continue
        kept.append(Mark(line.part, "inner", path))
    return kept


def apartness(path, others):
    """The mean distance from a path to the nearest of the others."""
    return min(
        (sum(near(q, o) for q in path[::3]) / len(path[::3]) for o in others),
        default=inf,
    )


def bundles(paths, close=46):
    """Strands that run side by side, as separate groups."""
    groups = []
    for path in paths:
        middle = path[len(path) // 2]
        mine = [g for g in groups if any(near(middle, o) < close for o in g)]
        merged = [path, *(o for g in mine for o in g)]
        groups = [g for g in groups if g not in mine] + [merged]
    return groups


def single(path):
    """The two halves of a strand that runs up and back on itself, each downward."""
    if dist(path[0], path[-1]) > 0.5 * size(path):
        return [path]
    top = max(range(len(path)), key=lambda i: dist(path[i], path[0]))
    halves = path[: top + 1], path[top:]
    return [
        half if half[0][1] < half[-1][1] else half[::-1]
        for half in halves
        if len(half) > 2
    ]


def strands(lines, outline, body):
    """The hairline, and long strands that run from the crown to the end of the hair."""
    raw = [even(list(n.points), 12) for n in lines if n.kind == "strand"]
    paths = [half for path in raw for half in single(path)]
    raw = [path for path in raw if dist(path[0], path[-1]) > 0.5 * size(path)]
    head = [m.points for m in outline if m.body == "head"]
    face = [q for m in outline if m.body == "face" for q in m.points]
    edge = [m.points for m in outline if m.body in ("hair", "head")]
    radius = max((dist(q, body.head) for path in head for q in path), default=0)
    paths = [path for path in paths if not stray(path, paths, body, radius)]
    on_cap, falling = [], []
    for path in paths:
        inside = max(dist(q, body.head) for q in path) < 1.12 * radius
        (on_cap if inside else falling).append(path)
    chosen, crown, hairlines = [], [], []
    skull = [q for path in head for q in path]
    for group in bundles(on_cap):
        long = longest(group)
        crown += long
        if long and face:
            jaw = max(face, key=lambda q: dist(q, body.head))
            first = min(long, key=lambda path: near(jaw, path))
            if near(jaw, first) < 1.1 * dist(jaw, body.head):
                hairlines.append(first)
    if hairlines:
        chosen.append(Mark("hair", "strand", even(max(hairlines, key=size)), 1.0))
    hairline = chosen[0].points if chosen else []
    falls = []
    for group in bundles(falling):
        long, picked = longest(group), []
        clear = [o for o in long if not crosses(o, hairline[2:-2])]
        long = clear or long
        while long and len(picked) < 3:
            best = max(
                long,
                key=lambda path: (
                    min(apartness(path, [*picked, *edge]), 60) + 0.1 * size(path)
                ),
            )
            if apartness(best, [*picked, *edge]) < 14:
                break
            picked.append(best)
        for path, force in zip(picked, (1.25, 0.75, 0.95), strict=False):
            others = [m.points for m in falls]
            hair = [o for o in paths if o is not path] or [path]
            top = skull_top(skull, body) if skull else body.head
            for bow in (0.28, 0.4, 0.55):
                start = from_crown(path, crown, (skull, others, radius), body, bow)
                added = start[: len(start) - len(path)]
                over = [q for q in added if dist(q, top) > 0.5 * radius]
                on_face = any(
                    min(near(q, o) for o in hair) > 26
                    or sum(near(q, o) < 42 for o in hair) < 3
                    for q in over
                )
                middle = added[len(added) // 3 : 2 * len(added) // 3]
                if middle and apartness(middle, [skull]) < 14:
                    continue
                if not lock(start, raw, 33, 0.56):
                    continue
                if not on_face and not crosses([*added, path[0]], hairline[2:-2]):
                    path = start
                    break
            falls.append(Mark("hair", "strand", even(path), force))
    return [
        m
        for m in chosen + falls
        if lock(m.points, raw, 33, 0.56)
        and size(m.points) >= 0.63 * lock(m.points, raw)
    ]


def lock(path, strands, reach=37, share=0.46):
    """The visible length of the lock that a strand belongs to."""
    path = even(path)
    core = path[len(path) // 3 : 3 * len(path) // 4]
    found = [0.0]
    for other in strands:
        close = [q for q in core if near(q, other) <= reach]
        if len(close) < share * len(core):
            continue
        a, b = (min(other, key=lambda r: dist(q, r)) for q in (core[0], core[-1]))
        if dist(a, b) > 8 and angle(core[0], core[-1], a, b) < 48:
            found.append(size(other))
    return max(found)


def stray(path, paths, body, radius):
    """Does this strand run alone over the face? Hair on the head has company."""
    alone = 0
    for q in path[::2]:
        if dist(q, body.head) < 0.95 * radius:
            company = sum(near(q, o) < 50 for o in paths if o is not path)
            alone = alone + 1 if company < 3 else 0
            if alone > 1:
                return True
    return False


def skull_top(skull, body):
    return max(skull, key=lambda q: q[0] * body.up[0] + q[1] * body.up[1])


def longest(group):
    """The strands that are long in their bundle. Small waves do not add length."""
    sizes = [size(even(path, 48)) for path in group]
    if max(sizes) < 110:
        return []
    return [
        path for path, n in zip(group, sizes, strict=True) if n >= 0.64 * max(sizes)
    ]


def from_crown(path, crown, taken, body, bow):
    """Start a falling strand at the crown, and let it flow into its own start."""
    outline, others, radius = taken
    if not outline:
        return path
    top = between(skull_top(outline, body), body.head, 0.07)
    if dist(path[0], body.head) < 0.95 * radius:
        if near(top, path) < 60:
            return path
        start = sweep(top, path, body, bow)
        low = start[len(start) // 2 :]
        if others and apartness(low, others) < 14:
            return path
        return [*start, *path]
    best = None
    for over in crown:
        over = over[len(over) // 2 :]
        gap = dist(over[-1], path[0])
        if gap > 120:
            continue
        ahead = inner_end(path, True)
        turn = angle(over[-4], over[-1], path[0], ahead)
        if gap > 12:
            turn = angle(over[-4], over[-1], over[-1], path[0])
            turn += angle(over[-1], path[0], path[0], ahead)
        start = [*sweep(top, over, body, bow), *over]
        space = apartness(start, [outline, *others])
        if turn > 110 or space < 22:
            continue
        cost = gap + turn - 1.5 * min(space, 60)
        if best is None or cost < best[0]:
            best = cost, start
    if best is None:
        return path
    return [*best[1], *bridge(best[1], path), *path]


def crosses(path, other):
    """Do two lines cut each other?"""

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0

    return any(
        side(a, b, c) != side(a, b, d) and side(c, d, a) != side(c, d, b)
        for a, b in pairwise(path)
        for c, d in pairwise(other)
    )


def sweep(top, path, body, bow):
    """A curve from the crown into the start of a path. It bows away from the centre."""
    q = path[0]
    middle = between(top, q, 0.5)
    out = middle[0] - body.head[0], middle[1] - body.head[1]
    k = bow * dist(top, q) / (dist(middle, body.head) or 1)
    side = middle[0] + out[0] * k, middle[1] + out[1] * k
    return [
        between(between(top, side, t), between(side, q, t), t)
        for t in (i / 24 for i in range(24))
    ]


def folds(lines, outline, body):
    """The pleats that end where the hem swings or where a thigh pushes the skirt."""
    pleats = [
        n
        for n in lines
        if n.part == "skirt" and n.kind not in ("contour", "inner", "hatch")
    ]
    found = [even(list(n.points)) for n in pleats]
    sides = [m.points for m in outline if m.body == "skirt"]
    if not found or not sides:
        return []
    feet = [path[-1] for path in found]
    hem = min(sides, key=lambda path: sum(near(q, path) for q in feet))
    found = [path for path in found if near(path[-1], hem) < 20 and size(path) > 90]
    bend = turns(hem, 8)
    spots = [
        (bend[i], hem[i])
        for i in range(8, len(hem) - 8)
        if 7 < bend[i] < 45 and bend[i] == max(bend[i - 8 : i + 9])
    ]
    for name in SIDES:
        hip, knee = body.bones[f"leg.{name}"][0]
        crossing = min(hem, key=lambda q: off(q, hip, knee))
        if off(crossing, hip, knee) < 10:
            lean = angle(hip, knee, (0, 0), (0, 1))
            spots.append((lean / 2, crossing))
    waist = body.bones["skirt"][0][0]
    edge = [
        q for n in lines if (n.part, n.kind) == ("skirt", "contour") for q in n.points
    ]
    blocks = [
        n.points for n in lines if n.part != "skirt" and n.kind in ("contour", "strand")
    ]
    ranked = []
    for path in found:
        foot = path[-1]
        third = len(path) // 3
        if not spots or apartness(path[third:-third], sides) < 45:
            continue
        close = [(w - dist(q, foot) / 4, q) for w, q in spots if dist(q, foot) < 110]
        if close:
            ranked.append((*max(close), path))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    kept = []
    for _, spot, path in ranked:
        if len(kept) == 2 or any(dist(spot, m.points[-1]) < 90 for m in kept):
            continue
        dx, dy = spot[0] - path[-1][0], spot[1] - path[-1][1]
        last = len(path) - 1
        moved = [
            (x + dx * (i / last) ** 2, y + dy * (i / last) ** 2)
            for i, (x, y) in enumerate(path)
        ]
        rise = risen(moved, waist, (0.12, 0.26)[len(kept)], blocks, edge)
        if rise is None:
            continue
        kept.append(
            Mark(
                "skirt",
                pleats[0].kind,
                [*rise, *moved],
                (1.2, 0.7)[len(kept)],
            )
        )
    return kept


def risen(path, waist, share, blocks, edge):
    """The way from the waist to the start of a pleat, or None when it has no way.

    A pleat that comes out from under a hand or the hair reads as a stray line.
    """
    a, foot = path[0], path[-1]
    long = dist(waist, foot)
    if dist(a, waist) <= share * long:
        return []
    t = project(a, waist, foot)[0]
    on = between(waist, foot, t)
    top = waist[0] + 0.5 * (a[0] - on[0]), waist[1] + 0.5 * (a[1] - on[1])
    up = inner_end(path, True, 60)
    k = 0.4 * dist(a, top) / (dist(a, up) or 1)
    side = a[0] + (a[0] - up[0]) * k, a[1] + (a[1] - up[1]) * k
    rise = []
    n = ceil(dist(a, top) / STEP)
    for i in range(1, n + 1):
        q = between(between(a, side, i / n), between(side, top, i / n), i / n)
        if any(near(q, block) < 18 for block in blocks) or near(q, edge) < 16:
            last = rise[-1] if rise else a
            return rise[::-1] if dist(last, waist) < long / 3 else None
        rise.append(q)
        if dist(q, waist) <= share * long:
            return rise[::-1]
    return rise[::-1] if dist(rise[-1], waist) < long / 3 else None


def directed(m, body):
    """Draw from the head or the waist outward, and other lines from the top."""
    a, b = m.points[0], m.points[-1]
    if m.kind not in ("contour", "inner"):
        return m
    if m.body == "hair":
        turn = dist(a, body.head) > dist(b, body.head)
    elif m.body in ("arm", "hand", "leg"):
        root = body.bones[m.part][0][0]
        turn = dist(a, root) > dist(b, root)
    else:
        turn = (a[1], a[0]) > (b[1], b[0])
    return replace(m, points=m.points[::-1]) if turn else m


def crossings(m, lines, body):
    """Where another mass goes under this line: there its own line stops."""
    if m.body not in ("arm", "hand", "leg"):
        return []
    spots = []
    for line in lines:
        if line.kind != "contour" or dist(line.points[0], line.points[-1]) < 1:
            continue
        if mass_of(body.name(line)) == mass_of(m.part):
            continue
        if line.part == "hair":
            continue
        spots += [
            q for q in (line.points[0], line.points[-1]) if near(q, m.points) < 18
        ]
    return spots


def accent(m, q, body):
    """How much the place of a point adds to the weight of its line."""
    if m.body == "shoe" and m.kind == "contour":
        return 1.55 if off(q, *body.bones[m.part][0]) < 14 else 1.0
    if m.body == "face":
        a = angle(
            body.head,
            (body.head[0] - body.up[0], body.head[1] - body.up[1]),
            body.head,
            q,
        )
        return 1.0 + 0.75 * max(0.0, 1 - a / 75)
    if m.body in ("arm", "torso") and m.kind == "contour":
        way = min(dist(q, body.bones[f"arm.{name}"][0][0]) for name in SIDES)
        return 1.0 + 0.4 * exp(-((way / 80) ** 2))
    return 1.0


def outside(m, marks, body):
    """Is this the edge of the hair that is farther from the trunk?"""
    edges = [o for o in marks if o.part == "hair" and o.kind == "contour"]

    def way(o):
        return sum(off(q, *body.trunk) for q in o.points) / len(o.points)

    return way(m) >= max(map(way, edges)) - 1


def pressures(m, spots, marks, body, rng):
    path = m.points
    total = size(path)
    force = FORCE.get((m.body, m.kind), PLEAT) * m.force
    if m.body in ("leg", "shoe") and m.kind == "contour":
        share = body.load[m.part.split(".")[1]]
        least = 0.64 if m.body == "leg" else 0.86
        force *= least + (1.38 - least) * share**6 / (share**6 + (1 - share) ** 6)
    edge = m.part == "hair" and m.kind == "contour"
    if edge and outside(m, marks, body):
        force *= 1.5
    others = [o.points for o in marks if o is not m]
    bound = m.body in ("hair", "skirt")
    caps = []
    for end in (path[0], path[-1]):
        meets = any(near(end, o) < 32 for o in others)
        caps.append((30, 0.5) if meets and not bound else (60, 0.25))
    if m.body == "hand":
        caps = [(24, 0.6)] * 2
    if bound:
        caps[0] = (50, 0.4)
    bend = turns(path, 4)
    phase = rng.uniform(0, 2 * pi)
    solid = [o.points for o in marks if o.body in ("arm", "torso") and o is not m]
    run, flat = 0.0, []
    for i, q in enumerate(path):
        if i:
            run += dist(path[i - 1], q)
        shade = 0.6
        if m.kind == "contour" and m.part in body.bones:
            a, b = body.bone(m.part, q)
            t = min(1.0, max(0.0, project(q, a, b)[0]))
            c = between(a, b, t)
            d = dist(q, c) or 1
            shade = 0.5 + 0.5 * (0.75 * (q[0] - c[0]) + 0.66 * (q[1] - c[1])) / d
        if m.body == "leg":
            shade = 0.5 + 0.45 * (shade - 0.5)
        over = max((exp(-((dist(q, spot) / 90) ** 2)) for spot in spots), default=0)
        sharp, sway = 0.5, 0.2
        if m.body == "hand":
            # A hand is small: every side of it is firm, and its corners stay open.
            shade, sharp, sway = 0.6 + 0.1 * (shade - 0.5), 0.12, 0.08
        press = force * (0.4 + 0.95 * shade) * (1 + sharp * min(1, bend[i] / 50))
        if m.body == "hand":
            over *= 0.15 if m.kind == "contour" else 0.0
        press *= (1 + 0.8 * over) * (1 + sway * sin(run / 95 + phase))
        press *= accent(m, q, body)
        if m.kind == "strand" and any(near(q, o) < 15 for o in solid):
            press *= 0.5
        flat.append((run, press))
    out = []
    least = {"contour": 0.43, "inner": 0.36}.get(m.kind, 0.0)
    for (run, press), b in zip(calm(flat, 12), bend, strict=True):
        press = max(press, least * (1 + 0.3 * min(1, b / 50)))
        if press > 0.7:
            press = 1 - 0.3 * exp((0.7 - press) / 0.3)
        for way, (reach, low) in zip((run, total - run), caps, strict=True):
            reach = min(reach, 0.36 * total)
            press *= low + (1 - low) * sin(pi / 2 * min(1, max(0, way) / reach)) ** 0.9
        out.append(press)
    if bound:
        # The tip of the hair and the edge of the skirt leave the paper.
        n = min(len(out) - 1, 12)
        for k in range(n + 1):
            out[-1 - k] = min(out[-1 - k], 0.1 + 0.9 * (k / n) ** 1.1)
    return out, bend


def leaned(press, path, tail):
    """Lean on the bends: none of them is lighter than the straight part of its line."""
    bend = turns(path)
    inside = range(6, len(press) - tail)
    flats = [
        sorted(press[i] for i in range(6, len(press) - end) if bend[i] < 8)
        for end in (tail, 14)
    ]
    least = max((flat[len(flat) // 2] for flat in flats if flat), default=0)
    least = min(1.0, 1.02 * least)
    for i in inside:
        sharp = max(
            bend[j] - 4 * abs(i - j) for j in range(max(0, i - 4), i + 5) if j in inside
        )
        share = min(1.0, max(0.0, (sharp - 8) / 12))
        press[i] += share * max(0.0, least - press[i])


def draw(m, spots, marks, body, seed):
    q = m.points[0]
    rng = Random(f"{seed} {m.part} {m.kind} {q[0]:.0f} {q[1]:.0f}")
    force, bend = pressures(m, spots, marks, body, rng)
    phases = [rng.uniform(0, 2 * pi) for _ in range(2)]
    wide, tall = (n * S for n in body.p.size)
    path, times = [], []
    time = run = 0.0
    for i, (x, y) in enumerate(m.points):
        if i:
            step = dist(m.points[i - 1], (x, y))
            run += step
            time += max(1e-4, step * (0.0014 + 0.005 * min(1, bend[i] / 50)))
        x += 1.3 * sin(run / 41 + phases[0]) + rng.uniform(-0.15, 0.15)
        y += 1.3 * sin(run / 53 + phases[1]) + rng.uniform(-0.15, 0.15)
        path.append(
            (
                round(min(wide - 1, max(0, x)), 2),
                round(min(tall - 1, max(0, y)), 2),
            )
        )
        times.append(round(time, 6))
    leaned(force, path, 14 if m.body in ("hair", "skirt") else 7)
    return Stroke(
        tuple(
            Sample(x, y, round(f, 4), t)
            for (x, y), f, t in zip(path, force, times, strict=True)
        )
    )


def chosen(lines, p, s, build=FLAT):
    """The strokes of the loose drawing, in the order the hand draws them."""
    body = Body(p, s, build)
    outline = contours(lines, body)
    hair = strands(lines, outline, body)
    marks = [
        *outline,
        *fingers(lines, outline, body),
        *inners(lines),
        *hair,
        *folds(lines, outline, body),
    ]
    marks = [
        directed(replace(m, points=calm(m.points, 0 if m.body == "hand" else 5)), body)
        for m in marks
    ]

    def turn(m):
        group = next(i for i, parts in enumerate(ORDER) if m.body in parts)
        return (
            group,
            ORDER[group].index(m.body),
            m.part,
            min(m.points, key=lambda q: q[1])[1],
        )

    return sorted(marks, key=turn), body


def plan(
    lines: tuple[Line, ...],
    p: Pose,
    s: Stance,
    seed: int = 42,
    build: Build = FLAT,
) -> tuple[tuple[str, str, Stroke], ...]:
    """The strokes of the loose drawing, each with the part and the kind it shows."""
    lines = [
        replace(line, points=tuple((x * S, y * S) for x, y in line.points))
        for line in lines
    ]
    marks, body = chosen(lines, p, s, build)
    return tuple(
        (
            "hand" if m.body == "hand" else m.part,
            m.kind,
            draw(m, crossings(m, lines, body), marks, body, seed),
        )
        for m in marks
    )


def loose(
    lines: tuple[Line, ...],
    p: Pose,
    s: Stance,
    seed: int = 42,
    build: Build = FLAT,
) -> Recording:
    """A loose drawing of the figure these lines come from."""
    strokes = tuple(stroke for _, _, stroke in plan(lines, p, s, seed, build))
    return Recording(tuple(n * S for n in p.size), strokes, DIAMETER, seed)
