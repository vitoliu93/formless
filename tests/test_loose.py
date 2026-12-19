import ast
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from inspect import getsource, signature
from itertools import pairwise
from math import atan2, cos, degrees, dist, radians
from statistics import median

import pytest

from formless import loose as module
from formless.builds import BUILDS
from formless.figure import Line, figure, lines
from formless.intent import stand
from formless.lens import shot
from formless.loose import Body, loose, plan
from formless.mannequin import FLAT, solve
from formless.mypaint import render
from formless.poses import POSES
from formless.replay import Recording
from formless.sound import centre
from formless.space import INTENTS
from formless.stances import build
from formless.stroke import Stroke

POSED = INTENTS | POSES
YAWS = range(0, 360, 45)
LIMBS = [f"{limb}.{side}" for limb in ("arm", "leg") for side in ("left", "right")]
ORDER = (
    ("face", "head", "torso"),
    ("sleeve", "arm", "hand", "leg"),
    ("hair", "skirt"),
    ("shoe", "ground"),
)


def size(path):
    return sum(dist(a, b) for a, b in pairwise(path))


def even(path, step=6.0):
    out, left = [path[0]], step
    for a, b in pairwise(path):
        way, run = dist(a, b), 0.0
        while way - run >= left:
            run += left
            t = run / way
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            left = step
        left -= way - run
    return [*out, path[-1]]


def near(q, path):
    return min(dist(q, r) for r in path)


def heading(a, b):
    return degrees(atan2(b[1] - a[1], b[0] - a[0]))


def between(a, b):
    """Degrees between two headings."""
    return abs((a - b + 180) % 360 - 180)


def turns(path, reach=8):
    out = [0.0] * len(path)
    for i in range(reach, len(path) - reach):
        one = heading(path[i - reach], path[i])
        out[i] = between(one, heading(path[i], path[i + reach]))
    return out


def beside(q, a, b):
    """Where q lies along the bone from a to b, and how far from it."""
    u, v = (b[0] - a[0], b[1] - a[1]), (q[0] - a[0], q[1] - a[1])
    t = (u[0] * v[0] + u[1] * v[1]) / (u[0] ** 2 + u[1] ** 2 or 1)
    t = min(0.999, max(0.0, t))
    return t, dist(q, (a[0] + t * u[0], a[1] + t * u[1]))


def bones(p, part):
    limb, side = part.split(".")
    names = {"arm": ("shoulder", "elbow", "wrist"), "leg": ("hip", "knee", "ankle")}[
        limb
    ]
    joints = [tuple(2 * n for n in getattr(p.side(side), k)) for k in names]
    return list(pairwise(joints))


@cache
def posed(name, body="standard", yaw=0):
    kind = BUILDS[body]
    s = shot(stand(POSED[name], build=kind), yaw, kind)
    p = build(s, kind)
    return lines(p, s, build=kind), p, s


@dataclass(frozen=True)
class Mark:
    """A stroke of the plan, with its path."""

    part: str
    kind: str
    points: list
    stroke: Stroke


def planned(found, p, s, kind=FLAT):
    return [
        Mark(part, kind, [(q.x, q.y) for q in stroke.samples], stroke)
        for part, kind, stroke in plan(found, p, s, build=kind)
    ]


def wide(found):
    """The lines on the canvas of the recording."""
    return tuple(
        replace(n, points=tuple((2 * x, 2 * y) for x, y in n.points)) for n in found
    )


def paths(rec):
    return [[(q.x, q.y) for q in stroke.samples] for stroke in rec.strokes]


def grouped(strands):
    """The raw strands in bundles: lines that run side by side."""
    groups = []
    for path in strands:
        middle = path[len(path) // 2]
        mine = [g for g in groups if any(near(middle, o) < 46 for o in g)]
        groups = [g for g in groups if g not in mine]
        groups.append([path, *(o for g in mine for o in g)])
    return groups


class Trail:
    """A stroke, to ask many times which points it passes."""

    def __init__(self, path, reach=10):
        self.reach, self.cells = reach, defaultdict(list)
        for q in even(path, 2):
            self.cells[int(q[0] // reach), int(q[1] // reach)].append(q)

    def passes(self, q):
        x, y = (int(c // self.reach) for c in q)
        return any(
            dist(q, r) <= self.reach
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for r in self.cells.get((x + i, y + j), ())
        )


def limbs(found, p, marks):
    """One stroke of a limb follows half of the longer visible side of each bone."""
    for part in LIMBS:
        rows = bones(p, part)
        trails = [
            Trail(m.points) for m in marks if (m.part, m.kind) == (part, "contour")
        ]
        sides = defaultdict(list)
        for line in found:
            if (line.part, line.kind) != (part, "contour"):
                continue
            for a, b in pairwise(even(line.points, 2)):
                q = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                i = min((0, 1), key=lambda i: beside(q, *rows[i])[1])
                (x, y), (u, v) = rows[i]
                way = (q[0] - x) * (u - x) + (q[1] - y) * (v - y)
                if 0 <= way <= dist(*rows[i]) ** 2:
                    left = (u - x) * (q[1] - y) >= (v - y) * (q[0] - x)
                    sides[i, left].append((q, dist(a, b)))
        for i in (0, 1):
            mine = [sides[i, left] for left in (False, True)]
            full = max(sum(n for _, n in side) for side in mine)
            best = max(
                (sum(n for q, n in o if t.passes(q)) for o in mine for t in trails),
                default=0,
            )
            if full >= 2 and best < 0.5 * full:
                yield f"{part} {i}: {best:.0f} of {full:.0f}"


def overlaps(found, marks):
    """Where the outline of a limb stops at another limb, that limb has its own line."""
    outlines = [
        (n.part, even(n.points, 2))
        for n in found
        if n.kind == "contour" and n.part.startswith(("arm", "leg", "hand"))
    ]
    for part, under in outlines:
        if part == "hand" or dist(under[0], under[-1]) < 8 or len(under) < 12:
            continue
        for end, inner in ((under[0], under[8]), (under[-1], under[-9])):
            for top, path in outlines:
                if top == part or len(path) < 14:
                    continue
                if near(end, path[5:-5]) >= 8 or near(inner, path[5:-5]) < 13:
                    continue
                own = [m.points for m in marks if (m.part, m.kind) == (top, "contour")]
                gap = min((near(end, even(o, 2)) for o in own), default=999)
                if gap > 18:
                    yield f"{top} lost its line over {part}: {gap:.0f}"


def locks(found, marks):
    """No strand is shorter than 0.6 of the visible lock that it belongs to."""
    raw = [even(n.points, 2) for n in found if n.kind == "strand"]
    raw = [o for o in raw if dist(o[0], o[-1]) > 0.5 * size(o)]
    for m in marks:
        if m.kind != "strand":
            continue
        path = even(m.points, 2)
        core = path[len(path) // 3 : 3 * len(path) // 4]
        lengths = []
        for other in raw:
            trail = Trail(other, 35)
            if 2 * sum(trail.passes(q) for q in core[::4]) < len(core[::4]):
                continue
            a, b = (min(other, key=lambda r: dist(q, r)) for q in (core[0], core[-1]))
            if (
                dist(a, b) < 8
                or between(heading(core[0], core[-1]), heading(a, b)) > 45
            ):
                continue
            lengths.append(size(other))
        if not lengths:
            yield f"strand of {size(path):.0f} belongs to no lock"
        elif size(path) < 0.6 * max(lengths):
            yield f"strand of {size(path):.0f} in a lock of {max(lengths):.0f}"


def bends(marks):
    """In one stroke, the bends are not lighter than the straight parts."""
    for m in marks:
        press = [q.pressure for q in m.stroke.samples]
        sharp, flat = [], []
        for i in range(6, len(press) - 14):
            a, q, b = (m.points[k] for k in (i - 4, i, i + 4))
            turn = between(heading(a, q), heading(q, b))
            if turn >= 28:
                sharp.append(press[i])
            elif turn < 8:
                flat.append(press[i])
        if sharp and flat and median(sharp) < median(flat):
            yield f"{m.part} {m.kind}: {median(sharp):.3f} < {median(flat):.3f}"


def hair(found, rec, marks, p):
    head = tuple(2 * n for n in p.head)
    edge = [q for n in found if n.part == "head" for q in n.points]
    radius = 1.12 * max((dist(q, head) for q in edge), default=0)
    raw = [even(n.points, 12) for n in found if n.kind == "strand"]
    # A strand that runs up and back on itself has no direction of its own.
    raw = [o for o in raw if dist(o[0], o[-1]) > 0.5 * size(o)]
    cap = [o for o in raw if max(dist(q, head) for q in o) < radius]
    low = [o for o in raw if o not in cap]
    bundles = grouped(cap) + grouped(low)
    for m, path in zip(marks, paths(rec), strict=True):
        if m.kind != "strand":
            continue
        # On the skull a long strand comes down from the crown, across the cap.
        fall = [q for q in path if dist(q, head) >= radius]
        if size(fall) <= 60:
            fall = (
                [q for q in path if min(near(q, o) for o in low) < 12] if low else path
            )
        if size(fall) <= 60:
            fall = path
        few = fall[::6]
        bundle = min(
            bundles, key=lambda g: min(sum(near(q, o) for q in few) for o in g)
        )
        # The strokes do not follow the small waves of the raw strands.
        most = max(size(even(o, 48)) for o in bundle)
        if size(even(path, 48)) < 0.58 * most:
            yield f"strand of {size(path):.0f} in a bundle of {most:.0f}"
        slants = []
        for a, b in pairwise(fall[4::16]):
            ways = []
            for o in sorted(bundle, key=lambda o: near(a, o))[:8]:
                i = min(range(len(o)), key=lambda i: dist(o[i], a))
                k = min(max(0, i - 1), max(0, len(o) - 9))
                ways.append(heading(o[k], o[min(len(o) - 1, k + 8)]))
            slants.append(min(between(heading(a, b), way) for way in ways))
        if slants and median(slants) > 30:
            yield f"strand leaves its bundle by {median(slants):.0f} degrees"


def cuts(path, other):
    """Do two lines cut each other?"""

    def left(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0])

    return any(
        left(a, b, c) != left(a, b, d) and left(c, d, a) != left(c, d, b)
        for a, b in pairwise(path[::2])
        for c, d in pairwise(other[::2])
    )


def skull(found, rec, marks, p):
    """Strands on the head: one hairline, and no band across the cap or the face."""
    head = tuple(2 * n for n in p.head)
    edge = [q for n in found if n.part == "head" for q in n.points]
    radius = 1.12 * max((dist(q, head) for q in edge), default=0)
    mine = [q for m, q in zip(marks, paths(rec), strict=True) if m.kind == "strand"]
    cap = [o for o in mine if max(dist(q, head) for q in o) < radius]
    if len(cap) > 1:
        yield f"{len(cap)} strands stay on the cap"
    raw = [n.points for n in found if n.kind == "strand"]
    top = min(edge, key=lambda q: q[1]) if edge else head
    for path in mine:
        alone = 0
        for q in path[::3]:
            low = dist(q, head) < 0.84 * radius and dist(q, top) > 0.6 * radius
            alone = alone + 1 if low and sum(near(q, o) < 52 for o in raw) < 3 else 0
            if alone > 2:
                yield "a strand goes over the face"
                break
    for line in cap[:1]:
        # In a back view the long hair lies over the end of the hairline.
        line = even(line)[6:-6]
        start = [o for o in mine if dist(o[0], top) < 0.35 * radius]
        if any(cuts(o, line) for o in start if o not in cap):
            yield "a strand cuts the hairline"


def weights(found, rec, marks):
    peaks = [max(q.pressure for q in stroke.samples) for stroke in rec.strokes]
    if max(peaks) < 0.85:
        yield f"the heaviest line has only {max(peaks):.2f}"
    raw = [n for n in found if n.part == "hair" and n.kind == "contour"]
    edge = [
        peak
        for m, peak in zip(marks, peaks, strict=True)
        if m.part == "hair" and m.kind == "contour"
    ]
    if any(size(n.points) > 400 for n in raw) and max(edge, default=0) < 0.7:
        yield f"the edge of the hair is light: {max(edge, default=0):.2f}"


def pleats(found, rec, marks, p):
    skirt = [even(n.points) for n in found if n.part == "skirt" and n.kind == "contour"]
    waist = tuple(2 * n for n in p.waist)
    mine = [q for m, q in zip(marks, paths(rec), strict=True) if m.kind == "fold"]
    # The hem swings, or a thigh pushes it.
    spots = []
    # The hem may come in two lines that meet. It swings there too.
    ends = [(a, b) for a in skirt for b in skirt if a is not b]
    hems = [even([*a, *b]) for a, b in ends if dist(a[-1], b[0]) < 30]
    for path in [*skirt, *hems]:
        bend = turns(path)
        spots += [q for q, t in zip(path, bend, strict=True) if t > 5]
    edge = [q for path in skirt for q in path]
    for side in ("left", "right"):
        (hip, knee), _ = bones(p, f"leg.{side}")
        spots += [q for q in edge if beside(q, hip, knee)[1] < 12]
    for path in mine:
        if dist(path[0], waist) >= dist(path[-1], waist):
            yield "a pleat runs up"
        if dist(path[0], waist) > dist(path[-1], waist) / 3:
            yield f"a pleat starts {dist(path[0], waist):.0f} from the waist"
        if any(cuts(path[:-4], o) for o in skirt):
            yield "a pleat cuts the outline of the skirt"
        if near(path[-1], edge) > 16:
            yield "a pleat stops before the hem"
        elif near(path[-1], spots) > 36:
            yield f"a pleat ends at no swing: {near(path[-1], spots):.0f}"


def scraps(marks):
    """Two strokes that are one line."""
    solid = [m for m in marks if m.kind == "contour" and m.part.split(".")[0] != "shoe"]
    for i, m in enumerate(solid):
        for n in solid[i + 1 :]:
            if m.part != n.part:
                continue
            for a in (m.points, m.points[::-1]):
                for b in (n.points, n.points[::-1]):
                    k, j = min(6, len(a) - 1), min(6, len(b) - 1)
                    turn = between(heading(a[-1 - k], a[-1]), heading(b[0], b[j]))
                    if dist(a[-1], b[0]) < 12 and turn < 25:
                        yield f"{m.part} is in two pieces"


def hands(found, marks, p):
    """A hand keeps its whole outline, firm on every side, in one stroke a piece."""
    wrists = [tuple(2 * n for n in h.wrist) for h in (p.left, p.right)]
    mine = [m for m in marks if m.part == "hand"]
    edge = [m for m in mine if m.kind == "contour"]
    for line in found:
        if line.part != "hand" or line.kind != "contour" or size(line.points) < 100:
            continue
        path = [q for q in even(line.points) if near(q, wrists) > 40]
        # Where the edges of two hands nearly coincide, one line is enough.
        seen = max(
            (
                sum(
                    near(q, m.points) < 6
                    or any(6 < near(q, o.points) < 14 for o in edge if o is not m)
                    for q in path
                )
                / (len(path) or 1)
                for m in edge
            ),
            default=0,
        )
        if path and seen < 0.95:
            yield f"one stroke shows {seen:.2f} of the outline"
    for m in edge:
        press = [q.pressure for q in m.stroke.samples]
        if size(m.points) > 100 and max(press) < 0.75:
            yield f"light: {max(press):.2f}"
        if size(m.points) > 100 and min(press[6:-6]) < 0.65:
            yield f"fades in the middle: {min(press[6:-6]):.2f}"
    inside = [m for m in mine if m.kind == "inner"]
    if len(inside) > 2 or (inside and len(mine) > max(4, 1 + len(edge))):
        yield f"{len(mine)} strokes"


def collars(found, marks):
    """The top edge of a shoe tells it from a bare foot."""
    for line in found:
        if line.part.startswith("shoe") and line.kind == "inner":
            # Shoes side by side may share the line where the two nearly coincide.
            peaks = [
                max(q.pressure for q in m.stroke.samples)
                for m in marks
                if m.part.startswith("shoe") and m.kind == "inner"
                if sum(near(q, m.points) for q in line.points) < 30 * len(line.points)
            ]
            if size(line.points) > 50 and max(peaks, default=0) < 0.5:
                yield f"{line.part} has no clear top edge"


def measure(case):
    """What is wrong with the loose drawing of one figure, rule by rule."""
    name, body, yaw = case
    wrong = defaultdict(list)
    try:
        found, p, s = posed(name, body, yaw)
        kind = BUILDS[body]
        rec = loose(found, p, s, build=kind)
        marks, share = planned(found, p, s, kind), Body(p, s, kind).load["left"]
    except Exception as error:  # noqa: BLE001
        return case, {"error": [repr(error)]}
    raw = len(figure(p, s, build=BUILDS[body])[1].strokes)
    found = wide(found)
    wrong["limbs"] = [*limbs(found, p, marks)]
    wrong["overlap"] = [*overlaps(found, marks)]
    wrong["locks"] = [*locks(found, marks)]
    wrong["bends"] = [*bends(marks)]
    wrong["strands"] = [*hair(found, rec, marks, p)]
    wrong["skull"] = [*skull(found, rec, marks, p)]
    wrong["weights"] = [*weights(found, rec, marks)]
    wrong["pleats"] = [*pleats(found, rec, marks, p)]
    wrong["joined"] = [*scraps(marks)]
    wrong["hands"] = [*hands(found, marks, p)]
    wrong["collars"] = [*collars(found, marks)]
    if len(marks) != len(rec.strokes) or any(m.kind == "hatch" for m in marks):
        wrong["hatch"].append("hatching")
    wrong["hatch"] += sorted(
        {(m.part, m.kind) for m in marks} - {(n.part, n.kind) for n in found}
    )
    drawn = {m.part.split(".")[0] for m in marks if m.kind == "contour"}
    visible = {n.part.split(".")[0] for n in found if n.kind == "contour"}
    wrong["parts"] = sorted({*visible, "torso", "skirt"} - {"hair"} - drawn)
    wrong["parts"] += {"shoe.left", "shoe.right"} & {n.part for n in found} - {
        m.part for m in marks
    }
    kinds = [n.kind for n in found]
    soft = sum(m.kind in ("strand", "fold") for m in marks)
    if 4 * soft > kinds.count("strand") + kinds.count("fold"):
        wrong["quarter"].append(soft)
    if 3 * len(rec.strokes) > raw:
        wrong["third"].append((len(rec.strokes), raw))
    peaks = []
    for m, stroke in zip(marks, rec.strokes, strict=True):
        press = [q.pressure for q in stroke.samples]
        peaks.append(max(press))
        if max(press[0], press[-1]) >= max(press[1:-1]):
            wrong["ends"].append(m.part)
        if m.part in ("hair", "skirt") and press[-1] > 0.15:
            wrong["tips"].append((m.part, press[-1]))
        times = [q.time_s for q in stroke.samples]
        if any(b <= a for a, b in pairwise(times)):
            wrong["time"].append(m.part)
    if max(peaks) - min(peaks) < 0.3:
        wrong["range"].append(max(peaks) - min(peaks))
    if abs(share - 0.5) > 0.06:
        rows = {
            side: median(
                q.pressure
                for m, stroke in zip(marks, rec.strokes, strict=True)
                if m.part == f"leg.{side}"
                for q in stroke.samples
            )
            for side in ("left", "right")
            if any(m.part == f"leg.{side}" for m in marks)
        }
        heavy, light = ("left", "right") if share > 0.5 else ("right", "left")
        if len(rows) == 2 and rows[heavy] <= rows[light]:
            wrong["load"].append((share, rows))
    turn = [
        next(i for i, parts in enumerate(ORDER) if m.part.split(".")[0] in parts)
        for m in marks
    ]
    if turn != sorted(turn):
        wrong["order"].append(turn)
    return case, {rule: rows for rule, rows in wrong.items() if rows}


@pytest.fixture(scope="module")
def sweep():
    cases = [(n, b, yaw) for n in POSED for b in BUILDS for yaw in YAWS]
    assert len(cases) == len(POSED) * 4 * 8
    with ProcessPoolExecutor(6) as pool:
        return dict(pool.map(measure, cases, chunksize=8))


@pytest.mark.parametrize(
    "rule",
    [
        *("error", "hatch", "limbs", "parts", "overlap", "quarter", "strands"),
        *("pleats", "joined", "third", "ends", "tips", "range", "load", "time"),
        *("order", "skull", "weights", "hands", "collars"),
        *("locks", "bends"),
    ],
)
def test_every_figure_keeps_the_rule(sweep, rule):
    wrong = {case: rows[rule] for case, rows in sweep.items() if rule in rows}
    assert not wrong


def test_each_visible_hand_has_a_line():
    for name in POSED:
        found, p, s = posed(name)
        drawn = [m.points for m in planned(found, p, s) if m.part == "hand"]
        for line in wide(found):
            if (
                line.part == "hand"
                and line.kind == "contour"
                and size(line.points) > 60
            ):
                spots = [(2 * h.hand[0], 2 * h.hand[1]) for h in (p.left, p.right)]
                middle = line.points[len(line.points) // 2]
                spot = min(spots, key=lambda q: dist(middle, q))
                assert any(near(spot, path) < 70 for path in drawn), name


def test_the_plan_is_the_drawing():
    for name in POSED:
        found, p, s = posed(name)
        rows, rec = plan(found, p, s, seed=5), loose(found, p, s, seed=5)
        assert isinstance(rows, tuple) and rec.size == (2000, 2920)
        assert tuple(stroke for _, _, stroke in rows) == rec.strokes
        labels = {(n.part, n.kind) for n in found}
        assert {(part, kind) for part, kind, _ in rows} <= labels


def test_each_planned_stroke_follows_lines_of_its_label():
    for name in POSED:
        found, p, s = posed(name)
        for m in planned(found, p, s):
            mine = [
                q
                for n in wide(found)
                if (n.part, n.kind) == (m.part, m.kind)
                for q in even(n.points)
            ]
            gaps = sorted(near(q, mine) for q in m.points[::4])
            # A pleat may move its foot to the place where the hem swings.
            most = 50 if m.kind == "fold" else 25
            assert gaps[len(gaps) // 2] < most, (name, m.part, m.kind)


def test_the_main_figures_have_pleats_that_are_not_evenly_spaced():
    spread = []
    for name in POSED:
        found, p, s = posed(name)
        marks = planned(found, p, s)
        feet = [m for m in marks if m.kind == "fold"]
        assert 1 <= len(feet) <= 3, name
        if len(feet) > 1:
            hem = [q for m in marks if m.part == "skirt" for q in m.points]
            left, right = min(q[0] for q in hem), max(q[0] for q in hem)
            spots = sorted(m.points[-1][0] for m in feet)
            gaps = [b - a for a, b in pairwise([left, *spots, right])]
            spread.append(max(gaps) / min(gaps))
    assert min(spread) > 1.15


def test_a_few_lines_give_a_few_strokes():
    for name in ("late", "laces"):
        found, p, s = posed(name)
        assert loose((), p, s).strokes == ()
        for i in range(0, len(found), 3):
            loose(found[i : i + 1], p, s)
            loose(found[i : i + 4], p, s)
    short = [tuple((x + i, 570.0) for i in range(66)) for x in (250, 349)]
    assert plan([Line("torso", "contour", path, 0.8) for path in short], p, s)


TORSO = "torso", "contour"


def alone(*rows):
    """Loose strokes of lines that stand alone beside a real figure."""
    _, p, s = posed("waiting")
    found = tuple(
        Line(*label, tuple((x / 2, y / 2) for x, y in path), 0.8)
        for label, path in rows
    )
    return loose(found, p, s)


def bent(turn, x=300.0, y=300.0, reach=40):
    path = [(x, y + 10.0 * i) for i in range(reach)]
    a = radians(90 - turn)
    for _ in range(reach):
        path.append((path[-1][0] + 10 * cos(a), path[-1][1] + 10 * cos(radians(turn))))
    return path


def test_a_bend_is_heavier_and_slower_than_a_straight():
    for x in (150.0, 1500.0):
        (stroke,) = alone((TORSO, bent(55, x))).strokes
        (plain,) = alone((TORSO, bent(0, x))).strokes
        at = min(
            range(len(stroke.samples)), key=lambda i: abs(stroke.samples[i].y - 690)
        )
        press = [
            median(q.pressure for q in k.samples[at - 3 : at + 4])
            for k in (stroke, plain)
        ]
        assert press[0] > 1.1 * press[1]

        def speed(samples):
            way = size([(q.x, q.y) for q in samples])
            return way / (samples[-1].time_s - samples[0].time_s)

        bend = speed(stroke.samples[at - 4 : at + 5])
        assert bend < 0.6 * speed(stroke.samples[15:30])


def test_a_line_is_heavier_where_another_limb_goes_under_it():
    _, p, _ = posed("waiting")
    (a, b), _ = bones(p, "leg.left")
    over = [
        (a[0] + 30 + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) for t in (0, 0.5, 1)
    ]
    middle = over[1]
    under = [(middle[0] + 4 + 10 * i, middle[1]) for i in range(20)]
    top = ("leg.left", "contour"), over
    plain = alone(top).strokes[0].samples
    crossed = next(
        k.samples
        for k in alone(top, (("arm.right", "contour"), under)).strokes
        if size([(q.x, q.y) for q in k.samples]) > 250
        and max(q.x for q in k.samples) < middle[0] + 60
    )

    def at(samples):
        close = [q.pressure for q in samples if dist((q.x, q.y), middle) < 20]
        return median(close)

    assert at(crossed) > 1.1 * at(plain)


def test_pieces_that_go_on_become_one_stroke():
    whole = bent(20)
    rec = alone((TORSO, whole[:38]), (TORSO, whole[40:]))
    assert len(rec.strokes) == 1
    corner = bent(120)
    rec = alone((TORSO, corner[:40]), (TORSO, corner[40:]))
    assert len(rec.strokes) == 2


def test_loose_is_repeatable_and_replays_to_the_same_image(tmp_path):
    found, p, s = posed("late")
    rec = loose(found, p, s)
    assert rec == loose(found, p, s)
    assert rec != loose(found, p, s, seed=7)
    rec.save(tmp_path / "late.json")
    again = Recording.load(tmp_path / "late.json")
    assert again == rec
    assert render(again).tobytes() == render(rec).tobytes()


def elbow(s):
    (one, (upper, fore, hand)) = s.arms
    return replace(s, arms=(one, (upper, fore + 25, hand + 25)))


def knee(s):
    """Lift one foot by bending the knee. The hips stay."""
    (thigh, shin), other = s.legs
    length, lean = FLAT.leg[1], radians(s.depth.legs[0][1])
    up = length * cos(lean) * (cos(radians(shin)) - cos(radians(shin + 30)))
    depth = replace(s.depth, lift=(s.depth.lift[0] + up, s.depth.lift[1]))
    return replace(s, legs=((thigh, shin + 30), other), depth=depth)


def pitch(s):
    return replace(s, pitch=s.pitch - 24)


@pytest.mark.parametrize(
    "name, change, moved, still",
    [
        (
            "arms_out",
            elbow,
            "arm.right",
            ("leg.left", "leg.right", "arm.left", "skirt"),
        ),
        ("waiting", knee, "leg.left", ("arm.left", "arm.right", "torso", "face")),
        ("late", pitch, "face", ("leg.left", "leg.right", "skirt", "shoe.left")),
    ],
    ids=["elbow", "knee", "head"],
)
def test_strokes_follow_the_joint_that_moves(name, change, moved, still):
    _, p, s = posed(name)
    s2 = change(s)
    p2 = build(s2, FLAT)
    before, after = lines(p, s), lines(p2, s2)
    old, new = loose(before, p, s), loose(after, p2, s2)
    old_marks, new_marks = planned(before, p, s), planned(after, p2, s2)
    before, after = wide(before), wide(after)

    def of(part, marks, rec):
        rows = zip(marks, paths(rec), strict=True)
        return [path for m, path in rows if m.part == part and m.kind == "contour"]

    def outline(part, found):
        return [q for n in found if n.part == part for q in even(n.points)]

    fresh = [q for path in of(moved, new_marks, new) for q in path]
    stale = outline(moved, before)
    assert max(near(q, stale) for q in fresh) > 40
    gaps = sorted(near(q, outline(moved, after)) for q in fresh)
    assert gaps[int(0.9 * len(gaps))] < 10
    for part in still:
        was, now = of(part, old_marks, old), of(part, new_marks, new)
        assert was and len(was) == len(now), part
        a, b = [q for path in was for q in path], [q for path in now for q in path]
        assert max(near(q, b) for q in a) < 8, part
        assert max(near(q, a) for q in b) < 8, part


def test_loose_reads_only_lines_joints_and_stance():
    assert list(signature(loose).parameters) == [*("lines", "p", "s", "seed", "build")]
    assert signature(plan).parameters.keys() == signature(loose).parameters.keys()
    source = getsource(module)
    tree = ast.parse(source)
    names = {"figure", "mannequin", "pose", "replay", "sound", "stances", "stroke"}
    used = {
        n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level
    }
    assert used <= names
    taken = {
        a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
    }
    assert not taken & {"STANCES", "WAITING", "figure", "late", "late_free"}
    assert not re.search(r"late_free|from \.late", source)


def test_loose_has_no_sample_coordinates_and_no_pose_names():
    source = getsource(module)
    tree = ast.parse(source)
    words = set(re.findall(r"[a-z_]+", source.lower()))
    others = "touch stride walk hail mull akimbo laces wave chin late"
    assert not words & {*POSED, *others.split()}
    for node in ast.walk(tree):
        if isinstance(node, ast.List | ast.Tuple):
            pairs = [
                n
                for n in node.elts
                if isinstance(n, ast.Tuple)
                and len(n.elts) == 2
                and all(
                    isinstance(c, ast.Constant)
                    and isinstance(c.value, int | float)
                    and abs(c.value) > 9
                    for c in n.elts
                )
            ]
            assert len(pairs) < 3


@pytest.mark.parametrize(
    ("name", "yaw"),
    [*((n, 0) for n in ("waiting", "looking", "wind", "late")), ("waiting", 180)],
)
def test_a_strand_runs_from_the_crown_to_the_end_of_the_hair(name, yaw):
    found, p, s = posed(name, yaw=yaw)
    head = (2 * p.head[0], 2 * p.head[1])
    up = (2 * p.head[0] - 2 * p.neck[0], 2 * p.head[1] - 2 * p.neck[1])
    skull = [q for n in wide(found) if n.part == "head" for q in n.points]
    top = max(skull, key=lambda q: q[0] * up[0] + q[1] * up[1])
    radius = max(dist(q, head) for q in skull)
    mine = [m.points for m in planned(found, p, s) if m.kind == "strand"]
    assert any(
        dist(o[0], top) < 0.35 * radius and dist(o[-1], head) > 1.5 * radius
        for o in mine
    )


@pytest.mark.parametrize("yaw", [30, 345])
@pytest.mark.parametrize("name", ["waiting", "looking", "wind", "late"])
def test_no_strand_goes_over_the_face(name, yaw):
    found, p, s = posed(name, yaw=yaw)
    assert not [*skull(wide(found), loose(found, p, s), planned(found, p, s), p)]


def test_the_weight_on_each_leg_comes_from_the_build():
    changed = 0
    for name in POSED:
        for body in ("tall", "child", "broad"):
            kind = BUILDS[body]
            found, p, s = posed(name, body)
            points = solve(s, kind)
            mass = centre(points)
            gaps = []
            for side in ("left", "right"):
                heel, toe = points[f"{side}.heel"], points[f"{side}.toe"]
                if max(heel[1], toe[1]) > 4:
                    break
                middle = [(heel[i] + toe[i]) / 2 for i in (0, 2)]
                gaps.append(dist(middle, (mass[0], mass[2])))
            if len(gaps) < 2:
                continue
            left, right = gaps
            load = Body(p, s, kind).load["left"]
            assert load == pytest.approx(right / (left + right))
            changed += loose(found, p, s, build=kind) != loose(found, p, s)
    assert changed
