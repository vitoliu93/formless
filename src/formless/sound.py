"""Is a figure in space plausible? Checks need no camera and no drawing."""

import itertools
from math import acos, degrees, dist, hypot

from .mannequin import FLAT, Build

ELBOW, KNEE, WRIST = 155, 150, 80
SOLE = 1e-6
"""A foot higher than this is off the ground. It is also the room for rounding."""
MASSES = (
    (8, "head", "head", 0),
    (50, "chest", "pelvis", 0.5),
    *(
        (weight, f"{side}.{a}", f"{side}.{b}", t)
        for side in ("left", "right")
        for weight, a, b, t in (
            (3, "shoulder", "elbow", 0.5),
            (1.5, "elbow", "wrist", 0.5),
            (0.5, "wrist", "hand", 0.5),
            (10, "hip", "knee", 0.45),
            (4.5, "knee", "ankle", 0.45),
            (1.5, "ankle", "toe", 0.4),
        )
    ),
)


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))


def bend(a, b, c) -> float:
    """Degrees by which the joint b leaves a straight line."""
    u = [q - p for p, q in zip(a, b, strict=True)]
    v = [q - p for p, q in zip(b, c, strict=True)]
    dot = sum(x * y for x, y in zip(u, v, strict=True))
    return degrees(acos(max(-1, min(1, dot / (hypot(*u) * hypot(*v))))))


def reach(p, a, b) -> float:
    """Distance from p to the segment ab."""
    ab = [y - x for x, y in zip(a, b, strict=True)]
    t = sum((q - x) * d for q, x, d in zip(p, a, ab, strict=True)) / sum(
        d * d for d in ab
    )
    return dist(p, mix(a, b, max(0, min(1, t))))


def gap(points, p, build: Build = FLAT) -> tuple[float, str]:
    """Distance from p to the nearest body surface. Negative means inside."""
    spine = [points[k] for k in ("pelvis", "waist", "chest")]
    trunk = min(reach(p, a, b) for a, b in itertools.pairwise(spine)) - build.trunk
    skull = dist(p, points["head"]) - hypot(*build.temple)
    return min((trunk, "躯干"), (skull, "头"))


def centre(points):
    total = sum(w for w, *_ in MASSES)
    parts = [(w, mix(points[a], points[b], t)) for w, a, b, t in MASSES]
    return tuple(sum(w * p[i] for w, p in parts) / total for i in range(3))


def hull(dots):
    """Convex hull on the ground, counter-clockwise."""
    dots = sorted(set(dots))

    def half(seq):
        out = []
        for p in seq:
            while (
                len(out) > 1
                and (
                    (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                )
                <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return half(dots) + half(dots[::-1])


def planted(points) -> list[str]:
    """The sides whose foot is flat on the ground."""
    return [
        side
        for side in ("left", "right")
        if max(abs(points[f"{side}.{end}"][1]) for end in ("heel", "toe")) < SOLE
    ]


def over(points, side) -> float:
    """How far the centre of mass is inside the heel and the toe of one foot.

    The foot is a line, so x and z are each held between its two ends.
    """
    heel, toe = (points[f"{side}.{end}"] for end in ("heel", "toe"))
    mass = centre(points)
    return min(
        min(mass[i] - min(heel[i], toe[i]), max(heel[i], toe[i]) - mass[i])
        for i in (0, 2)
    )


def margin(points) -> float:
    """How far the centre of mass stands inside the feet. Negative means outside."""
    down = planted(points)
    if len(down) == 1:
        return over(points, *down)
    if not down:
        return -1.0
    feet = [
        (points[f"{side}.{end}"][0], points[f"{side}.{end}"][2])
        for side in ("left", "right")
        for end in ("heel", "toe")
    ]
    ring = hull(feet)
    x, _, z = centre(points)
    if len(ring) < 3:
        return -1.0
    return min(
        ((b[0] - a[0]) * (z - a[1]) - (b[1] - a[1]) * (x - a[0])) / dist(a, b)
        for a, b in zip(ring, ring[1:] + ring[:1])
    )


ARM_BONES = (
    ("上臂", "shoulder", "elbow", 12),
    ("前臂", "elbow", "wrist", 9),
    ("手", "wrist", "hand", 5),
)
LEG_BONES = (("大腿", "hip", "knee", 26), ("小腿", "knee", "ankle", 16))
SOCKET = 1 / 3
"""The share of the upper arm, from the shoulder, that may lie inside the trunk."""
OVERLAP = 0.6
"""Two bones pass through each other below this share of their summed radii."""


def span(a, b, c, d) -> float:
    """Shortest distance between the segments ab and cd."""
    best = min(reach(a, c, d), reach(b, c, d), reach(c, a, b), reach(d, a, b))
    u = [q - p for p, q in zip(a, b, strict=True)]
    v = [q - p for p, q in zip(c, d, strict=True)]
    w = [q - p for p, q in zip(c, a, strict=True)]
    uu, uv, vv, uw, vw = (
        sum(x * y for x, y in zip(m, n, strict=True))
        for m, n in ((u, u), (u, v), (v, v), (u, w), (v, w))
    )
    # Endpoints cover every case except two inner points; parallels have none alone.
    denom = uu * vv - uv * uv
    if denom > 1e-9 * uu * vv:
        s, t = (uv * vw - vv * uw) / denom, (uu * vw - uv * uw) / denom
        if 0 <= s <= 1 and 0 <= t <= 1:
            best = min(best, dist(mix(a, b, s), mix(c, d, t)))
    return best


def cross(points, build: Build = FLAT) -> list[str]:
    """Return which arm bones pass through the other arm or through a leg."""

    def bones(side, label, table):
        return [
            (label + name, points[f"{side}.{a}"], points[f"{side}.{b}"], radius)
            for name, a, b, radius in table
        ]

    sides = (("left", "左"), ("right", "右"))
    left, right = (bones(*side, ARM_BONES) for side in sides)
    legs = [bone for side in sides for bone in bones(*side, LEG_BONES)]
    # The bone nearer the hand is named first; on a tie the left one is.
    pairs = [
        (a, b) if i >= j else (b, a)
        for i, a in enumerate(left)
        for j, b in enumerate(right)
    ]
    pairs += itertools.product(left + right, legs)
    return [
        f"{name}穿过{other}"
        for (name, a, b, r), (other, c, d, s) in pairs
        if span(a, b, c, d) < OVERLAP * (r + s) * build.limb
    ]


def audit(points, build: Build = FLAT, skin=4) -> list[str]:
    """Return what is wrong. An empty list means the figure is plausible."""
    found = []
    for side, label in (("left", "左"), ("right", "右")):
        arm = [points[f"{side}.{k}"] for k in ("shoulder", "elbow", "wrist", "hand")]
        leg = [points[f"{side}.{k}"] for k in ("hip", "knee", "ankle")]
        if bend(*arm[:3]) > ELBOW:
            found.append(f"{label}肘弯过头")
        if bend(*arm[1:]) > WRIST:
            found.append(f"{label}腕弯过头")
        if bend(*leg) > KNEE:
            found.append(f"{label}膝弯过头")
        toe = points[f"{side}.toe"]
        if min(toe[1], points[f"{side}.heel"][1], leg[2][1]) < -SOLE:
            found.append(f"{label}脚伸进地面")
        ahead = [t - a for a, t in zip(leg[2], toe, strict=True)]
        knee = [k - m for k, m in zip(leg[1], mix(leg[0], leg[2], 0.5), strict=True)]
        if ahead[0] * knee[0] + ahead[2] * knee[2] < -skin * dist(leg[2], toe):
            found.append(f"{label}膝反折")
        spine = [points[k] for k in ("pelvis", "waist", "chest")]
        rest = mix(arm[0], arm[1], SOCKET), arm[1]
        near = min(span(*rest, a, b) for a, b in itertools.pairwise(spine))
        if near < build.trunk - SOLE:
            found.append(f"{label}上臂穿过躯干")
        for name, a, b in (("前臂", arm[1], arm[2]), ("手", arm[2], arm[3])):
            deep, part = min(gap(points, mix(a, b, i / 8), build) for i in range(1, 9))
            if deep < -skin:
                found.append(f"{label}{name}穿过{part}")
    down = planted(points)
    if len(down) == 1:
        if margin(points) < -SOLE:
            found.append("重心在支撑脚之外")
    elif not down:
        found.append("双脚都离地")
    elif margin(points) < 0:
        found.append("重心在双脚之外")
    return found
