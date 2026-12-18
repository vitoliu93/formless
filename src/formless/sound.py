"""Is a figure in space plausible? Checks need no camera and no drawing."""

import itertools
from math import acos, degrees, dist, hypot

from .mannequin import FLAT, Build

ELBOW, KNEE, WRIST = 155, 150, 80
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


def margin(points) -> float:
    """How far the centre of mass stands inside the feet. Negative means outside."""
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
        ahead = [t - a for a, t in zip(leg[2], toe, strict=True)]
        knee = [k - m for k, m in zip(leg[1], mix(leg[0], leg[2], 0.5), strict=True)]
        if ahead[0] * knee[0] + ahead[2] * knee[2] < -skin * dist(leg[2], toe):
            found.append(f"{label}膝反折")
        for name, a, b in (("前臂", arm[1], arm[2]), ("手", arm[2], arm[3])):
            deep, part = min(gap(points, mix(a, b, i / 8), build) for i in range(1, 9))
            if deep < -skin:
                found.append(f"{label}{name}穿过{part}")
    if margin(points) < 0:
        found.append("重心在双脚之外")
    return found
