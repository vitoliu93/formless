"""Static landmark study. Units: mm. Not a motion or muscle model."""

from itertools import pairwise
from math import cos, dist, pi, radians, sin, sqrt, sumprod
from types import MappingProxyType

from .hands3d import hands
from .rig3d import BONES, POSE

SPINE = tuple(
    f"{letter}{i + 1}"
    for letter, n in (("C", 7), ("T", 12), ("L", 5))
    for i in range(n)
)
BACK = SPINE + ("sacrum", "pelvis")
STRUTS = (("T3", "sternum"), ("sternum", "xiphoid"))
ARM = 305, 262


def joint(a, w, hint):
    """Closest point to the old elbow on the intersection of two spheres."""
    upper, lower = ARM
    d = dist(a, w)
    if not abs(upper - lower) < d < upper + lower:
        raise ValueError("Unreachable wrist")
    axis = tuple((y - x) / d for x, y in zip(a, w, strict=True))
    t = (upper**2 - lower**2 + d * d) / (2 * d)
    direction = tuple(x - y for x, y in zip(hint, a, strict=True))
    projection = sumprod(direction, axis)
    v = tuple(x - projection * y for x, y in zip(direction, axis, strict=True))
    k = sqrt((upper**2 - t * t) / sumprod(v, v))
    return tuple(x + t * y + k * z for x, y, z in zip(a, axis, v, strict=True))


def shoulder(sign, lift=None):
    if lift is None:
        lift = float(sign == 1)
    sc = (sign * 18, 1400, 68)
    dy, dz = 26 + 28 * lift, -62 + 26 * lift
    ac = (sign * (18 + sqrt(160**2 - dy**2 - dz**2)), 1400 + dy, 68 + dz)
    angle = radians(27 * lift)

    def rotate(x, y, z):
        return (
            ac[0] + sign * (x * cos(angle) - y * sin(angle)),
            ac[1] + x * sin(angle) + y * cos(angle),
            ac[2] + z,
        )

    return {
        "sc": sc,
        "ac": ac,
        "shoulder": rotate(6, -27, -7),
        "medial": rotate(-103, -15, -108),
        "inferior": rotate(-91, -145, -111),
        "ridge": rotate(-29, -16, -75),
    }


def build():
    pts = {
        k: v
        for k, v in POSE.items()
        if k not in {"neck", "chest", "waist", "left.index", "right.index"}
    }
    pts.update(sternum=(0, 1392, 77), xiphoid=(0, 1225, 93), sacrum=(0, 971, -57))
    for i, k in enumerate(SPINE):
        if i < 7:
            u = i / 6
            y, z = 1500 - 84 * u, -23 - 35 * u + 16 * sin(pi * u)
        elif i < 19:
            u = (i - 7) / 11
            y, z = 1398 - 236 * u, -64 + 20 * u - 31 * sin(pi * u)
        else:
            u = (i - 18) / 6
            y, z = 1162 - 191 * u, -44 - 13 * u + 39 * sin(pi * u)
        pts[k] = (0, y, z)
    edges = [(a, b) for a, b in BONES if a in pts and b in pts]
    edges.append(("head", "C1"))
    edges.extend(pairwise(BACK))
    edges.extend(STRUTS)
    for side, sign in (("left.", 1), ("right.", -1)):
        pts.update({side + k: v for k, v in shoulder(sign).items()})
        pts[side + "elbow"] = joint(
            pts[side + "shoulder"], pts[side + "wrist"], POSE[side + "elbow"]
        )
        edges.append(("sternum", side + "sc"))
        for chain in ("sc ac shoulder", "ac ridge medial inferior shoulder ridge"):
            edges.extend(pairwise(side + key for key in chain.split()))
    digits, phalanges = hands()
    pts.update(digits)
    edges.extend(phalanges)
    return MappingProxyType(pts), tuple(edges)


BODY, LINKS = build()
