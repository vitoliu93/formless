"""The same figure from a camera that moves around it. The figure is posed once."""

import itertools
from dataclasses import replace
from math import cos, dist, isfinite, radians, sin

from .figure import gust
from .mannequin import FLAT, Build, solve, spin

Spot = tuple[float, float]


def around(a: Spot, b: Spot, c: Spot) -> Spot | None:
    """The point at the same distance from three points, or None on a line."""
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    u, v, w = (x * x + y * y for x, y in (a, b, c))
    return (
        (u * (by - cy) + v * (cy - ay) + w * (ay - by)) / d,
        (u * (cx - bx) + v * (ax - cx) + w * (bx - ax)) / d,
    )


def pivot(points) -> Spot:
    """Centre of the smallest circle on the ground plan that holds every joint.

    This point stays with the figure, so shots add up and the figure keeps its place
    in the picture.
    """
    spots = sorted({(x, z) for x, _, z in points.values()})
    centres = [
        ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        for a, b in itertools.combinations(spots, 2)
    ]
    centres += [around(*three) for three in itertools.combinations(spots, 3)]
    return min(
        (c for c in centres if c), key=lambda c: max(dist(c, spot) for spot in spots)
    )


def shot(stance, yaw: float, build: Build = FLAT, *, about: Spot | None = None):
    """The same figure from a camera that went `yaw` degrees toward picture right.

    `about` is the axis on the ground, (x, z). All frames of a movement need the same
    one. Without it the axis is the centre of this figure.
    """
    if not isfinite(yaw):
        raise ValueError("yaw 需要有限的角度")
    if about is not None and not all(map(isfinite, about)):
        raise ValueError("about 需要有限的坐标")
    yaw = (yaw + 180) % 360 - 180
    if not yaw:
        return stance
    points = solve(stance, build)
    x, z = about or pivot(points)
    px, _, pz = points["pelvis"]
    a = radians(yaw)
    hip_x = x + (px - x) * cos(a) - (pz - z) * sin(a)
    # The breeze is read from the angles in the picture, so fix it before the turn.
    seen = replace(spin(stance, yaw, build), hip_x=hip_x, breeze=gust(stance))
    if about is None:
        return seen
    hip_z = z + (px - x) * sin(a) + (pz - z) * cos(a)
    return replace(seen, depth=replace(seen.depth, hip_z=hip_z))
