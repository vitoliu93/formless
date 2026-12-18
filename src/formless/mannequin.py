"""A posable figure in space. X is picture right in the front view, Y up, Z to the viewer.

Sides follow the 2D stances: `left` is the picture's left in the front view.
Angles are in degrees. A limb angle is what the front view shows. A depth angle
leans the same bone toward the viewer and shortens it in the front view.
"""

from dataclasses import dataclass
from math import cos, radians, sin, sqrt

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Build:
    """Bone lengths in one unit. They are a style choice, not a measurement."""

    spine: tuple[float, float, float, float]
    shoulder: float
    pelvis: float
    arm: tuple[float, float, float]
    leg: tuple[float, float]
    ankle: float
    heel: Point
    toe: Point
    temple: tuple[float, float]


FLAT = Build(
    spine=(108, 188, 57, 105),
    shoulder=84,
    pelvis=114,
    arm=(160, 145, 62),
    leg=(318, 286),
    ankle=60,
    heel=(32, 0, 0),
    toe=(-94, 0, 0),
    temple=(57, 38),
)


@dataclass(frozen=True)
class Depth:
    """Lean of each bone toward the viewer. The fields mirror the stance."""

    legs: tuple[tuple[float, float], tuple[float, float]] = ((0, 0), (0, 0))
    spine: tuple[float, float, float, float] = (0, 0, 0, 0)
    arms: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0, 0, 0),
        (0, 0, 0),
    )


def step(origin: Point, length: float, angle: float, depth: float, up=False) -> Point:
    a, t = radians(angle), radians(depth)
    return (
        origin[0] + length * sin(a) * cos(t),
        origin[1] + (1 if up else -1) * length * cos(a) * cos(t),
        origin[2] + length * sin(t),
    )


def solve(stance, build: Build = FLAT, depth: Depth = Depth()) -> dict[str, Point]:
    """Place every joint. Both ankles rest at ankle height above the ground."""
    drops = [
        sum(
            length * cos(radians(a)) * cos(radians(t))
            for length, a, t in zip(build.leg, angles, leans, strict=True)
        )
        for angles, leans in zip(stance.legs, depth.legs, strict=True)
    ]
    if abs(drops[0] - drops[1]) > build.pelvis:
        raise ValueError("Hip height difference exceeds pelvis width")
    dx = sqrt(build.pelvis**2 - (drops[0] - drops[1]) ** 2) / 2
    hips = [
        (stance.hip_x + sign * dx, build.ankle + drop, 0.0)
        for sign, drop in zip((-1, 1), drops, strict=True)
    ]
    points = {"pelvis": tuple((a + b) / 2 for a, b in zip(*hips, strict=True))}
    last = points["pelvis"]
    for name, length, angle, lean in zip(
        ("waist", "chest", "neck", "head"),
        build.spine,
        stance.spine,
        depth.spine,
        strict=True,
    ):
        last = points[name] = step(last, length, angle, lean, True)
    tilt = radians(stance.shoulders)
    for i, side in enumerate(("left", "right")):
        sign = (-1, 1)[i]
        x, y, z = points["chest"]
        last = points[f"{side}.shoulder"] = (
            x + sign * build.shoulder * cos(tilt),
            y - sign * build.shoulder * sin(tilt),
            z,
        )
        for name, length, angle, lean in zip(
            ("elbow", "wrist", "hand"),
            build.arm,
            stance.arms[i],
            depth.arms[i],
            strict=True,
        ):
            last = points[f"{side}.{name}"] = step(last, length, angle, lean)
        last = points[f"{side}.hip"] = hips[i]
        for name, length, angle, lean in zip(
            ("knee", "ankle"), build.leg, stance.legs[i], depth.legs[i], strict=True
        ):
            last = points[f"{side}.{name}"] = step(last, length, angle, lean)
        for name, offset in (("heel", build.heel), ("toe", build.toe)):
            points[f"{side}.{name}"] = (last[0] + offset[0], 0.0, last[2] + offset[2])
    return points
