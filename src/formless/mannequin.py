"""A posable figure in space. X is picture right in the front view, Y up, Z to the viewer.

Sides follow the 2D stances: `left` is the picture's left in the front view.
Angles are in degrees. A limb angle is what the front view shows. A depth angle
leans the same bone toward the viewer and shortens it in the front view.
"""

import itertools
from dataclasses import dataclass, replace
from math import asin, atan2, cos, degrees, dist, hypot, radians, sin, sqrt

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
    trunk: float
    head: float = 1
    """Size of the drawn head: its outline and its jaw. `temple` is given at this size."""
    limb: float = 1
    """Thickness of the arms and the legs, and of the gap between a hand and its place."""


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
    trunk=52,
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
    feet: tuple[float, float] = (0, 0)
    """Turn of each foot from side-on toward the viewer."""
    turn: tuple[float, float] = (0, 0)
    """Turn of the pelvis and of the shoulders. At 0 they span the picture; at 90
    the figure faces picture left and the `right` side is nearer the viewer."""
    head: float = 90
    """Where the face points, on the same scale: 90 is a profile, 0 faces the viewer."""
    tilt: float = 0
    """Roll of the head about its nose. Positive takes the crown to the `right` side.
    The bone from the neck to the head already has it."""
    lift: tuple[float, float] = (0, 0)
    """How far each ankle is above the height at which it stands."""
    droop: tuple[float, float] = (0, 0)
    """How far the toe of each foot points down. A foot on the ground has 0."""
    hip_z: float = 0
    """Where the pelvis is toward the viewer. `hip_x` is the same across the picture."""


def step(origin: Point, length: float, angle: float, depth: float, up=False) -> Point:
    a, t = radians(angle), radians(depth)
    return (
        origin[0] + length * sin(a) * cos(t),
        origin[1] + (1 if up else -1) * length * cos(a) * cos(t),
        origin[2] + length * sin(t),
    )


def solve(stance, build: Build = FLAT, depth: Depth | None = None) -> dict[str, Point]:
    """Place every joint. A foot rests on the ground unless the depth lifts it."""
    depth = depth or getattr(stance, "depth", None) or Depth()
    drops = [
        sum(
            length * cos(radians(a)) * cos(radians(t))
            for length, a, t in zip(build.leg, angles, leans, strict=True)
        )
        + lift
        for angles, leans, lift in zip(stance.legs, depth.legs, depth.lift, strict=True)
    ]
    if abs(drops[0] - drops[1]) > build.pelvis:
        raise ValueError("Hip height difference exceeds pelvis width")
    dx = sqrt(build.pelvis**2 - (drops[0] - drops[1]) ** 2) / 2
    low, high = (radians(a) for a in depth.turn)
    hips = [
        (stance.hip_x + sign * dx * cos(low), build.ankle + drop, sign * dx * sin(low))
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
            x + sign * build.shoulder * cos(tilt) * cos(high),
            y - sign * build.shoulder * sin(tilt),
            z + sign * build.shoulder * cos(tilt) * sin(high),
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
        yaw, down = radians(depth.feet[i]), radians(depth.droop[i])
        for name, (x, _, z) in (("heel", build.heel), ("toe", build.toe)):
            y = 0.0
            if depth.lift[i] or down:
                y = last[1] + x * sin(down) - build.ankle * cos(down)
                x = x * cos(down) + build.ankle * sin(down)
            points[f"{side}.{name}"] = (
                last[0] + x * cos(yaw) + z * sin(yaw),
                y,
                last[2] + z * cos(yaw) - x * sin(yaw),
            )
    if depth.hip_z:
        points = {k: (x, y, z + depth.hip_z) for k, (x, y, z) in points.items()}
    return points


def elbow(
    shoulder: Point, wrist: Point, upper: float, fore: float, hint: Point
) -> Point:
    """The point nearest the hint that keeps both arm bones at their length."""
    d = dist(shoulder, wrist)
    if not abs(upper - fore) < d < upper + fore:
        raise ValueError("手够不到目标")
    axis = [(b - a) / d for a, b in zip(shoulder, wrist, strict=True)]
    along = (upper**2 - fore**2 + d * d) / (2 * d)
    out = [h - a for a, h in zip(shoulder, hint, strict=True)]
    dot = sum(x * y for x, y in zip(out, axis, strict=True))
    out = [x - dot * y for x, y in zip(out, axis, strict=True)]
    size = sqrt(sum(x * x for x in out))
    if size < 1e-9:
        raise ValueError("肘的方向不确定")
    k = sqrt(upper**2 - along**2) / size
    return tuple(
        a + along * u + k * v for a, u, v in zip(shoulder, axis, out, strict=True)
    )


def heading(a: Point, b: Point) -> tuple[float, float]:
    """The limb angle and depth angle of the bone from a to b."""
    x, y, z = ((q - p) / dist(a, b) for p, q in zip(a, b, strict=True))
    return degrees(atan2(x, -y)), degrees(asin(max(-1, min(1, z))))


def aim(stance, side: str, target: Point, build: Build = FLAT, push: Point = (0, 0, 0)):
    """Move one hand end to the target. The hand keeps its direction.

    `push` moves the old elbow before the nearest new elbow is chosen.
    """
    depth = stance.depth or Depth()
    points = solve(stance, build)
    i = ("left", "right").index(side)
    hand, wrist, old = (points[f"{side}.{k}"] for k in ("hand", "wrist", "elbow"))
    shoulder = points[f"{side}.shoulder"]
    goal = tuple(t - h + w for t, h, w in zip(target, hand, wrist, strict=True))
    hint = tuple(o + p for o, p in zip(old, push, strict=True))
    joint = elbow(shoulder, goal, *build.arm[:2], hint)
    (a, ta), (b, tb) = heading(shoulder, joint), heading(joint, goal)
    arms, leans = list(stance.arms), list(depth.arms)
    arms[i] = (a, b, arms[i][2])
    leans[i] = (ta, tb, leans[i][2])
    return replace(stance, arms=tuple(arms), depth=replace(depth, arms=tuple(leans)))


def lay(stance, side: str, palm: Point, normal: Point, build=FLAT, push=(0, 0, 0)):
    """Lay one hand flat on a surface: its middle on `palm`, its length across `normal`.

    Of all the directions in the surface, the hand takes the one nearest its forearm.
    """
    size = hypot(*normal)
    n = tuple(c / size for c in normal)
    i = ("left", "right").index(side)
    points = solve(stance, build)
    along = tuple(p - s for p, s in zip(palm, points[f"{side}.shoulder"], strict=True))
    for _ in range(4):
        out = sum(a * c for a, c in zip(along, n, strict=True))
        flat = tuple(a - out * c for a, c in zip(along, n, strict=True))
        if hypot(*flat) < 1e-6:
            raise ValueError("前臂正对接触面，手掌放不平")
        d = tuple(c / hypot(*flat) for c in flat)
        angle, lean = heading((0, 0, 0), d)
        depth = stance.depth or Depth()
        arms, leans = list(stance.arms), list(depth.arms)
        arms[i], leans[i] = (*arms[i][:2], angle), (*leans[i][:2], lean)
        stance = replace(
            stance, arms=tuple(arms), depth=replace(depth, arms=tuple(leans))
        )
        tip = tuple(p + build.arm[2] / 2 * c for p, c in zip(palm, d, strict=True))
        stance = aim(stance, side, tip, build, push)
        points = solve(stance, build)
        along = tuple(
            w - e
            for w, e in zip(
                points[f"{side}.wrist"], points[f"{side}.elbow"], strict=True
            )
        )
    return stance


def spin(stance, angle: float, build: Build = FLAT):
    """Turn the whole figure about the vertical line through the pelvis.

    A positive angle turns a figure that faces the viewer toward picture left.
    """
    depth = stance.depth or Depth()
    points = solve(stance, build)
    c, s = cos(radians(angle)), sin(radians(angle))
    ox, _, oz = points["pelvis"]

    def turned(name):
        x, y, z = points[name]
        x, z = x - ox, z - oz
        return ox + x * c - z * s, y, oz + x * s + z * c

    def chain(names, up=False):
        pairs = []
        for a, b in itertools.pairwise(names):
            limb, lean = heading(turned(a), turned(b))
            pairs.append(((180 - limb + 180) % 360 - 180 if up else limb, lean))
        return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)

    spine, spine_lean = chain(("pelvis", "waist", "chest", "neck", "head"), True)
    arms, legs = [], []
    for side in ("left", "right"):
        arms.append(
            chain([f"{side}.{k}" for k in ("shoulder", "elbow", "wrist", "hand")])
        )
        legs.append(chain([f"{side}.{k}" for k in ("hip", "knee", "ankle")]))
    return replace(
        stance,
        spine=spine,
        arms=tuple(a for a, _ in arms),
        legs=tuple(a for a, _ in legs),
        depth=Depth(
            legs=tuple(t for _, t in legs),
            spine=spine_lean,
            arms=tuple(t for _, t in arms),
            feet=tuple(f - angle for f in depth.feet),
            turn=tuple(t + angle for t in depth.turn),
            head=depth.head + angle,
            tilt=depth.tilt,
            lift=depth.lift,
            droop=depth.droop,
            hip_z=depth.hip_z,
        ),
    )
