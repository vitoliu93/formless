"""The fine layer of the one skeleton: spine and shoulder girdle.

Every point follows from a solved mannequin, in its frame, its units and its side
names. Each size is a share of the build. docs/skeleton.md has the rules.
"""

import itertools
from dataclasses import replace
from math import acos, cos, degrees, dist, hypot, radians, sin, sqrt

from .intent import across, dot, minus, nod, outward, plus, unit
from .mannequin import FLAT, Build, Depth, Point, solve
from .sound import mix
from .stances import Stance

MM = 1600 / (FLAT.ankle + sum(FLAT.leg) + sum(FLAT.spine))
"""Millimetres in one unit, when the head of an upright FLAT is 1600 mm high."""
UPRIGHT = Stance(0, ((0, 0), (0, 0)), (0, 0, 0, 0), 0, 0, ((0, 0, 0), (0, 0, 0)), None)
SIDES = ("left", "right")
AXIS = ("pelvis", "waist", "chest", "neck", "head")

# Each centre: the bone of the axis it lies beside, how far along that bone, and
# how far ahead of it as a share of the half shoulder width. Behind is negative.
BACK = {
    "C1": (3, 0.360, -0.136),
    "C2": (3, 0.240, -0.123),
    "C3": (3, 0.100, -0.123),
    "C4": (2, 0.883, -0.145),
    "C5": (2, 0.650, -0.192),
    "C6": (2, 0.417, -0.261),
    "C7": (2, 0.183, -0.343),
    "T1": (1, 0.977, -0.379),
    "T2": (1, 0.907, -0.420),
    "T3": (1, 0.836, -0.456),
    "T4": (1, 0.766, -0.485),
    "T5": (1, 0.696, -0.503),
    "T6": (1, 0.625, -0.506),
    "T7": (1, 0.555, -0.496),
    "T8": (1, 0.485, -0.470),
    "T9": (1, 0.414, -0.431),
    "T10": (1, 0.344, -0.381),
    "T11": (1, 0.274, -0.323),
    "T12": (1, 0.203, -0.260),
    "L1": (1, 0.099, -0.158),
    "L2": (0, 0.990, -0.086),
    "L3": (0, 0.797, -0.068),
    "L4": (0, 0.604, -0.112),
    "L5": (0, 0.411, -0.209),
    "sacrum": (0, 0.218, -0.337),
}
SPINE = tuple(k for k in BACK if k != "sacrum")
EASE = 0.5
"""How round the line of the spine is at a joint. At 0 it is the straight bones."""
TWIST = 0.22, 1.2
"""Where the turn between the hips and the shoulders starts and ends, in bones."""
NECK = 2.0, 3.36
"""The same for the turn between the shoulders and the head."""

# On the chest: across from the middle and ahead as shares of the half shoulder
# width, up as a share of the bone from the waist to the chest.
STERNUM = (0, 0.957, 0.456)
XIPHOID = (0, 0.410, 0.550)
COLLAR = (0.107, 0.984, 0.402)
CLAVICLE = 0.947
"""Length of the collar bone, as a share of the half shoulder width."""
ACROMION = 0.169
"""From the outer end of the collar bone to the shoulder joint."""
REST, TILT = 60, 20
"""Degrees from over the joint toward the front at which the outer end of the collar
bone lies when the arm hangs, and by how many it comes up as the arm rises. The
blade is stiff with that end, so it tips back by as many."""
# The shoulder blade is one stiff piece with the joint and the end of the collar
# bone. From the joint: toward that end, outward, up, in half shoulder widths.
BLADE = {
    "ridge": (-0.392, -0.18, 0.275),
    "medial": (-0.592, -0.604, 0.373),
    "inferior": (-0.964, -0.506, -0.297),
}
RAISE = 13.2, 99.7
"""Angles of the upper arm from the trunk between which the girdle follows it."""
UPWARD = 27
"""Degrees by which the shoulder blade turns under a raised arm."""

GIRDLE = ("sc", "ac", *BLADE)
INFERRED = frozenset(f"{side}.{name}" for side in SIDES for name in ("ac", *BLADE))
"""Points that rest on something the pose does not hold: where the outer end of
the collar bone lies on its circle, and how far the shoulder blade turns."""


def chains(side):
    yield (f"{side}.sc", f"{side}.ac")
    yield tuple(f"{side}.{k}" for k in ("ac", "ridge", "medial", "inferior"))


PIECE = ("shoulder", "ac", *BLADE)
RIGID = tuple(
    pair
    for side in SIDES
    for pair in (
        (f"{side}.sc", f"{side}.ac"),
        *((f"{side}.{a}", f"{side}.{b}") for a, b in itertools.combinations(PIECE, 2)),
    )
)
"""Pairs of points that keep their distance in every pose of one build."""
LINKS = (
    *itertools.pairwise(("head", *SPINE, "sacrum", "pelvis")),
    ("T3", "sternum"),
    ("sternum", "xiphoid"),
    *(
        pair
        for side in SIDES
        for chain in (
            ("sternum", f"{side}.sc"),
            *chains(side),
            tuple(f"{side}.{k}" for k in ("ac", "shoulder", "inferior")),
            tuple(f"{side}.{k}" for k in ("shoulder", "ridge")),
        )
        for pair in itertools.pairwise(chain)
    ),
)
"""The lines to draw."""


class Detail(dict[str, Point]):
    """Points by name. `inferred` names those that rest on more than the pose."""

    def __init__(self, points, inferred):
        super().__init__(points)
        self.inferred = frozenset(inferred)


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def share(value, low, high):
    return max(0.0, min(1.0, (value - low) / (high - low)))


def blend(*terms):
    """The sum of vectors, each given with its weight."""
    return tuple(sum(k * v[i] for k, v in terms) for i in range(3))


def frame(points, pair, low, high):
    """Axes of one part of the trunk: to the `right` side, up its bone, ahead."""
    span = minus(points[f"right.{pair}"], points[f"left.{pair}"])
    up = unit(minus(points[high], points[low]))
    side = across(span, up)
    return side, up, cross(side, up)


def curve(line):
    """A smooth line through the joints: the point and the direction at a place.

    A place is the number of a bone and the share of that bone.
    """
    gaps = [dist(a, b) for a, b in itertools.pairwise(line)]
    stops = [0, *itertools.accumulate(gaps)]
    last = len(line) - 1
    slopes = []
    for i in range(len(line)):
        a, b = max(i - 1, 0), min(i + 1, last)
        gap = (stops[b] - stops[a]) / EASE
        slopes.append(tuple(c / gap for c in minus(line[b], line[a])))

    def at(i, t):
        h = gaps[i]
        ends = line[i], slopes[i], line[i + 1], slopes[i + 1]
        place = (
            2 * t**3 - 3 * t**2 + 1,
            h * (t**3 - 2 * t**2 + t),
            -2 * t**3 + 3 * t**2,
            h * (t**3 - t**2),
        )
        way = (
            6 * t**2 - 6 * t,
            h * (3 * t**2 - 4 * t + 1),
            -6 * t**2 + 6 * t,
            h * (3 * t**2 - 2 * t),
        )
        return blend(*zip(place, ends, strict=True)), unit(
            blend(*zip(way, ends, strict=True))
        )

    return at


def spine(points, stance, build, hips, chest):
    """The centres of the vertebrae and the two ends of the breastbone."""
    at = curve([points[k] for k in AXIS])
    beside = crown(stance)[0]
    out = {}
    for name, (bone, t, ahead) in BACK.items():
        centre, way = at(bone, t)
        low, high = share(bone + t, *TWIST), share(bone + t, *NECK)
        side = blend(
            (1 - low, hips[0]), (low * (1 - high), chest[0]), (low * high, beside)
        )
        out[name] = plus(centre, unit(cross(side, way)), ahead * build.shoulder)
    for name, spot in (("sternum", STERNUM), ("xiphoid", XIPHOID)):
        out[name] = on_chest(points, chest, build, spot)
    return out


def on_chest(points, chest, build, spot, sign=1):
    x, t, z = spot
    side, _, ahead = chest
    place = mix(points["waist"], points["chest"], t)
    return blend(
        (1, place), (sign * x * build.shoulder, side), (z * build.shoulder, ahead)
    )


def raised(points, side, chest) -> float:
    """How far the girdle follows the upper arm: 0 when it hangs, 1 when it is up."""
    upper = aimed(minus(points[f"{side}.elbow"], points[f"{side}.shoulder"]), chest[1])
    angle = degrees(acos(max(-1, min(1, -dot(upper, chest[1])))))
    lift = share(angle, *RAISE)
    return lift * (0.5 + 0.5 * lift)


def aimed(v, spare):
    """The direction of v. Where v has none, the spare one."""
    size = hypot(*v)
    return tuple(c / size for c in v) if size > 1e-9 else spare


def square(v, axis, spare):
    """The part of v that is square to the axis, at length one."""
    return aimed(plus(v, axis, -dot(v, axis)), spare)


def girdle(points, side, chest, build):
    """The collar bone and the shoulder blade of one side.

    The collar bone starts on the breastbone and keeps its length. Its outer end
    keeps its distance from the shoulder joint, so it lies on a circle about the
    line from the breastbone to the joint. The blade is one stiff piece with that
    end and the joint: as the arm rises the end comes up the circle, and the blade
    turns about the line from the joint to the end. The joint stays.
    """
    sign, (across_, up, ahead) = outward(side), chest
    out = tuple(sign * c for c in across_)
    joint = points[f"{side}.shoulder"]
    sc = on_chest(points, chest, build, COLLAR, sign)
    long, near = CLAVICLE * build.shoulder, ACROMION * build.shoulder
    gap, way = dist(sc, joint), aimed(minus(joint, sc), out)
    lift = raised(points, side, chest)
    ac = plus(sc, way, long)
    if abs(long - near) < gap < long + near:
        along = (long**2 - near**2 + gap**2) / (2 * gap)
        rim, turn = sqrt(long**2 - along**2), radians(REST - TILT * lift)
        top = square(up, way, ahead)
        front = tuple(sign * c for c in cross(way, top))
        ac = blend(
            (1, sc), (along, way), (rim * cos(turn), top), (rim * sin(turn), front)
        )
    axis = aimed(minus(ac, joint), ahead)
    wide = square(out, axis, up)
    high = tuple(sign * c for c in cross(axis, wide))
    spin = radians(UPWARD * lift)
    wide, high = (
        blend((cos(spin), wide), (sin(spin), high)),
        blend((-sin(spin), wide), (cos(spin), high)),
    )
    found = {"sc": sc, "ac": ac}
    for name, spot in BLADE.items():
        found[name] = blend(
            (1, joint),
            *((build.shoulder * c, v) for c, v in zip(spot, (axis, wide, high))),
        )
    return {f"{side}.{k}": q for k, q in found.items()}


def crown(stance):
    """Axes of the head: to its `right` side, to its top, to the face."""
    _, beside, jaw = nod(replace(stance, depth=stance.depth or Depth()), "right")
    top = tuple(-c for c in jaw)
    return beside, top, cross(beside, top)


def check(points, build):
    for side in SIDES:
        for names, lengths in (
            (("shoulder", "elbow", "wrist", "hand"), build.arm),
            (("hip", "knee", "ankle"), build.leg),
        ):
            for (a, b), length in zip(itertools.pairwise(names), lengths, strict=True):
                found = dist(points[f"{side}.{a}"], points[f"{side}.{b}"])
                if abs(found - length) > 0.01 * length:
                    raise ValueError(f"{side}.{a} 到 {side}.{b} 的长度与比例不符")
    if (
        abs(
            dist(points["left.shoulder"], points["right.shoulder"]) / 2 - build.shoulder
        )
        > 0.01 * build.shoulder
    ):
        raise ValueError("肩宽与比例不符")


def detail(points: dict[str, Point], stance, build: Build) -> Detail:
    """The fine points of a solved mannequin, in its own frame and units.

    `build` is the one the joints were solved with. Another one is refused.
    """
    check(points, build)
    hips = frame(points, "hip", "pelvis", "waist")
    chest = frame(points, "shoulder", "waist", "chest")
    out = spine(points, stance, build, hips, chest)
    for side in SIDES:
        out |= girdle(points, side, chest, build)
    return Detail(out, INFERRED)


def skeleton(stance, build: Build = FLAT) -> Detail:
    """Every point of the one skeleton: the joints and the fine points."""
    points = solve(stance, build)
    return Detail(points | detail(points, stance, build), INFERRED)
