"""The fine layer of the one skeleton: spine, shoulder girdle and fingers.

Every point follows from a solved mannequin, in its frame, its units and its side
names. Each size is a share of the build. docs/skeleton.md has the rules.
"""

import itertools
from dataclasses import replace
from math import acos, cos, degrees, dist, hypot, radians, sin, sqrt

from .intent import across, dot, minus, nod, opposite, outward, plus, unit
from .mannequin import FLAT, Build, Depth, Point, solve
from .sound import ARM_BONES, LEG_BONES, mix
from .stances import Stance

MM = 1600 / (FLAT.ankle + sum(FLAT.leg) + sum(FLAT.spine))
"""Millimetres in one unit, when the head of an upright FLAT is 1600 mm high."""
UPRIGHT = Stance(0, ((0, 0), (0, 0)), (0, 0, 0, 0), 0, 0, ((0, 0, 0), (0, 0, 0)), None)
SIDES = ("left", "right")
AXIS = ("pelvis", "waist", "chest", "neck", "head")

# Each centre: the bone of the axis it lies beside, how far along that bone, and
# how far ahead of it as a share of the half shoulder width. Behind is negative.
BACK = {
    "C1": (3, 0.259, -0.136),
    "C2": (3, 0.156, -0.123),
    "C3": (3, 0.052, -0.123),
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
NECK = 2.0, 3.26
"""The same for the turn between the shoulders and the head."""

# On the chest: across from the middle and ahead as shares of the half shoulder
# width, up as a share of the bone from the waist to the chest.
STERNUM = (0, 0.957, 0.456)
XIPHOID = (0, 0.410, 0.550)
COLLAR = (0.107, 0.984, 0.402)
CLAVICLE = 0.947
"""Length of the collar bone, as a share of the half shoulder width."""
ACROMION = 0.169
"""From the outer end of the collar bone to the shoulder joint of an arm that hangs."""
# The shoulder blade, from the outer end of the collar bone: outward, up, ahead.
BLADE = {
    "ridge": (-0.172, -0.095, -0.444),
    "medial": (-0.609, -0.089, -0.639),
    "inferior": (-0.538, -0.858, -0.657),
}
RAISE = 13.2, 99.7
"""Angles of the upper arm from the trunk between which the girdle follows it."""
ELEVATION = 10.3
"""Degrees by which the collar bone rises under a raised arm."""
UPWARD = 27
"""Degrees by which the shoulder blade turns under a raised arm."""

# The hand, as shares of the length from the wrist to the hand end. Axes: to the
# fingers, to the thumb, out of the palm. Each finger: its knuckle, its spread in
# degrees, its three bones and how far each joint of a relaxed hand bends.
FINGERS = {
    "index": ((0.484, 0.121, 0), 4, (0.231, 0.137, 0.104), (12, 22, 10)),
    "middle": ((0.478, 0.005, -0.011), 0, (0.253, 0.159, 0.110), (17, 27, 13)),
    "ring": ((0.445, -0.099, 0), -4, (0.231, 0.148, 0.110), (21, 31, 15)),
    "little": ((0.401, -0.192, 0.022), -9, (0.181, 0.110, 0.093), (24, 33, 16)),
}
THUMB = (
    (0.121, 0.115, 0.038),
    (0.295, 0.260, 0.123),
    (0.446, 0.331, 0.178),
    (0.576, 0.361, 0.213),
)
JOINTS = ("mcp", "pip", "dip", "tip")
THUMB_JOINTS = ("cmc", "mcp", "ip", "tip")
DIGITS = {"thumb": THUMB_JOINTS} | dict.fromkeys(FINGERS, JOINTS)
SLACK = 0.25
"""How much a straight arm turns its thumb to the front of the chest."""
NEAR = 80
"""A palm nearer than this to a part of the body starts to turn its face to it."""

GIRDLE = ("sc", "ac", *BLADE)
INFERRED = frozenset(
    f"{side}.{name}"
    for side in SIDES
    for name in (
        "ac",
        *BLADE,
        *(f"{digit}.{joint}" for digit, joints in DIGITS.items() for joint in joints),
    )
)
"""Points that rest on something the pose does not hold: how the shoulder blade
glides, how the palm is turned and how far the fingers bend."""


def chains(side):
    yield (f"{side}.sc", f"{side}.ac")
    yield tuple(f"{side}.{k}" for k in ("ac", "ridge", "medial", "inferior"))
    for digit, joints in DIGITS.items():
        yield (f"{side}.wrist", *(f"{side}.{digit}.{joint}" for joint in joints))


RIGID = tuple(
    pair
    for side in SIDES
    for chain in chains(side)
    for pair in itertools.pairwise(chain)
) + tuple(
    (f"{side}.{a}", f"{side}.{b}")
    for side in SIDES
    for a, b in (("ac", "medial"), ("ac", "inferior"), ("ridge", "inferior"))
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
"""The lines to draw. The three that end at a shoulder joint change their length."""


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
    _, beside, _ = nod(replace(stance, depth=stance.depth or Depth()), "right")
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
    upper = unit(minus(points[f"{side}.elbow"], points[f"{side}.shoulder"]))
    angle = degrees(acos(max(-1, min(1, -dot(upper, chest[1])))))
    lift = share(angle, *RAISE)
    return lift * (0.5 + 0.5 * lift)


def girdle(points, side, chest, build):
    """The collar bone and the shoulder blade of one side.

    The collar bone keeps its length and starts on the breastbone. Its outer end
    lies over the shoulder joint, and rises as the arm does. The joint stays.
    """
    sign, (across_, up, ahead) = outward(side), chest
    joint = points[f"{side}.shoulder"]
    sc = on_chest(points, chest, build, COLLAR, sign)
    long, near = CLAVICLE * build.shoulder, ACROMION * build.shoulder
    gap, way = dist(sc, joint), unit(minus(joint, sc))
    if abs(long - near) < gap < long + near:
        along = (long**2 - near**2 + gap**2) / (2 * gap)
        way = unit(blend((along, way), (sqrt(long**2 - along**2), across(up, way))))
    lift = raised(points, side, chest)
    rise = radians(ELEVATION * lift)
    way = blend((cos(rise), way), (sin(rise), across(up, way)))
    ac = plus(sc, way, long)
    turn = radians(UPWARD * lift)
    out = {"sc": sc, "ac": ac}
    for name, (x, y, z) in BLADE.items():
        out[name] = blend(
            (1, ac),
            (sign * build.shoulder * (x * cos(turn) - y * sin(turn)), across_),
            (build.shoulder * (x * sin(turn) + y * cos(turn)), up),
            (build.shoulder * z, ahead),
        )
    return {f"{side}.{k}": p for k, p in out.items()}


def nearest(p, a, b):
    ab = minus(b, a)
    size = dot(ab, ab)
    return mix(a, b, max(0, min(1, dot(minus(p, a), ab) / size))) if size else a


def surfaces(points, side, build):
    """Parts of the body that a palm may lie on: two ends and a thickness."""
    yield points["head"], points["head"], hypot(*build.temple)
    for a, b in itertools.pairwise(("pelvis", "waist", "chest")):
        yield points[a], points[b], build.trunk
    other = opposite(side)
    for _, a, b, thick in ARM_BONES[:2]:
        yield points[f"{other}.{a}"], points[f"{other}.{b}"], thick * build.limb
    for leg in SIDES:
        for _, a, b, thick in LEG_BONES:
            yield points[f"{leg}.{a}"], points[f"{leg}.{b}"], thick * build.limb


def palm(points, side, chest, build):
    """Axes of one hand: to the fingers, to the thumb, out of the palm.

    The pose holds the first axis only. The forearm is taken as not turned: the
    thumb lies in the plane in which the elbow bends, on the side of the upper arm.
    A palm that is near a part of the body turns to face it.
    """
    sign = outward(side)
    shoulder, elbow, wrist, end = (
        points[f"{side}.{k}"] for k in ("shoulder", "elbow", "wrist", "hand")
    )
    along, fore = unit(minus(end, wrist)), unit(minus(wrist, elbow))
    back = unit(minus(shoulder, elbow))
    thumb = blend(
        (1, back),
        (-dot(back, fore), fore),
        (SLACK, chest[2]),
        (-SLACK * dot(chest[2], fore), fore),
    )
    out = unit(tuple(sign * c for c in cross(along, thumb)))
    middle, free, pull = mix(wrist, end, 0.5), 1.0, (0.0, 0.0, 0.0)
    for a, b, thick in surfaces(points, side, build):
        spot = nearest(middle, a, b)
        away = dist(middle, spot)
        k = share(away - thick, NEAR * build.limb, 0)
        if away > 1e-9 and k:
            k = k * k * (3 - 2 * k)
            free = min(free, 1 - k)
            pull = plus(pull, minus(spot, middle), k / away)
    out = plus(pull, out, free)
    out = plus(out, along, -dot(out, along))
    if hypot(*out) < 1e-9:
        out = cross(along, chest[1])
    out = unit(out)
    return along, tuple(sign * c for c in cross(out, along)), out


def finger(name):
    knuckle, spread, bones, bends = FINGERS[name]
    chain, angle, side = [knuckle], 0.0, radians(spread)
    for bone, bend in zip(bones, bends, strict=True):
        angle += radians(bend)
        way = (cos(angle) * cos(side), cos(angle) * sin(side), sin(angle))
        chain.append(plus(chain[-1], way, bone))
    return chain


HAND = {"thumb": THUMB} | {name: finger(name) for name in FINGERS}
"""A relaxed hand in its own axes."""


def hand(points, side, chest, build):
    axes = palm(points, side, chest, build)
    wrist, size = points[f"{side}.wrist"], build.arm[2]
    return {
        f"{side}.{digit}.{joint}": blend(
            (1, wrist), *((size * c, axis) for c, axis in zip(p, axes, strict=True))
        )
        for digit, joints in DIGITS.items()
        for joint, p in zip(joints, HAND[digit], strict=True)
    }


def detail(points: dict[str, Point], stance, build: Build = FLAT) -> Detail:
    """The fine points of a solved mannequin, in its own frame and units."""
    hips = frame(points, "hip", "pelvis", "waist")
    chest = frame(points, "shoulder", "waist", "chest")
    out = spine(points, stance, build, hips, chest)
    for side in SIDES:
        out |= girdle(points, side, chest, build)
        out |= hand(points, side, chest, build)
    return Detail(out, INFERRED)


def skeleton(stance, build: Build = FLAT) -> Detail:
    """Every point of the one skeleton: the joints and the fine points."""
    points = solve(stance, build)
    return Detail(points | detail(points, stance, build), INFERRED)
