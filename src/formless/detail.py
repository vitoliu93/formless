"""The fine layer of the one skeleton: spine, shoulder girdle and fingers.

Every point follows from a solved mannequin, in its frame, its units and its side
names. Each size is a share of the build. docs/skeleton.md has the rules.
"""

import itertools
from dataclasses import replace
from math import acos, atan2, cos, degrees, dist, hypot, radians, sin, sqrt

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

# The hand, as shares of the length from the wrist to the hand end. Axes: to the
# fingers, to the thumb, out of the palm. Each finger: its knuckle, its spread in
# degrees, its three bones and how far each joint of a relaxed hand bends.
FINGERS = {
    "index": ((0.484, 0.121, 0), 4, (0.231, 0.137, 0.104), (12, 22, 10)),
    "middle": ((0.478, 0, 0), 0, (0.253, 0.159, 0.110), (17, 27, 13)),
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
WAY = (0, 0.7, 0.7)
"""Where the thumb of a free hand points: outward, up, ahead."""
SPARE = (1, 0, 0)
"""Where it points when the hand itself points that way or against it."""
EDGE, LEAN = 30, 0.5
"""Degrees from that way within which the spare way comes in, and its most weight."""
NEAR = 80
"""A palm nearer than this to a part of the body starts to turn its face to it."""
FLEX = 120
"""Degrees up to which a palm turns the whole way to the body it is near."""
HOLD = 0.7
"""The share of that turn that a palm makes. More makes the fingers of the preset
movements change their speed by more than a joint may."""
SURE = 0.3
"""A hand that points at the body has no side to turn to it. Its turn fades out
below this sine of the angle between the hand and the way to the body."""

# The drawn trunk as rings: the share of its bone, then half the width and half
# the depth. The chest counts in half shoulder widths, the hips in pelvis widths.
RIBS = (
    (1.082, 0.495, 0.297),
    (0.885, 0.841, 0.522),
    (0.590, 0.868, 0.593),
    (0.295, 0.703, 0.451),
    (0.197, 0.593, 0.385),
)
HIPS = ((0.576, 0.704, 0.459), (0.139, 0.770, 0.480), (-0.382, 0.505, 0.367))
# The drawn head, in lengths of the temple of the build: across, up, ahead.
SKULL = (0.819, 1.177, 1.024)
NOSE = (0, -0.235, 1.249)
EARS = ((-0.819, -0.102, -0.051), (0.819, -0.102, -0.051))
CAP = 0.12
"""Past its last ring the trunk closes in a round end of this share of its bone."""
PAD = 0.04
"""Room between a finger and the head or the trunk, as a share of their size."""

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


PIECE = ("shoulder", "ac", *BLADE)
RIGID = tuple(
    pair
    for side in SIDES
    for chain in (
        (f"{side}.sc", f"{side}.ac"),
        *(c for c in chains(side) if "wrist" in c[0]),
    )
    for pair in itertools.pairwise(chain)
) + tuple(
    (f"{side}.{a}", f"{side}.{b}")
    for side in SIDES
    for a, b in itertools.combinations(PIECE, 2)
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


def smooth(k):
    """A share between 0 and 1 that starts and ends without a kink."""
    return k * k * (3 - 2 * k)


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


def nearest(p, a, b):
    ab = minus(b, a)
    size = dot(ab, ab)
    return mix(a, b, max(0, min(1, dot(minus(p, a), ab) / size))) if size else a


def solids(points, build):
    """The head and the trunk as the space check has them: two ends and a radius."""
    yield points["head"], points["head"], hypot(*build.temple)
    for a, b in itertools.pairwise(("pelvis", "waist", "chest")):
        yield points[a], points[b], build.trunk


def crown(stance):
    """Axes of the head: to its `right` side, to its top, to the face."""
    _, beside, jaw = nod(replace(stance, depth=stance.depth or Depth()), "right")
    top = tuple(-c for c in jaw)
    return beside, top, cross(beside, top)


def shells(points, stance, build):
    """The drawn head and trunk: a middle, three axes, their sizes and the rings."""
    temple = hypot(*build.temple)
    yield points["head"], crown(stance), tuple(temple * c for c in SKULL), None
    for low, high, pair, wide, rings in (
        ("waist", "chest", "shoulder", build.shoulder, RIBS),
        ("pelvis", "waist", "hip", build.pelvis, HIPS),
    ):
        tall = dist(points[low], points[high])
        yield points[low], frame(points, pair, low, high), (wide, tall, wide), rings


def girth(rings, t):
    """Half the width and half the depth of a trunk at the share t of its bone."""
    rings = sorted(rings)
    for (t0, *low), (t1, *high) in itertools.pairwise(rings):
        if t0 <= t <= t1:
            k = (t - t0) / (t1 - t0)
            return tuple(a + (b - a) * k for a, b in zip(low, high, strict=True))
    end = rings[0] if t < rings[0][0] else rings[-1]
    k = sqrt(max(0.0, 1 - ((t - end[0]) / CAP) ** 2))
    return k * end[1], k * end[2]


def local(p, shell):
    """p in the axes of a shell, and its two half sizes there. None for a head."""
    middle, axes, sizes, rings = shell
    q = tuple(dot(minus(p, middle), a) / s for a, s in zip(axes, sizes, strict=True))
    return q, girth(rings, q[1]) if rings else None


def depth(p, shell) -> float:
    """Where p is in a shell: 0 in its middle, 1 on its surface, more outside."""
    q, around = local(p, shell)
    if not around:
        return hypot(*q)
    return hypot(q[0] / around[0], q[2] / around[1]) if around[0] > 0 else 1e9


def clear(p, around, spare):
    """p, moved out of every shell: from its middle, or from the bone of a trunk."""
    for shell in around:
        n = depth(p, shell)
        if n >= 1 + PAD:
            continue
        if n < 1e-9:
            p = plus(p, spare, 1e-6)
            n = depth(p, shell)
        q, rings = local(p, shell)
        k = (1 + PAD) / n
        q = (q[0] * k, q[1] * (1 if rings else k), q[2] * k)
        middle, axes, sizes, _ = shell
        p = blend((1, middle), *((c * s, a) for c, s, a in zip(q, sizes, axes)))
    return p


def palm(points, side, chest, build):
    """Axes of one hand: to the fingers, to the thumb, out of the palm.

    The pose holds the first axis only. The thumb of a free hand points as near
    to one way of the trunk as the hand allows. A hand that points along that way
    has no such thumb, so near it a second way of the trunk comes in by degrees.
    A palm near the head or the trunk turns its face toward it about the hand. A
    palm that faces the other way has no shorter way round, so its turn fades out.
    """
    sign, (across_, up, ahead) = outward(side), chest
    shoulder, elbow, wrist, end = (
        points[f"{side}.{k}"] for k in ("shoulder", "elbow", "wrist", "hand")
    )

    def way(v):
        return unit(blend((sign * v[0], across_), (v[1], up), (v[2], ahead)))

    goal, spare = way(WAY), way(SPARE)
    fore = aimed(minus(wrist, elbow), aimed(minus(elbow, shoulder), goal))
    along = aimed(minus(end, wrist), fore)
    k = smooth(share(degrees(acos(min(1, abs(dot(along, goal))))), EDGE, 0))
    lean = blend((1, goal), (LEAN * k, spare))
    thumb = square(lean, along, square(up, along, across_))
    out = tuple(sign * c for c in cross(along, thumb))
    middle, pull, free = mix(wrist, end, 0.5), (0.0, 0.0, 0.0), 1.0
    for a, b, thick in solids(points, build):
        spot = nearest(middle, a, b)
        away = dist(middle, spot)
        k = smooth(share(away - thick, NEAR * build.limb, 0))
        if away > 1e-9 and k:
            pull, free = plus(pull, minus(spot, middle), k / away), free * (1 - k)
    pull = plus(pull, along, -dot(pull, along))
    size = hypot(*pull)
    if size > 1e-9:
        round_ = degrees(atan2(dot(cross(out, pull), along), dot(out, pull)))
        round_ *= 1 - smooth(share(abs(round_), FLEX, 180))
        turn = radians(HOLD * (1 - free) * smooth(min(1.0, size / SURE)) * round_)
        out = blend((cos(turn), out), (sin(turn), cross(along, out)))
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


def hand(points, side, chest, around, build):
    """The joints of one relaxed hand. A finger gives way to the head and the trunk.

    Each bone keeps its length: a joint that would lie inside is moved out, and the
    bone turns about the joint before it.
    """
    axes = palm(points, side, chest, build)
    wrist, size = points[f"{side}.wrist"], build.arm[2]
    found = {}
    for digit, joints in DIGITS.items():
        plan = [
            blend((1, wrist), *((size * c, v) for c, v in zip(q, axes, strict=True)))
            for q in HAND[digit]
        ]
        last = wrist
        for joint, (a, b) in zip(joints, itertools.pairwise([wrist, *plan])):
            bone = minus(b, a)
            long, way = hypot(*bone), unit(bone)
            spot = plus(last, bone)
            for _ in range(6):
                moved = clear(spot, around, axes[2])
                if moved == spot:
                    break
                spot = plus(last, aimed(minus(moved, last), way), long)
            last = found[f"{side}.{digit}.{joint}"] = spot
    return found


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
    around = tuple(shells(points, stance, build))
    for side in SIDES:
        out |= girdle(points, side, chest, build)
        out |= hand(points, side, chest, around, build)
    return Detail(out, INFERRED)


def skeleton(stance, build: Build = FLAT) -> Detail:
    """Every point of the one skeleton: the joints and the fine points."""
    points = solve(stance, build)
    return Detail(points | detail(points, stance, build), INFERRED)
