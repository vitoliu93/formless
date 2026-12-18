"""Left arm path from hanging to the forehead touch. Units: mm. Axes follow rig3d."""

from math import acos, cos, dist, sin, sumprod

from .body3d import ARM, BODY
from .hands3d import (
    FINGERS,
    JOINTS,
    LEFT_BEND,
    LEFT_THUMB_SIDE,
    RIGHT_AIM,
    RIGHT_BEND,
    RIGHT_THUMB_SIDE,
    THUMB_JOINTS,
    axes,
    cross,
    finger,
    step,
    thumb,
    touch,
    unit,
)


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def mirror(p):
    return -p[0], p[1], p[2]


def turn(m, p):
    return tuple(sumprod(row, p) for row in m)


def transpose(m):
    return tuple(zip(*m, strict=True))


def mul(a, b):
    return transpose(tuple(turn(a, column) for column in transpose(b)))


def spin(axis, angle):
    c, s = cos(angle), sin(angle)
    columns = []
    for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        k = sumprod(axis, e) * (1 - c)
        side = cross(axis, e)
        columns.append(
            tuple(c * x + s * y + k * z for x, y, z in zip(e, side, axis, strict=True))
        )
    return transpose(columns)


def path(a, b):
    """Return the shortest turn from a to b as a function of t."""
    m = mul(transpose(a), b)
    angle = acos(max(-1, min(1, (m[0][0] + m[1][1] + m[2][2] - 1) / 2)))
    axis = unit((m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]))
    return lambda t: mul(a, spin(axis, t * angle))


def elbow(shoulder, joint, wrist):
    """Return the upper arm frame, with the hinge as its third axis, and the bend."""
    upper, lower = unit(minus(joint, shoulder)), unit(minus(wrist, joint))
    hinge = unit(cross(upper, lower))
    frame = transpose((upper, cross(hinge, upper), hinge))
    return frame, acos(sumprod(upper, lower))


def palm(local_aim, aim, thumb_side):
    source = axes(local_aim, (0, 1, 0))
    return mul(transpose(axes(aim, thumb_side)), source)


def bend(angle):
    return spin((0, 0, 1), angle)


def build():
    right = [mirror(BODY["right." + k]) for k in ("shoulder", "elbow", "wrist")]
    left = [BODY["left." + k] for k in ("shoulder", "elbow", "wrist")]
    (low, a), (high, b) = elbow(*right), elbow(*left)
    aim = minus(BODY["left.index.tip"], left[2])
    bends = LEFT_BEND | {"index": touch(dist(BODY["left.index.tip"], left[2]))}
    start = palm((1, 0, 0), mirror(RIGHT_AIM), mirror(RIGHT_THUMB_SIDE))
    end = palm(finger("index", bends["index"])[-1], aim, LEFT_THUMB_SIDE)
    hand = path(
        mul(transpose(mul(low, bend(a))), start),
        mul(transpose(mul(high, bend(b))), end),
    )
    return path(low, high), (a, b), hand, bends


UPPER, FLEX, HAND, TOUCH = build()


def arm(t: float, shoulder: tuple) -> dict:
    """Place the left arm at eased time t. The pose moves with the shoulder."""
    if not 0 <= t <= 1:
        raise ValueError("t must be between 0 and 1")
    upper = UPPER(t)
    fore = mul(upper, bend(FLEX[0] + t * (FLEX[1] - FLEX[0])))
    joint = step(shoulder, turn(upper, (1, 0, 0)), ARM[0])
    wrist = step(joint, turn(fore, (1, 0, 0)), ARM[1])
    hand = mul(fore, HAND(t))
    chains = {"thumb": (THUMB_JOINTS, thumb())}
    for name in FINGERS:
        pair = zip(RIGHT_BEND[name], TOUCH[name], strict=True)
        chains[name] = JOINTS, finger(name, [a + t * (b - a) for a, b in pair])
    points = {"left.elbow": joint, "left.wrist": wrist}
    for name, (joints, chain) in chains.items():
        for key, p in zip(joints, chain, strict=True):
            points[f"left.{name}.{key}"] = tuple(
                a + b for a, b in zip(wrist, turn(hand, p), strict=True)
            )
    return points
