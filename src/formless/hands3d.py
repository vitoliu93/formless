"""Two fixed hands in mm for the forehead touch. Axes follow rig3d."""

from itertools import pairwise
from math import cos, dist, hypot, radians, sin, sumprod

from formless.rig3d import POSE

JOINTS = ("mcp", "pip", "dip", "tip")
THUMB_JOINTS = ("cmc", "mcp", "ip", "tip")

# Local axes: wrist to fingers, toward the thumb, out of the palm.
# Each finger: knuckle position, sideways spread in degrees, phalanx lengths.
FINGERS = {
    "index": ((88, 22, 0), 4, (42, 25, 19)),
    "middle": ((87, 1, -2), 0, (46, 29, 20)),
    "ring": ((81, -18, 0), -4, (42, 27, 20)),
    "little": ((73, -35, 4), -9, (33, 20, 17)),
}
THUMB = (
    ((22, 21, 7), 1),
    ((0.72, 0.60, 0.35), 44),
    ((0.86, 0.40, 0.31), 32),
    ((0.94, 0.22, 0.26), 25),
)

# Bend at each joint in degrees. The left index row is a ratio; touch() scales it.
LEFT_BEND = {
    "index": (20, 30, 15),
    "middle": (6, 16, 8),
    "ring": (10, 20, 10),
    "little": (12, 22, 12),
}
RIGHT_BEND = {
    "index": (12, 22, 10),
    "middle": (17, 27, 13),
    "ring": (21, 31, 15),
    "little": (24, 33, 16),
}
LEFT_THUMB_SIDE = (0, 0.87, -0.5)
RIGHT_AIM = (15, -150, 30)
RIGHT_THUMB_SIDE = (0.45, 0, 1)


def unit(v):
    size = hypot(*v)
    return tuple(a / size for a in v)


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def step(start, direction, length):
    return tuple(a + length * b for a, b in zip(start, unit(direction), strict=True))


def finger(name, bends):
    knuckle, spread, lengths = FINGERS[name]
    points, angle, side = [knuckle], 0, radians(spread)
    for bend, length in zip(bends, lengths, strict=True):
        angle += radians(bend)
        direction = (cos(angle) * cos(side), cos(angle) * sin(side), sin(angle))
        points.append(step(points[-1], direction, length))
    return points


def thumb():
    points = [THUMB[0][0]]
    for direction, length in THUMB[1:]:
        points.append(step(points[-1], direction, length))
    return points


def touch(reach):
    low, high = 0, 2
    for _ in range(60):
        scale = (low + high) / 2
        bends = tuple(scale * bend for bend in LEFT_BEND["index"])
        if hypot(*finger("index", bends)[-1]) > reach:
            low = scale
        else:
            high = scale
    return bends


def axes(aim, side):
    first = unit(aim)
    along = sumprod(first, side)
    second = unit(tuple(b - along * a for a, b in zip(first, side, strict=True)))
    return first, second, cross(first, second)


def place(side, bends, local_aim, aim, thumb_side):
    wrist = POSE[side + ".wrist"]
    source = axes(local_aim, (0, 1, 0))
    one, two, three = axes(aim, thumb_side)
    if side == "right":
        three = tuple(-a for a in three)
    chains = {"thumb": (THUMB_JOINTS, thumb())}
    chains |= {name: (JOINTS, finger(name, bends[name])) for name in FINGERS}
    points, bones = {}, []
    for name, (joints, chain) in chains.items():
        names = [f"{side}.{name}.{joint}" for joint in joints]
        for key, point in zip(names, chain, strict=True):
            parts = [sumprod(axis, point) for axis in source]
            points[key] = tuple(
                origin + sumprod(parts, row)
                for origin, row in zip(wrist, zip(one, two, three), strict=True)
            )
        bones += pairwise([side + ".wrist", *names])
    return points, bones


def hands():
    target, wrist = POSE["forehead"], POSE["left.wrist"]
    bends = LEFT_BEND | {"index": touch(dist(target, wrist))}
    aim = tuple(a - b for a, b in zip(target, wrist, strict=True))
    tip = finger("index", bends["index"])[-1]
    points, bones = place("left", bends, tip, aim, LEFT_THUMB_SIDE)
    points["left.index.tip"] = target
    right, right_bones = place(
        "right", RIGHT_BEND, (1, 0, 0), RIGHT_AIM, RIGHT_THUMB_SIDE
    )
    return points | right, bones + right_bones
