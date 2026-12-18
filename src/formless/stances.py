"""Angles in degrees: limbs start downward, spine upward, positive moves right."""

from dataclasses import dataclass
from math import cos, radians, sin, sqrt

from .pose import Pose, Side, between

GROUND = 1319


@dataclass(frozen=True)
class Stance:
    hip_x: float
    legs: tuple[tuple[float, float], tuple[float, float]]
    spine: tuple[float, float, float, float]
    shoulders: float
    pitch: float
    arms: tuple[tuple[float, float, float], tuple[float, float, float]]
    lead: str | None
    breeze: float | None = None


STANCES = {
    "waiting": Stance(
        520,
        ((-6, 2), (-2, 6)),
        (6, -3, -18, -18),
        3,
        -14,
        ((-11, 5, 6), (13, -4, -14)),
        None,
    ),
    "looking": Stance(
        571,
        ((-16, -6), (2, 19)),
        (-16, -15, -10, 6),
        -6,
        25,
        ((45, 61, 63), (58, -3, -37)),
        "left",
    ),
    "wind": Stance(
        586,
        ((-34, 5), (13, 25)),
        (-5, -28, -23, -21),
        15,
        -18,
        ((-90, 139, 150), (54, 41, 32)),
        "right",
    ),
}


def move(origin, length, angle, up=False):
    a = radians(angle)
    return origin[0] + length * sin(a), origin[1] + (-1 if up else 1) * length * cos(a)


def build(s: Stance) -> Pose:
    heights = [
        GROUND - 60 - 318 * cos(radians(a)) - 286 * cos(radians(b)) for a, b in s.legs
    ]
    if abs(heights[0] - heights[1]) > 114:
        raise ValueError("Hip height difference exceeds pelvis width")
    dx = sqrt(114**2 - (heights[0] - heights[1]) ** 2) / 2
    hips = [(s.hip_x - dx, heights[0]), (s.hip_x + dx, heights[1])]
    waist = move(between(*hips), 108, s.spine[0], True)
    chest = move(waist, 188, s.spine[1], True)
    neck = move(chest, 57, s.spine[2], True)
    head = move(neck, 105, s.spine[3], True)
    sides = []
    for i, hip in enumerate(hips):
        shoulder = move(chest, (-84, 84)[i], 90 - s.shoulders)
        a, b, c = s.arms[i]
        elbow = move(shoulder, 160, a)
        wrist = move(elbow, 145, b)
        hand = move(wrist, 62, c)
        knee = move(hip, 318, s.legs[i][0])
        ankle = move(knee, 286, s.legs[i][1])
        heel = (ankle[0] + 32, GROUND)
        toe = (ankle[0] - 94, GROUND)
        sides.append(Side(shoulder, elbow, wrist, hand, hip, knee, ankle, heel, toe))
    return Pose((1000, 1460), head, neck, waist, *sides, "both", s.lead, s.pitch)


WAITING = {
    "quiet": Stance(
        520,
        ((-13, 11), (-4, 4)),
        (9, -5, -12, -12),
        6,
        -6,
        ((-13, -4, 20), (-12, -53, -60)),
        "right",
        0.18,
    ),
    "hope": Stance(
        562,
        ((-17, -6), (1, 19)),
        (-14, -13, -19, -17),
        -6,
        10,
        ((-4, 5, 2), (-62, -142, -169)),
        "left",
        0.18,
    ),
    "late": Stance(
        546,
        ((-10, 5), (-13, 15)),
        (5, -12, -29, -33),
        9,
        -32,
        ((-10, 106, 111), (2, -99, -101)),
        "left",
        0.18,
    ),
}
