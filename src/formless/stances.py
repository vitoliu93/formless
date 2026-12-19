"""Angles in degrees: limbs start downward, spine upward, positive moves right."""

from dataclasses import dataclass

from .mannequin import FLAT, Build, Depth, solve
from .pose import Pose, Side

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
    depth: Depth | None = None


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


def build(s: Stance, sizes: Build = FLAT) -> Pose:
    """The front view of the figure in space. Nothing is lost while it has no depth."""
    points = solve(s, sizes)

    def flat(name):
        x, y, _ = points[name]
        return x, GROUND - y

    sides = [
        Side(*(flat(f"{side}.{f}") for f in Side.__dataclass_fields__))
        for side in ("left", "right")
    ]
    return Pose(
        (1000, 1460),
        *map(flat, ("head", "neck", "waist")),
        *sides,
        "both",
        s.lead,
        s.pitch,
    )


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
