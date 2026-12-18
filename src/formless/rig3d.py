"""One fixed study in mm. +X is the subject's left, +Y up, +Z forward."""

import itertools
from math import sqrt
from types import MappingProxyType

HEAD = (0, 1600, 15)
RADII = (80, 115, 100)


def forehead(x, y):
    return (
        x,
        y,
        HEAD[2]
        + RADII[2] * sqrt(1 - (x / RADII[0]) ** 2 - ((y - HEAD[1]) / RADII[1]) ** 2),
    )


POSE = MappingProxyType(
    {
        "head": HEAD,
        "forehead": forehead(32, 1645),
        "neck": (0, 1465, -12),
        "chest": (0, 1320, 0),
        "waist": (0, 1100, -12),
        "pelvis": (0, 935, 0),
        "left.shoulder": (182, 1410, 0),
        "left.elbow": (385, 1465, 220),
        "left.wrist": (174, 1610, 166),
        "left.index": forehead(32, 1645),
        "right.shoulder": (-182, 1400, 0),
        "right.elbow": (-225, 1103, -45),
        "right.wrist": (-243, 858, 50),
        "right.index": (-228, 708, 80),
        "left.hip": (98, 935, 0),
        "left.knee": (148, 496, 30),
        "left.ankle": (175, 65, -20),
        "right.hip": (-98, 935, 0),
        "right.knee": (-120, 495, 47),
        "right.ankle": (-142, 65, -9),
        "left.heel": (175, 0, -70),
        "left.toe": (223, 0, 166),
        "right.heel": (-142, 0, -59),
        "right.toe": (-190, 0, 177),
    }
)

CHAINS = (
    ("head", "neck", "chest", "waist", "pelvis"),
    *(
        tuple(side + "." + name for name in chain.split())
        for side in ("left", "right")
        for chain in ("shoulder elbow wrist index", "hip knee ankle heel toe ankle")
    ),
    ("left.shoulder", "neck", "right.shoulder"),
    ("left.hip", "pelvis", "right.hip"),
)
BONES = tuple((a, b) for chain in CHAINS for a, b in itertools.pairwise(chain))
