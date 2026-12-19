"""Figures of different proportions. Nothing here is code."""

from .mannequin import FLAT, Build

BUILDS: dict[str, Build] = {
    "standard": FLAT,
    "tall": Build(
        spine=(102, 176, 60, 94),
        shoulder=80,
        pelvis=104,
        arm=(172, 157, 62),
        leg=(350, 316),
        ankle=60,
        heel=(32, 0, 0),
        toe=(-96, 0, 0),
        temple=(51.3, 34.2),
        trunk=45,
        head=0.9,
        limb=0.85,
    ),
    "broad": Build(
        spine=(108, 194, 50, 104),
        shoulder=104,
        pelvis=126,
        arm=(162, 146, 66),
        leg=(284, 256),
        ankle=62,
        heel=(34, 0, 0),
        toe=(-98, 0, 0),
        temple=(57, 38),
        trunk=63,
        limb=1.25,
    ),
    "child": Build(
        spine=(80, 134, 40, 92),
        shoulder=62,
        pelvis=84,
        arm=(114, 102, 44),
        leg=(204, 184),
        ankle=44,
        heel=(24, 0, 0),
        toe=(-70, 0, 0),
        temple=(57, 38),
        trunk=40,
        limb=0.8,
    ),
}
LABELS: dict[str, str] = {
    "standard": "标准",
    "tall": "高挑",
    "broad": "壮实",
    "child": "孩子",
}
