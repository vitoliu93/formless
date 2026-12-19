"""Figures of different proportions. Nothing here is code."""

from .mannequin import FLAT, Build

BUILDS: dict[str, Build] = {
    "standard": FLAT,
    "tall": Build(
        spine=(102, 176, 60, 94),
        shoulder=74,
        pelvis=96,
        arm=(172, 157, 62),
        leg=(350, 316),
        ankle=60,
        heel=(32, 0, 0),
        toe=(-96, 0, 0),
        temple=(49.02, 32.68),
        trunk=42,
        head=0.86,
        limb=0.78,
    ),
    "broad": Build(
        spine=(108, 196, 48, 104),
        shoulder=110,
        pelvis=132,
        arm=(162, 146, 66),
        leg=(276, 250),
        ankle=62,
        heel=(34, 0, 0),
        toe=(-98, 0, 0),
        temple=(57, 38),
        trunk=66,
        limb=1.35,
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
