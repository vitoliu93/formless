"""Movements, each written as keyed intents. Nothing here is code."""

from dataclasses import replace

from .intent import Hand, Intent
from .motion import Key
from .stances import Stance

HANG = Intent(
    Stance(
        520,
        ((-7, 1), (-1, 5)),
        (3, -2, -8, -10),
        2,
        -4,
        ((-6, -2, -2), (6, -4, -8)),
        None,
        0.16,
    ),
    look=62,
)
BROW = replace(
    HANG,
    body=replace(
        HANG.body,
        spine=(1, -5, -12, -8),
        pitch=2,
        arms=((-90, 139, 150), (6, -4, -8)),
    ),
    left=Hand("brow"),
    look=72,
)
CROSSED = replace(
    HANG,
    body=replace(HANG.body, spine=(4, -4, -12, -14), pitch=-8),
    left=Hand("upper_arm"),
    right=Hand("upper_arm"),
)
GATHER = replace(
    HANG,
    body=replace(
        HANG.body,
        legs=((3, 8), (3, 8)),
        arms=((-8, -14, -14), (8, 0, -4)),
    ),
)
AHEAD = replace(
    GATHER,
    body=replace(
        GATHER.body,
        legs=((-14, 2), (3, 8)),
        spine=(0, -4, -10, -10),
        arms=((20, 8, 4), (-24, -36, -36)),
    ),
)
CLOSE = replace(
    AHEAD,
    body=replace(
        AHEAD.body,
        legs=((-14, 2), (-3, 4)),
        spine=(-4, -8, -14, -12),
        arms=((-8, -14, -14), (8, 0, -4)),
    ),
)
SET_OUT = Intent(
    Stance(
        710,
        ((-5.23, 7.84), (-5.23, 7.84)),
        (0, -3, -8, -10),
        0,
        -2,
        ((-4, -10, -10), (-4, -10, -10)),
        None,
        0.16,
    ),
    look=84,
    view=0,
)
STEP_LEFT = replace(
    SET_OUT,
    body=replace(
        SET_OUT.body,
        hip_x=650,
        legs=((-15.63, 7.17), (-3.06, 17.71)),
        spine=(-2, -5, -10, -10),
        arms=((20, 8, 4), (-24, -36, -36)),
    ),
)
STEP_RIGHT = replace(
    STEP_LEFT,
    body=replace(
        STEP_LEFT.body,
        hip_x=530,
        legs=((-3.06, 17.71), (-15.63, 7.17)),
        arms=((-24, -36, -36), (20, 8, 4)),
    ),
)
STEP_LEFT_2 = replace(STEP_LEFT, body=replace(STEP_LEFT.body, hip_x=410))
ARRIVED = replace(SET_OUT, body=replace(SET_OUT.body, hip_x=350))
STROLL_0 = replace(SET_OUT, look=49, view=35)
STROLL_1 = replace(STEP_LEFT, look=49, view=35)
STROLL_2 = replace(STEP_RIGHT, look=49, view=35)
STROLL_3 = replace(STEP_LEFT_2, look=49, view=35)
STROLL_4 = replace(ARRIVED, look=49, view=35)
HAIL = replace(
    HANG,
    body=replace(HANG.body, arms=((-6, -2, -2), (0, 180, 180)), pitch=4),
    look=40,
    spread=(0, (95, 25, 25)),
    tilt=8,
)
HAIL_IN = replace(HAIL, spread=(0, (95, -15, -15)), tilt=12)
MULL = replace(
    HANG,
    body=replace(
        HANG.body,
        spine=(4, -2, -14, -28),
        pitch=-4,
        arms=((0, -40, -40), (0, -40, -40)),
    ),
    left=Hand("cheek"),
    right=Hand("elbow"),
)
MULL_LOW = replace(
    MULL, body=replace(MULL.body, spine=(4, -3, -16, -32), pitch=-12), look=56
)

MOVES: dict[str, tuple[Key, ...]] = {
    "touch": (Key(HANG, 0, 0.2), Key(BROW, 1.8, 0.8), Key(HANG, 4.2, 0.2)),
    "fold": (Key(HANG, 0, 0.2), Key(CROSSED, 1.8, 0.8)),
    "stride": (
        Key(GATHER, 0, 0.2),
        Key(AHEAD, 1.8, 0.1, "left"),
        Key(CLOSE, 3.5, 0.4, "right"),
    ),
    "walk": (
        Key(SET_OUT, 0, 0.2),
        Key(STEP_LEFT, 1.3, 0, "left"),
        Key(STEP_RIGHT, 2.4, 0, "right"),
        Key(STEP_LEFT_2, 3.5, 0, "left"),
        Key(ARRIVED, 4.6, 0.4, "right"),
    ),
    "stroll": (
        Key(STROLL_0, 0, 0.2),
        Key(STROLL_1, 1.3, 0, "left"),
        Key(STROLL_2, 2.4, 0, "right"),
        Key(STROLL_3, 3.5, 0, "left"),
        Key(STROLL_4, 4.6, 0.4, "right"),
    ),
    "hail": (
        Key(HANG, 0, 0.2),
        Key(HAIL, 2.2),
        Key(HAIL_IN, 2.7),
        Key(HAIL, 3.2),
        Key(HAIL_IN, 3.7),
        Key(HANG, 5.7, 0.2),
    ),
    "mull": (
        Key(HANG, 0, 0.2),
        Key(MULL, 1.8, 0.4),
        Key(MULL_LOW, 3.0, 0.5),
        Key(MULL, 4.3, 0.2),
    ),
}
LABELS: dict[str, str] = {
    "touch": "抬手触额",
    "fold": "抱起双臂",
    "stride": "迈步",
    "walk": "向前走",
    "stroll": "斜向走",
    "hail": "侧举招手",
    "mull": "托腮沉思",
}
