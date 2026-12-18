"""New figures, each written as an intent. Nothing here is code."""

from .intent import Hand, Intent
from .stances import Stance

POSES: dict[str, Intent] = {
    "akimbo": Intent(
        Stance(
            520,
            ((-16, 6), (3, 3)),
            (5, -3, -6, -4),
            6,
            4,
            ((0, -10, -10), (0, -10, -10)),
            None,
        ),
        left=Hand("hip"),
        right=Hand("hip"),
        look=40,
        view=50,
    ),
    "chin": Intent(
        Stance(
            530,
            ((-12, 4), (2, 4)),
            (4, -2, -14, -32),
            8,
            0,
            ((0, -40, -40), (0, -40, -40)),
            None,
        ),
        left=Hand("cheek"),
        right=Hand("elbow"),
        look=50,
        view=45,
        twist=20,
    ),
    "wave": Intent(
        Stance(
            520,
            ((-9, 0), (2, 8)),
            (2, 4, 8, 12),
            -6,
            20,
            ((-128, 174, 170), (6, -4, -6)),
            None,
        ),
        look=55,
        view=45,
    ),
    "laces": Intent(
        Stance(
            640,
            ((-106, 16), (-66, 78)),
            (-65, -75, -80, -55),
            0,
            -32,
            ((-30, -40, -40), (-30, -40, -40)),
            None,
        ),
        left=Hand("foot", "left"),
        right=Hand("foot", "left"),
        look=70,
        twist=0,
    ),
}
LABELS: dict[str, str] = {
    "akimbo": "叉腰",
    "chin": "托腮",
    "wave": "挥手",
    "laces": "系鞋带",
}
