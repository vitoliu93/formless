"""The six stances as figures in space: feet turned, arms in front of the body."""

from dataclasses import replace
from math import cos, hypot, radians, sin, sqrt

from .mannequin import FLAT, Depth, aim, solve, spin
from .sound import audit, gap, mix
from .stances import STANCES, WAITING

SKIN = 6
ARM = 20
LEGS = ((7, -7), (7, -7))
FEET = (40, 40)
SPINES = {
    "waiting": (0, 2, 4, 6),
    "looking": (2, 2, 0, -4),
    "wind": (4, 2, 2, 4),
    "quiet": (0, 2, 6, 10),
    "hope": (2, 2, 2, 0),
    "late": (0, 4, 14, 24),
}


def brow(points, pitch, inward=0.72):
    """A point on the forehead, on the picture-left side, toward the viewer."""
    a = radians(pitch)
    out, up = FLAT.temple
    x = inward * (-out * cos(a) + up * sin(a))
    y = inward * (out * sin(a) + up * cos(a))
    z = sqrt((hypot(out, up) + SKIN) ** 2 - x * x - y * y)
    hx, hy, hz = points["head"]
    return hx + x, hy + y, hz + z


def front(points, a, b, t, lift=ARM + SKIN):
    """A point in front of the bone from a to b."""
    x, y, z = mix(points[a], points[b], t)
    return x, y, z + lift


def near(stance, side, target, push=(0, 0, 0)):
    """Aim at the target. If the arm is too short, stop on the way to it."""
    shoulder = solve(stance)[f"{side}.shoulder"]
    for _ in range(40):
        try:
            return aim(stance, side, target, push=push)
        except ValueError:
            target = mix(target, shoulder, 0.03)
    raise ValueError(f"{side} 手够不到目标")


def clear(stance, side, step=6, limit=40):
    """Bring a forearm that passes through the body out to the viewer's side."""
    label = {"left": "左", "right": "右"}[side]
    for _ in range(limit):
        points = solve(stance)
        if not any(
            found.startswith(label) and "穿过" in found for found in audit(points)
        ):
            return stance
        x, y, z = points[f"{side}.hand"]
        stance = near(stance, side, (x, y, z + step), (0, 0, 4 * step))
    raise ValueError(f"{side} 手臂无法移出身体")


def settle(name, stance):
    stance = replace(stance, depth=Depth(legs=LEGS, spine=SPINES[name], feet=FEET))
    points = solve(stance)
    if name == "wind":
        stance = near(stance, "left", brow(points, stance.pitch), (0, 0, 60))
    elif name == "quiet":
        stance = near(stance, "left", front(points, "left.wrist", "left.hand", 1, 30))
        target = front(solve(stance), "left.wrist", "left.hand", 0, ARM)
        stance = near(stance, "right", target, (0, 0, 60))
    elif name == "late":
        stance = aim(
            stance,
            "right",
            front(points, "left.shoulder", "left.elbow", 0.8),
            push=(0, 0, 80),
        )
        target = front(solve(stance), "right.shoulder", "right.elbow", 0.7, 2 * ARM)
        stance = near(stance, "left", target, (0, 0, 120))
    for side in ("left", "right"):
        stance = clear(stance, side)
    return stance


def profile(stance, twist=12, view=35):
    """Read the flat drawing as a side view, then turn the figure toward the viewer.

    The flat stance already bends its knees and leans its spine toward picture left.
    So the picture plane is the figure's own fore-and-aft plane. The pelvis and the
    shoulders go across it. `twist` leaves the shoulders a little open to the viewer.
    """
    stance = replace(stance, depth=Depth(turn=(90, 90 - twist)))
    points = solve(stance)
    reach = hypot(*FLAT.temple) + SKIN
    hx, hy, hz = points["head"]
    eyes = (hx - 0.80 * reach, hy + 0.36 * reach, hz - 0.48 * reach)
    stance = near(stance, "left", eyes, (-40, 0, -40))
    for side in ("left", "right"):
        stance = clear(stance, side)
    return spin(stance, -view)


TURNED = {"wind": profile(STANCES["wind"])}
SPACE = {name: settle(name, stance) for name, stance in (STANCES | WAITING).items()}

if __name__ == "__main__":
    from .sound import margin

    for name, stance in (SPACE | {"wind 斜侧": TURNED["wind"]}).items():
        points = solve(stance)
        hands = {
            side: round(gap(points, points[f"{side}.hand"])[0])
            for side in ("left", "right")
        }
        print(name, audit(points), round(margin(points)), hands)
