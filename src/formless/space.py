"""The six stances as figures in space: feet turned, arms in front of the body."""

import itertools
from dataclasses import replace
from math import cos, hypot, radians, sin, sqrt

from .mannequin import FLAT, Depth, aim, heading, lay, solve, spin
from .sound import audit, gap, mix, reach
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
HEADS = {"waiting": 70, "looking": 85, "wind": 75, "quiet": 60, "hope": 70, "late": 65}
"""Where each turned figure looks: 90 is picture left, 0 is at the viewer."""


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


def rest(stance, side, palm, normal, push=(0, 0, 0)):
    """Lay the hand flat on a surface. If the arm is too short, stop on the way."""
    shoulder = solve(stance)[f"{side}.shoulder"]
    for _ in range(40):
        try:
            return lay(stance, side, palm, normal, push=push)
        except ValueError:
            palm = mix(palm, shoulder, 0.03)
    raise ValueError(f"{side} 手够不到目标")


def apart(points, side):
    """How far the palm and the forearm of one arm are from the other arm."""
    other = "right" if side == "left" else "left"
    upper = (points[f"{other}.shoulder"], points[f"{other}.elbow"])
    fore = (points[f"{other}.elbow"], points[f"{other}.wrist"])
    palm = mix(points[f"{side}.wrist"], points[f"{side}.hand"], 0.5)
    mine = [
        mix(points[f"{side}.elbow"], points[f"{side}.wrist"], i / 8) for i in range(9)
    ]
    return reach(palm, *upper), min(reach(q, *fore) for q in mine)


def tuck(stance, side, grip=ARM + 2, room=ARM - 4):
    """Fold one forearm so that its palm lies on the other upper arm.

    The upper arm stays. Of the forearm directions that work, take the one nearest
    the present one. The wrist is straight, so the hand lies across the arm it holds.
    """
    i = ("left", "right").index(side)
    points = solve(stance)
    now = tuple(
        w - e
        for w, e in zip(points[f"{side}.wrist"], points[f"{side}.elbow"], strict=True)
    )
    limb, lean = heading((0, 0, 0), now)
    turns = sorted(
        itertools.product(range(-64, 65, 4), range(-64, 65, 4)),
        key=lambda pair: hypot(*pair),
    )
    for da, dt in turns:
        if abs(lean + dt) > 88:
            continue
        arms, leans = list(stance.arms), list(stance.depth.arms)
        arms[i] = (arms[i][0], limb + da, limb + da)
        leans[i] = (leans[i][0], lean + dt, lean + dt)
        tried = replace(
            stance, arms=tuple(arms), depth=replace(stance.depth, arms=tuple(leans))
        )
        found = solve(tried)
        palm, clear_of = apart(found, side)
        if abs(palm - grip) <= 2 and clear_of >= room and not audit(found):
            return tried
    raise ValueError(f"{side} 手放不到对侧上臂")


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


def free(stance, side, step, limit=40):
    """Move a hand along `step` until its forearm no longer passes through the body."""
    label = {"left": "左", "right": "右"}[side]
    for _ in range(limit):
        points = solve(stance)
        if not any(
            found.startswith(label) and "穿过" in found for found in audit(points)
        ):
            return stance
        target = tuple(p + d for p, d in zip(points[f"{side}.hand"], step, strict=True))
        stance = near(stance, side, target, tuple(3 * d for d in step))
    raise ValueError(f"{side} 手臂无法移出身体")


def off(points, name, shift):
    return tuple(p + d for p, d in zip(points[name], shift, strict=True))


def profile(name, stance, twist=12, view=35):
    """Read the flat drawing as a side view, then turn the figure toward the viewer.

    The flat stance already bends its knees and leans its spine toward picture left.
    So the picture plane is the figure's own fore-and-aft plane: front is -X, the
    `right` side is +Z. The pelvis and the shoulders go across it. `twist` leaves the
    shoulders a little open to the viewer.
    """
    face = HEADS[name] + view
    stance = replace(stance, depth=Depth(turn=(90, 90 - twist), head=face))
    points = solve(stance)
    grip = ARM + SKIN
    if name == "wind":
        reach = hypot(*FLAT.temple) + SKIN
        x, z = -0.80 * reach, -0.48 * reach
        c, s = cos(radians(face - 90)), sin(radians(face - 90))
        out = (x * c - z * s, 0.36 * reach, x * s + z * c)
        stance = rest(stance, "left", off(points, "head", out), out, (-40, 0, -40))
    elif name == "quiet":
        x, y, _ = points["left.hand"]
        stance = near(stance, "left", (x, y, -12), (-20, 0, -60))
        stance = free(stance, "left", (-6, 0, 0))
        wrist = off(solve(stance), "left.wrist", (-grip, 0, 14))
        stance = rest(stance, "right", wrist, (-grip, 0, 14), (-20, 0, 60))
    elif name == "looking":
        x, y, _ = points["right.hand"]
        stance = near(stance, "right", (x, y, 12), (30, 0, 60))
        stance = free(stance, "right", (6, 0, 0))
        wrist = off(solve(stance), "right.wrist", (grip, 0, -14))
        stance = rest(stance, "left", wrist, (grip, 0, -14), (30, 0, -60))
    elif name == "late":
        hold = mix(points["left.shoulder"], points["left.elbow"], 0.75)
        target = (hold[0] - grip, hold[1], hold[2] + 10)
        stance = rest(stance, "right", target, (-1, 0, 0), (-80, -20, 30))
        hold = mix(points["right.shoulder"], points["right.elbow"], 0.7)
        target = (hold[0] - 2 * grip, hold[1], hold[2] - 10)
        stance = rest(stance, "left", target, (-1, 0, 0), (-120, -20, -30))
        stance = tuck(tuck(stance, "right"), "left")
    back = name == "looking"
    for side, out in (("left", -3), ("right", 3)):
        stance = free(stance, side, (4 if back else -6, 0, out))
    return spin(stance, -view)


TURNED = {name: profile(name, stance) for name, stance in (STANCES | WAITING).items()}
SPACE = {name: settle(name, stance) for name, stance in (STANCES | WAITING).items()}

if __name__ == "__main__":
    from .sound import margin

    for name, stance in (SPACE | {k + " 斜侧": s for k, s in TURNED.items()}).items():
        points = solve(stance)
        hands = {
            side: round(gap(points, points[f"{side}.hand"])[0])
            for side in ("left", "right")
        }
        print(name, audit(points), round(margin(points)), hands)
