"""Arms that meet: how far they are apart, and how to clasp them."""

import itertools
from dataclasses import replace
from math import hypot

from .mannequin import FLAT, Build, aim, heading, solve
from .sound import audit, mix, reach

SKIN = 6
ARM = 20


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


def tuck(stance, side, grip=ARM + 2, room=ARM - 4, build: Build = FLAT):
    """Fold one forearm so that its palm lies on the other upper arm.

    The upper arm stays. Of the forearm directions that work, take the one nearest
    the present one. The wrist is straight, so the hand lies across the arm it holds.
    """
    i = ("left", "right").index(side)
    thick = build.limb
    points = solve(stance, build)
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
        found = solve(tried, build)
        palm, clear_of = apart(found, side)
        if abs(palm - grip * thick) > 2 * thick or clear_of < room * thick:
            continue
        if not audit(found, build):
            return tried
    raise ValueError(f"{side} 手放不到对侧上臂")


def retreat(move, stance, side, target, build: Build = FLAT):
    """Make the move. If the arm is too short, stop on the way to the target."""
    shoulder = solve(stance, build)[f"{side}.shoulder"]
    for _ in range(40):
        try:
            return move(target)
        except ValueError:
            target = mix(target, shoulder, 0.03)
    raise ValueError("手臂不够长")


def near(stance, side, target, push=(0, 0, 0), build: Build = FLAT):
    """Aim at the target. If the arm is too short, stop on the way to it."""
    return retreat(
        lambda p: aim(stance, side, p, build, push), stance, side, target, build
    )


def clear(stance, side, step, push, through, build: Build = FLAT):
    """Move the hand along `step` until `through` finds the arm out of the body."""
    for _ in range(40):
        points = solve(stance, build)
        if not through(points):
            return stance
        target = tuple(p + d for p, d in zip(points[f"{side}.hand"], step, strict=True))
        stance = near(stance, side, target, push, build)
    raise ValueError("手臂无法移出身体")
