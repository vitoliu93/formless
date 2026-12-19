"""Input constraints for the front-facing, two-foot standing study."""

import itertools
import json
from dataclasses import fields, replace
from math import (
    atan2,
    cos,
    degrees,
    dist,
    hypot,
    isfinite,
    pi,
    radians,
    remainder,
    sin,
    sqrt,
)
from pathlib import Path

from .intent import NECK, TILT
from .mannequin import FLAT, Build, Depth, aim, lay, solve
from .pose import Pose, Side
from .sound import audit, bend, cross
from .stances import GROUND, Stance

GRIP = 22
PALM = 6


def load_stance(path: Path) -> Stance:
    data = json.loads(path.read_text())
    expected = {f.name for f in fields(Stance)}
    if (
        not isinstance(data, dict)
        or set(data) - expected
        or expected - {"breeze", "depth"} - set(data)
    ):
        raise ValueError("需要单个 *-stance.json 参数文件，而非关节点或笔迹")
    for name, width in (("arms", 3), ("legs", 2)):
        rows = data[name]
        if (
            not isinstance(rows, list)
            or len(rows) != 2
            or any(not isinstance(row, list) or len(row) != width for row in rows)
        ):
            raise ValueError(f"{name} 需要左右两组，每组 {width} 个角度")
        data[name] = tuple(tuple(row) for row in rows)
    if not isinstance(data["spine"], list) or len(data["spine"]) != 4:
        raise ValueError("spine 需要四个角度")
    data["spine"] = tuple(data["spine"])
    if data.get("depth") is not None:
        lean = data["depth"]
        data["depth"] = Depth(
            tuple(map(tuple, lean["legs"])),
            tuple(lean["spine"]),
            tuple(map(tuple, lean["arms"])),
            tuple(lean["feet"]),
            tuple(lean["turn"]),
            lean.get("head", 90),
            lean.get("tilt", 0),
        )
    return Stance(**data)


def front(s: Stance, build: Build = FLAT) -> Pose:
    """The front view of a figure of any build."""
    flat = {k: (x, GROUND - y) for k, (x, y, _) in solve(s, build).items()}
    sides = [
        Side(*(flat[f"{side}.{f}"] for f in Side.__dataclass_fields__))
        for side in ("left", "right")
    ]
    spots = (flat[k] for k in ("head", "neck", "waist"))
    return Pose((1000, 1460), *spots, *sides, "both", s.lead, s.pitch)


def checked_pose(s: Stance, build: Build = FLAT) -> Pose:
    def check(name, x, lo, hi):
        if type(x) not in (int, float) or not lo <= x <= hi or not isfinite(x):
            raise ValueError(f"{name} 需要 {lo} 至 {hi} 之间的数值")

    check("hip_x", s.hip_x, 0, 1000)
    check("pitch", s.pitch, -60, 60)
    check("shoulders", s.shoulders, -45, 45)
    if s.breeze is not None:
        check("breeze", s.breeze, 0, 1)
    if s.lead not in ("left", "right", None):
        raise ValueError("lead 只能是 left、right 或 null")
    for angle in s.spine:
        check("spine", angle, -180 if s.depth else -60, 180 if s.depth else 60)
    for name, (a, b), (upper, fore, hand) in zip(
        ("left", "right"), s.legs, s.arms, strict=True
    ):
        for angle in (upper, fore, hand):
            check(f"{name} 手臂", angle, -180, 180)
        if s.depth:
            continue
        check(f"{name} 大腿", a, -60, 60)
        check(f"{name} 小腿", b, -60, 60)
        check(f"{name} 膝关节", b - a, -5, 90)
        check(f"{name} 肘关节", abs(remainder(fore - upper, 360)), 0, 155)
        check(f"{name} 腕关节", abs(remainder(hand - fore, 360)), 0, 80)
    p = front(s, build)
    if s.depth:
        if abs(s.depth.head - s.depth.turn[1]) > NECK:
            raise ValueError(f"头相对肩的转动超过 {NECK}°")
        check("tilt", s.depth.tilt, -TILT, TILT)
        points = solve(s, build)
        if found := audit(points, build) + cross(points, build):
            raise ValueError("、".join(found))
    elif p.right.knee[0] <= p.left.knee[0] or p.right.ankle[0] <= p.left.ankle[0]:
        raise ValueError("当前站姿不支持双腿交叉")
    elif not p.projection()[1]:
        raise ValueError("重心投影超出双脚支撑范围")
    if not 100 <= p.head[0] <= 900 or p.head[1] < 100:
        raise ValueError("头部超出画布")
    for side in (p.left, p.right):
        for x, y in vars(side).values():
            if not (0 <= x < 1000 and 0 <= y < 1460):
                raise ValueError("关节或脚掌超出画布")
    return p


def touch(s: Stance, side: str, target: str, build: Build = FLAT) -> Stance:
    """Move one hand to a contact point in space, then check the whole figure."""
    points = solve(s, build)
    grip = GRIP * build.limb
    shoulder = points[f"{side}.shoulder"]
    other = "right" if side == "left" else "left"
    if target == "temple":
        h = radians(s.depth.head)
        face, across = (-sin(h), 0, cos(h)), (cos(h), 0, sin(h))
        head = points["head"]
        if sum((a - b) * c for a, b, c in zip(shoulder, head, across, strict=True)) < 0:
            across = tuple(-c for c in across)
        aim_at = [0.7 * f + 0.55 * c for f, c in zip(face, across, strict=True)]
        aim_at[1] = 0.4
        reach = (hypot(*build.temple) + PALM * build.limb) / hypot(*aim_at)
        places = [
            (tuple(o + reach * d for o, d in zip(head, aim_at, strict=True)), aim_at)
        ]
    elif target in ("wrist", "elbow"):
        joint = points[f"{other}.{target}"]
        start = points[f"{other}.{'elbow' if target == 'wrist' else 'shoulder'}"]
        axis = tuple(
            (j - a) / dist(start, joint) for a, j in zip(start, joint, strict=True)
        )
        toward = tuple(a - j for j, a in zip(joint, shoulder, strict=True))
        places = []
        for k in range(12):
            spoke = [cos(k * pi / 6), sin(k * pi / 6) * 0.8, sin(k * pi / 6) * 0.6]
            spoke[2] += 0.5 * cos(k * pi / 6)
            along = sum(c * a for c, a in zip(spoke, axis, strict=True))
            n = [c - along * a for c, a in zip(spoke, axis, strict=True)]
            size = hypot(*n)
            if size > 0.2 and sum(c * d for c, d in zip(n, toward, strict=True)) > 0:
                n = tuple(c / size for c in n)
                places.append(
                    (tuple(j + grip * c for j, c in zip(joint, n, strict=True)), n)
                )
    else:
        raise ValueError("未知接触点")
    old, found, reason = points[f"{side}.elbow"], [], None
    pushes = list(itertools.product((0, -90, 90), (0, -60), (0, -90, 90)))
    for (goal, normal), push in itertools.product(places, pushes):
        try:
            solved = lay(s, side, goal, normal, build, push)
            checked_pose(solved, build)
        except ValueError as error:
            reason = reason or error
            continue
        arm = [solve(solved, build)[f"{side}.{k}"] for k in ("elbow", "wrist", "hand")]
        found.append((dist(arm[0], old) + 2 * bend(*arm), solved))
    if not found and target != "temple":
        # No flat rest works. Touch the joint with the fingertips instead.
        size = dist(shoulder, joint)
        tip = tuple(
            j + (grip + 4 * build.limb) * c / size
            for j, c in zip(joint, toward, strict=True)
        )
        for push in pushes:
            try:
                solved = aim(s, side, tip, build, push)
                checked_pose(solved, build)
            except ValueError:
                continue
            found.append((dist(solve(solved, build)[f"{side}.elbow"], old), solved))
    if not found:
        raise ValueError(f"接触点够不到或会穿过身体：{reason}")
    return min(found, key=lambda pair: pair[0])[1]


def solve_contact(s: Stance, side: str, target: str, build: Build = FLAT) -> Stance:
    """Solve two circles at the elbow. Keep hand direction and the closest bend."""
    if s.depth:
        return touch(s, side, target, build)
    p = checked_pose(s, build)
    arm = p.side(side)
    other = p.right if side == "left" else p.left
    if target == "temple":
        a = radians(s.pitch)
        out, up = build.temple
        x = p.head[0] - out * cos(a) + up * sin(a)
        y = p.head[1] - out * sin(a) - up * cos(a)
    elif target in ("wrist", "elbow"):
        x, y = getattr(other, target)
    else:
        raise ValueError("未知接触点")
    dx = x - (arm.hand[0] - arm.wrist[0]) - arm.shoulder[0]
    dy = y - (arm.hand[1] - arm.wrist[1]) - arm.shoulder[1]
    d = hypot(dx, dy)
    upper = dist(arm.shoulder, arm.elbow)
    fore = dist(arm.elbow, arm.wrist)
    if not abs(upper - fore) <= d <= upper + fore:
        raise ValueError("手够不到目标，请调整肩部或手掌方向")
    along = (d * d + upper * upper - fore * fore) / (2 * d)
    offset = sqrt(max(0, upper * upper - along * along))
    candidates = []
    for sign in (1, -1):
        ex = (dx * along - sign * dy * offset) / d
        ey = (dy * along + sign * dx * offset) / d
        arms = list(s.arms)
        i = 0 if side == "left" else 1
        arms[i] = (degrees(atan2(ex, ey)), degrees(atan2(dx - ex, dy - ey)), arms[i][2])
        solved = replace(s, arms=tuple(arms))
        try:
            result = checked_pose(solved, build)
        except ValueError:
            continue
        candidates.append((dist(result.side(side).elbow, arm.elbow), solved))
    if not candidates:
        raise ValueError("接触点超出关节约束，请调整肩部或手掌方向")
    return min(candidates, key=lambda pair: pair[0])[1]
