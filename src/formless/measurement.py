from math import hypot, isfinite

from .pose import Point, Pose, Side

ANCHORS = ("left.shoulder", "right.shoulder", "left.hip", "right.hip")
CORE = ("head", "neck", "waist")


def landmarks(p: Pose) -> dict[str, Point]:
    points = {name: getattr(p, name) for name in CORE}
    for side in ("left", "right"):
        for name in Side.__dataclass_fields__:
            points[f"{side}.{name}"] = getattr(p.side(side), name)
    return points


def checked(name: str, point) -> Point:
    if (
        not isinstance(point, (tuple, list))
        or len(point) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in point)
        or not all(isfinite(v) for v in point)
    ):
        raise ValueError(f"{name} 必须是两个有限数字")
    return float(point[0]), float(point[1])


def torso(points: dict[str, Point], source: str) -> tuple[complex, complex, float]:
    ls, rs, lh, rh = (complex(*points[name]) for name in ANCHORS)
    top, bottom = (ls + rs) / 2, (lh + rh) / 2
    axis = bottom - top
    length = hypot(axis.real, axis.imag)
    if not isfinite(length) or length < 1e-6:
        raise ValueError(f"{source}躯干长度为零或无效")
    return top, axis, length


def compare(p: Pose, marks: dict[str, Point], excluded: set[str]) -> dict:
    """Align by torso midpoints only, then measure prediction minus mark."""
    if isinstance(excluded, str):
        raise TypeError("excluded 必须是关节名集合")
    pose = {name: checked(f"骨架 {name}", q) for name, q in landmarks(p).items()}
    if unknown := (set(marks) | set(excluded)) - set(pose):
        raise ValueError(f"未知关节：{', '.join(sorted(unknown))}")
    if missing := [name for name in ANCHORS if name not in marks]:
        raise ValueError(f"缺少锚点：{', '.join(missing)}")
    photo = {name: checked(f"标注 {name}", q) for name, q in marks.items()}

    pose_top, pose_axis, pose_px = torso(pose, "骨架")
    photo_top, photo_axis, torso_px = torso(photo, "照片")
    # Complex multiplication is rotation plus positive uniform scale, never a flip.
    turn = photo_axis / pose_axis
    projected = {}
    for name, q in pose.items():
        z = photo_top + (complex(*q) - pose_top) * turn
        projected[name] = (z.real, z.imag)

    errors, unscored = {}, {}
    for name, (x, y) in projected.items():
        if name in ANCHORS:
            unscored[name] = "anchor"
        elif name in excluded:
            unscored[name] = "excluded"
        elif name not in photo:
            unscored[name] = "missing"
        else:
            dx, dy = x - photo[name][0], y - photo[name][1]
            px = hypot(dx, dy)
            errors[name] = {"px": px, "ratio": px / torso_px, "dx": dx, "dy": dy}
    return {
        "projected": projected,
        "errors": errors,
        "torso_px": torso_px,
        "scale": torso_px / pose_px,
        "unscored": unscored,
    }
