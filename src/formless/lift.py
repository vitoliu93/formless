"""Kinematic forehead reach, in the same world frame as body3d."""

from math import atan2, cos, hypot, pi, radians, sin

from .body3d import BACK, BODY, shoulder
from .lift_arm import arm


def delta(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def elevation(d):
    x, y, z = d
    return atan2(hypot(x, z), -y)


def sweep(p, angles, weight):
    x, y, z = p
    pitch, yaw, roll = (radians(a * weight) for a in angles)
    y, z = y * cos(pitch) - z * sin(pitch), y * sin(pitch) + z * cos(pitch)
    x, z = x * cos(yaw) + z * sin(yaw), z * cos(yaw) - x * sin(yaw)
    return (x * cos(roll) - y * sin(roll), x * sin(roll) + y * cos(roll), z)


def sample(t):
    if not 0 <= t <= 1:
        raise ValueError("Progress outside [0, 1]")
    start = elevation(delta(BODY["right.elbow"], BODY["right.shoulder"]))
    end = elevation(delta(BODY["left.elbow"], BODY["left.shoulder"]))
    origin = BODY["left.shoulder"]
    limb = arm(t, origin)
    height = elevation(delta(limb["left.elbow"], origin))
    lift = max(0, min(1, (height - start) / (end - start)))
    girdle = lift * (0.50 + 0.50 * lift)
    local = {"left." + k: v for k, v in shoulder(1, girdle).items()}
    offset = delta(local["left.shoulder"], origin)
    local.update({k: add(p, offset) for k, p in limb.items()})
    reach = sin(pi * lift) ** 2
    angles = (
        1.8 * lift + 3 * reach,
        -4.5 * lift - 6 * reach,
        1.5 * girdle + 1.4 * reach,
    )
    pts = dict(BODY)
    root = "sacrum"
    for i, key in enumerate(("L5", "L4", "L3", "L2", "L1", "T12"), 1):
        pts[key] = add(pts[root], sweep(delta(BODY[key], BODY[root]), angles, i / 6))
        root = key

    def torso(p):
        return add(pts["T12"], sweep(delta(p, BODY["T12"]), angles, 1))

    for k in (*BACK[:18], "head", "forehead", "sternum", "xiphoid"):
        pts[k] = torso(BODY[k])
    for key in ("sc", "ac", "medial", "inferior", "ridge", "shoulder"):
        k = "right." + key
        pts[k] = torso(BODY[k])
    shift = delta(pts["right.shoulder"], BODY["right.shoulder"])
    for k in BODY:
        if k.startswith("right.") and (
            k.count(".") == 2 or k in ("right.elbow", "right.wrist")
        ):
            pts[k] = add(BODY[k], shift)
    pts.update({k: torso(p) for k, p in local.items()})
    return pts, torso, (27 * girdle, *angles)
