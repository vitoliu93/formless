"""What one photograph can say about bone lengths. Lengths in units, marks in px.

The camera is scaled orthographic: px = scale * length, depth is not observed.
A segment that looks short can be a short bone or a bone that tilts in depth.
"""

from math import acos, degrees, dist

from .detail import UPRIGHT
from .mannequin import solve

SEGMENTS = {
    f"{side}.{name}": (f"{side}.{a}", f"{side}.{b}")
    for side in ("left", "right")
    for name, a, b in (
        ("upper_arm", "shoulder", "elbow"),
        ("forearm", "elbow", "wrist"),
        ("thigh", "hip", "knee"),
        ("shank", "knee", "ankle"),
    )
} | {
    "shoulders": ("left.shoulder", "right.shoulder"),
    "hips": ("left.hip", "right.hip"),
}


def lengths(points) -> dict[str, float]:
    return {k: dist(points[a], points[b]) for k, (a, b) in SEGMENTS.items()}


MODEL = lengths(solve(UPRIGHT))
"""The bones of the mannequin. Multiply by detail.MM for millimetres."""


def read(marks, model=MODEL, upright=()):
    """Return the scale, each segment's tilt in degrees, and the segments that do not fit.

    Without `upright` the scale is the smallest one that fits every marked segment.
    Then nothing can fail to fit. `upright` names segments taken as parallel to the
    image. They set the scale. A marked segment longer than its bone then fails.
    """
    seen = {
        k: dist(marks[a], marks[b])
        for k, (a, b) in SEGMENTS.items()
        if a in marks and b in marks
    }
    if not seen:
        raise ValueError("没有可测的骨段")
    if missing := [k for k in upright if k not in seen]:
        raise ValueError(f"缺少基准骨段：{', '.join(missing)}")
    need = {k: v / model[k] for k, v in seen.items()}
    scale = (
        sum(need[k] for k in upright) / len(upright) if upright else max(need.values())
    )
    tilt, short = {}, {}
    for k, v in need.items():
        if v > scale * (1 + 1e-9):
            short[k] = v / scale
        else:
            tilt[k] = degrees(acos(min(1, v / scale)))
    return {"scale": scale, "tilt": tilt, "short": short}
