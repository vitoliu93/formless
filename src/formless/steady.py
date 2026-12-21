"""Move the pelvis over the feet until the figure stands with room to spare."""

from dataclasses import replace
from math import atan2, cos, degrees, hypot, inf, radians, sin

from .mannequin import FLAT, Build, Depth, elbow, heading, solve
from .sound import audit, cross, margin, mix

STRIDE = 2.0
FINE = 1e-3
SIDES = ("left", "right")


def pole(points, side):
    """Which way the knee points, never against the foot. A straight leg follows it."""
    hip, knee, ankle = (points[f"{side}.{k}"] for k in ("hip", "knee", "ankle"))
    axis = [b - a for a, b in zip(hip, ankle, strict=True)]
    t = sum((k - h) * d for k, h, d in zip(knee, hip, axis, strict=True))
    foot = mix(hip, ankle, t / sum(d * d for d in axis))
    out = tuple(k - f for k, f in zip(knee, foot, strict=True))
    ends = (points[f"{side}.{k}"] for k in ("heel", "toe"))
    ahead = tuple(b - a for a, b in zip(*ends, strict=True))
    if hypot(*out) < 1e-3:
        return ahead
    dot = sum(o * a for o, a in zip(out, ahead, strict=True))
    back = 2 * min(0, dot) / sum(a * a for a in ahead)
    return tuple(o - back * a for o, a in zip(out, ahead, strict=True))


def shift(stance, dx: float, dz: float, build: Build = FLAT, points=None, dy=0.0):
    """Move the pelvis level over feet that stay. Only the legs change their angles.

    `solve` keeps the pelvis at z = 0, so a move of the pelvis along z shows as the
    opposite move of both feet. The hips keep their height, so they also keep their
    place in the pelvis. `dy` lowers or lifts both hips by the same amount.
    """
    points = points or solve(stance, build)
    depth = stance.depth or Depth()
    legs, leans = [], []
    for side in SIDES:
        x, y, z = points[f"{side}.hip"]
        hip = (x + dx, y + dy, z)
        x, y, z = points[f"{side}.ankle"]
        ankle = (x, y, z - dz)
        hint = tuple(h + p for h, p in zip(hip, pole(points, side), strict=True))
        knee = elbow(hip, ankle, *build.leg, hint)
        (thigh, lean), (shin, tilt) = heading(hip, knee), heading(knee, ankle)
        legs.append((thigh, shin))
        leans.append((lean, tilt))
    return replace(
        stance,
        hip_x=stance.hip_x + dx,
        legs=tuple(legs),
        depth=replace(depth, legs=tuple(leans)),
    )


def steady(stance, least: float = 15.0, build: Build = FLAT):
    """Return the stance with its margin at `least` after the shortest pelvis move."""
    points = solve(stance, build)
    if margin(points) >= least:
        return stance

    def wrong(found):
        return {*audit(found, build), *cross(found, build)}

    faults = {fault for fault in wrong(points) if "反折" not in fault}
    peak = (margin(points), 0.0, 0.0)

    def room(dx, dz):
        """The margin after a move. None: a leg is too short. -inf: a new fault."""
        try:
            found = solve(shift(stance, dx, dz, build, points), build)
        except ValueError:
            return None
        got = margin(found)
        # A move that is neither enough nor the best so far needs no check.
        if got < min(least, peak[0]):
            return got
        return got if wrong(found) <= faults else -inf

    def trial(dx, dz):
        nonlocal peak
        got = room(dx, dz)
        if got is not None:
            peak = max(peak, (got, dx, dz))
        return got

    def along(angle, far):
        return far * cos(radians(angle)), far * sin(radians(angle))

    def trim(angle, low, high):
        """Shorten a move that holds, down to the edge of what holds."""
        while high - low > FINE:
            middle = (low + high) / 2
            got = trial(*along(angle, middle))
            if got is not None and got >= least:
                high = middle
            else:
                low = middle
        return high

    def first(angle, limit):
        """The shortest move on one ray, if it is no longer than the limit."""
        low = 0.0
        while low < limit:
            high = min(low + STRIDE, limit)
            got = trial(*along(angle, high))
            if got is None:
                return None
            if got >= least:
                return trim(angle, low, high)
            low = high
        return None

    best, way = 2 * sum(build.leg), None
    for angle in range(0, 360, 6):
        far = first(angle, best)
        if far is not None:
            best, way = far, angle
    if way is None:
        size = 8.0
        while peak[0] < least and size > FINE:
            top, dx, dz = peak
            for angle in range(0, 360, 5):
                a, b = along(angle, size)
                trial(dx + a, dz + b)
            if peak[0] < top + size / 50:
                size /= 2
        top, dx, dz = peak
        if not top >= least:
            raise ValueError(f"站不稳：重心余量最多到 {top:.1f}，要求 {least:g}")
        way = degrees(atan2(dz, dx))
        best = trim(way, 0.0, hypot(dx, dz))
    size = 4.0
    while size > 0.01:
        start = best
        x, z = along(way, best)
        for angle in range(0, 360, 5):
            a, b = along(angle, size)
            far = hypot(x + a, z + b)
            if far < best - FINE:
                got = trial(x + a, z + b)
                if got is not None and got >= least:
                    way = degrees(atan2(z + b, x + a))
                    best = trim(way, 0.0, far)
        if best == start:
            size /= 2
    return shift(stance, *along(way, best), build, points)
