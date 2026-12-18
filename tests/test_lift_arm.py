from itertools import pairwise
from math import acos, degrees, dist, hypot, sumprod

import pytest

from formless.body3d import BODY
from formless.hands3d import cross, hands
from formless.lift_arm import arm, minus, mirror, unit
from formless.rig3d import HEAD, RADII

START, END = mirror(BODY["right.shoulder"]), BODY["left.shoulder"]
N = 1000
BONES = [
    ("left.shoulder", "left.elbow"),
    ("left.elbow", "left.wrist"),
    *(b for b in hands()[1] if b[0].startswith("left.")),
]


def pose(t):
    shoulder = tuple(a + t * (b - a) for a, b in zip(START, END, strict=True))
    return {"left.shoulder": shoulder} | arm(t, shoulder)


FRAMES = [pose(i / N) for i in range(N + 1)]


def head_level(a, b):
    a, b = (
        tuple((x - c) / r for x, c, r in zip(p, HEAD, RADII, strict=True))
        for p in (a, b)
    )
    d = minus(b, a)
    t = min(1, max(0, -sumprod(a, d) / sumprod(d, d)))
    return hypot(*(x + t * y for x, y in zip(a, d, strict=True)))


def angle(a, b):
    return degrees(acos(max(-1, min(1, sumprod(unit(a), unit(b))))))


def test_endpoints():
    assert len(arm(0, START)) == 22
    for k, p in FRAMES[0].items():
        assert p == pytest.approx(mirror(BODY[k.replace("left", "right")]), abs=1e-6)
    for k, p in FRAMES[-1].items():
        assert p == pytest.approx(BODY[k], abs=1e-6)


def test_lengths():
    for p in FRAMES:
        for a, b in BONES:
            assert dist(p[a], p[b]) == pytest.approx(dist(BODY[a], BODY[b]), abs=1e-6)


def test_path_is_smooth_and_direct():
    for k in FRAMES[0]:
        track = [p[k] for p in FRAMES]
        steps = [minus(b, a) for a, b in pairwise(track)]
        assert max(hypot(*s) for s in steps) < 2.5, k
        assert max(dist(a, b) for a, b in pairwise(steps)) < 0.02, k
    for k in ("left.elbow", "left.wrist", "left.index.tip"):
        heights = [p[k][1] for p in FRAMES]
        assert max(heights) - heights[-1] < 40, k
        top = heights.index(max(heights))
        assert all(b > a for a, b in pairwise(heights[: top + 1])), k


def test_arm_rises_in_front():
    middle = FRAMES[N // 2]
    assert middle["left.wrist"][2] > middle["left.elbow"][2] > END[2]
    for p in FRAMES:
        assert p["left.wrist"][0] > 100


def test_wrist_stays_in_range():
    for p in FRAMES:
        fore = minus(p["left.wrist"], p["left.elbow"])
        hand = minus(p["left.middle.mcp"], p["left.wrist"])
        assert angle(fore, hand) < 60


def test_left_hand():
    for p in FRAMES:
        index, little, thumb = (
            minus(p[f"left.{k}"], p["left.wrist"])
            for k in ("index.mcp", "little.mcp", "thumb.tip")
        )
        assert sumprod(cross(little, index), thumb) > 0


def test_stays_outside_head():
    for i, p in enumerate(FRAMES):
        for a, b in BONES:
            floor = 1 - 1e-9 if b == "left.index.tip" else 1.05
            assert head_level(p[a], p[b]) > floor, (i / N, a, b)


def test_moves_with_shoulder():
    move = (12, -7, 30)
    a, b = arm(0.6, END), arm(0.6, tuple(x + y for x, y in zip(END, move)))
    assert all(minus(b[k], a[k]) == pytest.approx(move) for k in a)


@pytest.mark.parametrize("t", [-0.1, 1.1, float("nan")])
def test_rejects_bad_time(t):
    with pytest.raises(ValueError):
        arm(t, END)
