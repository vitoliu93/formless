from itertools import pairwise
from math import dist, hypot, sumprod

import pytest

from formless.hands3d import cross, hands
from formless.rig3d import HEAD, POSE, RADII

POINTS, BONES = hands()
ALL = dict(POSE) | POINTS
FINGERS = ("thumb", "index", "middle", "ring", "little")


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def head_level(a, b):
    """Return the exact minimum on segment ab. Below 1 is inside the head."""
    a, b = (
        tuple((x - c) / r for x, c, r in zip(p, HEAD, RADII, strict=True))
        for p in (a, b)
    )
    d = minus(b, a)
    t = min(1, max(0, -sumprod(a, d) / sumprod(d, d)))
    return hypot(*(x + t * y for x, y in zip(a, d, strict=True)))


def test_contact_and_names():
    assert POINTS["left.index.tip"] == POSE["forehead"]
    assert not POINTS.keys() & (POSE.keys() - {"left.index", "right.index"})
    assert len(POINTS) == 40


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("finger", FINGERS)
def test_chain(side, finger):
    joints = "cmc mcp ip tip" if finger == "thumb" else "mcp pip dip tip"
    names = [side + ".wrist"] + [f"{side}.{finger}.{j}" for j in joints.split()]
    prefix = f"{side}.{finger}."
    assert [b for b in BONES if b[1].startswith(prefix)] == list(pairwise(names))


def test_bones_are_complete():
    assert len(BONES) == len(set(BONES)) == 40
    assert {b for _, b in BONES} == POINTS.keys()


def test_matching_lengths():
    for a, b in BONES[:20]:
        other = [n.replace("left", "right") for n in (a, b)]
        assert dist(ALL[a], ALL[b]) == pytest.approx(
            dist(*(ALL[n] for n in other)), abs=1e-6
        )


def test_segments_stay_outside_head():
    for a, b in BONES:
        level = head_level(ALL[a], ALL[b])
        if b == "left.index.tip":
            assert level == pytest.approx(1, abs=1e-9)
        else:
            assert level > 1.05, (a, b, level)


def test_head_check_detects_crossing():
    assert head_level((-200, 1600, 15), (200, 1600, 15)) == 0


@pytest.mark.parametrize(("side", "sign"), [("left", 1), ("right", -1)])
def test_palm_and_thumb(side, sign):
    wrist = ALL[side + ".wrist"]
    index = minus(ALL[side + ".index.mcp"], wrist)
    little = minus(ALL[side + ".little.mcp"], wrist)
    palm = tuple(sign * x for x in cross(little, index))
    target = HEAD if side == "left" else POSE["right.hip"]
    assert sumprod(palm, minus(target, wrist)) > 0
    assert sumprod(palm, minus(ALL[side + ".thumb.tip"], wrist)) > 0
    for finger in FINGERS[1:]:
        chain = [ALL[f"{side}.{finger}.{j}"] for j in ("mcp", "pip", "dip", "tip")]
        bones = [minus(b, a) for a, b in pairwise(chain)]
        slopes = [sumprod(palm, b) / hypot(*b) for b in bones]
        assert slopes == sorted(slopes)
