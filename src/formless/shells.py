"""The drawn head and trunk of the one skeleton: a skull, a rib cage and the hips.

The five-camera pictures draw them, and they tell how deep a point lies in them.
"""

import itertools
from math import dist, hypot, sqrt

from .detail import crown, frame
from .intent import dot, minus

# The trunk as rings: the share of its bone, then half the width and half the
# depth. The chest counts in half shoulder widths, the hips in pelvis widths.
RIBS = (
    (1.082, 0.495, 0.297),
    (0.885, 0.841, 0.522),
    (0.590, 0.868, 0.593),
    (0.295, 0.703, 0.451),
    (0.197, 0.593, 0.385),
)
HIPS = ((0.576, 0.704, 0.459), (0.139, 0.770, 0.480), (-0.382, 0.505, 0.367))
# The head, in lengths of the temple of the build: across, up, ahead.
SKULL = (0.819, 1.177, 1.024)
NOSE = (0, -0.235, 1.249)
EARS = ((-0.819, -0.102, -0.051), (0.819, -0.102, -0.051))
CAP = 0.12
"""Past its last ring a trunk closes in a round end of this share of its bone."""


def shells(points, stance, build):
    """The head, the chest and the hips: a middle, three axes, sizes and rings."""
    temple = hypot(*build.temple)
    yield points["head"], crown(stance), tuple(temple * c for c in SKULL), None
    for low, high, pair, wide, rings in (
        ("waist", "chest", "shoulder", build.shoulder, RIBS),
        ("pelvis", "waist", "hip", build.pelvis, HIPS),
    ):
        tall = dist(points[low], points[high])
        yield points[low], frame(points, pair, low, high), (wide, tall, wide), rings


def girth(rings, t):
    """Half the width and half the depth of a trunk at the share t of its bone."""
    rings = sorted(rings)
    for (t0, *low), (t1, *high) in itertools.pairwise(rings):
        if t0 <= t <= t1:
            k = (t - t0) / (t1 - t0)
            return tuple(a + (b - a) * k for a, b in zip(low, high, strict=True))
    end = rings[0] if t < rings[0][0] else rings[-1]
    k = sqrt(max(0.0, 1 - ((t - end[0]) / CAP) ** 2))
    return k * end[1], k * end[2]


def depth(p, shell) -> float:
    """Where p is in a shell: 0 in its middle, 1 on its surface, more outside."""
    middle, axes, sizes, rings = shell
    q = tuple(dot(minus(p, middle), a) / s for a, s in zip(axes, sizes, strict=True))
    if not rings:
        return hypot(*q)
    wide, deep = girth(rings, q[1])
    return hypot(q[0] / wide, q[2] / deep) if wide > 0 else 1e9
