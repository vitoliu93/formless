from itertools import pairwise
from math import dist, hypot, sumprod

import pytest

from formless.body3d import BODY, LINKS
from formless.lift import delta, sample
from formless.lift_movie import VIEWS, N, progress, shot
from formless.rig3d import RADII


def test_all_poses():
    for i in range(401):
        p, torso, _ = sample(i / 400)
        for a, b in LINKS:
            assert abs(dist(p[a], p[b]) - dist(BODY[a], BODY[b])) < 1e-7
        for k in ("pelvis", "sacrum", "left.toe", "right.toe"):
            assert p[k] == BODY[k]
        basis = [
            delta(torso(e), torso((0, 0, 0))) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        ]

        def unit(q, p=p, basis=basis):
            return tuple(
                sumprod(delta(q, p["head"]), axis) / r
                for axis, r in zip(basis, RADII, strict=True)
            )

        for a, b in LINKS:
            if not b.startswith("left.") or b.count(".") != 2:
                continue
            u = unit(p[a])
            v = delta(unit(p[b]), u)
            f = min(1, max(0, -sumprod(u, v) / sumprod(v, v)))
            assert hypot(*(x + f * y for x, y in zip(u, v, strict=True))) >= 1 - 1e-8


def test_framing_and_contact():
    cams = [shot(y, p) for _, y, p in VIEWS]
    gaps = []
    for i in range(N):
        points, _, _ = sample(progress(i))
        gaps.append(dist(points["left.index.tip"], points["forehead"]))
        for name, q in points.items():
            if q[1] < 610:
                continue
            for cam in cams:
                u, v, _ = cam.project(q)
                assert 10 < u < 460 and 22 < v < 602, (i, name, u, v)
    assert all(a >= b for a, b in pairwise(gaps))
    assert gaps[119] > 0
    assert max(gaps[120:]) < 1e-8


def test_response():
    rest, mid, end = [sample(t) for t in [0, 0.6, 1]]
    assert rest[2][0] == 0 < mid[2][0] < end[2][0]
    assert end[2][0] == pytest.approx(27)
    assert abs(mid[2][2]) > abs(end[2][2]) > 0
    for k in ["T12", "L3", "left.sc", "left.inferior", "sternum"]:
        assert dist(mid[0][k], rest[0][k]) > 0
