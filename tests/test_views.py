from math import dist

import pytest

from formless.rig3d import BONES, HEAD, POSE, RADII
from formless.views import VIEWS, H, W, camera


def test_fixed_contact_on_head():
    assert POSE["left.index"] == POSE["forehead"]
    assert sum(
        ((x - h) / r) ** 2
        for x, h, r in zip(POSE["left.index"], HEAD, RADII, strict=True)
    ) == pytest.approx(1)
    assert all(dist(POSE[a], POSE[b]) > 0 for a, b in BONES)
    with pytest.raises(TypeError):
        POSE["left.index"] = (0, 0, 0)


def test_orbit():
    lengths = []
    for _, y, p in VIEWS:
        cam = camera(y, p)
        q = {k: cam.project(v) for k, v in POSE.items()}
        assert q["left.index"] == q["forehead"]
        assert all(0 < x < W and 0 < v < H and z > 0 for x, v, z in q.values())
        lengths.append(dist(q["left.elbow"][:2], q["left.wrist"][:2]))
    assert len(set(lengths)) == 5
    assert lengths[1] < lengths[0]
