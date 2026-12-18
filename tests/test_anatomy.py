from dataclasses import replace

import pytest
from PIL import Image, ImageDraw

from formless.anatomy import arm, forward, grip, hand, leg, limb, normals
from formless.pose import Side

LEFT = Side(
    (300, 300),
    (290, 460),
    (300, 600),
    (305, 660),
    (340, 640),
    (330, 950),
    (350, 1230),
    (382, 1319),
    (256, 1319),
)


def mirror(q):
    return 1000 - q[0], q[1]


def mirrored(side):
    return Side(*(mirror(getattr(side, k)) for k in Side.__dataclass_fields__))


def close(a, b):
    return all(p == pytest.approx(q) for p, q in zip(a, b, strict=True))


def test_grip_depends_on_contact():
    other = Side(*[(600, 300), (620, 460), (500, 560), (450, 600)], *[(0, 0)] * 5)
    touching = replace(other, wrist=(360, 560), hand=(302, 570))
    assert grip(touching, LEFT) == 1
    assert grip(other, LEFT) == 0
    assert grip(mirrored(touching), mirrored(LEFT)) == 1
    gaps = [replace(other, wrist=(x + 62, 530), hand=(x, 530)) for x in range(300, 360)]
    values = [grip(side, LEFT) for side in gaps]
    assert values == sorted(values, reverse=True)
    assert any(0 < v < 1 for v in values)


@pytest.mark.parametrize("hold", [0, 0.5, 1])
def test_shapes_mirror(hold):
    other = mirrored(LEFT)
    assert (forward(LEFT), forward(other)) == (-1, 1)
    for make in (
        lambda s: arm(s, s.shoulder, forward(s), hold),
        lambda s: [leg(s, forward(s))],
    ):
        for one, two in zip(make(LEFT), make(other), strict=True):
            for a, b in zip(one, two, strict=True):
                assert close(map(mirror, a), b)


def test_outlines_contain_the_bones():
    parts = arm(LEFT, LEFT.shoulder, -1)[0] + leg(LEFT, -1)
    image = Image.new("L", (1000, 1460))
    for part in parts:
        ImageDraw.Draw(image).polygon(part, 255)
    for name in ("shoulder", "elbow", "wrist", "hand", "hip", "knee", "ankle"):
        assert image.getpixel(getattr(LEFT, name))


def test_limb_sides_are_independent():
    part = limb((500, 100), (500, 400), [20, 20, 20], [20, 50, 20], -1)
    assert min(x for x, _ in part) == pytest.approx(480)
    assert max(x for x, _ in part) == pytest.approx(550)


def test_holding_hand_is_wider_but_not_longer():
    d, n = normals(LEFT.wrist, LEFT.hand, -1)

    def span(points, axis):
        values = [x * axis[0] + y * axis[1] for x, y in points]
        return max(values) - min(values)

    relaxed, holding = (hand(LEFT, -1, h)[0] for h in (0, 1))
    assert span(holding, d) == pytest.approx(span(relaxed, d))
    assert span(holding[:40], n) > span(relaxed[:40], n)
