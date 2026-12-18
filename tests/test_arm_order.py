from dataclasses import replace

import pytest
from PIL import Image, ImageDraw, ImageFilter

from formless.anatomy import arm, forward, grip
from formless.figure import SIZE, S, figure, resample
from formless.mannequin import Depth, solve
from formless.pose import between
from formless.stances import STANCES, build

UPPER, FORE, HAND = 0, 1, 2


def stance(left, right, left_lean, right_lean):
    return replace(
        STANCES["waiting"],
        spine=(0, 0, 0, 0),
        shoulders=0,
        arms=(left, right),
        depth=Depth(arms=(left_lean, right_lean), head=0),
    )


CROSSED = ((10, 60, 60), (-10, -60, -60))
NEAR, FAR = (35, 0, 0), (15, 0, 0)
LEFT_NEAR = stance(*CROSSED, NEAR, FAR)
RIGHT_NEAR = stance(*CROSSED, FAR, NEAR)
LEFT_OVER_HAND = stance((0, 80, 80), (0, -108, -108), NEAR, FAR)
RIGHT_OVER_HAND = stance((0, 108, 108), (0, -80, -80), FAR, NEAR)
FOLDED = stance((0, 115, 115), (0, -108, -108), (18, 15, 15), (40, 0, 0))


def outlines(s):
    """The outlines of both arms and their finger lines, as the figure builds them."""
    p = build(s)
    ahead = forward(p.left)
    turn = max(0.0, min(1.0, (p.left.elbow[0] - p.left.shoulder[0]) / 100))
    front = between(p.left.shoulder, p.shoulders, 0.57 * turn)
    return {
        "left": arm(p.left, front, ahead, grip(p.left, p.right)),
        "right": arm(p.right, p.right.shoulder, ahead, grip(p.right, p.left)),
    }


def area(*polygons, grow=0):
    image = Image.new("L", SIZE, 0)
    pen = ImageDraw.Draw(image)
    for polygon in polygons:
        pen.polygon(polygon, 255)
    if grow:
        kind = ImageFilter.MaxFilter if grow > 0 else ImageFilter.MinFilter
        image = image.filter(kind(2 * abs(grow) + 1))
    return image


def samples(s):
    strokes = figure(build(s), s)[1].strokes
    return [
        (n, q.x / S, q.y / S)
        for n, stroke in enumerate(strokes)
        for q in stroke.samples
    ]


def inked(s, under, over):
    """Split the outline of one part, where it crosses another part, by ink.

    Skip the ends that its own arm hides and the rim where the other part is drawn.
    """
    shapes = outlines(s)
    (side, i), (rival, j) = under, over
    own = shapes[side][0]
    inside = area(shapes[rival][0][j], grow=-5)
    hides = area(*own[:i], *own[i + 1 :], grow=4)
    other = shapes[rival][0]
    rest = area(*other[:j], *other[j + 1 :], grow=4)
    dots = [
        (x, y)
        for x, y in resample(own[i], 2.0)
        if inside.getpixel((int(x), int(y)))
        and not hides.getpixel((int(x), int(y)))
        and not rest.getpixel((int(x), int(y)))
    ]
    assert len(dots) >= 6
    ink = samples(s)
    return [any(abs(a - x) < 4 and abs(b - y) < 4 for _, a, b in ink) for x, y in dots]


def test_the_arms_of_the_cases_are_in_front():
    for s in (LEFT_NEAR, RIGHT_NEAR, LEFT_OVER_HAND, RIGHT_OVER_HAND, FOLDED):
        points = solve(s)
        assert max(points[k][2] for k in ("pelvis", "waist", "chest", "neck")) == 0
        for side in ("left", "right"):
            assert all(points[f"{side}.{k}"][2] > 0 for k in ("elbow", "wrist", "hand"))


@pytest.mark.parametrize(
    ("s", "near", "far"),
    [(LEFT_NEAR, "left", "right"), (RIGHT_NEAR, "right", "left")],
    ids=["left", "right"],
)
def test_the_nearer_forearm_hides_the_other(s, near, far):
    assert not any(inked(s, (far, FORE), (near, FORE)))
    assert all(inked(s, (near, FORE), (far, FORE)))


def test_folded_arms_keep_the_finger_lines_of_both_hands():
    ink = samples(FOLDED)
    for _, seams in outlines(FOLDED).values():
        for seam in seams:
            x, y = seam[len(seam) // 2]
            assert any(abs(a - x) < 3 and abs(b - y) < 3 for _, a, b in ink)


def test_folded_arms_are_sorted_part_by_part():
    assert not any(inked(FOLDED, ("left", FORE), ("right", FORE)))
    assert all(inked(FOLDED, ("right", FORE), ("left", FORE)))
    assert not any(inked(FOLDED, ("right", UPPER), ("left", HAND)))
    assert all(inked(FOLDED, ("left", HAND), ("right", UPPER)))


@pytest.mark.parametrize(
    ("s", "near", "far"),
    [(LEFT_OVER_HAND, "left", "right"), (RIGHT_OVER_HAND, "right", "left")],
    ids=["left", "right"],
)
def test_the_finger_lines_of_a_covered_hand_are_hidden(s, near, far):
    shapes = outlines(s)
    cover = area(*shapes[near][0], grow=-5)
    lines = area(*shapes[far][0][HAND:], grow=-3)
    covered = [
        (x, y)
        for seam in shapes[far][1]
        for x, y in seam
        if cover.getpixel((int(x), int(y))) and lines.getpixel((int(x), int(y)))
    ]
    assert covered
    ink = samples(s)
    assert not any(
        abs(a - x) < 3 and abs(b - y) < 3 for x, y in covered for _, a, b in ink
    )


@pytest.mark.parametrize(
    ("s", "near", "far"),
    [(LEFT_NEAR, "left", "right"), (RIGHT_NEAR, "right", "left")],
    ids=["left", "right"],
)
def test_the_nearer_arm_is_drawn_last(s, near, far):
    shapes = outlines(s)
    ink = samples(s)

    def drawn(side, rival):
        """Strokes along the free part of the forearm of this side."""
        own, other = shapes[side][0], shapes[rival][0]
        away = area(*other, own[UPPER], own[HAND], grow=8)
        dots = [q for q in own[FORE] if not away.getpixel((int(q[0]), int(q[1])))]
        return {
            n for n, a, b in ink for x, y in dots if abs(a - x) < 2 and abs(b - y) < 2
        }

    assert max(drawn(far, near)) < max(drawn(near, far))
