"""Lines that a half-hidden part must not leave behind."""

from functools import cache
from math import dist

from PIL import ImageFilter

from formless.anatomy import arm, forward, leg
from formless.figure import S, figure
from formless.intent import stand
from formless.poses import POSES
from formless.stances import build

DARK = 0.6


@cache
def drawn(name):
    stance = stand(POSES[name])
    pose = build(stance)
    mask, recording = figure(pose, stance)
    return pose, mask, recording.strokes


def inked(strokes, q, near=6.0, pressure=0.0):
    return any(
        dist(q, (k.x / S, k.y / S)) < near and k.pressure > pressure
        for stroke in strokes
        for k in stroke.samples
    )


def forearm(pose, side):
    """The two edges of a forearm from elbow to wrist, and its end at the wrist."""
    bones = pose.side(side)
    outline = arm(bones, bones.shoulder, forward(pose.left))[0][1]
    edge = (len(outline) - 10) // 2
    fore, end = outline[:edge], outline[edge : edge + 5]
    return fore, outline[edge + 5 : 2 * edge + 5][::-1], end


def test_a_forearm_that_reaches_behind_the_body_stays_open():
    pose, _, strokes = drawn("akimbo")
    fore, back, end = forearm(pose, "right")
    inner = min(end, key=lambda q: q[0])
    assert not inked(strokes, inner, pressure=DARK)
    for edge in (fore, back):
        assert all(inked(strokes, q) for q in edge[2 : int(len(edge) * 0.7)])


def test_no_loose_hair_in_the_gap_between_arm_and_body():
    pose, mask, strokes = drawn("akimbo")
    elbow = pose.right.elbow
    gap = (elbow[0] - 30, elbow[1] - 15)
    assert mask.getpixel((round(gap[0] * S), round(gap[1] * S))) == 0
    around = mask.filter(ImageFilter.MaxFilter(13))
    loose = [
        k
        for stroke in strokes
        for k in stroke.samples
        if dist(gap, (k.x / S, k.y / S)) < 50
        and not around.getpixel((round(k.x), round(k.y)))
    ]
    assert loose == []


def test_the_round_end_of_a_thigh_stays_under_the_skirt():
    pose, mask, strokes = drawn("laces")
    x, y = leg(pose.right, forward(pose.right))[0][-3]
    assert mask.getpixel((round(x * S), round(y * S))) == 0
    assert not inked(strokes, (x, y), 4)


def test_a_folded_forearm_is_drawn_whole_over_its_upper_arm():
    pose, _, strokes = drawn("chin")
    fore, back, _ = forearm(pose, "left")
    for edge in (fore, back):
        assert all(inked(strokes, q) for q in edge[1:-4])


def test_no_stray_dashes_beside_the_elbow():
    pose, _, strokes = drawn("chin")
    beside = [
        stroke
        for stroke in strokes
        if all(dist(pose.left.elbow, (k.x / S, k.y / S)) < 60 for k in stroke.samples)
    ]
    assert beside
    assert min(len(stroke.samples) for stroke in beside) >= 6


def test_the_edge_of_a_holding_hand_meets_its_forearm():
    pose, _, strokes = drawn("chin")
    wrist, elbow = pose.right.wrist, pose.left.elbow
    tops = [
        [(k.x / S, k.y / S) for k in stroke.samples]
        for stroke in strokes
        if dist(wrist, (stroke.samples[-1].x / S, stroke.samples[-1].y / S)) < 16
        and all(dist(elbow, (k.x / S, k.y / S)) < 60 for k in stroke.samples)
    ]
    others = [
        (k.x / S, k.y / S)
        for stroke in strokes
        for k in stroke.samples
        if dist(elbow, (k.x / S, k.y / S)) >= 45
    ]
    assert tops
    for top in tops:
        assert min(dist(a, b) for a in top for b in others if b not in top) < 5
