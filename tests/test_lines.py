import ast
import hashlib
import inspect
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from math import dist

import pytest
from PIL import ImageFilter

from formless import figure as module
from formless.builds import BUILDS
from formless.figure import Line, both, figure, lines
from formless.intent import stand
from formless.lens import shot
from formless.poses import POSES
from formless.space import INTENTS
from formless.stances import build

SIDED = {
    f"{part}.{side}" for part in ("arm", "leg", "shoe") for side in ("left", "right")
}
PARTS = {"head", "face", "hair", "torso", "sleeve", "hand", "skirt", "ground"} | SIDED
KINDS = {"contour", "inner", "strand", "fold", "hatch"}
CASES = [
    ("late", "standard", 0),
    ("looking", "tall", 90),
    ("wind", "broad", 225),
    ("laces", "child", 45),
    ("wave_side", "standard", 180),
    ("arms_out", "standard", 315),
]
BEFORE = {
    ("late", "standard", 0): "bb420cf5058442ce",
    ("looking", "tall", 90): "2d9aba9c80b5ec54",
    ("wind", "broad", 225): "1a266dccf14fa77b",
    ("laces", "child", 45): "3d664d20cbeff068",
    ("wave_side", "standard", 180): "784f89165b7d2e1b",
    ("arms_out", "standard", 315): "b9a0117aa3664f7a",
}
"""Digests of what figure returned before it knew labelled lines."""


def posed(name, body, yaw):
    kind = BUILDS[body]
    s = shot(stand((INTENTS | POSES)[name], build=kind), yaw, kind)
    return build(s, kind), s, kind


def digest(drawing):
    mask, rec = drawing
    return hashlib.sha256(mask.tobytes() + repr(rec).encode()).hexdigest()[:16]


@pytest.fixture(scope="module", params=CASES, ids=lambda c: "-".join(map(str, c)))
def case(request):
    p, s, kind = posed(*request.param)
    return (
        request.param,
        lines(p, s, build=kind),
        figure(p, s, build=kind),
        (p, s, kind),
    )


def test_figure_still_returns_the_same_bytes(case):
    assert digest(case[2]) == BEFORE[case[0]]


def test_lines_have_the_agreed_shape(case):
    assert [f.name for f in fields(Line)] == ["part", "kind", "points", "weight"]
    assert list(inspect.signature(lines).parameters) == [
        "p",
        "s",
        "seed",
        "build",
        "sort",
    ]
    found = case[1]
    assert isinstance(found, tuple) and found
    for line in found:
        assert line.part in PARTS and line.kind in KINDS
        assert isinstance(line.points, tuple) and len(line.points) >= 4
        assert 0 < line.weight <= 2


def test_lines_are_the_lines_the_pencil_draws(case):
    _, found, (_, rec), _ = case
    ink = {(int(q.x) // 8, int(q.y) // 8) for k in rec.strokes for q in k.samples}
    drawn = {(int(x) // 4, int(y) // 4) for n in found for x, y in n.points}

    def off(cells, others):
        near = {
            (x + i, y + j) for x, y in others for i in (-1, 0, 1) for j in (-1, 0, 1)
        }
        return len(cells - near) / len(cells)

    assert off(drawn, ink) < 0.01
    assert off(ink, drawn) < 0.01


def test_lines_and_figure_share_one_computation():
    tree = ast.parse(inspect.getsource(module))
    body = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("figure", "lines", "both"):
        calls = [n.func.id for n in ast.walk(body[name]) if isinstance(n, ast.Call)]
        assert calls == ["drawn"]


def test_both_is_the_figure_and_its_lines(case):
    _, found, drawing, (p, s, kind) = case
    assert both(p, s, build=kind) == (drawing, found)


def covered(case):
    """Runs of covered points in the lines of one figure: how long each run is."""
    runs, emitted = [], 0

    def spy(frame, event, _):
        nonlocal emitted
        code = frame.f_code
        if event != "call" or code.co_name != "emit":
            return
        points, covers = frame.f_locals["run"], frame.f_back.f_locals["covers"]
        if len(points) < 4:
            return
        emitted += 1
        n = 0
        for x, y, _ in [*points, (None, None, None)]:
            if x is not None and any(m.getpixel((int(x), int(y))) for m in covers):
                n += 1
            elif n:
                runs.append(n)
                n = 0

    p, s, kind = posed(*case)
    sys.setprofile(spy)
    try:
        found = lines(p, s, build=kind)
    finally:
        sys.setprofile(None)
    assert emitted == len(found)
    return case, runs


def test_at_most_two_points_in_a_row_lie_under_cover():
    cases = [
        (name, body, yaw)
        for name in INTENTS | POSES
        for body in BUILDS
        for yaw in range(0, 360, 45)
    ]
    with ProcessPoolExecutor(6) as pool:
        found = dict(pool.map(covered, cases, chunksize=8))
    assert len(found) == 416 and any(found.values())
    assert not {case: runs for case, runs in found.items() if max(runs, default=0) > 2}


def test_a_line_is_one_continuous_visible_piece(case):
    _, found, (mask, _), _ = case
    near = mask.filter(ImageFilter.MaxFilter(9)).load()
    for line in found:
        steps = [dist(a, b) for a, b in zip(line.points, line.points[1:], strict=False)]
        assert max(steps) < 12
        if line.kind != "inner":
            assert all(near[int(2 * x), int(2 * y)] for x, y in line.points)


def test_an_interrupted_outline_becomes_several_lines():
    p, s, kind = posed("late", "standard", 0)
    found = lines(p, s, build=kind)
    pieces = [n for n in found if n.part == "arm.left" and n.kind == "contour"]
    assert len(pieces) >= 3


def test_a_side_is_the_side_of_the_picture():
    for yaw in (0, 180):
        p, s, kind = posed("arms_out", "standard", yaw)
        found = lines(p, s, build=kind)
        for side in ("left", "right"):
            for part, joint in (("arm", "elbow"), ("leg", "knee"), ("shoe", "toe")):
                x, y = getattr(p.side(side), joint)
                rows = {
                    name: min(
                        dist(q, (x, y))
                        for n in found
                        if n.part == f"{part}.{name}" and n.kind == "contour"
                        for q in n.points
                    )
                    for name in ("left", "right")
                }
                other = {"left": "right", "right": "left"}[side]
                assert rows[side] < 30 and rows[side] < rows[other]


def test_lines_are_repeatable(case):
    p, s, kind = case[3]
    assert lines(p, s, build=kind) == case[1]
