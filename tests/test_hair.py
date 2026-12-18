from dataclasses import replace
from math import atan2, degrees

import pytest

from formless import figure as drawing
from formless.figure import S, figure, slack
from formless.intent import stand
from formless.mannequin import solve
from formless.poses import POSES
from formless.space import TURNED
from formless.stances import GROUND, STANCES, WAITING, build

NEW = {name: stand(intent) for name, intent in POSES.items()}
LACES = NEW["laces"]
UPRIGHT = TURNED | {name: NEW[name] for name in ("akimbo", "chin", "wave")}
TIPS = {
    "waiting": ((587.8, 462.4), (610.3, 482.3), (621.1, 511.3)),
    "looking": ((645.2, 503.6), (657.7, 531.0), (645.3, 557.7)),
    "wind": ((713.5, 462.0), (739.3, 472.6), (723.1, 546.7)),
    "quiet": ((595.3, 465.7), (620.1, 488.1), (630.6, 520.1)),
    "hope": ((588.4, 494.2), (616.8, 522.4), (621.9, 550.2)),
    "late": ((597.3, 486.7), (615.6, 492.2), (634.5, 521.9)),
    "akimbo": ((607.3, 468.3), (633.0, 495.4), (638.7, 524.0)),
    "chin": ((613.3, 480.8), (637.9, 507.7), (642.7, 535.1)),
    "wave": ((621.8, 480.8), (647.2, 512.4), (634.8, 532.0)),
}
"""Tips of the first, middle and last lock when hair only followed the back."""


@pytest.fixture
def locks(monkeypatch):
    """Draw a stance; return the centre line of each lock and the recording."""
    paths = []
    tress = drawing.tress

    def record(*args):
        paths.append(tress(*args))
        return paths[-1]

    monkeypatch.setattr(drawing, "tress", record)

    def draw(s, seed=42):
        paths.clear()
        recording = figure(build(s), s, seed)[1]
        return list(paths), recording

    return draw


def off_vertical(path):
    (x0, y0), (x1, y1) = path[len(path) // 2], path[-1]
    return abs(degrees(atan2(x1 - x0, y1 - y0)))


@pytest.mark.parametrize("seed", [42, 1, 7])
def test_hair_of_a_bent_body_hangs_down(locks, seed):
    paths, _ = locks(LACES, seed)
    assert len(paths) == 9
    assert all(off_vertical(path) < 30 for path in paths)


def test_hanging_hair_is_drawn_over_the_body_and_above_the_ground(locks):
    paths, recording = locks(LACES)
    ink = [(q.x / S, q.y / S) for k in recording.strokes for q in k.samples]
    for path in paths:
        drawn = [
            any(abs(a - x) < 8 and abs(b - y) < 8 for a, b in ink)
            for x, y in path[len(path) // 2 : -2]
        ]
        assert all(drawn)
    tip = max(y for path in paths for _, y in path)
    beside = [
        max(b for a, b in ink if abs(a - path[-1][0]) < 8 and abs(b - path[-1][1]) < 8)
        for path in paths
    ]
    assert max(tip, *beside) < GROUND


def test_hanging_hair_is_in_the_silhouette(locks):
    paths, _ = locks(LACES)
    mask = figure(build(LACES), LACES)[0]
    assert all(
        mask.getpixel((round(x * S), round(y * S)))
        for path in paths[:9]
        for x, y in path[:-1]
    )


def test_hair_of_a_deep_bow_stops_above_the_ground(locks):
    s = replace(LACES, spine=(-95, -105, -115, -110))
    paths, _ = locks(s)
    assert max(y for path in paths for _, y in path) < GROUND - 10


def test_hair_leaves_the_back_little_by_little():
    spines = [(-a, -a, -a, -a) for a in range(0, 91, 5)]
    loose = [slack(solve(replace(LACES, spine=spine))) for spine in spines]
    assert loose == sorted(loose)
    assert loose[0] == 0 and loose[-1] == 1
    assert any(0.2 < k < 0.8 for k in loose)


@pytest.mark.parametrize("name", UPRIGHT)
def test_hair_of_an_upright_body_stays_as_it_was(locks, name):
    assert slack(solve(UPRIGHT[name])) == 0
    paths, _ = locks(UPRIGHT[name])
    for i, tip in zip((0, 4, 8), TIPS[name], strict=True):
        assert paths[i][-1] == pytest.approx(tip, abs=0.1)


@pytest.mark.parametrize("name", STANCES | WAITING)
def test_a_flat_figure_never_asks_how_far_hair_hangs(monkeypatch, name):
    def fail(_):
        raise AssertionError("flat figures have no depth")

    monkeypatch.setattr(drawing, "slack", fail)
    s = (STANCES | WAITING)[name]
    figure(build(s), s)


@pytest.mark.parametrize("lean", [45, 55, 58, 61, 67])
def test_hair_is_along_the_back_or_straight_down_but_never_across_the_body(locks, lean):
    upright = replace(UPRIGHT["akimbo"], arms=((-5, -20, -20),) * 2)
    bent = replace(upright, spine=(8 - lean, -lean, -lean - 3, 10 - lean), pitch=-20)
    paths, _ = locks(bent)
    loose = slack(solve(bent))
    steep = max(off_vertical(path) for path in paths)
    if loose > 0.8:
        assert steep < 30
    else:
        chest = solve(bent)["chest"][0]
        assert all(path[-1][0] > chest for path in paths)
