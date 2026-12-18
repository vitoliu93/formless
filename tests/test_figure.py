from dataclasses import replace

from PIL import ImageFilter

from formless.figure import figure, gust
from formless.stances import STANCES, WAITING, build


def test_figure_is_complete_and_repeatable():
    for s in (*STANCES.values(), *WAITING.values()):
        p = build(s)
        mask, rec = figure(p, s)
        again, same = figure(p, s)
        assert mask.mode == "L" and mask.size == rec.size == (2000, 2920)
        assert mask.getextrema() == (0, 255)
        assert set(mask.tobytes()) == {0, 255}
        assert rec.strokes and rec == same and mask.tobytes() == again.tobytes()
        assert figure(p, s, seed=7)[1] != rec


def test_strokes_stay_on_the_silhouette():
    for s in (*STANCES.values(), *WAITING.values()):
        mask, rec = figure(build(s), s)
        near = mask.filter(ImageFilter.MaxFilter(9)).load()
        points = [q for stroke in rec.strokes for q in stroke.samples]
        inside = sum(near[int(q.x), int(q.y)] > 0 for q in points)
        assert inside == len(points)
        assert len({round(q.pressure, 1) for q in points}) > 4


def test_same_scale_and_feet_on_ground():
    boxes = [figure(build(s), s)[0].getbbox() for s in STANCES.values()]
    assert all(abs(b[3] - 2 * 1319) <= 2 for b in boxes)
    tops = [b[1] for b in boxes]
    assert max(tops) - min(tops) < 260


def test_wind_is_strongest_and_blows_right():
    w = {k: gust(s) for k, s in STANCES.items()}
    assert w["wind"] > w["looking"] > w["waiting"]
    reach = {}
    for k, s in STANCES.items():
        p = build(s)
        reach[k] = (
            figure(p, s)[0].crop((0, 0, 2000, int(2 * p.neck[1]))).getbbox()[2]
            - 2 * p.head[0]
        )
    assert reach["wind"] > reach["looking"] > reach["waiting"]


def test_wind_clips_at_canvas_edge():
    stance = replace(STANCES["wind"], hip_x=820)
    mask, recording = figure(build(stance), stance)
    assert mask.getbbox()[2] == mask.width
    assert recording.strokes


def test_neck_contour():
    waiting, looking = [
        figure(build(s), s)[0] for s in (STANCES["waiting"], STANCES["looking"])
    ]

    def span(mask, y):
        return [x for x in range(mask.width) if mask.getpixel((x, y))]

    neck = span(waiting, 669)
    assert neck == list(range(neck[0], neck[-1] + 1))
    assert abs(min(span(looking, 713)) - min(span(looking, 809))) < 65


def test_waiting_beats():
    assert {gust(s) for s in WAITING.values()} == {0.18}
    quiet, hope, late = map(build, WAITING.values())
    assert late.pitch < quiet.pitch < 0 < hope.pitch
    assert quiet.right.hand[1] > quiet.waist[1]
    assert hope.right.hand[1] < hope.neck[1]
    assert hope.right.hand[0] < hope.head[0]
    assert late.right.wrist[0] < late.left.wrist[0]
