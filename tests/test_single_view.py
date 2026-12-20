import pytest

from formless.camera import Camera
from formless.mannequin import solve
from formless.single_view import MODEL, SEGMENTS, read
from formless.space import TURNED

POSE = solve(TURNED["wind"])

SCALE = 0.4
VIEWS = {"front": 0, "oblique": 35, "side": 80}


def photo(yaw):
    far = Camera((0, 600, 0), 1e10, yaw, 0, SCALE * 1e10, (500, 500))
    joints = {name for pair in SEGMENTS.values() for name in pair}
    return {name: far.project(POSE[name])[:2] for name in joints}


@pytest.fixture(params=VIEWS.values(), ids=VIEWS)
def marks(request):
    return photo(request.param)


def test_true_bones_fit_every_view(marks):
    r = read(marks)
    assert not r["short"]
    assert r["scale"] <= SCALE * (1 + 1e-6)
    assert set(r["tilt"]) == set(SEGMENTS)


@pytest.mark.parametrize("factor", [0.5, 0.9, 1.1, 2])
@pytest.mark.parametrize("bone", ["left.thigh", "right.forearm", "shoulders"])
def test_a_wrong_bone_still_fits(marks, bone, factor):
    r = read(marks, MODEL | {bone: MODEL[bone] * factor})
    assert not r["short"]


def test_upright_reference_catches_only_short_bones():
    marks = photo(0)
    marks["left.knee"] = (marks["left.hip"][0], marks["left.hip"][1] + 100)
    marks["left.ankle"] = (marks["left.knee"][0], marks["left.knee"][1] + 100)
    model = MODEL | {"left.thigh": 250, "left.shank": 250}
    ok = read(marks, model, ["left.thigh"])
    assert ok["scale"] == pytest.approx(0.4)
    assert not ok["short"]
    assert ok["tilt"]["left.shank"] == pytest.approx(0, abs=1e-3)

    long = read(marks, model | {"left.shank": 275}, ["left.thigh"])
    assert not long["short"]
    assert long["tilt"]["left.shank"] == pytest.approx(24.62, abs=0.01)

    short = read(marks, model | {"left.shank": 225}, ["left.thigh"])
    assert short["short"] == {"left.shank": pytest.approx(250 / 225)}


def test_bad_input():
    with pytest.raises(ValueError, match="没有可测的骨段"):
        read({"left.hip": (0, 0)})
    with pytest.raises(ValueError, match="缺少基准骨段"):
        read({"left.hip": (0, 0), "left.knee": (0, 9)}, upright=["hips"])
