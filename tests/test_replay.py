import shutil
import subprocess

import pytest
from PIL import ImageStat

from formless.compare import exercises
from formless.mypaint import render
from formless.replay import Recording
from formless.stroke import Sample, Stroke


def test_round_trip(tmp_path):
    drawing = exercises()
    path = tmp_path / "test.json"
    drawing.save(path)
    restored = Recording.load(path)
    assert drawing == restored
    assert drawing.reference().tobytes() == restored.reference().tobytes()


def test_no_native_tools(monkeypatch):
    monkeypatch.setenv("PATH", "")
    drawing = exercises()
    with pytest.raises(RuntimeError, match="pkg-config"):
        render(drawing)
    assert drawing.reference().size == drawing.size


@pytest.fixture
def native():
    if (
        not (shutil.which("pkg-config") and shutil.which("cc"))
        or subprocess.run(
            ["pkg-config", "--exists", "libmypaint"], check=False, timeout=5
        ).returncode
    ):
        pytest.skip("Missing optional libmypaint toolchain")
    return render


def test_native_tiles_and_pen_lift(native):
    drawing = Recording(
        (151, 93),
        (
            Stroke((Sample(10, 10, 1, 0),)),
            Stroke((Sample(15, 74, 1, 0), Sample(146, 74, 1, 0.3))),
            Stroke((Sample(5, 32, 0, 0), Sample(148, 32, 0, 0.2))),
        ),
        6,
        0,
        ink="black",
        paper="white",
    )
    image = native(drawing).convert("L")
    assert image.crop((4, 4, 17, 17)).getextrema()[0] < 255
    assert image.crop((0, 20, 151, 60)).getextrema() == (255, 255)
    for x in (20, 64, 128, 141):
        assert image.crop((x, 70, x + 2, 80)).getextrema()[0] < 255


def test_native_pressure_and_layers(native):
    im = native(exercises()).convert("L")

    def mean(x, y, w, h):
        return ImageStat.Stat(im.crop((x, y, x + w, y + h))).mean[0]

    assert mean(70, 68, 20, 20) > mean(305, 68, 20, 20)
    assert (
        mean(459, 448, 124, 124) > mean(588, 448, 124, 124) > mean(717, 448, 124, 124)
    )
    assert im.crop((603, 60, 623, 100)).getextrema()[0] == im.getpixel((0, 0))
