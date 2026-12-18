import pytest
from PIL import Image

from formless.stroke import Sample, Stroke, draw
from formless.study import study


def line(p, q):
    image = Image.new("L", (101, 41))
    draw(image, Stroke((Sample(10, 20, p, 0), Sample(90, 20, q, 1))), 20, "white")
    return image


def test_pressure_controls_width():
    assert line(0, 0).getbbox() is None
    assert line(1, 1).getpixel((50, 27)) == 255
    assert line(0.5, 0.5).getpixel((50, 27)) == 0
    gradient = line(0, 1)
    assert gradient.getpixel((25, 25)) == 0
    assert gradient.getpixel((75, 25)) == 255


def test_replay():
    assert study().tobytes() == study().tobytes()


@pytest.mark.parametrize("p", [-1, 1.1, float("nan")])
def test_invalid_pressure(p):
    with pytest.raises(ValueError):
        Sample(0, 0, p, 0)


def test_time_order():
    with pytest.raises(ValueError):
        Stroke((Sample(1, 1, 0.3, 1), Sample(2, 2, 0.2, 1)))
