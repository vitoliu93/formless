from dataclasses import FrozenInstanceError
from math import cos, inf, nan, radians, sin, sqrt

import pytest

from formless.camera import Camera

R = sqrt(0.5)
VIEWS = {
    "front": (0, 0),
    "three-quarter": (45, 0),
    "side": (90, 0),
    "high": (0, 30),
    "low": (0, -30),
}


def camera(yaw=0, pitch=0, target=(0, 0, 0), distance=10):
    return Camera(target, distance, yaw, pitch, 100, (500, 400))


# Each row: screen right, screen up and depth of the unit X, Y and Z points.
@pytest.mark.parametrize(
    "view, expected",
    [
        ("front", [(1, 0, 10), (0, 1, 10), (0, 0, 9)]),
        ("three-quarter", [(R, 0, 10 - R), (0, 1, 10), (-R, 0, 10 - R)]),
        ("side", [(0, 0, 9), (0, 1, 10), (-1, 0, 10)]),
        (
            "high",
            [(1, 0, 10), (0, sqrt(0.75), 9.5), (0, -0.5, 10 - sqrt(0.75))],
        ),
        (
            "low",
            [(1, 0, 10), (0, sqrt(0.75), 10.5), (0, 0.5, 10 - sqrt(0.75))],
        ),
    ],
)
def test_known_views(view, expected):
    target = (2, 3, 4)
    cam = camera(*VIEWS[view], target)
    for axis, (right, up, depth) in enumerate(expected):
        point = tuple(t + (i == axis) for i, t in enumerate(target))
        assert cam.project(point) == pytest.approx(
            (500 + 100 * right / depth, 400 - 100 * up / depth, depth)
        )


@pytest.mark.parametrize("view", VIEWS.values(), ids=VIEWS)
def test_target_stays_centered(view):
    cam = camera(*view, (2, 3, 4))
    assert cam.project((2, 3, 4)) == pytest.approx((500, 400, 10))


def test_near_objects_look_larger():
    cam = camera()
    near, far = (cam.project((1, 0, z))[0] - 500 for z in (5, -10))
    assert (near, far) == pytest.approx((20, 5))


def test_limb_toward_camera_is_foreshortened():
    def length(yaw):
        a, b = (camera(yaw).project((x, 0, 0))[0] for x in (-1, 1))
        return b - a

    assert length(0) == pytest.approx(20)
    assert length(60) == pytest.approx(
        100 * (0.5 / (10 - sqrt(0.75)) + 0.5 / (10 + sqrt(0.75)))
    )
    assert length(90) == pytest.approx(0)


def test_straight_down_keeps_screen_right():
    cam = camera(pitch=90)
    assert cam.project((1, 0, 0)) == pytest.approx((510, 400, 10))
    assert cam.project((0, 0, 1)) == pytest.approx((500, 410, 10))


@pytest.mark.parametrize("view", VIEWS.values(), ids=VIEWS)
@pytest.mark.parametrize("reach", [1, 2])
def test_rejects_points_at_or_behind_camera(view, reach):
    yaw, pitch = map(radians, view)
    position = (sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch))
    with pytest.raises(ValueError, match="in front"):
        camera(*view).project(tuple(10 * reach * p for p in position))


@pytest.mark.parametrize("point", [(nan, 0, 0), (0, inf, 0), (0, 0, -inf), (0, 0)])
def test_rejects_invalid_points(point):
    with pytest.raises(ValueError):
        camera().project(point)


@pytest.mark.parametrize(
    "args",
    [
        ((0, 0, 0), 0, 0, 0, 100, (0, 0)),
        ((0, 0, 0), -1, 0, 0, 100, (0, 0)),
        ((0, 0, 0), 10, 0, 0, 0, (0, 0)),
        ((0, 0, 0), 10, nan, 0, 100, (0, 0)),
        ((0, 0, 0), 10, 0, inf, 100, (0, 0)),
        ((0, nan, 0), 10, 0, 0, 100, (0, 0)),
        ((0, 0), 10, 0, 0, 100, (0, 0)),
        ((0, 0, 0), 10, 0, 0, 100, (0, inf)),
    ],
)
def test_rejects_degenerate_camera(args):
    with pytest.raises(ValueError):
        Camera(*args)


def test_is_frozen():
    with pytest.raises(FrozenInstanceError):
        camera().yaw = 5
