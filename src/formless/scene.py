"""Light colours and the painted sky and ground."""

import math
import random
from dataclasses import dataclass

from .paint import Coat, Painting
from .stances import GROUND
from .stroke import Sample, Stroke

SIZE = (2000, 2920)
# The horizon is a fraction of the height. It sits above the figure's ground line.
HORIZON = 0.76
GROUND_LINE = 2 * GROUND / SIZE[1]
CLEAR_WIDTH = 0.34
LEVELS = 14


def _rgb(color):
    if not isinstance(color, str) or len(color) != 7 or color[0] != "#":
        raise ValueError(f"Expected #rrggbb color, got {color!r}")
    return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))


def _hex(rgb):
    return "#" + "".join(f"{max(0, min(255, round(c))):02x}" for c in rgb)


def _mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _scale(rgb, k):
    return tuple(c * k for c in rgb)


def _luma(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


@dataclass(frozen=True)
class Light:
    sun: tuple[float, float, float]
    sun_ink: str
    sky_ink: str
    ground_ink: str
    haze: float

    def __post_init__(self):
        if len(self.sun) != 3 or not abs(math.hypot(*self.sun) - 1) <= 1e-3:
            raise ValueError("sun must be a unit vector")
        for ink in (self.sun_ink, self.sky_ink, self.ground_ink):
            _rgb(ink)
        if not 0 <= self.haze <= 1:
            raise ValueError("haze must be between 0 and 1")


def _unit(x, y, z):
    n = math.hypot(x, y, z)
    return x / n, y / n, z / n


LIGHTS = {
    "backlit": Light(_unit(0.3, 0.5, -0.8), "#ffe6a6", "#c4877a", "#5e4638", 0.1),
    "overcast": Light(_unit(0.1, 0.9, 0.4), "#dcdedd", "#b4bcc2", "#8d8f89", 0.9),
    "side": Light(_unit(-0.85, 0.4, 0.34), "#f7e8c4", "#93b1cc", "#8a7454", 0.25),
}

LABELS = {"backlit": "逆光", "overcast": "阴天", "side": "侧光"}


def shadow_ink(light: Light) -> str:
    ground = _rgb(light.ground_ink)
    tinted = _mix(ground, _rgb(light.sky_ink), 0.3)
    target = _luma(ground) * (1 - (0.46 - 0.3 * light.haze))
    return _hex(_scale(tinted, target / max(_luma(tinted), 1e-6)))


def sun_point(light: Light, size, horizon=HORIZON):
    """Where the sun sits on the canvas."""
    w, h = size
    height = max(0.0, min(1.0, light.sun[1]))
    return w * (0.5 + 0.4 * light.sun[0]), h * horizon * (1 - 0.85 * height)


def _sky_tone(light, x, y, size, horizon):
    """How much sunlight reaches a point of the sky, and how bright it is."""
    sx, sy = sun_point(light, size, horizon)
    reach = 0.42 * size[1] * horizon
    far = math.hypot(x - sx, y - sy) / reach
    clear = 1 - light.haze
    return clear * math.exp(-far * far), 1 - 0.28 * clear * min(1.0, far / 1.8)


def _sky_color(light, glow, value):
    color = _mix(_rgb(light.sky_ink), _rgb(light.sun_ink), glow)
    return _scale(color, value)


def _stroke(rng, x0, y0, x1, y1, diameter, pressure, bend):
    n = 7
    bow = rng.uniform(-bend, bend) * diameter
    speed = rng.uniform(700, 1100) * diameter / 150
    duration = max(math.hypot(x1 - x0, y1 - y0) / speed, 0.05)
    samples = []
    for i in range(n):
        t = i / (n - 1)
        swell = math.sin(math.pi * t)
        samples.append(
            Sample(
                x0 + (x1 - x0) * t + rng.uniform(-0.05, 0.05) * diameter,
                y0 + (y1 - y0) * t + bow * swell + rng.uniform(-0.06, 0.06) * diameter,
                max(0.0, min(1.0, pressure * (0.78 + 0.22 * swell))),
                duration * t,
            )
        )
    return Stroke(tuple(samples))


def _rows(rng, box, diameter, length, gap, slope, wander):
    """Short slanted pieces that cover a box, row by row."""
    x0, y0, x1, y1 = box
    y = y0
    while y < y1:
        x = x0 - rng.uniform(0, length)
        while x < x1:
            run = length * rng.uniform(0.7, 1.3)
            tilt = run * (slope + rng.uniform(-wander, wander))
            mid = y + rng.uniform(-0.2, 0.2) * diameter
            yield x, mid - tilt / 2, x + run, mid + tilt / 2
            x += run * rng.uniform(0.72, 0.9)
        y += gap


def backdrop(
    light: Light,
    size=SIZE,
    horizon=HORIZON,
    seed=0,
    clear_width=CLEAR_WIDTH,
) -> Painting:
    """Paint sky and ground. horizon and clear_width are fractions of the canvas."""
    if not 0 < horizon < 1:
        raise ValueError("horizon must be between 0 and 1")
    if not 0 <= clear_width < 1:
        raise ValueError("clear_width must be between 0 and 1")
    w, h = size
    unit = w / SIZE[0]
    line = h * horizon
    rng = random.Random(seed)
    clear = 1 - light.haze

    def quietness(x0, x1):
        """1 in the middle of the reserved strip, falling to 0 at its sides."""
        if not clear_width:
            return 0.0
        off = abs((x0 + x1) / 2 - w / 2) / (w * clear_width / 2)
        return max(0.0, min(1.0, (1.25 - off) * 2))

    coats = []

    def add(strokes, ink, diameter, wet, cover):
        if strokes:
            coats.append(Coat(tuple(strokes), ink, diameter * unit, wet, cover))

    def sky(diameter, length, gap, wet, cover, vary, calm):
        d = diameter * unit
        bins = {}
        box = (0, 0, w, line)
        for x0, y0, x1, y1 in _rows(
            rng, box, d, length * unit, gap * unit, -0.05, 0.05
        ):
            quiet = quietness(x0, x1) if calm else 0.0
            if rng.random() < 0.75 * quiet:
                continue
            glow, value = _sky_tone(light, (x0 + x1) / 2, (y0 + y1) / 2, size, horizon)
            value *= 1 + rng.uniform(-vary, vary)
            key = round(glow * LEVELS), round(value * LEVELS * 2), quiet > 0.5
            bins.setdefault(key, []).append(
                _stroke(rng, x0, y0, x1, y1, d, rng.uniform(0.7, 0.95), 0.12)
            )
        inks = [
            (_sky_color(light, g / LEVELS, v / LEVELS / 2), quiet, strokes)
            for (g, v, quiet), strokes in bins.items()
        ]
        # Paint the dark patches first so that the light ones stay clean.
        for color, quiet, strokes in sorted(inks, key=lambda item: _luma(item[0])):
            add(strokes, _hex(color), diameter, wet, cover * (0.5 if quiet else 1))

    sky(230, 430, 100, 0.65, 1.0, 0.0, False)
    sky(95, 320, 140, 0.45, 0.6, 0.02 + 0.05 * clear, True)

    ground = _rgb(light.ground_ink)

    def land(diameter, length, gap, wet, cover, shade, calm, top, slope, wander):
        d = diameter * unit
        strokes, faint = [], []
        box = (0, line + top * d, w, h + 0.3 * d)
        for x0, y0, x1, y1 in _rows(
            rng, box, d, length * unit, gap * unit, slope, wander
        ):
            quiet = quietness(x0, x1) if calm else 0.0
            if rng.random() < 0.7 * quiet:
                continue
            if rng.random() < quiet:
                faint.append(_stroke(rng, x0, y0, x1, y1, d, 0.45, 0.1))
            else:
                pressure = rng.uniform(0.6, 0.95)
                strokes.append(_stroke(rng, x0, y0, x1, y1, d, pressure, 0.2))
        ink = _hex(_scale(ground, shade))
        add(strokes, ink, diameter, wet, cover)
        add(faint, ink, diameter, wet, cover * 0.45)

    # Two passes, so that no paper shows through the ground.
    land(170, 480, 70, 0.3, 1.0, 1.0, False, 0.4, 0.0, 0.03)
    land(130, 400, 75, 0.2, 1.0, 1.0, False, 0.7, 0.0, 0.03)
    contrast = 0.1 + 0.15 * clear
    for shade, diameter, length, gap in (
        (1 - contrast, 60, 220, 95),
        (1 + contrast, 42, 170, 110),
        (1 - 1.5 * contrast, 22, 110, 115),
    ):
        land(diameter, length, gap, 0.0, 0.8, shade, True, 0.8, 0.03, 0.2)

    # Where the strokes leave a gap, the paper must not shine.
    paper = _hex(_sky_color(light, 0.0, 1 - 0.14 * clear))
    return Painting((w, h), tuple(coats), paper=paper, seed=seed)
