from dataclasses import dataclass
from math import ceil, hypot, isfinite

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Sample:
    x: float
    y: float
    pressure: float
    time_s: float

    def __post_init__(self):
        if not all(map(isfinite, (self.x, self.y, self.pressure, self.time_s))):
            raise ValueError("Sample values must be finite")
        if not 0 <= self.pressure <= 1 or self.time_s < 0:
            raise ValueError("Invalid pressure or time")


@dataclass(frozen=True)
class Stroke:
    samples: tuple[Sample, ...]

    def __post_init__(self):
        if not self.samples:
            raise ValueError("A stroke needs at least one sample")
        if any(b.time_s <= a.time_s for a, b in zip(self.samples, self.samples[1:])):
            raise ValueError("Time must increase within a stroke")


def draw(image: Image.Image, stroke: Stroke, diameter: float, color: str) -> None:
    if not isfinite(diameter) or diameter <= 0:
        raise ValueError("Diameter must be positive")
    pen = ImageDraw.Draw(image)

    def dab(x, y, pressure):
        if pressure > 0:
            pen.circle((x, y), radius=pressure * diameter / 2, fill=color)

    a = stroke.samples[0]
    dab(a.x, a.y, a.pressure)
    for b in stroke.samples[1:]:
        steps = max(1, ceil(hypot(b.x - a.x, b.y - a.y) * 2))
        for i in range(1, steps + 1):
            t = i / steps
            dab(
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.pressure + (b.pressure - a.pressure) * t,
            )
        a = b
