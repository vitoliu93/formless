import json
from dataclasses import dataclass
from math import comb, cos, radians, sin
from pathlib import Path

Point = tuple[float, float]


def between(a: Point, b: Point, t: float = 0.5) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


@dataclass(frozen=True)
class Side:
    shoulder: Point
    elbow: Point
    wrist: Point
    hand: Point
    hip: Point
    knee: Point
    ankle: Point
    heel: Point
    toe: Point

    def masses(self):
        return (
            (3, between(self.shoulder, self.elbow)),
            (1.5, between(self.elbow, self.wrist)),
            (0.5, between(self.wrist, self.hand)),
            (10, between(self.hip, self.knee, 0.45)),
            (4.5, between(self.knee, self.ankle, 0.45)),
            (1.5, between(self.ankle, between(self.toe, self.heel))),
        )


@dataclass(frozen=True)
class Pose:
    size: tuple[int, int]
    head: Point
    neck: Point
    waist: Point
    left: Side
    right: Side
    support: str
    lead: str | None = None
    pitch: float | None = None

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text())
        for side in ("left", "right"):
            data[side] = Side(**{k: tuple(v) for k, v in data[side].items()})
        for k in ("size", "head", "neck", "waist"):
            data[k] = tuple(data[k])
        return cls(**data)

    @property
    def shoulders(self):
        return between(self.left.shoulder, self.right.shoulder)

    @property
    def pelvis(self):
        return between(self.left.hip, self.right.hip)

    def side(self, name):
        return {"left": self.left, "right": self.right}[name]

    def center(self) -> Point:
        masses = (
            (8, self.head),
            (50, between(self.shoulders, self.pelvis)),
            *self.left.masses(),
            *self.right.masses(),
        )
        total = sum(w for w, _ in masses)
        return (
            sum(w * p[0] for w, p in masses) / total,
            sum(w * p[1] for w, p in masses) / total,
        )

    def contact(self):
        if self.support == "both":
            ends = [self.left.heel, self.left.toe, self.right.heel, self.right.toe]
            return min(ends), max(ends)
        foot = self.side(self.support)
        return tuple(sorted((foot.toe, foot.heel)))

    def projection(self):
        a, b = self.contact()
        x = self.center()[0]
        if b[0] == a[0]:
            raise ValueError("Contact needs a nonzero horizontal span")
        return between(a, b, (x - a[0]) / (b[0] - a[0])), a[0] <= x <= b[0]

    def action(self, head: float = 1.0):
        """The line of movement. `head` is the size of the head."""
        key = self.lead or self.support
        leg = self.side(key) if key != "both" else None
        crown = between(self.neck, self.head, 1.94)
        if self.pitch is not None:
            a = radians(self.pitch)
            tall = 97 * head
            crown = self.head[0] + tall * sin(a), self.head[1] - tall * cos(a)
        controls = [
            crown,
            self.head,
            self.shoulders,
            self.waist,
            leg.hip if leg else self.pelvis,
            leg.knee if leg else between(self.left.knee, self.right.knee),
            leg.ankle if leg else between(self.left.ankle, self.right.ankle),
            between(leg.heel, leg.toe, 0.4) if leg else between(*self.contact()),
        ]
        return curve(controls)


def curve(points: list[Point], steps=160):
    """Use the landmarks as Bézier controls rather than interpolation targets."""
    n = len(points) - 1
    result = []
    for i in range(steps + 1):
        t = i / steps
        weights = [comb(n, k) * (1 - t) ** (n - k) * t**k for k in range(n + 1)]
        result.append(
            (
                sum(w * p[0] for w, p in zip(weights, points)),
                sum(w * p[1] for w, p in zip(weights, points)),
            )
        )
    return result
