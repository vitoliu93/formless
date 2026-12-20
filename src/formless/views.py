"""Five orbit cameras on the one skeleton. Depth-sorted diagnostic drawing.

The cameras stand in the frame of the mannequin and turn about its own front.
docs/skeleton.md has the rules.
"""

import argparse
import itertools
import json
from dataclasses import dataclass, replace
from functools import lru_cache
from math import atan2, ceil, cos, degrees, dist, hypot, pi, radians, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .camera import Camera
from .detail import (
    AXIS,
    EARS,
    GIRDLE,
    HIPS,
    LINKS,
    NOSE,
    RIBS,
    SKULL,
    SPINE,
    Detail,
    cross,
    crown,
    frame,
    skeleton,
)
from .intent import unit
from .mannequin import FLAT, Build, Point

VIEWS = (
    ("正面", 0, 0),
    ("侧面", 90, 0),
    ("斜前方", 45, 0),
    ("俯视", 0, 38),
    ("仰视", 0, -38),
)
W, H = 470, 900
S = 3
AIM = 610
"""Height at which every camera looks."""
AWAY = 2490
FOCAL = 1550
BG = "#101923"
LINE = "#344352"
WHITE = "#e4edf0"
PALE = "#9bb3c6"
GOLD = "#ffac55"
BLUE = "#6fc7ff"
PINK = "#ff8892"
GUESS = "#b58cff"
OUT = Path("output/views")

BALL = 12
"""Radius of the largest mark of a joint."""
MARGIN = 6
"""Room in pixels between a drawn mark and the edge of a picture."""
TILE = 105
"""Side of one square of the ground."""
UP = (0, 1, 0)


@lru_cache
def font(n):
    return ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", n)


@dataclass(frozen=True)
class Body:
    """One figure to draw: its points and the frames of its three shells."""

    points: Detail
    torso: tuple
    hips: tuple
    head: tuple
    build: Build


def body(stance, build: Build = FLAT) -> Body:
    points = skeleton(stance, build)
    return Body(
        points,
        frame(points, "shoulder", "waist", "chest"),
        frame(points, "hip", "pelvis", "waist"),
        crown(stance),
        build,
    )


def level(v):
    if hypot(v[0], v[2]) < 1e-6:
        raise ValueError("骨盆或肩没有水平方向，判断不出人朝哪")
    return unit((v[0], 0, v[2]))


def facing(points) -> float:
    """The yaw of a camera that stands in front of the figure.

    The hips and the shoulders give the line across the body. At turn 0 the figure
    faces the viewer and `right` is picture right.
    """
    lines = [
        level(tuple(b - a for a, b in zip(points[f"left.{k}"], points[f"right.{k}"])))
        for k in ("hip", "shoulder")
    ]
    side = level(tuple(a + b for a, b in zip(*lines, strict=True)))
    ahead = cross(side, UP)
    return degrees(atan2(ahead[0], ahead[2]))


@dataclass(frozen=True)
class Stage:
    """Where the five cameras look, and the yaw of the one in front."""

    x: float
    z: float
    yaw: float
    away: float = AWAY

    def camera(self, yaw, pitch) -> Camera:
        return Camera(
            (self.x, AIM, self.z),
            self.away,
            self.yaw + yaw,
            pitch,
            FOCAL,
            (W / 2, H / 2),
        )

    def cameras(self) -> list[Camera]:
        return [self.camera(yaw, pitch) for _, yaw, pitch in VIEWS]

    def ground(self, a, b) -> Point:
        """A point of the ground: `a` to the right of the front camera, `b` to it."""
        c, s = cos(radians(self.yaw)), sin(radians(self.yaw))
        return self.x + a * c + b * s, 0.0, self.z - a * s + b * c


def rings(shown: Body):
    """The drawn trunk: for the chest and for the hips, rings of 32 points."""
    p, build = shown.points, shown.build
    for low, high, axes, wide, levels in (
        ("waist", "chest", shown.torso, build.shoulder, RIBS),
        ("pelvis", "waist", shown.hips, build.pelvis, HIPS),
    ):
        at = placed(p[low], axes, (wide, dist(p[low], p[high]), wide))
        yield [
            [at((rx * cos(i * pi / 16), t, rz * sin(i * pi / 16))) for i in range(32)]
            for t, rx, rz in levels
        ]


def skull(shown: Body):
    """The drawn head: a point of its surface by two angles, and a point by place."""
    head = placed(shown.points["head"], shown.head, (hypot(*shown.build.temple),) * 3)

    def at(a, b):
        return head(
            (SKULL[0] * cos(a) * sin(b), SKULL[1] * sin(a), SKULL[2] * cos(a) * cos(b))
        )

    return at, head


def drawn(shown: Body):
    """Everything that `render` draws of a figure: a point and the radius of its mark."""
    yield from ((q, BALL) for q in shown.points.values())
    for shell in rings(shown):
        yield from ((q, 1.7) for ring in shell for q in ring)
    at, head = skull(shown)
    yield from (
        (at(i * pi / 20, j * pi / 16), 1.4) for i in range(-10, 11) for j in range(32)
    )
    yield head(NOSE), 2.8
    yield from ((head(ear), 8.4) for ear in EARS)


def stage(bodies) -> Stage:
    """Cameras about the first figure, moved back until every drawn mark is inside."""
    first = bodies[0].points
    set_up = Stage(first["pelvis"][0], first["pelvis"][2], facing(first))
    cloud = [mark for shown in bodies for mark in drawn(shown)]

    def inside(cam):
        for q, r in cloud:
            u, v, z = cam.project(q)
            pad = MARGIN + cam.focal * r / z
            if not (pad < u < W - pad and pad < v < H - pad):
                return False
        return True

    def fits(tried):
        return all(map(inside, tried.cameras()))

    if not fits(set_up):
        x, z = (
            (min(c) + max(c)) / 2 for c in ([q[i] for q, _ in cloud] for i in (0, 2))
        )
        set_up = replace(set_up, x=x, z=z)
    while not fits(set_up):
        set_up = replace(set_up, away=set_up.away * 1.02)
    return set_up


def blend(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))


def placed(origin, axes, sizes):
    def at(q):
        return tuple(
            o + sum(k * c * axis[i] for k, c, axis in zip(sizes, q, axes, strict=True))
            for i, o in enumerate(origin)
        )

    return at


def sticks(points: Detail, tube, ball):
    """The skeleton: pale limbs, the `left` arm in gold, pink spine, blue girdle."""
    fine = {"sternum", "xiphoid", "sacrum", *SPINE}
    arm = {f"left.{k}" for k in ("shoulder", "elbow", "wrist", "hand")}
    for side in ("left", "right"):
        for chain, thick in (
            ("shoulder elbow wrist hand", 5.6),
            ("hip knee ankle", 5.6),
        ):
            names = [f"{side}.{k}" for k in chain.split()]
            for a, b in itertools.pairwise(names):
                hot = a in arm
                tube(points[a], points[b], 7 if hot else thick, GOLD if hot else PALE)
        for a, b in (("ankle", "heel"), ("heel", "toe"), ("toe", "ankle")):
            tube(points[f"{side}.{a}"], points[f"{side}.{b}"], 5.6, PALE)
    tube(points["left.hip"], points["right.hip"], 5.6, PALE)
    for a, b in LINKS:
        key = b.split(".")[-1]
        if b in fine and a in ("head", *fine):
            c, r = (PINK, 4.9) if a not in ("T3", "sternum") else (PALE, 2.8)
        elif b.count(".") == 2:
            c, r = GOLD if b.startswith("left.") else WHITE, 2.1
        elif key in GIRDLE or key == "shoulder" or a == "sternum":
            c, r = BLUE, 4.2 if key == "ac" else 2.8
        else:
            c, r = PALE, 2.8
        tube(points[a], points[b], r, c)
    for name, p in points.items():
        key = name.split(".")[-1]
        if name == "head":
            continue
        rim = GUESS if name in points.inferred else None
        if name.count(".") == 2:
            ball(p, 3.5, rim)
        elif name in fine and name not in ("sternum", "xiphoid"):
            ball(p, 7, PINK)
        elif key in GIRDLE or name in fine:
            ball(p, 6.3, rim or BLUE)
        elif name in AXIS:
            ball(p, 8.4, WHITE)
        else:
            small = key in ("toe", "heel", "hand", "wrist")
            ball(p, 8.4 if small else BALL, GOLD if name in arm else WHITE)


def render(cam: Camera, shown: Body, set_up: Stage, scale=S) -> Image.Image:
    """One camera's picture of one figure on the ground of the stage."""
    im = Image.new("RGB", (W * scale, H * scale), BG)
    d = ImageDraw.Draw(im)

    def xy(q):
        return (round(q[0] * scale), round(q[1] * scale))

    for i in range(-3, 4):
        for a, b in (((i, -2.8), (i, 2.8)), ((-2.8, i), (2.8, i))):
            ends = [set_up.ground(TILE * u, TILE * v) for u, v in (a, b)]
            d.line([xy(cam.project(q)) for q in ends], "#223141", scale)
    queue = []

    def tube(a, b, r, c):
        n = max(1, ceil(dist(a, b) / 12.6))
        u = cam.project(a)
        for i in range(1, n + 1):
            v = cam.project(blend(a, b, i / n))
            queue.append(((u[2] + v[2]) / 2 - r, "line", [xy(u), xy(v)], c, r))
            u = v

    def ball(p, r, c):
        q = cam.project(p)
        queue.append((q[2] - r, "ball", xy(q), c, r))

    def loop(ring, c, r):
        for a, b in zip(ring, ring[1:] + ring[:1]):
            tube(a, b, r, c)

    sticks(shown.points, tube, ball)
    for shell in rings(shown):
        for ring in shell:
            loop(ring, "#718c9e", 1.7)
        for last, ring in itertools.pairwise(shell):
            for i in range(0, 32, 4):
                tube(last[i], ring[i], 1.4, "#50697c")
    surface, head = skull(shown)

    for i in range(-10, 10):
        for j in range(32):
            a, b = (i + 0.5) * pi / 20, (j + 0.5) * pi / 16
            corners = [
                cam.project(surface(x * pi / 20, y * pi / 16))
                for x, y in [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            ]
            k = 0.52 + 0.22 * sin(a) + 0.18 * cos(a) * cos(b) - 0.12 * cos(a) * sin(b)
            color = tuple(round(v * k) for v in (177, 202, 218))
            depth = sum(q[2] for q in corners) / 4
            queue.append((depth, "face", [xy(q) for q in corners], color, 0))
    for a in (0, 0.42):
        loop([surface(a, j * pi / 32) for j in range(64)], WHITE, 1.4)
    for i in range(-9, 9):
        tube(surface(i * pi / 20, 0), surface((i + 1) * pi / 20, 0), 1.4, WHITE)
    for q in [surface(0.08, 0), surface(-0.25, 0.16), surface(-0.25, -0.16)]:
        tube(q, head(NOSE), 2.8, WHITE)
    for ear in EARS:
        ball(head(ear), 8.4, PALE)

    for z, kind, spots, c, r in sorted(queue, key=lambda a: -a[0]):
        radius = max(1, round(scale * cam.focal * r / z))
        if kind == "face":
            d.polygon(spots, c)
        elif kind == "line":
            d.line(spots, c, 2 * radius)
            for spot in spots:
                d.circle(spot, radius, c)
        else:
            d.circle(spots, radius, c or WHITE, BG, width=scale)
            if radius > 3 * scale:
                d.circle(spots, radius * 0.37, BG)
    return im


def board(rows, path):
    """Each row: a label and a figure. All rows share the cameras of the first."""
    top, side = 120, 60
    page = Image.new("RGB", (side + W * len(VIEWS), top + H * len(rows)), BG)
    d = ImageDraw.Draw(page)

    def text(x, y, s, n=28, c=WHITE):
        d.text((x, y), s, c, font=font(n), anchor="mm")

    for i, (label, c) in enumerate(
        (
            ("橙：left 一侧的手臂", GOLD),
            ("粉：脊柱", PINK),
            ("蓝：肩带", BLUE),
            ("紫：推定的点", GUESS),
        )
    ):
        text(side + W * (i + 0.5), 34, label, 26, c)
    set_up = stage([shown for _, shown in rows])
    for i, ((name, yaw, pitch), cam) in enumerate(
        zip(VIEWS, set_up.cameras(), strict=True)
    ):
        x = side + i * W
        text(x + W / 2, 88, f"{name}  {abs(pitch or yaw)}°")
        for j, (_, shown) in enumerate(rows):
            im = render(cam, shown, set_up)
            page.paste(im.resize((W, H), Image.Resampling.LANCZOS), (x, top + j * H))
        d.line((x, 60, x, page.height), LINE, 2)
    for j, (label, _) in enumerate(rows):
        d.line((0, top + j * H, page.width, top + j * H), LINE, 2)
        for k, char in enumerate(label):
            text(side / 2, top + (j + 0.5) * H + 34 * (k - len(label) / 2), char)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path)


def main(argv=None):
    from .builds import BUILDS, LABELS
    from .intent import stand
    from .poses import POSES
    from .space import INTENTS

    intents = INTENTS | POSES
    parser = argparse.ArgumentParser(description="Draw a pose from five cameras.")
    parser.add_argument("pose", choices=intents)
    parser.add_argument("--build", choices=BUILDS, default="standard")
    args = parser.parse_args(argv)
    build = BUILDS[args.build]
    try:
        shown = body(stand(intents[args.pose], build=build), build)
    except ValueError as error:
        parser.error(f"{args.pose}（{args.build}）：{error}")
    name = args.pose if args.build == "standard" else f"{args.pose}-{args.build}"
    board([(LABELS[args.build], shown)], OUT / f"{name}.png")
    report = {
        "build": args.build,
        "points": shown.points,
        "inferred": sorted(shown.points.inferred),
    }
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
