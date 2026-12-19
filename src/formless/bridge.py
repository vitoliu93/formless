"""Carry a posed mannequin into the frame of the fine rig. docs/bridge.md has the rules.

In: picture units, sides named from the front view. Out: mm, the subject's own sides,
+X to the subject's left, +Y up, +Z ahead, the pelvis above the origin.
"""

import argparse
import itertools
import json
from dataclasses import replace
from functools import partial
from math import dist, hypot, sumprod
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .body3d import BODY, SPINE
from .hands3d import FINGERS, RIGHT_BEND, cross, finger, unit
from .mannequin import FLAT, Build, Depth, Point, solve
from .rig3d import BONES, HEAD, POSE
from .views import BG, GOLD, LINE, PALE, VIEWS, WHITE, H, W, camera, render

MM = HEAD[1] / (FLAT.ankle + sum(FLAT.leg) + sum(FLAT.spine))
"""One scale for every build: an upright FLAT is as tall as the fine rig."""
OWN = {"right": "left", "left": "right"}
"""The mannequin's side name to the subject's own side. facing() proves it."""
AXIAL = ("pelvis", "waist", "chest", "neck", "head")
LIMBS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "toe")
KNUCKLE = "middle.mcp"
FINGER = hypot(*finger("index", RIGHT_BEND["index"])[-1]) / hypot(*FINGERS["middle"][0])
"""Wrist to a relaxed fingertip, as a multiple of wrist to knuckle."""
SHOULDERS = (POSE["left.shoulder"][1] + POSE["right.shoulder"][1]) / 2
REST = (
    POSE["pelvis"][1],
    POSE["waist"][1],
    SHOULDERS,
    POSE["neck"][1],
    HEAD[1],
)
UP = (0, 1, 0)
GUESS = "#b58cff"
OUT = Path("output/bridge")


class Fine(dict[str, Point]):
    """Points by name. `inferred` names those the mannequin does not have."""

    def __init__(self, points, inferred):
        super().__init__(points)
        self.inferred = frozenset(inferred)


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def level(v):
    if hypot(v[0], v[2]) < 1e-6:
        raise ValueError("骨盆、肩或脚没有水平方向，判断不出人朝哪")
    return unit((v[0], 0, v[2]))


def facing(points) -> tuple[Point, Point]:
    """The subject's own left and ahead, level, in the mannequin's frame.

    The hips and the shoulders give the line across the body. The side names give
    its sense: at turn 0 the figure faces the viewer and `right` is picture right.
    The feet must agree, or the names are not the mannequin's.
    """
    lines = [
        level(minus(points[f"right.{k}"], points[f"left.{k}"]))
        for k in ("hip", "shoulder")
    ]
    left = level(tuple(a + b for a, b in zip(*lines, strict=True)))
    ahead = cross(left, UP)
    feet = [
        sumprod(level(minus(points[f"{side}.toe"], points[f"{side}.heel"])), ahead)
        for side in OWN
    ]
    if sum(feet) / 2 < -0.5:
        raise ValueError("脚尖朝向身体背面：左右的命名与通用人形不符")
    return left, ahead


def check(points, build):
    for side in OWN:
        for names, lengths in (
            (("shoulder", "elbow", "wrist", "hand"), build.arm),
            (("hip", "knee", "ankle"), build.leg),
        ):
            for (a, b), length in zip(itertools.pairwise(names), lengths, strict=True):
                if abs(dist(points[f"{side}.{a}"], points[f"{side}.{b}"]) - length) > 1:
                    raise ValueError(f"{side}.{a} 到 {side}.{b} 的长度与比例不符")


def along(line, height):
    """The point of the mannequin's spine that lies as high as `height` in the rig."""
    for i, (low, high) in enumerate(itertools.pairwise(REST)):
        if height <= high:
            t = (height - low) / (high - low)
            return tuple(a + t * (b - a) for a, b in zip(*line[i : i + 2], strict=True))
    raise ValueError("高度超出头心")


def fine(points: dict[str, Point], build: Build = FLAT) -> Fine:
    """Every joint of a solved mannequin, with the names and the axes of the fine rig."""
    check(points, build)
    axes = facing(points)
    left, ahead = axes
    origin = points["pelvis"]

    def carry(p):
        d = minus(p, origin)
        return MM * sumprod(d, left), MM * p[1], MM * sumprod(d, ahead)

    out = {k: carry(points[k]) for k in AXIAL}
    guess = {}
    for side, own in OWN.items():
        out |= {f"{own}.{k}": carry(points[f"{side}.{k}"]) for k in LIMBS}
        wrist, palm = out[f"{own}.wrist"], carry(points[f"{side}.hand"])
        out[f"{own}.{KNUCKLE}"] = palm
        guess[f"{own}.index"] = tuple(
            a + FINGER * (b - a) for a, b in zip(wrist, palm, strict=True)
        )
    line = [out[k] for k in AXIAL]
    guess |= {k: along(line, BODY[k][1]) for k in (*SPINE, "sacrum")}
    return Fine(out | guess, guess)


def frame(origin, across, up, rest, scale, stretch):
    """Map the rest space of the fine rig onto one part of the posed body."""
    y = unit(up)
    x = unit(minus(across, tuple(sumprod(across, y) * c for c in y)))
    z = cross(x, y)

    def placed(q):
        a, b, c = minus(q, rest)
        return tuple(
            o + scale * (a * u + c * w) + stretch * b * v
            for o, u, v, w in zip(origin, x, y, z, strict=True)
        )

    return placed


def shell(stance, points, joints, build):
    """Where the drawn ribs, pelvis and skull go."""
    from .intent import nod

    def part(low, high, pair, rest):
        a, b = (f"{side}.{pair}" for side in ("left", "right"))
        across, up = minus(joints[a], joints[b]), minus(joints[high], joints[low])
        width = hypot(*across) / dist(POSE[a], POSE[b])
        stretch = hypot(*up) / (rest[1] - rest[0])
        return frame(joints[low], across, up, (0, rest[0], 0), width, stretch)

    axes = facing(points)

    def turned(v):
        return sumprod(v, axes[0]), v[1], sumprod(v, axes[1])

    _, beside, jaw = nod(replace(stance, depth=stance.depth or Depth()), "right")
    size = hypot(*build.temple) / hypot(*FLAT.temple)
    crown = tuple(-c for c in turned(jaw))
    return {
        "torso": part("waist", "chest", "shoulder", REST[1:3]),
        "hips": part("pelvis", "waist", "hip", REST[:2]),
        "head": frame(joints["head"], turned(beside), crown, HEAD, size, size),
    }


def bones():
    for a, b in BONES:
        if b.endswith(".index"):
            side = b.split(".")[0]
            yield from itertools.pairwise((a, f"{side}.{KNUCKLE}", b))
        else:
            yield a, b


def sticks(joints, tube, ball):
    arm = [f"left.{k}" for k in ("shoulder", "elbow", "wrist", KNUCKLE)]
    for a, b in bones():
        hot = a in arm and b != "neck"
        if b in joints.inferred:
            tube(joints[a], joints[b], 5, GUESS)
        else:
            thick = 10 if hot else 3 if a in AXIAL and b in AXIAL else 8
            tube(joints[a], joints[b], thick, GOLD if hot else PALE)
    for name, p in joints.items():
        if name in joints.inferred:
            ball(p, 9, GUESS)
        elif name != "head":
            small = name.endswith(("toe", "heel", "mcp"))
            ball(p, 12 if small else 17, GOLD if name in arm else WHITE)


def cameras(figures):
    """The five cameras of views.py, moved back together until every point is inside."""
    cams = [camera(yaw, pitch) for _, yaw, pitch in VIEWS]
    cloud = [p for points in figures for p in points.values()]
    for points in figures:
        x, y, z = points["head"]
        cloud += [(x + a, y + b, z + a) for a in (-120, 120) for b in (-120, 120)]

    def inside(cam):
        spots = [cam.project(p) for p in cloud]
        return all(12 < u < W - 12 and 12 < v < H - 12 for u, v, _ in spots)

    if not all(map(inside, cams)):
        x, z = ((min(c) + max(c)) / 2 for c in ([p[i] for p in cloud] for i in (0, 2)))
        cams = [replace(cam, target=(x, cam.target[1], z)) for cam in cams]
    while not all(map(inside, cams)):
        cams = [replace(cam, distance=cam.distance * 1.02) for cam in cams]
    return cams


def board(rows, path):
    """Each row: a label, its points, and what render() needs to draw it."""
    top, side, scale = 120, 60, 3
    page = Image.new("RGB", (side + W * len(VIEWS), top + H * len(rows)), BG)
    d = ImageDraw.Draw(page)

    def text(x, y, s, n=28, c=WHITE):
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", n)
        d.text((x, y), s, c, font=font, anchor="mm")

    text(side + W / 2, 34, "橙：人物自己的左臂", 26, GOLD)
    text(side + W * 1.5, 34, "紫：推定的点", 26, GUESS)
    cams = cameras([points for _, points, _ in rows])
    for i, ((name, yaw, pitch), cam) in enumerate(zip(VIEWS, cams, strict=True)):
        x = side + i * W
        text(x + W / 2, 88, f"{name}  {abs(pitch or yaw)}°")
        for j, (_, _, how) in enumerate(rows):
            im = render(cam, scale=scale, touching=False, **how)
            page.paste(im.resize((W, H), Image.Resampling.LANCZOS), (x, top + j * H))
        d.line((x, 60, x, page.height), LINE, 2)
    for j, (label, _, _) in enumerate(rows):
        d.line((0, top + j * H, page.width, top + j * H), LINE, 2)
        for k, char in enumerate(label):
            text(side / 2, top + (j + 0.5) * H + 34 * (k - len(label) / 2), char)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path)


def row(label, stance, build: Build = FLAT):
    points = solve(stance, build)
    joints = fine(points, build)
    how = {"skeleton": partial(sticks, joints), **shell(stance, points, joints, build)}
    return label, joints, how


def hanging():
    """The first frame of the arm-raising film."""
    from .body_study import anatomy
    from .lift import sample

    points, torso, _ = sample(0)
    return (
        "抬手首帧",
        points,
        {"skeleton": partial(anatomy, points=points), "torso": torso},
    )


def builds():
    try:
        from .builds import BUILDS
    except ModuleNotFoundError as error:
        if error.name != "formless.builds":
            raise
        return {"standard": FLAT}
    return BUILDS


def main(argv=None):
    from .intent import stand
    from .poses import POSES
    from .space import INTENTS

    intents, sizes = INTENTS | POSES, builds()
    parser = argparse.ArgumentParser(description="Draw a pose as the fine rig sees it.")
    parser.add_argument("pose", choices=intents)
    parser.add_argument("--build", choices=sizes, default="standard")
    parser.add_argument(
        "--lift",
        action="store_true",
        help="add the first frame of the arm-raising film",
    )
    args = parser.parse_args(argv)
    build = sizes[args.build]
    try:
        shown = row("通用人形", stand(intents[args.pose], build=build), build)
    except ValueError as error:
        parser.error(f"{args.pose}（{args.build}）：{error}")
    name = args.pose if args.build == "standard" else f"{args.pose}-{args.build}"
    path = OUT / f"{name}{'-lift' if args.lift else ''}.png"
    board([hanging(), shown] if args.lift else [shown], path)
    joints = shown[1]
    report = {"points_mm": joints, "inferred": sorted(joints.inferred)}
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(path)


if __name__ == "__main__":
    main()
