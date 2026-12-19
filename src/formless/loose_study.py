"""Put the loose drawing beside the sketch it comes from. docs/loose.md is the contract."""

import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import pairwise
from math import atan2, cos, degrees, floor, hypot, inf, isfinite, radians, sin
from pathlib import Path
from random import Random

from PIL import Image, ImageChops, ImageDraw, ImageOps

from .builds import BUILDS
from .figure import S, resample
from .intent import dot, minus, plus, unit
from .lens import pivot, shot
from .mannequin import FLAT, heading, solve
from .mypaint import render
from .pose_study import CJK, INK, JADE, PAPER, RED, font
from .poses import LABELS, POSES
from .replay import Recording
from .sound import bend
from .space import TURNED
from .stances import build as front
from .standing import checked_pose
from .triptych import board, named

OUT = Path("output/loose")
NAMES = [*TURNED, *POSES]
TITLES = {
    "waiting": "等待",
    "looking": "眺望",
    "wind": "迎风",
    "quiet": "静候",
    "hope": "是你吗",
    "late": "迟了",
} | LABELS
SHEETS = {"sketch": "原始速写", "loose": "写意稿"}
JOINTS = {
    "left_elbow": "左肘",
    "right_elbow": "右肘",
    "left_knee": "左膝",
    "right_knee": "右膝",
    "head": "头的俯仰",
}
STRAIGHT = 3
"""A joint that bends less than this has no plane of its own to turn in."""
SLACK = 30
"""Some arms hang with the elbow bent back by less than this. A turn bends them forward."""
CELL = 16
ASKEW = 20
"""How many points of distance a line costs that runs square to the stroke."""


def angle(text):
    try:
        value = float(text)
    except ValueError:
        value = inf
    if not isfinite(value):
        raise argparse.ArgumentTypeError(f"需要一个角度（数字），不能是 {text}")
    return value


def pose_name(text):
    if text not in NAMES:
        raise argparse.ArgumentTypeError(f"没有姿态 {text}，可选：{'、'.join(NAMES)}")
    return text


def joint_turn(text):
    joint, equals, value = text.partition("=")
    if not equals:
        raise argparse.ArgumentTypeError(f"需要写成 JOINT=DEG，不能是 {text}")
    if joint not in JOINTS:
        raise argparse.ArgumentTypeError(f"没有关节 {joint}，可选：{'、'.join(JOINTS)}")
    return joint, angle(value)


# Turn one joint


def vector(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def turned(v, axis, deg):
    c, s = cos(radians(deg)), sin(radians(deg))
    out = plus(tuple(c * a for a in v), vector(axis, v), s)
    return plus(out, axis, dot(v, axis) * (1 - c))


def put(rows, i, row):
    return tuple(tuple(row) if k == i else old for k, old in enumerate(rows))


def hinge(points, names, toward, deg, label):
    """The axis of a joint. A positive turn bends it more."""
    a, b, c = (points[k] for k in names)
    now = bend(a, b, c)
    upper, lower = unit(minus(b, a)), unit(minus(c, b))
    own, axis = vector(upper, lower), vector(upper, toward)
    straight = now < STRAIGHT
    if straight and hypot(*axis) < 0.1:
        axis = vector(upper, (0, 1, 0))
    elif STRAIGHT <= now < SLACK and dot(own, axis) < -0.5 * hypot(*own) * hypot(*axis):
        now = -now
    elif not straight:
        axis = own
    if not min(0, now) <= now + deg <= 180:
        raise ValueError(f"{label}现在弯 {now:.1f}°，不能再转 {deg:g}°")
    return unit(axis)


def bend_elbow(s, i, side, deg, build):
    points, d = solve(s, build), s.depth
    chest = radians(d.turn[1])
    names = [f"{side}.{k}" for k in ("shoulder", "elbow", "wrist", "hand")]
    ahead = -sin(chest), 0, cos(chest)
    axis = hinge(points, names[:3], ahead, deg, JOINTS[f"{side}_elbow"])
    new = [
        heading((0, 0, 0), turned(minus(points[b], points[a]), axis, deg))
        for a, b in pairwise(names[1:])
    ]
    arm = s.arms[i][0], *(a for a, _ in new)
    lean = d.arms[i][0], *(t for _, t in new)
    depth = replace(d, arms=put(d.arms, i, lean))
    return replace(s, arms=put(s.arms, i, arm), depth=depth)


def bend_knee(s, i, side, deg, build):
    """Turn the shin under a hip that stays. The foot leaves the ground with it."""
    points, d = solve(s, build), s.depth
    label = JOINTS[f"{side}_knee"]
    way = radians(d.feet[i])
    ahead = -cos(way), 0, sin(way)
    names = [f"{side}.{k}" for k in ("hip", "knee", "ankle")]
    axis = hinge(points, names, tuple(-c for c in ahead), deg, label)
    old = minus(points[names[2]], points[names[1]])
    new = turned(old, axis, deg)
    lift = d.lift[i] + new[1] - old[1]
    if lift < 0:
        raise ValueError(f"{label}转 {deg:g}° 后，脚低于地面 {-lift:.1f}，请换一个角度")
    down = radians(d.droop[i])
    foot = turned(
        plus(tuple(cos(down) * c for c in ahead), (0, -sin(down), 0)), axis, deg
    )

    def clear(droop):
        t = radians(droop)
        low = min(x * sin(t) for x in (build.heel[0], build.toe[0]))
        return build.ankle + lift + low - build.ankle * cos(t) >= 0

    # The foot turns with the shin until its toe or its heel meets the ground.
    droop = degrees(atan2(-foot[1], dot(foot, ahead)))
    if not clear(droop):
        good, bad = 0.0, droop
        for _ in range(40):
            mid = (good + bad) / 2
            good, bad = (mid, bad) if clear(mid) else (good, mid)
        droop = good
    limb, lean = heading((0, 0, 0), new)
    depth = replace(
        d,
        legs=put(d.legs, i, (d.legs[i][0], lean)),
        lift=tuple(lift if k == i else v for k, v in enumerate(d.lift)),
        droop=tuple(droop if k == i else v for k, v in enumerate(d.droop)),
    )
    return replace(s, legs=put(s.legs, i, (s.legs[i][0], limb)), depth=depth)


def nudge(s, joint, deg, build=FLAT):
    """The same figure with one joint turned. The rest of the body stays in place."""
    if not deg:
        return s
    if joint == "head":
        return replace(s, pitch=s.pitch + deg)
    side, kind = joint.split("_")
    turn = {"elbow": bend_elbow, "knee": bend_knee}[kind]
    return turn(s, ("left", "right").index(side), side, deg, build)


def nudged_pose(s, build=FLAT):
    """Check the figure, but let it lose its balance: a study of lines may lift a foot."""
    try:
        return checked_pose(s, build)
    except ValueError as error:
        if any(not f.startswith("重心") for f in str(error).split("、")):
            raise
    p = front(s, build)
    for x, y in (p.head, *vars(p.left).values(), *vars(p.right).values()):
        if not (0 <= x < p.size[0] and 0 <= y < p.size[1]):
            raise ValueError("关节或脚掌超出画布")
    return p


# Draw


def posed(names, build, yaw):
    found = []
    for name, s in named(names, build).items():
        try:
            s = shot(s, yaw or 0, build)
            found.append((name, s, checked_pose(s, build)))
        except ValueError as error:
            raise ValueError(f"{name}：{error}") from error
    return {name: (s, p) for name, s, p in found}


def loosened(p, s, build):
    """The lines of a figure and the loose drawing made of them."""
    from .figure import lines
    from .loose import loose

    marks = lines(p, s, build=build)
    return marks, loose(marks, p, s)


def sketched(p, s, build):
    from .figure import figure

    return figure(p, s, build=build)[1]


def rendered(recordings):
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(render, recordings))


def canvas_scale(marks, sketch):
    """The size of the sketch over the size of its lines: they share one drawing."""
    tall = max(y for mark in marks for _, y in mark.points)
    full = max(q.y for stroke in sketch.strokes for q in stroke.samples)
    for by in (1, S):
        if abs(full / tall - by) < 0.05 * by:
            return by
    raise ValueError(f"figure.lines 与原始速写不是同一画幅：{tall:.0f} 对 {full:.0f}")


def ways(points):
    """Each point with the direction of its line there."""
    last = len(points) - 1
    for i, q in enumerate(points):
        a, b = points[max(0, i - 1)], points[min(last, i + 1)]
        long = hypot(b[0] - a[0], b[1] - a[1]) or 1
        yield q, ((b[0] - a[0]) / long, (b[1] - a[1]) / long)


def kinds(strokes, marks, by):
    """The kind of line that each stroke follows. A recording does not store it."""
    near = defaultdict(list)
    for mark in marks:
        points = resample(
            [(x * by / S, y * by / S) for x, y in mark.points], 2.0, False
        )
        for (x, y), way in ways(points):
            near[floor(x / CELL), floor(y / CELL)].append((x, y, way, mark.kind))
    known = list(dict.fromkeys(mark.kind for mark in marks))
    found = Counter()
    for stroke in strokes:
        samples = [(q.x / S, q.y / S) for q in stroke.samples]
        total = dict.fromkeys(known, 0.0)
        for (x, y), way in list(ways(samples))[:: max(1, len(samples) // 24)]:
            best = dict.fromkeys(known, float(CELL + ASKEW))
            cx, cy = floor(x / CELL), floor(y / CELL)
            for i in (cx - 1, cx, cx + 1):
                for j in (cy - 1, cy, cy + 1):
                    for a, b, to, kind in near.get((i, j), ()):
                        askew = abs(way[0] * to[1] - way[1] * to[0])
                        cost = hypot(a - x, b - y) + ASKEW * askew
                        best[kind] = min(best[kind], cost)
            for kind, cost in best.items():
                total[kind] += cost
        found[min(total, key=total.get)] += 1
    return found


def count(marks, sketch, recording):
    by = canvas_scale(marks, sketch)
    drawn = kinds(recording.strokes, marks, by)
    lines = Counter(mark.kind for mark in marks)
    return {
        "sketch": {
            "kinds": dict(lines),
            "lines": len(marks),
            "strokes": len(sketch.strokes),
        },
        "loose": {
            "kinds": {kind: drawn[kind] for kind in lines},
            "strokes": len(recording.strokes),
        },
    }


def replayed(recording, path):
    recording.save(path)
    return Recording.load(path)


def saved(image, path):
    image.save(path)
    print(path.resolve())


# The four commands


def pair(out, name, suffix, s, p, build):
    sketch = sketched(p, s, build)
    marks, recording = loosened(p, s, build)
    numbers = count(marks, sketch, recording)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{name}{suffix}"
    again = replayed(recording, Path(f"{stem}-loose.json"))
    images = rendered([sketch, again])
    saved(board(images, sketch.paper, SHEETS), Path(f"{stem}-pair.png"))
    saved(images[1], Path(f"{stem}-loose.png"))
    path = Path(f"{stem}-count.json")
    path.write_text(json.dumps(numbers, indent=2))
    for end in ("loose", "count"):
        print(Path(f"{stem}-{end}.json").resolve())


def sheet(out, names, suffix, poses, build):
    """Every figure in a column: the sketch above, the loose drawing below."""
    wide, tall, side, top = 700, 1022, 150, 70
    recordings = []
    for name in names:
        s, p = poses[name]
        recordings += [sketched(p, s, build), loosened(p, s, build)[1]]
    images = rendered(recordings)
    page = Image.new("RGB", (side + wide * len(names), top + 2 * tall), PAPER)
    d = ImageDraw.Draw(page)
    for row, (key, title) in enumerate(SHEETS.items()):
        label = title if CJK.exists() else key
        spot = side / 2, top + tall * (row + 0.5)
        d.text(spot, label, INK, font(15), "mm")
    for i, name in enumerate(names):
        label = TITLES[name] if CJK.exists() else name
        d.text((side + wide * (i + 0.5), top / 2), label, INK, font(20), "mm")
        for row in (0, 1):
            small = images[2 * i + row].resize((wide, tall), Image.Resampling.LANCZOS)
            page.paste(small, (side + wide * i, top + tall * row))
    out.mkdir(parents=True, exist_ok=True)
    saved(page, out / f"board{suffix}.png")


def blind(out, names, seed, poses, build, yaw):
    numbers = [f"{i:02}" for i in range(1, len(names) + 1)]
    if out.is_dir():
        left = {p.stem for p in out.glob("*.png") if re.fullmatch(r"\d{2,}", p.stem)}
        if extra := sorted(left - set(numbers)):
            raise ValueError(
                f"{out} 里有另一次盲测的图 {extra[0]}.png，请用 --out 换一个目录"
            )
    order = list(names)
    Random(seed).shuffle(order)
    images = rendered([loosened(poses[n][1], poses[n][0], build)[1] for n in order])
    out.mkdir(parents=True, exist_ok=True)
    for number, image in zip(numbers, images, strict=True):
        saved(image, out / f"{number}.png")
    key = {
        "seed": seed,
        "build": next(k for k, b in BUILDS.items() if b is build),
        "yaw": yaw or 0,
        "figures": dict(zip(numbers, order, strict=True)),
    }
    (out / "key.json").write_text(json.dumps(key, indent=2))
    print((out / "key.json").resolve())


def overlay(before, after, recording):
    """Both drawings on one page. A stroke that did not move turns dark."""
    dark, light = (
        Image.new("RGB", (1, 1), color).convert("L").getpixel((0, 0))
        for color in (recording.ink, recording.paper)
    )
    layers = [
        ImageOps.colorize(
            image.convert("L"), ink, "white", blackpoint=dark, whitepoint=light
        )
        for image, ink in ((before, RED), (after, JADE))
    ]
    return ImageChops.multiply(*layers)


def moved(out, name, suffix, joint, deg, s, build, yaw):
    about = pivot(solve(s, build))
    try:
        stances = [s, nudge(s, joint, deg, build)]
        stances = [shot(q, yaw or 0, build, about=about) for q in stances]
        poses = [nudged_pose(q, build) for q in stances]
    except ValueError as error:
        raise ValueError(f"{name} 的{JOINTS[joint]}转 {deg:g}°：{error}") from error
    recordings = [loosened(p, q, build)[1] for q, p in zip(stances, poses, strict=True)]
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{name}{suffix}-{joint}{deg:+g}"
    recordings = [
        replayed(r, out / f"{stem}-{when}.json")
        for when, r in zip(("before", "after"), recordings, strict=True)
    ]
    images = rendered(recordings)
    for when, image in zip(("before", "after"), images, strict=True):
        saved(image, out / f"{stem}-{when}.png")
    page = overlay(*images, recordings[0])
    d = ImageDraw.Draw(page)
    texts = (
        (TITLES[name], f"{JOINTS[joint]} {deg:+g}°", "改前", "改后")
        if CJK.exists()
        else (name, f"{joint} {deg:+g}", "before", "after")
    )
    for i, (text, ink) in enumerate(zip(texts, (INK, INK, RED, JADE), strict=True)):
        d.text((60, 60 + 70 * i), text, ink, font(22))
    saved(page, out / f"{stem}-overlay.png")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m formless.loose_study",
        description="把写意稿和原始速写放在一起看。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"姿态：{'、'.join(NAMES)}\n"
        f"关节：{'、'.join(f'{k}（{v}）' for k, v in JOINTS.items())}\n"
        "左右是默认机位的画面左右。肘和膝：正数弯得更多，负数伸直。头：正数抬头。",
    )
    parser.add_argument("name", nargs="?", type=pose_name, metavar="NAME")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--board",
        nargs="+",
        type=pose_name,
        metavar="NAME",
        help="多个姿态的两稿排成一张图",
    )
    modes.add_argument(
        "--blind",
        nargs="+",
        type=pose_name,
        metavar="NAME",
        help="只出不带文字的写意稿，编号乱序，答案在 key.json",
    )
    modes.add_argument(
        "--nudge",
        type=joint_turn,
        metavar="JOINT=DEG",
        help="把 NAME 的一个关节转过 DEG 度，出改前、改后和叠图",
    )
    parser.add_argument("--seed", type=int, help="--blind 的乱序种子，默认 42")
    parser.add_argument("--build", choices=BUILDS, default="standard")
    parser.add_argument("--yaw", type=angle, metavar="DEG", help="机位绕人物转过的角度")
    parser.add_argument("--out", type=Path, metavar="DIR", help=f"默认 {OUT}")
    args = parser.parse_args(argv)
    many = args.board or args.blind
    if many and args.name:
        parser.error("--board 和 --blind 自己带姿态名，前面不能再写 NAME")
    if not (many or args.name):
        parser.error(f"需要一个姿态名，可选：{'、'.join(NAMES)}")
    if args.seed is not None and not args.blind:
        parser.error("--seed 只用于 --blind")
    build = BUILDS[args.build]
    suffix = "" if args.build == "standard" else f"-{args.build}"
    if args.yaw is not None:
        suffix += f"-yaw{args.yaw:g}"
    out = args.out or (OUT / f"blind{suffix}" if args.blind else OUT)
    try:
        if args.nudge:
            s = named([args.name], build)[args.name]
            moved(out, args.name, suffix, *args.nudge, s, build, args.yaw)
            return
        poses = posed(many or [args.name], build, args.yaw)
        if args.board:
            sheet(out, args.board, suffix, poses, build)
        elif args.blind:
            seed = 42 if args.seed is None else args.seed
            blind(out, args.blind, seed, poses, build, args.yaw)
        else:
            pair(out, args.name, suffix, *poses[args.name], build)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
