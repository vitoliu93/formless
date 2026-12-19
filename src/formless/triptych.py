import argparse
import json
from dataclasses import asdict, replace
from functools import partial
from math import atan2, cos, degrees, hypot, pi, radians, sin
from pathlib import Path

from PIL import Image, ImageDraw

from .builds import BUILDS
from .builds import LABELS as BUILD_LABELS
from .intent import stand
from .lens import shot
from .mannequin import FLAT, solve
from .pose import between
from .pose_study import CJK, INK, JADE, PAPER, RED, Sheet, font, pt, report
from .poses import LABELS, POSES
from .replay import Recording
from .space import INTENTS, TURNED
from .stances import GROUND, STANCES, WAITING
from .standing import checked_pose, load_stance, solve_contact
from .stroke import Sample, Stroke, draw

FAR = "#7d9995"


def face_marks(yaw, pitch, rx, ry):
    """The visible parts of the middle line and the eye line of a head."""

    def spot(around, up):
        a, b = around, up
        x, y, z = sin(a) * cos(b), sin(b), cos(a) * cos(b)
        y, z = y * cos(pitch) + z * sin(pitch), z * cos(pitch) - y * sin(pitch)
        return -rx * (z * sin(yaw) - x * cos(yaw)), -ry * y, z * cos(yaw) + x * sin(yaw)

    steps = [i * pi / 36 for i in range(-13, 14)]
    for line in ([spot(0, t) for t in steps], [spot(t, 0) for t in steps]):
        run = []
        for x, y, z in [*line, (0, 0, -1)]:
            if z > 0:
                run.append((x, y))
            elif len(run) > 1:
                yield run
                run = []


def frame(p, s, sort=None, build=FLAT):
    """The skeleton. `sort` draws the parts from far to near.

    Without it the limbs are always on top, as in the first drawings. A figure that
    does not face picture left, or that turns its back, is always sorted.
    """
    sheet = Sheet(p, None, 0)
    if sort is None:
        angles = (*s.depth.turn, s.depth.head) if s.depth else (0,)
        sort = any(not 0 <= a <= 90 for a in angles)
    if sort:
        p = replace(p, pitch=s.pitch * sin(radians(s.depth.head)))
    roll = s.depth.tilt * cos(radians(s.depth.head)) if s.depth else 0
    if roll:
        p = replace(p, pitch=p.pitch + roll)
    skull, thick = build.head, build.limb
    chest_by, hip_by = build.shoulder / FLAT.shoulder, build.pelvis / FLAT.pelvis
    back_by = build.spine[1] / FLAT.spine[1]

    def polygon(points, fill):
        sheet.d.polygon([pt(q) for q in points], fill)

    def body(center, rx, ry, angle, head=False):
        def loc(a, b):
            return center[0] + a * cos(angle) - b * sin(angle), center[1] + b * cos(
                angle
            ) + a * sin(angle)

        ring = [loc(rx * cos(i * pi / 60), ry * sin(i * pi / 60)) for i in range(121)]
        polygon(ring, "#e4eae4")
        sheet.line(ring, FAR, 3)
        if head and sort:
            for mark in face_marks(radians(s.depth.head), radians(s.pitch), rx, ry):
                a = radians(roll)
                turned = [
                    (
                        center[0] + x * cos(a) - y * sin(a),
                        center[1] + x * sin(a) + y * cos(a),
                    )
                    for x, y in mark
                ]
                sheet.line(turned, FAR, 3)
        elif head:
            sheet.line(
                [
                    loc(-rx, -5 * skull),
                    loc(-42 * skull, 6 * skull),
                    loc(0, 8 * skull),
                    loc(49 * skull, 4 * skull),
                    loc(rx, -6 * skull),
                ],
                FAR,
                3,
            )
            sheet.line(
                [
                    loc(-20 * skull, -ry * 0.96),
                    loc(-48 * skull, -40 * skull),
                    loc(-53 * skull, 0),
                    loc(-48 * skull, 41 * skull),
                    loc(-27 * skull, ry * 0.94),
                ],
                FAR,
                3,
            )
        else:
            sheet.line(
                [
                    loc(-rx, 0),
                    loc(-rx * 0.55, ry * 0.19),
                    loc(0, ry * 0.25),
                    loc(rx * 0.55, ry * 0.19),
                    loc(rx, 0),
                ],
                "#b5c6bf",
                2,
            )

    def strip(start, end, w0, w1, tone):
        w0, w1 = w0 * thick, w1 * thick
        phi = atan2(end[1] - start[1], end[0] - start[0])

        def side(q, r):
            return (q[0] - sin(phi) * r, q[1] + cos(phi) * r)

        polygon(
            [side(start, w0), side(end, w1), side(end, -w1), side(start, -w0)], tone
        )

    def bone(start, end, w0, w1, tone):
        strip(start, end, w0, w1, tone)
        for q, r in [(start, w0 - 1), (end, w1)]:
            sheet.dot(q, r * thick, tone)

    def limb(a, b, c, tip, tone, leg):
        for start, end, w0, w1 in [(a, b, 16, 8), (b, c, 11, 5)]:
            strip(start, end, w0, w1, tone)
        for q, r in [(a, 15), (b, 12), (c, 8)]:
            sheet.dot(q, r * thick, tone)
        if leg:
            heel, toe = tip
            sheet.line([c, heel, toe, c], tone, 6)
        else:
            sheet.line([c, tip], tone, 10)

    sheet.line([(100, GROUND), (900, GROUND)], "#c9ccc3", 2)
    sides = [(p.left, FAR), (p.right, INK)]

    def draw_leg(side, tone):
        limb(side.hip, side.knee, side.ankle, (side.heel, side.toe), tone, True)

    if not sort:
        for side, tone in sides:
            draw_leg(side, tone)

    def seen(a, b, full):
        """Shrink a body mass when the figure turns away from the viewer."""
        ratio = hypot(b[0] - a[0], b[1] - a[1]) / full
        return 1 if ratio > 0.999 else max(0.6, ratio)

    def draw_pelvis():
        rise, run = p.right.hip[1] - p.left.hip[1], p.right.hip[0] - p.left.hip[0]
        wide = 90 * hip_by * seen(p.left.hip, p.right.hip, build.pelvis)
        body(p.pelvis, wide, 61 * hip_by, atan2(rise, run))

    def draw_chest():
        full = 2 * build.shoulder
        wide = 91 * chest_by * seen(p.left.shoulder, p.right.shoulder, full)
        tall, lean = 114 * back_by, s.spine[1]
        if sort:
            bone = p.shoulders[0] - p.waist[0], p.waist[1] - p.shoulders[1]
            tall = back_by * max(61, 114 * min(1, hypot(*bone) / build.spine[1]))
            lean = degrees(atan2(*bone))
        body(between(p.shoulders, p.waist, 0.40), wide, tall, radians(lean))

    def draw_spine():
        sheet.line([p.head, p.neck, p.shoulders, p.waist, p.pelvis], FAR, 4)

    def draw_head():
        body(p.head, 79 * skull, 97 * skull, radians(p.pitch), True)

    def draw_axes():
        for a, b in [(p.left.shoulder, p.right.shoulder), (p.left.hip, p.right.hip)]:
            sheet.line([between(a, b, -0.24), between(a, b, 1.24)], JADE, 6)

    if not sort:
        draw_pelvis()
        draw_chest()
        draw_spine()
        draw_head()
        draw_axes()
        for side, tone in sides:
            limb(side.shoulder, side.elbow, side.wrist, side.hand, tone, False)
            sheet.dot(side.hip, 13, JADE)
    else:
        points = solve(s, build)
        draw_spine()

        def z(*names):
            return sum(points[k][2] for k in names) / len(names)

        parts = [
            (z("pelvis"), draw_pelvis),
            (z("chest", "waist"), draw_chest),
            (z("head"), draw_head),
        ]
        for name, (side, tone) in zip(("left", "right"), sides, strict=True):
            bones = [
                (("hip", "knee"), 16, 8),
                (("knee", "ankle"), 11, 5),
                (("shoulder", "elbow"), 16, 8),
                (("elbow", "wrist"), 11, 5),
                (("wrist", "hand"), 5, 5),
            ]
            for (a, b), w0, w1 in bones:
                parts.append(
                    (
                        z(f"{name}.{a}", f"{name}.{b}"),
                        partial(bone, getattr(side, a), getattr(side, b), w0, w1, tone),
                    )
                )
            foot = [side.ankle, side.heel, side.toe, side.ankle]
            parts.append(
                (z(f"{name}.ankle", f"{name}.toe"), partial(sheet.line, foot, tone, 6))
            )
        for _, paint in sorted(parts, key=lambda part: part[0]):
            paint()
    points = p.action(build.head)
    stroke = Stroke(
        tuple(
            Sample(2 * x, 2 * y, 0.055 + 0.945 * sin(t * pi) ** 0.81, t)
            for i, (x, y) in enumerate(points)
            for t in [i / (len(points) - 1)]
        )
    )
    draw(sheet.im, stroke, 26, RED)
    return sheet.im, stroke


def board(images, paper, labels):
    result = Image.new("RGB", (1000 * len(labels), 1580), paper)
    d = ImageDraw.Draw(result)
    for i, (key, cn, im) in enumerate(
        zip(labels, labels.values(), images, strict=True)
    ):
        result.paste(im.resize((1000, 1460), Image.Resampling.LANCZOS), (1000 * i, 5))
        xx = 500 + i * 1000
        d.text((xx - 88, 1446), f"0{i + 1}", font=font(19), fill=RED, anchor="rm")
        d.text(
            (xx - 47, 1446),
            cn if CJK.exists() else key.upper(),
            font=font(26),
            fill=INK,
            anchor="lm",
        )
        if i:
            d.line((1000 * i, 94, 1000 * i, 1487), "#dadbd1", 2)
    return result


def export(out, name, images, labels, paper=PAPER):
    page = board(images, paper, labels)
    page.save(out / f"{name}.png")
    preview = "preview" if name == "board" else f"{name}-preview"
    half = (page.width // 2, page.height // 2)
    page.resize(half, Image.Resampling.LANCZOS).save(out / f"{preview}.png")
    print((out / f"{name}.png").resolve())


def balance_frame(p, mask):
    sheet = Sheet(p, None, 0)
    sheet.im.paste("#dfe6df", (0, 0, *mask.size), mask)
    sheet.axis(p.left.shoulder, p.right.shoulder, JADE)
    sheet.axis(p.left.hip, p.right.hip, JADE)
    a, b = p.contact()
    foot, _ = p.projection()
    sheet.line([a, b], FAR, 3)
    for side in (p.left, p.right):
        sheet.line([side.toe, side.heel], JADE, 10)
    sheet.dash(p.center(), foot, RED)
    sheet.dot(p.center(), 19, RED)
    sheet.dot(p.center(), 7, RED, RED)
    sheet.dot(foot, 10, RED, RED)
    return sheet.im


def figures(out, poses, labels, frames, build=FLAT):
    from .figure import figure
    from .mypaint import render

    silhouettes, pencils = [], []
    for key, (s, p) in poses.items():
        mask, recording = figure(p, s, build=build)
        silhouette = Image.new("RGB", mask.size, PAPER)
        silhouette.paste(INK, (0, 0, *mask.size), mask)
        silhouettes.append(silhouette)
        path = out / f"{key}-strokes.json"
        recording.save(path)
        pencil = render(Recording.load(path))
        pencil.save(out / f"{key}-2b.png")
        pencils.append(pencil)
        layers = [frames[key], balance_frame(p, mask), pencil]
        export(
            out,
            f"{key}-study",
            layers,
            {"action": "动态线", "balance": "重心", "pencil": "速写"},
        )
    if len(poses) > 1:
        export(out, "silhouettes", silhouettes, labels)
        export(out, "pencils", pencils, labels, recording.paper)
    else:
        silhouettes[0].save(out / f"{next(iter(poses))}-silhouette.png")


def around(out, name, s, pencils=False, build=FLAT):
    """One figure from eight cameras: skeletons, silhouettes and pencil drawings."""
    from .figure import figure
    from .mypaint import render

    yaws = range(0, 360, 45)
    rows = 3 if pencils else 2
    wide, tall, top = 700, 1022, 60
    page = Image.new("RGB", (wide * len(yaws), top + tall * rows), PAPER)
    d = ImageDraw.Draw(page)
    for i, yaw in enumerate(yaws):
        seen = shot(s, yaw, build)
        p = checked_pose(seen, build)
        mask, recording = figure(p, seen, build=build)
        silhouette = Image.new("RGB", mask.size, PAPER)
        silhouette.paste(INK, (0, 0, *mask.size), mask)
        cells = [frame(p, seen, True, build)[0], silhouette]
        if pencils:
            cells.append(render(recording).convert("RGB"))
        d.text((wide * (i + 0.5), top / 2), f"{yaw}°", INK, font(17), "mm")
        for row, cell in enumerate(cells):
            small = cell.resize((wide, tall), Image.Resampling.LANCZOS)
            page.paste(small, (wide * i, top + tall * row))
    path = out / f"around-{name}.png"
    page.save(path)
    print(path.resolve())


def cast(out, names, labels, yaw):
    """Every build in a row, every figure in a column, all on one scale."""
    from .figure import figure
    from .mypaint import render

    wide, tall, side, top = 500, 730, 120, 60
    page = Image.new("RGB", (side + wide * len(names), top + tall * len(BUILDS)), PAPER)
    d = ImageDraw.Draw(page)
    for i, name in enumerate(names):
        label = labels[name] if CJK.exists() else name
        d.text((side + wide * (i + 0.5), top / 2), label, INK, font(26), "mm")
    for row, (key, build) in enumerate(BUILDS.items()):
        y = top + tall * row
        label = BUILD_LABELS[key] if CJK.exists() else key
        d.text((side / 2, y + tall / 2), label, INK, font(26), "mm")
        for i, name in enumerate(names):
            x = side + wide * i
            try:
                s = shot(posed(name, build), yaw or 0, build)
                p = checked_pose(s, build)
            except ValueError as exc:
                print(f"{name}（{key}）：{exc}")
                d.text((x + wide / 2, y + tall / 2), "摆不出来", FAR, font(22), "mm")
                continue
            cell = render(figure(p, s, build=build)[1])
            page.paste(cell.resize((wide, tall), Image.Resampling.LANCZOS), (x, y))
    path = out / "cast.png"
    page.save(path)
    print(path.resolve())


def named(names, build):
    """The figures of these names. An error names the figure."""
    found = {}
    for name in names:
        try:
            found[name] = posed(name, build)
        except ValueError as exc:
            raise ValueError(f"{name}：{exc}") from exc
    return found


def posed(name, build=FLAT):
    """A named figure that stands, of any build."""
    if build == FLAT and name in TURNED:
        return TURNED[name]
    return stand((INTENTS | POSES)[name], build=build)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Add silhouettes and libmypaint 2B drawings",
    )
    parser.add_argument("--out", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--waiting", action="store_true")
    source.add_argument("--poses", action="store_true", help="Draw the new figures")
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Draw the old flat presets, not the figures in space",
    )
    source.add_argument(
        "--stance", type=Path, help="Render one edited *-stance.json file"
    )
    parser.add_argument(
        "--reach",
        choices=[
            f"{side}:{target}"
            for side in ("left", "right")
            for target in ("temple", "wrist", "elbow")
        ],
        help="Move a hand to the temple or opposite wrist/elbow",
    )
    parser.add_argument(
        "--yaw",
        type=float,
        help="Degrees the camera goes around the figures, positive to picture right",
    )
    source.add_argument(
        "--around",
        metavar="NAME",
        help="Draw one figure from eight cameras on one page",
    )
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument(
        "--build", choices=BUILDS, help="Draw figures of other proportions"
    )
    sizes.add_argument(
        "--cast",
        action="store_true",
        help="Add cast.png: every build with every figure, in pencil",
    )
    args = parser.parse_args()
    build = BUILDS[args.build or "standard"]
    if args.reach and not args.stance:
        parser.error("--reach 需要 --stance")
    if args.flat and (args.around or args.yaw is not None):
        parser.error("--flat 的平面预设没有深度，不能换机位")
    if args.flat and (args.build or args.cast):
        parser.error("--flat 的平面预设只有标准比例")
    if args.cast and (args.stance or args.around):
        parser.error("--cast 画成组的姿态，不能和 --stance、--around 一起用")
    if args.around:
        if args.yaw is not None:
            parser.error("--around 已经画八个机位，不能再加 --yaw")
        names = [*TURNED, *POSES]
        if args.around not in names:
            parser.error(f"没有姿态 {args.around}，可选：{'、'.join(names)}")
        out = args.out or Path("output/around")
        try:
            s = posed(args.around, build)
            out.mkdir(parents=True, exist_ok=True)
            around(out, args.around, s, args.figures, build)
        except (ValueError, OSError) as exc:
            parser.error(f"{args.around}：{exc}")
        return
    presets = WAITING if args.waiting else STANCES
    name = "waiting" if args.waiting else "stances"
    try:
        if not (args.flat or args.poses or args.stance):
            presets = named(presets, build)
        if args.poses:
            name = "poses"
            if not POSES:
                parser.error("poses.py 的 POSES 是空的，没有姿态可画")
            presets = named(POSES, build)
        if args.stance:
            name = "custom"
            stance = load_stance(args.stance)
            if args.reach:
                stance = solve_contact(stance, *args.reach.split(":"), build)
            presets = {name: stance}
        if args.yaw is not None:
            if any(s.depth is None for s in presets.values()):
                parser.error("--yaw 需要带 depth 的姿态")
            presets = {key: shot(s, args.yaw, build) for key, s in presets.items()}
        poses = {key: (s, checked_pose(s, build)) for key, s in presets.items()}
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    out = args.out or Path("output") / name
    if args.stance and out.is_dir():
        for path in [out / "balance.json", *out.glob("custom*")]:
            if path.is_file() and path.samefile(args.stance):
                parser.error("输入文件可能被覆盖，请用 --out 选择另一个目录")
    out.mkdir(parents=True, exist_ok=True)
    frames = {}
    balance = {}
    for key, (s, p) in poses.items():
        im, stroke = frame(p, s, True if args.yaw else None, build)
        frames[key] = im
        balance[key] = report(p)
        im.save(out / f"{key}.png")
        (out / f"{key}-stance.json").write_text(json.dumps(asdict(s), indent=2))
        (out / f"{key}.json").write_text(json.dumps(asdict(p), indent=2))
        Recording(im.size, (stroke,), 26, 0, RED, PAPER).save(
            out / f"{key}-action.json"
        )
    (out / "balance.json").write_text(json.dumps(balance, indent=2))
    labels = {}
    if not args.stance:
        titles = (
            ("静候", "是你吗", "迟了") if args.waiting else ("等待", "眺望", "迎风")
        )
        if args.poses:
            titles = tuple(LABELS.get(key, key) for key in poses)
        labels = dict(zip(poses, titles, strict=True))
        export(out, "board", frames.values(), labels)
    else:
        print((out / "custom.png").resolve())
    if args.figures:
        figures(out, poses, labels, frames, build)
    if args.cast:
        cast(out, list(poses), labels, args.yaw)
