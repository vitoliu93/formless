import argparse
import json
from dataclasses import asdict
from math import atan2, cos, hypot, pi, radians, sin
from pathlib import Path

from PIL import Image, ImageDraw

from .intent import stand
from .mannequin import FLAT
from .pose import between
from .pose_study import CJK, INK, JADE, PAPER, RED, Sheet, font, pt, report
from .poses import LABELS, POSES
from .replay import Recording
from .space import TURNED
from .stances import GROUND, STANCES, WAITING
from .standing import checked_pose, load_stance, solve_contact
from .stroke import Sample, Stroke, draw

FAR = "#7d9995"


def frame(p, s):
    sheet = Sheet(p, None, 0)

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
        if head:
            sheet.line(
                [loc(-rx, -5), loc(-42, 6), loc(0, 8), loc(49, 4), loc(rx, -6)], FAR, 3
            )
            sheet.line(
                [
                    loc(-20, -ry * 0.96),
                    loc(-48, -40),
                    loc(-53, 0),
                    loc(-48, 41),
                    loc(-27, ry * 0.94),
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

    def limb(a, b, c, tip, tone, leg):
        for start, end, w0, w1 in [(a, b, 16, 8), (b, c, 11, 5)]:
            phi = atan2(end[1] - start[1], end[0] - start[0])

            def side(q, r, phi=phi):
                return (q[0] - sin(phi) * r, q[1] + cos(phi) * r)

            polygon(
                [side(start, w0), side(end, w1), side(end, -w1), side(start, -w0)], tone
            )
        for q, r in [(a, 15), (b, 12), (c, 8)]:
            sheet.dot(q, r, tone)
        if leg:
            heel, toe = tip
            sheet.line([c, heel, toe, c], tone, 6)
        else:
            sheet.line([c, tip], tone, 10)

    sheet.line([(100, GROUND), (900, GROUND)], "#c9ccc3", 2)
    for side, tone in [(p.left, FAR), (p.right, INK)]:
        limb(side.hip, side.knee, side.ankle, (side.heel, side.toe), tone, True)

    def seen(a, b, full):
        """Shrink a body mass when the figure turns away from the viewer."""
        ratio = hypot(b[0] - a[0], b[1] - a[1]) / full
        return 1 if ratio > 0.999 else max(0.6, ratio)

    body(
        p.pelvis,
        90 * seen(p.left.hip, p.right.hip, FLAT.pelvis),
        61,
        atan2(p.right.hip[1] - p.left.hip[1], p.right.hip[0] - p.left.hip[0]),
    )
    wide = 91 * seen(p.left.shoulder, p.right.shoulder, 2 * FLAT.shoulder)
    body(between(p.shoulders, p.waist, 0.40), wide, 114, radians(s.spine[1]))
    sheet.line([p.head, p.neck, p.shoulders, p.waist, p.pelvis], FAR, 4)
    body(p.head, 79, 97, radians(s.pitch), True)
    for a, b in [(p.left.shoulder, p.right.shoulder), (p.left.hip, p.right.hip)]:
        sheet.line([between(a, b, -0.24), between(a, b, 1.24)], JADE, 6)
    for side, tone in [(p.left, FAR), (p.right, INK)]:
        limb(side.shoulder, side.elbow, side.wrist, side.hand, tone, False)
        sheet.dot(side.hip, 13, JADE)
    points = p.action()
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


def figures(out, poses, labels, frames):
    from .figure import figure
    from .mypaint import render

    silhouettes, pencils = [], []
    for key, (s, p) in poses.items():
        mask, recording = figure(p, s)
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
    args = parser.parse_args()
    if args.reach and not args.stance:
        parser.error("--reach 需要 --stance")
    presets = WAITING if args.waiting else STANCES
    if not args.flat:
        presets = {key: TURNED[key] for key in presets}
    name = "waiting" if args.waiting else "stances"
    try:
        if args.poses:
            name = "poses"
            if not POSES:
                parser.error("poses.py 的 POSES 是空的，没有姿态可画")
            presets = {}
            for key, intent in POSES.items():
                try:
                    presets[key] = stand(intent)
                except ValueError as exc:
                    parser.error(f"{key}：{exc}")
        if args.stance:
            name = "custom"
            stance = load_stance(args.stance)
            if args.reach:
                stance = solve_contact(stance, *args.reach.split(":"))
            presets = {name: stance}
        poses = {key: (s, checked_pose(s)) for key, s in presets.items()}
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
        im, stroke = frame(p, s)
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
        figures(out, poses, labels, frames)
