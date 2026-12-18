import argparse
import json
from math import atan2, cos, degrees, hypot, pi, radians, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .pose import Pose, between, curve
from .replay import Recording
from .stroke import Sample, Stroke, draw

INK = "#243b42"
RED = "#c44631"
JADE = "#197d7e"
PALE = "#97aba7"
PAPER = "#faf8f2"
S = 2


CJK = Path("/System/Library/Fonts/STHeiti Medium.ttc")


def font(size):
    try:
        return ImageFont.truetype(str(CJK), size * S)
    except OSError:
        return ImageFont.load_default(size * S)


def pt(p):
    return tuple(round(v * S) for v in p)


class Sheet:
    def __init__(self, pose, sketch, strength):
        self.pose = pose
        self.im = Image.new("RGB", pt(pose.size), PAPER)
        if sketch:
            with Image.open(sketch) as source:
                if source.size != self.im.size:
                    raise ValueError("Sketch and pose need the same 2x canvas")
                layer = ImageOps.colorize(
                    source.convert("L"), INK, PAPER, blackpoint=35, whitepoint=248
                )
                self.im = Image.blend(self.im, layer, strength)
        self.d = ImageDraw.Draw(self.im)

    def line(self, points, color=INK, w=5):
        self.d.line([pt(p) for p in points], color, round(w * S), joint="curve")

    def dot(self, p, r=10, color=INK, fill=PAPER):
        self.d.circle(pt(p), r * S, fill, color, 4 * S)

    def dash(self, a, b, color):
        length = hypot(b[0] - a[0], b[1] - a[1])
        for i in range(0, int(length), 22):
            self.line(
                [between(a, b, i / length), between(a, b, min(1, (i + 13) / length))],
                color,
                3,
            )

    def oval(self, center, rx, ry, angle):
        c, s = cos(angle), sin(angle)
        ring = []
        for i in range(101):
            t = i * pi / 50
            a, b = rx * cos(t), ry * sin(t)
            ring.append((center[0] + a * c - b * s, center[1] + a * s + b * c))
        self.line(ring, PALE, 3)

    def axis(self, a, b, color):
        self.line([between(a, b, -0.32), between(a, b, 1.32)], color, 7)

    def skeleton(self):
        p = self.pose
        self.oval(p.head, 80, 96, radians(p.pitch) if p.pitch is not None else -0.32)
        self.oval(
            between(p.shoulders, p.waist, 0.36),
            92,
            122,
            atan2(p.shoulders[0] - p.waist[0], p.waist[1] - p.shoulders[1]),
        )
        self.oval(
            p.pelvis,
            87,
            60,
            atan2(p.right.hip[1] - p.left.hip[1], p.right.hip[0] - p.left.hip[0]),
        )
        self.line(curve([p.head, p.neck, p.shoulders, p.waist, p.pelvis]), INK, 6)
        for side in [p.left, p.right]:
            self.line([side.hand, side.wrist, side.elbow, side.shoulder], INK, 6)
            self.line(
                [side.hip, side.knee, side.ankle, side.heel, side.toe, side.ankle],
                INK,
                6,
            )
            for q in [side.wrist, side.elbow, side.knee, side.ankle]:
                self.dot(q, 10)
        self.axis(p.left.shoulder, p.right.shoulder, RED)
        self.axis(p.left.hip, p.right.hip, JADE)
        for side in (p.left, p.right):
            self.dot(side.shoulder, 12, RED)
            self.dot(side.hip, 12, JADE)
        self.dot(p.neck, 8)
        self.dot(p.waist, 8)

    def balance(self):
        p = self.pose
        center = p.center()
        foot, inside = p.projection()
        a, b = p.contact()
        self.line([between(a, b, -1.65), between(a, b, 2.65)], PALE, 2)
        self.line([a, b], JADE, 12)
        self.dash(center, foot, RED)
        self.dot(center, 24, RED)
        self.dot(center, 10, RED, RED)
        self.dot(foot, 11, RED, RED if inside else PAPER)
        self.line([(center[0] - 30, center[1]), (center[0] - 200, center[1])], RED, 2)
        self.d.text(
            pt((center[0] - 210, center[1])),
            "估算重心" if CJK.exists() else "COM",
            font=font(25),
            fill=RED,
            anchor="rm",
        )

    def action(self):
        p = self.pose
        points = p.action()
        samples = []
        for i, (x, y) in enumerate(points):
            t = i / (len(points) - 1)
            samples.append(Sample(x * S, y * S, 0.04 + 0.96 * sin(pi * t) ** 0.82, t))
        self.gesture = Stroke(tuple(samples))
        draw(self.im, self.gesture, 14 * S, RED)
        self.axis(p.left.shoulder, p.right.shoulder, JADE)
        self.axis(p.left.hip, p.right.hip, JADE)


def report(p):
    def angle(a, b):
        return round(degrees(atan2(b[1] - a[1], b[0] - a[0])), 2)

    foot, inside = p.projection()
    return {
        "shoulder_deg": angle(p.left.shoulder, p.right.shoulder),
        "pelvis_deg": angle(p.left.hip, p.right.hip),
        "center": p.center(),
        "contact": p.contact(),
        "projection": foot,
        "inside": inside,
    }


def study(p, sketch, out):
    out.mkdir(parents=True, exist_ok=True)
    board = Image.new("RGB", (3000, 1610), PAPER)
    pen = ImageDraw.Draw(board)
    labels = [
        ("骨架", "SKELETON", "skeleton", 0.24),
        ("重心", "BALANCE", "balance", 0.87),
        ("动态线", "LINE OF ACTION", "action", 0.57),
    ]
    for i, (cn, en, name, strength) in enumerate(labels):
        sheet = Sheet(p, sketch, strength)
        if not sketch and name != "skeleton":
            sheet.skeleton()
            sheet.im = Image.blend(
                Image.new("RGB", sheet.im.size, PAPER), sheet.im, 0.24
            )
            sheet.d = ImageDraw.Draw(sheet.im)
        getattr(sheet, name)()
        if name == "action":
            Recording(sheet.im.size, (sheet.gesture,), 14 * S, 0, RED, PAPER).save(
                out / "action.json"
            )
        sheet.im.save(out / f"{name}.png")
        board.paste(
            sheet.im.resize((1000, 1460), Image.Resampling.LANCZOS), (1000 * i, 130)
        )
        offset = 1000 * i
        pen.text((offset + 92, 96), f"0{i + 1}", font=font(21), fill=RED, anchor="lm")
        pen.text(
            (offset + 180, 96),
            cn if CJK.exists() else en,
            font=font(23),
            fill=INK,
            anchor="lm",
        )
        if i:
            pen.line((offset, 58, offset, 1525), "#d8d8ca", 3)
    board.save(out / "board.png")
    board.resize((1440, 773), Image.Resampling.LANCZOS).save(out / "preview.png")
    (out / "balance.json").write_text(json.dumps(report(p), indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pose", type=Path)
    parser.add_argument("--sketch", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/pose"))
    args = parser.parse_args()
    study(Pose.load(args.pose), args.sketch, args.out)
    print((args.out / "board.png").resolve())
