"""Five orbit cameras, one world-space rig. Depth-sorted diagnostic drawing."""

import json
from dataclasses import asdict
from math import ceil, cos, dist, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .camera import Camera
from .rig3d import BONES, HEAD, POSE, RADII

VIEWS = (
    ("正面", 0, 0),
    ("侧面", 90, 0),
    ("斜前方", 45, 0),
    ("俯视", 0, 38),
    ("仰视", 0, -38),
)
W, H = 470, 900
S = 3
BG = "#101923"
LINE = "#344352"
WHITE = "#e4edf0"
PALE = "#9bb3c6"
GOLD = "#ffac55"
MINT = "#50f2ce"
OUT = Path("output/camera")


def camera(yaw, pitch):
    return Camera((0, 870, 0), 3550, yaw, pitch, 1550, (W / 2, H / 2))


def blend(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))


def render(
    cam,
    skeleton=None,
    scale=S,
    *,
    torso=None,
    hips=None,
    head=None,
    touching=True,
):
    """`torso`, `hips` and `head` move the drawn shells. The head follows the torso."""
    head = head or torso
    im = Image.new("RGB", (W * scale, H * scale), BG)
    d = ImageDraw.Draw(im)

    def xy(q):
        return (round(q[0] * scale), round(q[1] * scale))

    for i in range(-3, 4):
        for a, b in [
            ((i * 150, 0, -420), (i * 150, 0, 420)),
            ((-420, 0, i * 150), (420, 0, i * 150)),
        ]:
            d.line([xy(cam.project(a)), xy(cam.project(b))], "#223141", scale)
    queue = []

    def add(depth, kind, pts, c, r=0):
        queue.append((depth, kind, pts, c, r))

    def tube(a, b, r, c):
        n = ceil(dist(a, b) / 18)
        u = cam.project(a)
        for i in range(1, n + 1):
            v = cam.project(blend(a, b, i / n))
            add((u[2] + v[2]) / 2 - r, "line", [xy(u), xy(v)], c, r)
            u = v

    def ball(p, r, c):
        q = cam.project(p)
        add(q[2] - r, "ball", xy(q), c, r)

    def loop(points, c, r):
        for a, b in zip(points, points[1:] + points[:1]):
            tube(a, b, r, c)

    if skeleton:
        skeleton(tube, ball)
    else:
        for a, b in BONES:
            hot = a in ("left.shoulder", "left.elbow", "left.wrist") and b != "neck"
            tube(POSE[a], POSE[b], 10 if hot else 8, GOLD if hot else PALE)
        for name, p in POSE.items():
            if name in ("head", "forehead", "left.index"):
                continue
            hot = name in ("left.shoulder", "left.elbow", "left.wrist")
            ball(
                p,
                14 if name.endswith(("toe", "heel", "index")) else 19,
                GOLD if hot else WHITE,
            )
    for levels in [
        [
            (1430, 90, 54),
            (1370, 153, 95),
            (1280, 158, 108),
            (1190, 128, 82),
            (1160, 108, 70),
        ],
        [(1030, 138, 90), (958, 151, 94), (872, 99, 72)],
    ]:
        last = None
        for y, rx, rz in levels:
            ring = [
                (rx * cos(i * pi / 16), y, rz * sin(i * pi / 16)) for i in range(32)
            ]
            if move := torso if y > 1100 else hips:
                ring = [move(q) for q in ring]
            loop(ring, "#718c9e", 2.4)
            if last:
                for i in range(0, 32, 4):
                    tube(last[i], ring[i], 2, "#50697c")
            last = ring

    def world(p):
        return head(p) if head else p

    def skull(a, b):
        return world(
            (
                RADII[0] * cos(a) * sin(b),
                HEAD[1] + RADII[1] * sin(a),
                HEAD[2] + RADII[2] * cos(a) * cos(b),
            )
        )

    for i in range(-10, 10):
        for j in range(32):
            a, b = (i + 0.5) * pi / 20, (j + 0.5) * pi / 16
            points = [
                cam.project(skull(x * pi / 20, y * pi / 16))
                for x, y in [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            ]
            k = 0.52 + 0.22 * sin(a) + 0.18 * cos(a) * cos(b) - 0.12 * cos(a) * sin(b)
            color = tuple(round(v * k) for v in (177, 202, 218))
            add(sum(q[2] for q in points) / 4, "face", [xy(q) for q in points], color)
    for a in (0, 0.42):
        loop([skull(a, j * pi / 32) for j in range(64)], WHITE, 2)
    for i in range(-9, 9):
        tube(skull(i * pi / 20, 0), skull((i + 1) * pi / 20, 0), 2, WHITE)
    nose = world((0, 1577, 137))
    for p in [skull(0.08, 0), skull(-0.25, 0.16), skull(-0.25, -0.16)]:
        tube(p, nose, 4, WHITE)
    for x in (-80, 80):
        ball(world((x, 1590, 10)), 12, PALE)

    for z, kind, points, c, r in sorted(queue, key=lambda a: -a[0]):
        radius = max(1, round(scale * cam.focal * r / z))
        if kind == "face":
            d.polygon(points, c)
        elif kind == "line":
            d.line(points, c, 2 * radius)
            for pt in points:
                d.circle(pt, radius, c)
        else:
            d.circle(points, radius, c, BG, width=scale)
            if not skeleton or radius > 3 * scale:
                d.circle(points, radius * 0.37, BG)
    if touching:
        contact = xy(cam.project(world(POSE["forehead"])))
        d.circle(contact, (3 if skeleton else 6) * scale, MINT, BG, width=scale)
    return im


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    page = Image.new("RGB", (W * 5, 1410), BG)
    d = ImageDraw.Draw(page)

    def text(x, y, s, n, c=WHITE, en=False):
        font = ImageFont.truetype(
            "/System/Library/Fonts/" + ("SFNSMono.ttf" if en else "STHeiti Medium.ttc"),
            n,
        )
        d.text((x, y), s, c, font=font, anchor="lm")

    text(32, 55, "抬手触额    /    同一骨架，五个机位", 42)
    text(1460, 55, "抬手侧", 26, GOLD)
    text(1610, 55, "指尖与额头接触点", 26, MINT)
    text(2010, 55, "FORMLESS    3D", 30, PALE, True)
    report = {"world_mm": dict(POSE), "views": []}
    for i, (name, yaw, pitch) in enumerate(VIEWS):
        cam = camera(yaw, pitch)
        pts = {k: cam.project(p) for k, p in POSE.items()}
        length = dist(pts["left.elbow"][:2], pts["left.wrist"][:2])
        report["views"].append(
            {"camera": asdict(cam), "points": pts, "forearm_px": length}
        )
        x = i * W
        frame = render(cam)
        page.paste(frame.resize((W, H), Image.Resampling.LANCZOS), (x, 202))
        u, v, _ = pts["forehead"]
        a = round(u * S) - 260
        b = round(v * S) - 104
        page.paste(frame.crop((a, b, a + W - 44, b + 224)), (x + 22, 1118))
        d.rectangle((x + 22, 1118, x + W - 23, 1341), outline=LINE, width=2)
        text(x + 30, 150, name, 36)
        text(x + 201, 150, f"Y {yaw:02}°   P {pitch:+03}°", 23, PALE, True)
        text(x + 38, 1376, "前臂投影", 23, PALE)
        text(x + 260, 1376, f"{length:.1f} px", 25, GOLD, True)
        if i:
            d.line((x, 106, x, 1396), LINE, 2)
    d.line((20, 104, 2330, 104), LINE, 2)
    page.save(OUT / "five.png")
    page.resize((1510, 906), Image.Resampling.LANCZOS).save(OUT / "preview.png")
    (OUT / "pose.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
