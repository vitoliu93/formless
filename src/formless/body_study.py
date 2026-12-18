"""Render both fixed poses with identical cameras and matched crops."""

import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .body3d import BACK, BODY, LINKS, STRUTS
from .views import BG, GOLD, LINE, MINT, PALE, VIEWS, WHITE, H, W, camera, render

OUT = Path("output/body")
BLUE = "#6fc7ff"
PINK = "#ff8892"
SCALE = 5


def anatomy(tube, ball, points=BODY):
    for a, b in LINKS:
        key = b.split(".")[-1]
        if b in BACK and a in ("head", *BACK):
            c, r = PINK, 7
        elif (a, b) in STRUTS:
            c, r = PALE if a == "sternum" else "#405367", 4
        elif key in ("ac", "sc", "ridge", "inferior", "medial", "shoulder"):
            c, r = BLUE, 6 if key == "ac" else 4
        elif b.count(".") >= 2:
            c, r = GOLD if b.startswith("left.") else WHITE, 3
        elif b in ("left.elbow", "left.wrist"):
            c, r = GOLD, 9
        else:
            c, r = PALE, 8
        tube(points[a], points[b], r, c)
    for name, p in points.items():
        key = name.split(".")[-1]
        if name in ("head", "forehead", "left.index.tip"):
            continue
        if name in BACK:
            ball(p, 10, PINK)
        elif name.count(".") >= 2:
            ball(p, 5, "#ffe2b6" if name.startswith("left.") else WHITE)
        elif key in ("ac", "sc", "ridge", "inferior", "medial", "sternum"):
            ball(p, 9, BLUE)
        elif name in ("left.shoulder", "left.elbow", "left.wrist"):
            ball(p, 14, GOLD)
        else:
            ball(p, 12 if key in ("toe", "heel", "wrist", "xiphoid") else 17, WHITE)


def board(title, height):
    img = Image.new("RGB", (5 * W + 84, height * 2 + 176), BG)
    d = ImageDraw.Draw(img)

    def label(x, y, s, n, c=WHITE):
        f = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", n)
        d.text((x, y), s, c, font=f, anchor="mm")

    label(370, 44, title, 36)
    for i, (name, clr) in enumerate(
        [("肩带", BLUE), ("脊柱", PINK), ("抬手侧", GOLD), ("触点", MINT)]
    ):
        label(1600 + 210 * i, 44, name, 31, clr)
    for i, (name, yaw, pitch) in enumerate(VIEWS):
        x = 84 + i * W
        d.line((x, 90, x, img.height), LINE, 2)
        label(x + W // 2, 117, name + "  " + str(abs(pitch or yaw)) + "°", 29)
    for i, s in enumerate(["原版", "新版"]):
        y = 154 + i * (height + 10)
        d.line((0, y - 5, img.width, y - 5), LINE, 2)
        for j, char in enumerate(s):
            label(41, y + height / 2 - 20 + 40 * j, char, 32, PALE if i == 0 else MINT)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shots = {
        "compare": board("抬手触额    /    五机位结构对照", 540),
        "hands": board("食指触额    /    手部局部放大", 325),
        "full": board("三维骨架    /    全身对照", H),
    }
    report = {"points_mm": dict(BODY), "edges": LINKS, "views": []}
    for i, (_, yaw, pitch) in enumerate(VIEWS):
        cam = camera(yaw, pitch)
        pts = {k: cam.project(p) for k, p in BODY.items()}
        report["views"].append({"camera": asdict(cam), "points": pts})
        for j, model in enumerate((None, anatomy)):
            frame = render(cam, model, SCALE)
            for key, img in shots.items():
                h = (img.height - 176) // 2
                if key == "full":
                    part = frame
                else:
                    if key == "hands":
                        u, v = pts["forehead"][:2]
                        sx, sy = pts["left.wrist"][:2]
                        cx, cy = (u + sx) / 2, (v + sy) / 2
                        zoom = 4
                    else:
                        cx, cy = cam.project((46, 1315, 0))[:2]
                        zoom = 1.24
                    box = tuple(
                        round(SCALE * a)
                        for a in (
                            cx - W / 2 / zoom,
                            cy - h / 2 / zoom,
                            cx + W / 2 / zoom,
                            cy + h / 2 / zoom,
                        )
                    )
                    part = frame.crop(box)
                img.paste(
                    part.resize((W, h), Image.Resampling.LANCZOS),
                    (84 + i * W, 154 + j * (h + 10)),
                )
    for key, img in shots.items():
        img.save(OUT / f"{key}.png")
        img.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        img.save(OUT / f"{key}-preview.png")
    (OUT / "body.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
