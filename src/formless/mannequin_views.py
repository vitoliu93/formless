"""One figure in space, several cameras. A wire drawing to check the pose."""

import itertools
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .camera import Camera
from .mannequin import FLAT, Build, Depth, solve
from .stances import STANCES, WAITING

VIEWS = (("正面", 0, 0), ("斜前方", 45, 0), ("侧面", 90, 0), ("俯视", 0, 50))
W, H = 420, 760
BG, GRID, INK, MUTED = "#101923", "#223141", "#e4edf0", "#9bb3c6"
NEAR, FAR = "#ffac55", "#58c8f0"
OUT = Path("output/mannequin")
CHAINS = (
    ("pelvis", "waist", "chest", "neck", "head"),
    ("left.shoulder", "chest", "right.shoulder"),
    ("left.hip", "pelvis", "right.hip"),
    *(
        tuple(f"{side}.{name}" for name in chain.split())
        for side in ("left", "right")
        for chain in ("shoulder elbow wrist hand", "hip knee ankle toe heel ankle")
    ),
)
# Hand-set leans for the two poses whose arms must pass in front of the body.
DEPTHS = {
    "late": Depth(
        legs=((4, -6), (4, -6)),
        spine=(-4, 6, 14, 22),
        arms=((14, 30, 30), (20, 18, 18)),
    ),
    "wind": Depth(
        legs=((10, -8), (-12, -22)),
        spine=(4, 2, 4, 6),
        arms=((10, 34, 30), (-14, 10, 10)),
    ),
}


def camera(points, yaw, pitch):
    x = (points["left.hip"][0] + points["right.hip"][0]) / 2
    return Camera((x, 640, 0), 5200, yaw, pitch, 2600, (W / 2, H / 2 + 20))


def render(points, yaw, pitch, build: Build = FLAT, scale=2):
    cam = camera(points, yaw, pitch)
    im = Image.new("RGB", (W * scale, H * scale), BG)
    d = ImageDraw.Draw(im)
    x0 = cam.target[0]

    def xy(p):
        u, v, _ = cam.project(p)
        return u * scale, v * scale

    for i in range(-3, 4):
        d.line([xy((x0 + i * 150, 0, -450)), xy((x0 + i * 150, 0, 450))], GRID, scale)
        d.line([xy((x0 - 450, 0, i * 150)), xy((x0 + 450, 0, i * 150))], GRID, scale)
    parts = []
    for chain in CHAINS:
        color = FAR if chain[0].startswith("left") else NEAR
        if "." not in chain[0] or chain[1] in ("chest", "pelvis"):
            color = INK
        for a, b in itertools.pairwise(chain):
            depth = (cam.project(points[a])[2] + cam.project(points[b])[2]) / 2
            parts.append((depth, [xy(points[a]), xy(points[b])], color))
    head = cam.project(points["head"])
    parts.append((head[2], None, INK))
    for depth, line, color in sorted(parts, key=lambda part: -part[0]):
        if line is None:
            r = build.temple[0] * 1.25 * cam.focal / depth * scale
            d.circle((head[0] * scale, head[1] * scale), r, BG, INK, 3 * scale)
            continue
        d.line(line, BG, 9 * scale)
        d.line(line, color, 5 * scale)
        for p in line:
            d.circle(p, 4 * scale, color)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def board(rows, path: Path):
    page = Image.new("RGB", (230 + W * len(VIEWS), 70 + H * len(rows)), BG)
    d = ImageDraw.Draw(page)

    def text(x, y, s, n=26, c=INK):
        font = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", n)
        d.text((x, y), s, c, font=font, anchor="lm")

    for i, (name, _, _) in enumerate(VIEWS):
        text(250 + i * W, 36, name)
    text(230 + W * len(VIEWS) - 330, 36, "橙：画面右侧肢体  蓝：左侧", 20, MUTED)
    for j, (label, points) in enumerate(rows):
        text(24, 70 + j * H + H / 2, label)
        for i, (_, yaw, pitch) in enumerate(VIEWS):
            page.paste(render(points, yaw, pitch), (230 + i * W, 70 + j * H))
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save(path)


def main():
    stances = STANCES | WAITING
    board([(k, solve(s)) for k, s in stances.items()], OUT / "flat.png")
    rows = []
    for name, depth in DEPTHS.items():
        rows.append((name, solve(stances[name])))
        rows.append((name + " 加深度", solve(stances[name], depth=depth)))
    board(rows, OUT / "depth.png")


if __name__ == "__main__":
    main()
