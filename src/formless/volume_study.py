"""Sheets that show the volume of a figure and the light on it."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .builds import BUILDS
from .light import cast, shade
from .pose_study import CJK, INK, PAPER, font
from .poses import POSES
from .space import INTENTS
from .triptych import posed
from .volume import PARTS, Solid, solid

SUNS = {
    "左上": (-0.5, 0.78, 0.38),
    "右上": (0.5, 0.78, 0.38),
    "正上": (0, 0.95, 0.31),
    "后方": (-0.3, 0.72, -0.62),
}
ROOM = 600, 260
"""Pixels added at each side and below, so that the shadow on the ground fits."""
TOP = 70
COLOURS = {
    "head": "#e8c4a4",
    "torso": "#c8423c",
    "pelvis": "#7d3fa0",
    "hair": "#2e2d44",
    "skirt": "#a286ca",
    "left.upper_arm": "#3a74d8",
    "left.forearm": "#5ca9ee",
    "left.hand": "#a3ddff",
    "left.thigh": "#3c8a3c",
    "left.shin": "#70bd5c",
    "left.foot": "#b6e68c",
    "right.upper_arm": "#da7728",
    "right.forearm": "#f0aa48",
    "right.hand": "#ffdc84",
    "right.thigh": "#965b28",
    "right.shin": "#c08352",
    "right.foot": "#dcb484",
}


def depth_view(body: Solid) -> Image.Image:
    """Near is bright and far is dark."""
    small = body.depth.crop(body.mask.getbbox()).resize((400, 800))
    low, high = small.getextrema()
    by = 215 / max(high - low, 1)
    grey = body.depth.point(lambda v: v * by + (40 - low * by)).convert("L")
    return on_paper(grey.convert("RGB"), body)


def part_view(body: Solid) -> Image.Image:
    page = Image.new("RGB", body.size, PAPER)
    for name, number in PARTS.items():
        here = body.part.point([255 * (v == number) for v in range(256)])
        page.paste(COLOURS[name], (0, 0), here)
    return page


def on_paper(image: Image.Image, body: Solid) -> Image.Image:
    page = Image.new("RGB", body.size, PAPER)
    page.paste(image, (0, 0), body.mask)
    return page


def roomy(body: Solid) -> Solid:
    """The same figure on a larger page."""
    side, below = ROOM
    size = body.size[0] + 2 * side, body.size[1] + below

    def moved(image):
        page = Image.new(image.mode, size)
        page.paste(image, (side, 0))
        return page

    return Solid(size, *map(moved, (body.mask, body.depth, body.normal, body.part)))


def lit_view(body: Solid, sun) -> Image.Image:
    wide = roomy(body)
    page = Image.new("RGB", wide.size, PAPER)
    shadow = cast(wide, sun).point(lambda v: v * 0.55)
    page.paste("#6d7474", (0, 0), shadow)
    # The wide page keeps only the images. The light needs the whole parts too.
    lit = ImageOps.colorize(shade(body, sun), "#14181c", "#fbf8ee")
    page.paste(lit, (ROOM[0], 0), body.mask)
    return page


def sheet(rows) -> Image.Image:
    """Rows of (title, picture) pairs on one page, at half size."""
    size = rows[0][0][1].size
    wide, tall = size[0] // 2, size[1] // 2
    page = Image.new("RGB", (wide * len(rows[0]), (TOP + tall) * len(rows)), PAPER)
    pen = ImageDraw.Draw(page)
    for j, row in enumerate(rows):
        for i, (title, image) in enumerate(row):
            x, y = wide * i, (TOP + tall) * j
            small = image.resize((wide, tall), Image.Resampling.LANCZOS)
            page.paste(small, (x, y + TOP))
            pen.text((x + wide / 2, y + TOP / 2), title, INK, font(30), "mm")
    return page


def label(chinese: str, english: str) -> str:
    return chinese if CJK.exists() else english


def maps(body: Solid) -> Image.Image:
    return sheet(
        [
            [
                (label("深度", "depth"), depth_view(body)),
                (label("法线", "normal"), on_paper(body.normal, body)),
                (label("部位", "part"), part_view(body)),
            ]
        ]
    )


def lights(body: Solid) -> Image.Image:
    names = ("left", "right", "top", "back")
    return sheet(
        [
            [
                (label(title, name), lit_view(body, sun))
                for name, (title, sun) in zip(names, SUNS.items(), strict=True)
            ]
        ]
    )


def board(bodies: dict[str, Solid]) -> Image.Image:
    return sheet(
        [
            [
                (f"{name} {side}", lit_view(body, SUNS[sun]))
                for name, body in bodies.items()
            ]
            for side, sun in (("left", "左上"), ("right", "右上"))
        ]
    )


def main():
    names = [*INTENTS, *POSES]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=names)
    parser.add_argument("--board", nargs="+", choices=names, metavar="NAME")
    parser.add_argument("--build", choices=BUILDS, default="standard")
    parser.add_argument("--yaw", type=float, default=0)
    parser.add_argument("--out", type=Path, default=Path("output/volume"))
    args = parser.parse_args()
    if bool(args.name) == bool(args.board):
        parser.error("需要一个 NAME，或 --board NAME [NAME ...]")
    build = BUILDS[args.build]
    try:
        bodies = {
            name: solid(posed(name, build), build, args.yaw)
            for name in args.board or [args.name]
        }
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.board:
        pages = {"board": board(bodies)}
    else:
        body = bodies[args.name]
        pages = {f"{args.name}-maps": maps(body), f"{args.name}-light": lights(body)}
    for name, page in pages.items():
        path = args.out / f"{name}.png"
        page.save(path)
        print(path.resolve())


if __name__ == "__main__":
    main()
