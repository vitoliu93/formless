import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .paint import paint
from .scene import LABELS, LIGHTS, SIZE, backdrop, shadow_ink

OUT = Path("output/scene")
PAPER = "#faf8f2"
TEXT = "#3a3836"
CJK = Path("/System/Library/Fonts/STHeiti Medium.ttc")


def _font(n):
    if CJK.exists():
        return ImageFont.truetype(str(CJK), n)
    return ImageFont.load_default(n)


def legend(key: str, width: int, height: int) -> Image.Image:
    """The sun direction from the front and from above, and the four colours."""
    light = LIGHTS[key]
    card = Image.new("RGB", (width, height), PAPER)
    pen = ImageDraw.Draw(card)
    u = width / 200
    big, small = _font(round(26 * u)), _font(round(15 * u))
    pen.text((20 * u, 14 * u), LABELS[key], fill=TEXT, font=big)
    x, y, z = light.sun
    for cy, title, dx, dy in (
        (112 * u, "正面看", x, -y),
        (252 * u, "从上看（下是观察者）", x, z),
    ):
        cx, r = 100 * u, 48 * u
        pen.text((20 * u, cy - 66 * u), title, fill=TEXT, font=small)
        pen.circle((cx, cy), r, outline="#bbb6ac", width=max(1, round(u)))
        pen.circle((cx, cy), 4 * u, fill=TEXT)
        tip = cx + dx * r, cy + dy * r
        pen.line((cx, cy, *tip), fill=TEXT, width=max(1, round(2 * u)))
        pen.circle(tip, 8 * u, fill=light.sun_ink, outline=TEXT)
    for i, (name, ink) in enumerate(
        (
            ("直射光", light.sun_ink),
            ("天空", light.sky_ink),
            ("地面", light.ground_ink),
            ("投影", shadow_ink(light)),
        )
    ):
        top = (318 + 44 * i) * u
        pen.rectangle((20 * u, top, 66 * u, top + 34 * u), fill=ink)
        pen.text((76 * u, top + 8 * u), f"{name} {ink}", fill=TEXT, font=small)
    return card


def build_study(folder: Path, size=SIZE, seed=0) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths, tiles = [], []
    for key, light in LIGHTS.items():
        image = paint(backdrop(light, size=size, seed=seed))
        paths.append(folder / f"{key}.png")
        image.save(paths[-1])
        width = min(size[0], 800)
        height = round(size[1] * width / size[0])
        side = max(200, width // 3)
        tile = Image.new("RGB", (width + side, height), PAPER)
        tile.paste(image.resize((width, height), Image.Resampling.LANCZOS), (0, 0))
        tile.paste(legend(key, side, height), (width, 0))
        tiles.append(tile)
    gap = 24
    board = Image.new(
        "RGB",
        (sum(t.width for t in tiles) + gap * 4, tiles[0].height + gap * 2),
        PAPER,
    )
    x = gap
    for tile in tiles:
        board.paste(tile, (x, gap))
        x += tile.width + gap
    paths.append(folder / "board.png")
    board.save(paths[-1])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for path in build_study(args.out):
        print(path.resolve())


if __name__ == "__main__":
    main()
