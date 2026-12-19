import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

from .figure import figure
from .paint import Coat, Painting, paint
from .space import TURNED
from .standing import checked_pose
from .stroke import Sample, Stroke

PAPER = "#faf8f2"

SWATCH_PAIRS = (
    ("#1d4ed8", "#f2d024"),  # blue under, yellow over -> green when wet
    ("#1d4ed8", "#d93829"),  # blue under, red over -> purple when wet
    ("#f2d024", "#d93829"),  # yellow under, red over -> orange when wet
)
SWATCH_WETS = (0.0, 0.5, 1.0)


def _cell_cross(ox: float, oy: float) -> tuple[Stroke, Stroke]:
    steps = 48
    under = Stroke(
        tuple(
            Sample(
                ox + 100.0 + 6.0 * math.sin(math.pi * i / steps),
                oy + 34.0 + 192.0 * i / steps,
                0.78 + 0.18 * math.sin(math.pi * i / steps),
                0.55 * i / steps,
            )
            for i in range(steps + 1)
        )
    )
    over = Stroke(
        tuple(
            Sample(
                ox + 28.0 + 276.0 * i / steps,
                oy + 130.0 - 7.0 * math.sin(math.pi * i / steps),
                0.84 + 0.12 * math.sin(math.pi * i / steps),
                0.75 * i / steps,
            )
            for i in range(steps + 1)
        )
    )
    return under, over


def swatch_painting(seed: int = 7) -> Painting:
    cell_w, cell_h = 332, 260
    pad_x, pad_y = 44, 40
    gap_x, gap_y = 24, 20
    width = pad_x * 2 + cell_w * len(SWATCH_WETS) + gap_x * (len(SWATCH_WETS) - 1)
    height = pad_y * 2 + cell_h * len(SWATCH_PAIRS) + gap_y * (len(SWATCH_PAIRS) - 1)

    coats: list[Coat] = []
    for row, (bottom_ink, top_ink) in enumerate(SWATCH_PAIRS):
        oy = pad_y + row * (cell_h + gap_y)
        for col, wet in enumerate(SWATCH_WETS):
            ox = pad_x + col * (cell_w + gap_x)
            under, over = _cell_cross(ox, oy)
            coats.append(Coat((under,), bottom_ink, diameter=44.0, wet=0.0, cover=1.0))
            coats.append(Coat((over,), top_ink, diameter=34.0, wet=wet, cover=1.0))

    return Painting((width, height), tuple(coats), paper=PAPER, seed=seed)


def figure_paintings(
    pose_name: str = "wind", seed: int = 7
) -> tuple[Painting, Painting]:
    stance = TURNED[pose_name]
    _, recording = figure(checked_pose(stance), stance)
    base_strokes = tuple(
        s for s in recording.strokes if max(p.pressure for p in s.samples) < 0.5
    )
    line_strokes = tuple(
        s for s in recording.strokes if max(p.pressure for p in s.samples) >= 0.5
    )

    def make(wet: float) -> Painting:
        return Painting(
            recording.size,
            (
                Coat(base_strokes, "#e8b820", diameter=24.0, wet=wet, cover=1.0),
                Coat(line_strokes, "#1d4ed8", diameter=18.0, wet=wet, cover=1.0),
            ),
            paper=PAPER,
            seed=seed,
        )

    return make(0.0), make(1.0)


def build_study(folder: Path) -> tuple[Path, Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    swatch = swatch_painting()
    swatch_json = folder / "swatch.json"
    swatch.save(swatch_json)
    swatch_img = paint(swatch)
    swatch_png = folder / "swatch.png"
    swatch_img.save(swatch_png)

    dry_fig, wet_fig = figure_paintings()
    left = paint(dry_fig)
    right = paint(wet_fig)
    w, h = left.size
    pair = Image.new("RGB", (w * 2 + 2, h), PAPER)
    pair.paste(left, (0, 0))
    pair.paste(right, (w + 2, 0))
    draw = ImageDraw.Draw(pair)
    draw.line((w, 24, w, h - 24), fill="#d6d2c9", width=2)
    figure_png = folder / "figure.png"
    pair.save(figure_png)
    return swatch_png, figure_png, swatch_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("output/paint"))
    args = parser.parse_args()
    swatch_png, figure_png, swatch_json = build_study(args.out)
    print(swatch_png.resolve())
    print(figure_png.resolve())
    print(swatch_json.resolve())


if __name__ == "__main__":
    main()
