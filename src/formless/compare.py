import argparse
import random
from math import pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .mypaint import render
from .replay import Recording
from .stroke import Sample, Stroke


def exercises(seed=42):
    rng = random.Random(seed)
    strokes = []

    def add(points):
        strokes.append(
            Stroke(
                tuple(Sample(x, y, p, i / 180) for i, (x, y, p) in enumerate(points))
            )
        )

    for i in range(6):
        add([(80 + i * 47, 78, 0.25 + 0.15 * i)])
    for x in (420, 640):
        add([(x + i, 78, 0.8) for i in range(168)])
    for j in range(2):

        def wave(i, j=j):
            t = i / 720
            return (
                78 + i,
                210 + j * 141 - 48 * sin(2 * pi * t),
                0.1 + 0.9 * (t if j else 1 - t),
            )

        add([wave(i) for i in range(721)])
    add(
        [
            (79, 565, 0.2),
            (177, 437, 0.95),
            (248, 574, 0.6),
            (311, 443, 0.95),
            (397, 554, 0.15),
        ]
    )
    offsets = [(rng.uniform(-5, 5), rng.uniform(-4, 4)) for _ in range(9)]
    for passes, x in enumerate((459, 588, 717), 1):
        for i, (high, low) in enumerate(offsets):
            start = x + i * 10
            points = [
                (start + 41, 459 + high, 0.46),
                (start - 10, 558 + low, 0.46),
            ]
            for _ in range(passes):
                add(points)
    return Recording((880, 640), tuple(strokes), 16, seed)


def compare(recording, folder):
    folder.mkdir(parents=True, exist_ok=True)
    recording.save(folder / "strokes.json")
    replay = Recording.load(folder / "strokes.json")
    ref = replay.reference()
    ref.save(folder / "reference.png")
    pencil = render(replay)
    pencil.save(folder / "2b.png")
    w, h = replay.size
    pair = Image.new("RGB", (w * 2 + 2, h + 92), replay.paper)
    d = ImageDraw.Draw(pair)
    for i, (im, label) in enumerate(
        [(ref, "01    PILLOW   /   ROUND"), (pencil, "02    LIBMYPAINT   /   2B")]
    ):
        x = i * (w + 2)
        pair.paste(im, (x, 92))
        d.text(
            (x + 64, 36), label, fill="#49464a", font=ImageFont.load_default(size=25)
        )
    d.line((w, 30, w, h + 60), "#d6d2c9", 2)
    pair.save(folder / "pair.png")
    pair.thumbnail((1320, 1250), Image.Resampling.LANCZOS)
    pair.save(folder / "preview.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=Path("output/comparison"))
    args = parser.parse_args()
    data = Recording.load(args.recording) if args.recording else exercises()
    try:
        compare(data, args.out)
    except RuntimeError as error:
        parser.error(str(error))
    print((args.out / "pair.png").resolve())
