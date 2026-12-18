from math import pi, sin
from pathlib import Path

from PIL import Image

from .stroke import Sample, Stroke, draw


def study() -> Image.Image:
    scale = 3
    paper = Image.new("RGB", (1200 * scale, 720 * scale), "#f5f1e7")
    for row, profile in enumerate((lambda t: 0.26, lambda t: 1 - t, lambda t: t)):
        samples = []
        for i in range(401):
            t = i / 400
            x = 140 + 920 * t + 34 * sin(4 * pi * t)
            y = 160 + row * 200 - 58 * sin(2 * pi * t) + 14 * sin(4 * pi * t)
            samples.append(Sample(x * scale, y * scale, profile(t), t))
        draw(paper, Stroke(tuple(samples)), 36 * scale, "#1e3030")
    return paper.resize((1200, 720), Image.Resampling.LANCZOS)


def main():
    path = Path("output/study.png")
    path.parent.mkdir(exist_ok=True)
    study().save(path)
    print(path.resolve())
