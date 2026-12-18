import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from PIL import Image

from .stroke import Sample, Stroke, draw


@dataclass(frozen=True)
class Recording:
    size: tuple[int, int]
    strokes: tuple[Stroke, ...]
    diameter: float
    seed: int
    ink: str = "#25232b"
    paper: str = "#faf8f2"
    preset: str = "deevad-2B-v1"

    def __post_init__(self):
        if len(self.size) != 2 or any(
            type(n) is not int or not 0 < n <= 8192 for n in self.size
        ):
            raise ValueError("Invalid canvas size")
        if not isfinite(self.diameter) or not 1 <= self.diameter <= 128:
            raise ValueError("Invalid diameter")
        if self.preset != "deevad-2B-v1":
            raise ValueError("Unsupported preset")
        for stroke in self.strokes:
            for point in stroke.samples:
                if not (
                    0 <= point.x < self.size[0]
                    and 0 <= point.y < self.size[1]
                    and point.time_s <= 3600
                ):
                    raise ValueError("Sample outside canvas or time range")

    def save(self, path: Path):
        data = {
            "version": 1,
            "preset": self.preset,
            "size": self.size,
            "diameter": self.diameter,
            "seed": self.seed,
            "ink": self.ink,
            "paper": self.paper,
            "strokes": [
                [[p.x, p.y, p.pressure, p.time_s] for p in stroke.samples]
                for stroke in self.strokes
            ],
        }
        path.write_text(json.dumps(data, separators=(",", ":")))

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text())
        if data.pop("version") != 1:
            raise ValueError("Unsupported recording version")
        data["size"] = tuple(data["size"])
        data["strokes"] = tuple(
            Stroke(tuple(Sample(*p) for p in row)) for row in data["strokes"]
        )
        return cls(**data)

    def reference(self):
        image = Image.new("RGB", self.size, self.paper)
        for stroke in self.strokes:
            draw(image, stroke, self.diameter, self.ink)
        return image
