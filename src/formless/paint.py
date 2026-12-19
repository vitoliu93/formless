import atexit
import hashlib
import json
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from itertools import pairwise
from math import hypot, isfinite
from pathlib import Path

from PIL import Image

from .stroke import Sample, Stroke

ROOT = Path(__file__).parent
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_CACHE_DIR: Path | None = None
_CACHE_KEY: str | None = None
_CACHE_BIN: Path | None = None


def _parse_hex(color: str) -> tuple[float, float, float]:
    if not isinstance(color, str) or not _HEX_RE.match(color):
        raise ValueError(f"Expected #rrggbb color, got {color!r}")
    return (
        int(color[1:3], 16) / 255.0,
        int(color[3:5], 16) / 255.0,
        int(color[5:7], 16) / 255.0,
    )


@dataclass(frozen=True)
class Coat:
    strokes: tuple[Stroke, ...]
    ink: str
    diameter: float
    wet: float = 0.0
    cover: float = 1.0

    def __post_init__(self):
        _parse_hex(self.ink)
        if not isfinite(self.diameter) or self.diameter <= 0 or self.diameter > 512:
            raise ValueError("Invalid diameter")
        if not isfinite(self.wet) or not 0.0 <= self.wet <= 1.0:
            raise ValueError("wet must be between 0 and 1")
        if not isfinite(self.cover) or not 0.0 <= self.cover <= 1.0:
            raise ValueError("cover must be between 0 and 1")


@dataclass(frozen=True)
class Painting:
    size: tuple[int, int]
    coats: tuple[Coat, ...]
    paper: str = "#faf8f2"
    seed: int = 0

    def __post_init__(self):
        if len(self.size) != 2 or any(
            type(n) is not int or not 0 < n <= 8192 for n in self.size
        ):
            raise ValueError("Invalid canvas size")
        _parse_hex(self.paper)
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")

    def save(self, path: Path | str) -> None:
        data = {
            "version": 1,
            "size": list(self.size),
            "paper": self.paper,
            "seed": self.seed,
            "coats": [
                {
                    "ink": coat.ink,
                    "diameter": coat.diameter,
                    "wet": coat.wet,
                    "cover": coat.cover,
                    "strokes": [
                        [[p.x, p.y, p.pressure, p.time_s] for p in stroke.samples]
                        for stroke in coat.strokes
                    ],
                }
                for coat in self.coats
            ],
        }
        Path(path).write_text(json.dumps(data, separators=(",", ":")))

    @classmethod
    def load(cls, path: Path | str) -> "Painting":
        data = json.loads(Path(path).read_text())
        if data.pop("version") != 1:
            raise ValueError("Unsupported painting version")
        coats = tuple(
            Coat(
                strokes=tuple(
                    Stroke(tuple(Sample(*p) for p in row)) for row in item["strokes"]
                ),
                ink=item["ink"],
                diameter=item["diameter"],
                wet=item["wet"],
                cover=item["cover"],
            )
            for item in data["coats"]
        )
        return cls(
            size=tuple(data["size"]),
            coats=coats,
            paper=data["paper"],
            seed=data["seed"],
        )


def _cleanup_cache() -> None:
    if _CACHE_DIR is not None and _CACHE_DIR.exists():
        shutil.rmtree(_CACHE_DIR, ignore_errors=True)


atexit.register(_cleanup_cache)


def _binary() -> Path:
    global _CACHE_DIR, _CACHE_KEY, _CACHE_BIN
    src = ROOT / "paint.c"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    if _CACHE_BIN is not None and _CACHE_KEY == digest and _CACHE_BIN.exists():
        return _CACHE_BIN
    if _CACHE_DIR is None or not _CACHE_DIR.exists():
        _CACHE_DIR = Path(tempfile.mkdtemp(prefix="formless-paint-"))
    exe = _CACHE_DIR / f"paint-{digest}"
    try:
        subprocess.run(
            ["cc", "-O2", "-std=c11", str(src), "-o", str(exe), "-lm"],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("C compiler (cc) is required to build paint.c") from exc
    _CACHE_KEY = digest
    _CACHE_BIN = exe
    return exe


def _timeout(painting: Painting) -> float:
    """Seconds allowed: a minute, plus time for every pixel the brush visits.

    A full background visits 4.8e9 pixels and takes about 2.7 ns for each on a
    busy 12-core Mac. 50 ns leaves room for a machine many times slower.
    """
    visits = 0.0
    for coat in painting.coats:
        radius = coat.diameter / 2
        step = max(0.75, min(2.0, 0.14 * radius))
        dab = (2 * radius * (1 + 0.55 * coat.wet) + 3) ** 2
        for stroke in coat.strokes:
            length = sum(
                hypot(b.x - a.x, b.y - a.y) for a, b in pairwise(stroke.samples)
            )
            visits += (length / step + len(stroke.samples)) * dab
    return 60 + 50e-9 * visits


def paint(painting: Painting) -> Image.Image:
    w, h = painting.size
    pr, pg, pb = _parse_hex(painting.paper)
    seed_u32 = painting.seed & 0xFFFFFFFF

    chunks = [struct.pack("=iiIfffi", w, h, seed_u32, pr, pg, pb, len(painting.coats))]
    for coat in painting.coats:
        ir, ig, ib = _parse_hex(coat.ink)
        chunks.append(
            struct.pack(
                "=ffffffi",
                ir,
                ig,
                ib,
                float(coat.diameter),
                float(coat.wet),
                float(coat.cover),
                len(coat.strokes),
            )
        )
        for stroke in coat.strokes:
            n = len(stroke.samples)
            chunks.append(struct.pack("=i", n))
            flat = []
            for s in stroke.samples:
                flat.extend(
                    (float(s.x), float(s.y), float(s.pressure), float(s.time_s))
                )
            chunks.append(struct.pack(f"={n * 4}f", *flat))

    done = subprocess.run(
        [str(_binary())],
        input=b"".join(chunks),
        capture_output=True,
        check=False,
        timeout=_timeout(painting),
    )
    if done.returncode:
        raise RuntimeError(f"paint: {done.stderr.decode(errors='replace')[-500:]}")
    data = done.stdout
    if len(data) != w * h * 3:
        raise RuntimeError(f"Unexpected RGB length {len(data)} != {w * h * 3}")
    return Image.frombytes("RGB", painting.size, data)
