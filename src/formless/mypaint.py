import json
import math
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .replay import Recording

ROOT = Path(__file__).parent


def render(recording: Recording) -> Image.Image:
    brush = json.loads((ROOT / "2B.myb").read_text())
    radius = brush["settings"]["radius_logarithmic"]
    radius["base_value"] = (
        math.log(recording.diameter / 2) - radius["inputs"]["pressure"][-1][1]
    )
    w, h = recording.size
    lines = [json.dumps(brush), f"{w} {h}"]
    for stroke in recording.strokes:
        lines.append(str(len(stroke.samples)))
        lines.extend(f"{s.x} {s.y} {s.pressure} {s.time_s}" for s in stroke.samples)
    with TemporaryDirectory() as directory:
        exe = Path(directory) / "pencil"
        try:
            flags = subprocess.check_output(
                ["pkg-config", "--cflags", "--libs", "libmypaint"],
                text=True,
                timeout=10,
            )
            subprocess.run(
                [
                    "cc",
                    "-O2",
                    str(ROOT / "pencil.c"),
                    "-o",
                    str(exe),
                    *shlex.split(flags),
                ],
                check=True,
                timeout=30,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "需要 C 编译器、pkg-config 和 libmypaint。macOS: brew install pkgconf libmypaint"
            ) from exc
        done = subprocess.run(
            [str(exe)],
            input=("\n".join(lines) + "\n").encode(),
            capture_output=True,
            check=False,
            timeout=60,
        )
    if done.returncode:
        raise RuntimeError(f"pencil: {done.stderr.decode(errors='replace')[-500:]}")
    data = done.stdout
    if len(data) != w * h:
        raise RuntimeError("Unexpected mask length")
    image = Image.new("RGB", recording.size, recording.paper)
    image.paste(recording.ink, (0, 0, w, h), Image.frombytes("L", recording.size, data))
    return image
