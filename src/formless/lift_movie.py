"""Five synchronized views. Bottom strip enlarges the same pixels."""

import json
import subprocess
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .body_study import BLUE, PINK, anatomy
from .lift import sample
from .views import BG, GOLD, LINE, MINT, PALE, VIEWS, WHITE, W, camera, render

OUT = Path("output/lift")
FPS = 30
N = 150
S = 3


@lru_cache
def font(n):
    return ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", n)


def progress(i):
    u = max(0, min(1, (i - 15) / 105))
    return u * u * (3 - 2 * u)


def shot(yaw, pitch):
    cam = camera(yaw, pitch)
    return replace(cam, center=(331, 450)) if yaw == 90 else cam


def frame(t):
    pts, torso, angles = sample(t)
    page = Image.new("RGB", (W * 5, 1080), BG)
    d = ImageDraw.Draw(page)

    def label(x, y, s, n, c=WHITE):
        d.text((x, y), s, c, font=font(n), anchor="lm")

    label(32, 46, "抬手触额    /    五机位同步", 42)
    label(865, 46, f"肩胛上旋  {angles[0]:.1f}°", 31, BLUE)
    label(1260, 46, f"胸廓转动  {abs(angles[2]):.1f}°", 31, PALE)
    label(1680, 46, f"脊柱侧倾  {angles[3]:.1f}°", 31, PINK)
    label(
        2170,
        46,
        "已触额" if t == 1 else "抬手中" if t else "准备",
        32,
        MINT if t == 1 else GOLD,
    )
    d.rectangle((0, 88, W * 5, 93), LINE)
    d.rectangle((0, 88, round(W * 5 * t), 93), MINT)
    for i, (name, yaw, pitch) in enumerate(VIEWS):
        x = i * W
        cam = shot(yaw, pitch)
        im = render(cam, partial(anatomy, points=pts), S, torso=torso, touching=t == 1)
        label(x + 24, 133, name + "   " + str(abs(pitch or yaw)) + "°", 32)
        page.paste(
            im.crop((0, 12 * S, W * S, 612 * S)).resize(
                (W, 600), Image.Resampling.LANCZOS
            ),
            (x, 164),
        )
        u, v, _ = cam.project((32, 1360, 0))
        u, v = round(u * S), round(v * S)
        crop = im.crop((u - 352, v - 204, u + 352, v + 204))
        page.paste(crop.resize((W, 272), Image.Resampling.LANCZOS), (x, 808))
        d.line((x, 766, x + W, 766), LINE, 2)
        label(x + 24, 788, "肩带与胸廓   ×2", 23, PALE)
        if i:
            d.line((x, 100, x, 1080), LINE, 2)
    return page, {"t": t, "points": pts, "angles": angles}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "2350x1080",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "reach.mp4"),
    ]
    data = []
    last = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(N):
            t = progress(i)
            if t != last:
                page, record = frame(t)
                raw = page.tobytes()
                last = t
            if i in (0, 40, 68, 95, 120):
                page.resize((1175, 540), Image.Resampling.LANCZOS).save(
                    OUT / f"{i}.png"
                )
            data.append(record)
            proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait(timeout=45):
            raise RuntimeError("ffmpeg failed")
    (OUT / "frames.json").write_text(json.dumps({"fps": FPS, "frames": data}))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(OUT / "reach.mp4"),
            "-filter_complex",
            "fps=15,scale=1176:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4",
            "-loop",
            "0",
            str(OUT / "reach.gif"),
        ],
        timeout=60,
        check=True,
    )


if __name__ == "__main__":
    main()
