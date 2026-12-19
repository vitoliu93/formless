import colorsys
import math
import random
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest
from PIL import Image

from formless.paint import Coat, Painting, _timeout, paint
from formless.stroke import Sample, Stroke


def hline(
    x0: float,
    x1: float,
    y: float,
    pressure: float = 0.9,
    duration: float = 0.5,
    steps: int = 40,
) -> Stroke:
    return Stroke(
        tuple(
            Sample(
                x0 + (x1 - x0) * i / steps,
                y,
                pressure,
                duration * i / steps,
            )
            for i in range(steps + 1)
        )
    )


def vline(
    x: float,
    y0: float,
    y1: float,
    pressure: float = 0.9,
    duration: float = 0.5,
    steps: int = 40,
) -> Stroke:
    return Stroke(
        tuple(
            Sample(
                x,
                y0 + (y1 - y0) * i / steps,
                pressure,
                duration * i / steps,
            )
            for i in range(steps + 1)
        )
    )


def mean_rgb(
    img: Image.Image, cx: int, cy: int, half: int = 2
) -> tuple[float, float, float]:
    crop = img.crop((cx - half, cy - half, cx + half + 1, cy + half + 1))
    pixels = list(crop.get_flattened_data())
    n = len(pixels)
    return tuple(sum(p[c] for p in pixels) / n for c in range(3))


def rgb_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def hex_rgb(color: str) -> tuple[float, float, float]:
    return tuple(float(int(color[i : i + 2], 16)) for i in (1, 3, 5))


def edge_transition_width(
    img: Image.Image, x: int, y_center: int, paper: tuple[float, float, float]
) -> float:
    h = img.height
    profile = [rgb_dist(img.getpixel((x, y)), paper) for y in range(h)]
    peak = max(profile[max(0, y_center - 5) : min(h, y_center + 6)])
    assert peak > 30.0
    norm = [v / peak for v in profile]

    def crossing(ys, level):
        for a, b in pairwise(ys):
            va, vb = norm[a], norm[b]
            if (va <= level <= vb) or (vb <= level <= va):
                if abs(vb - va) < 1e-9:
                    return float(a)
                t = (level - va) / (vb - va)
                return a + t * (b - a)
        raise AssertionError(f"Level {level} not crossed")

    top_ys = list(range(y_center + 1))
    bot_ys = list(range(h - 1, y_center - 1, -1))
    top_w = abs(crossing(top_ys, 0.9) - crossing(top_ys, 0.1))
    bot_w = abs(crossing(bot_ys, 0.9) - crossing(bot_ys, 0.1))
    return 0.5 * (top_w + bot_w)


def test_data_defaults_and_validation():
    s = hline(20, 100, 50)
    coat = Coat((s,), "#1d4ed8", 20.0)
    assert coat.wet == 0.0
    assert coat.cover == 1.0
    p = Painting((160, 120), (coat,))
    assert p.paper == "#faf8f2"
    assert p.seed == 0

    img = paint(p)
    assert img.mode == "RGB"
    assert img.size == (160, 120)

    with pytest.raises(ValueError):
        Coat((s,), "#1d4ed8", 20.0, wet=-0.1)
    with pytest.raises(ValueError):
        Coat((s,), "#1d4ed8", 20.0, wet=1.1)
    with pytest.raises(ValueError):
        Coat((s,), "#1d4ed8", 20.0, cover=-0.1)
    with pytest.raises(ValueError):
        Coat((s,), "#1d4ed8", 20.0, cover=1.2)
    with pytest.raises(ValueError):
        Coat((s,), "#1d4ed8", 0.0)
    with pytest.raises(ValueError):
        Coat((s,), "blue", 20.0)
    with pytest.raises(ValueError):
        Painting((0, 100), ())


def test_deterministic_and_round_trip(tmp_path: Path):
    p = Painting(
        (200, 160),
        (
            Coat((vline(90, 20, 140),), "#1d4ed8", 26.0, wet=0.2, cover=0.9),
            Coat((hline(25, 175, 80),), "#f2d024", 24.0, wet=0.8, cover=0.85),
        ),
        paper="#f7f4ec",
        seed=17,
    )
    first = paint(p)
    second = paint(p)
    assert first.tobytes() == second.tobytes()

    path = tmp_path / "painting.json"
    p.save(path)
    loaded = Painting.load(path)
    assert loaded == p
    assert paint(loaded).tobytes() == first.tobytes()


def test_dry_cover_and_monotonic_transparency():
    under = Coat((vline(100, 20, 140),), "#1d4ed8", 32.0, wet=0.0, cover=1.0)
    top_stroke = hline(30, 170, 80, pressure=0.9)

    alone = paint(
        Painting(
            (200, 160), (Coat((top_stroke,), "#f2d024", 26.0, wet=0.0, cover=1.0),)
        )
    )
    alone_rgb = mean_rgb(alone, 100, 80)

    covered = paint(
        Painting(
            (200, 160),
            (under, Coat((top_stroke,), "#f2d024", 26.0, wet=0.0, cover=1.0)),
        )
    )
    covered_rgb = mean_rgb(covered, 100, 80)
    max_diff = max(abs(a - b) for a, b in zip(alone_rgb, covered_rgb))
    assert max_diff <= 8.0, (
        f"Dry cover=1 diff {max_diff} > 8 ({covered_rgb} vs {alone_rgb})"
    )

    # Monotonic transparency as cover decreases
    under_only = mean_rgb(paint(Painting((200, 160), (under,))), 100, 80)
    covers = [1.0, 0.75, 0.5, 0.25, 0.0]
    dists_to_under = []
    for c in covers:
        im = paint(
            Painting(
                (200, 160),
                (under, Coat((top_stroke,), "#f2d024", 26.0, wet=0.0, cover=c)),
            )
        )
        dists_to_under.append(rgb_dist(mean_rgb(im, 100, 80), under_only))
    for a, b in pairwise(dists_to_under):
        assert a > b + 5.0, (
            f"cover transparency not strictly monotonic: {dists_to_under}"
        )


def test_wet_mixing_monotonic_and_subtractive():
    under = Coat((vline(100, 20, 140),), "#1d4ed8", 34.0, wet=0.0, cover=1.0)
    top_stroke = hline(25, 175, 80, pressure=0.9)

    bottom_rgb = mean_rgb(paint(Painting((200, 160), (under,))), 100, 80)
    top_rgb = mean_rgb(
        paint(
            Painting(
                (200, 160), (Coat((top_stroke,), "#f2d024", 28.0, wet=0.0, cover=1.0),)
            )
        ),
        100,
        80,
    )

    wets = [0.0, 0.25, 0.5, 0.75, 1.0]
    overlaps = []
    for w in wets:
        im = paint(
            Painting(
                (200, 160),
                (under, Coat((top_stroke,), "#f2d024", 28.0, wet=w, cover=1.0)),
            )
        )
        overlaps.append(mean_rgb(im, 100, 80))

    # Moving away from pure top toward the mix monotonically as wet increases
    dists_from_top = [rgb_dist(c, top_rgb) for c in overlaps]
    dists_from_bottom = [rgb_dist(c, bottom_rgb) for c in overlaps]
    for a, b in pairwise(dists_from_top):
        assert b > a + 3.0, f"wet mix distance from top not monotonic: {dists_from_top}"
    for a, b in pairwise(dists_from_bottom):
        assert b < a - 3.0, (
            f"wet mix distance from bottom not monotonic: {dists_from_bottom}"
        )

    # Wet=1 overlap is strictly between top and bottom (not collapsed to either)
    wet_rgb = overlaps[-1]
    full_span = rgb_dist(top_rgb, bottom_rgb)
    assert 0.2 * full_span < rgb_dist(wet_rgb, top_rgb) < 0.85 * full_span
    assert 0.2 * full_span < rgb_dist(wet_rgb, bottom_rgb) < 0.85 * full_span

    # Subtractive check: Yellow over Blue MUST be green, NOT gray
    r, g, b = wet_rgb
    assert g > r + 15.0 and g > b + 20.0, f"Yellow+Blue overlap not green: {wet_rgb}"
    hue, sat, _ = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    assert 75.0 <= hue * 360.0 <= 165.0, f"Yellow+Blue hue not green: {hue * 360:.1f}"
    assert sat >= 0.28, f"Yellow+Blue too gray (sat={sat:.2f}): {wet_rgb}"

    # Also pure #ffff00 over #0000ff must be green (RGB average would be pure gray 128,128,128)
    pure_im = paint(
        Painting(
            (200, 160),
            (
                Coat((vline(100, 20, 140),), "#0000ff", 34.0, wet=0.0, cover=1.0),
                Coat((top_stroke,), "#ffff00", 28.0, wet=1.0, cover=1.0),
            ),
        )
    )
    pr, pg, pb = mean_rgb(pure_im, 100, 80)
    assert pg > pr + 20.0 and pg > pb + 10.0, (
        f"Pure #ffff00+#0000ff not green: {(pr, pg, pb)}"
    )
    ph, ps, _ = colorsys.rgb_to_hsv(pr / 255.0, pg / 255.0, pb / 255.0)
    assert 75.0 <= ph * 360.0 <= 170.0 and ps >= 0.25, (
        f"Pure Y+B not green: H={ph * 360:.1f} S={ps:.2f}"
    )

    # Red over Blue produces purple/violet (R and B both exceed G)
    rb_im = paint(
        Painting(
            (200, 160),
            (
                Coat((vline(100, 20, 140),), "#1d4ed8", 34.0, wet=0.0, cover=1.0),
                Coat((top_stroke,), "#d93829", 28.0, wet=1.0, cover=1.0),
            ),
        )
    )
    rr, rg, rb = mean_rgb(rb_im, 100, 80)
    assert rr > rg + 15.0 and rb > rg + 15.0, f"Red+Blue not purple: {(rr, rg, rb)}"


def test_wet_pigment_carry_and_dry_no_carry():
    under = Coat((vline(90, 20, 140),), "#1d4ed8", 32.0, wet=0.0, cover=1.0)
    top_stroke = hline(30, 290, 80, pressure=0.9, duration=0.8, steps=80)

    # Wet stroke with and without blue under-stroke
    wet_alone = paint(
        Painting(
            (320, 160), (Coat((top_stroke,), "#f2d024", 24.0, wet=1.0, cover=1.0),)
        )
    )
    wet_cross = paint(
        Painting(
            (320, 160),
            (under, Coat((top_stroke,), "#f2d024", 24.0, wet=1.0, cover=1.0)),
        )
    )

    # Sample at increasing distances past the blue band (blue center=90, radius~16 -> exits ~106)
    xs = [125, 150, 185, 240]
    shifts = [
        rgb_dist(mean_rgb(wet_cross, x, 80), mean_rgb(wet_alone, x, 80)) for x in xs
    ]
    assert shifts[0] > 20.0, f"Wet brush carried too little color after exit: {shifts}"
    for a, b in pairwise(shifts):
        assert a > b + 2.0, (
            f"Carried color did not fade monotonically with distance: {shifts}"
        )

    # Before the crossing, wet stroke carries nothing yet
    before_shift = rgb_dist(mean_rgb(wet_cross, 50, 80), mean_rgb(wet_alone, 50, 80))
    assert before_shift < 3.0, f"Wet brush affected before crossing: {before_shift}"

    # Dry stroke carries NO color after leaving the crossing
    dry_alone = paint(
        Painting(
            (320, 160), (Coat((top_stroke,), "#f2d024", 24.0, wet=0.0, cover=1.0),)
        )
    )
    dry_cross = paint(
        Painting(
            (320, 160),
            (under, Coat((top_stroke,), "#f2d024", 24.0, wet=0.0, cover=1.0)),
        )
    )
    for x in xs:
        diff = max(
            abs(a - b)
            for a, b in zip(mean_rgb(dry_cross, x, 80), mean_rgb(dry_alone, x, 80))
        )
        assert diff <= 2.0, f"Dry stroke carried color at x={x}: diff={diff}"


def test_edge_softness_ratio():
    stroke = hline(30, 190, 90, pressure=0.9)
    paper_hex = "#faf8f2"
    paper = hex_rgb(paper_hex)

    dry_im = paint(
        Painting(
            (220, 180),
            (Coat((stroke,), "#1d4ed8", 28.0, wet=0.0, cover=1.0),),
            paper=paper_hex,
        )
    )
    mid_im = paint(
        Painting(
            (220, 180),
            (Coat((stroke,), "#1d4ed8", 28.0, wet=0.5, cover=1.0),),
            paper=paper_hex,
        )
    )
    wet_im = paint(
        Painting(
            (220, 180),
            (Coat((stroke,), "#1d4ed8", 28.0, wet=1.0, cover=1.0),),
            paper=paper_hex,
        )
    )

    w_dry = edge_transition_width(dry_im, 110, 90, paper)
    w_mid = edge_transition_width(mid_im, 110, 90, paper)
    w_wet = edge_transition_width(wet_im, 110, 90, paper)

    assert w_wet >= 1.5 * w_dry, (
        f"Wet edge ({w_wet:.2f}) not >= 1.5x dry edge ({w_dry:.2f})"
    )
    assert w_dry < w_mid < w_wet, (
        f"Edge softness not monotonic: dry={w_dry:.2f} mid={w_mid:.2f} wet={w_wet:.2f}"
    )


def test_no_global_blur():
    left_stroke = hline(25, 135, 90, pressure=0.9)
    right_stroke = hline(185, 295, 90, pressure=0.9)
    paper_hex = "#faf8f2"
    paper = hex_rgb(paper_hex)

    only_dry = paint(
        Painting(
            (320, 180),
            (Coat((left_stroke,), "#1d4ed8", 26.0, wet=0.0, cover=1.0),),
            paper=paper_hex,
        )
    )
    mixed = paint(
        Painting(
            (320, 180),
            (
                Coat((left_stroke,), "#1d4ed8", 26.0, wet=0.0, cover=1.0),
                Coat((right_stroke,), "#1d4ed8", 26.0, wet=1.0, cover=1.0),
            ),
            paper=paper_hex,
        )
    )
    # Left half with dry stroke must be byte-for-byte untouched by the wet coat on the right
    assert (
        only_dry.crop((0, 0, 155, 180)).tobytes()
        == mixed.crop((0, 0, 155, 180)).tobytes()
    )

    w_left = edge_transition_width(mixed, 80, 90, paper)
    w_right = edge_transition_width(mixed, 240, 90, paper)
    assert w_right >= 1.5 * w_left


def test_pressure_and_speed_effects():
    paper_hex = "#faf8f2"
    paper = hex_rgb(paper_hex)

    def ink_energy(img: Image.Image) -> float:
        return sum(rgb_dist(p, paper) for p in img.get_flattened_data())

    def stroke_width(img: Image.Image, x: int) -> int:
        return sum(
            1 for y in range(img.height) if rgb_dist(img.getpixel((x, y)), paper) > 25.0
        )

    # Zero pressure leaves paper untouched
    zero_im = paint(
        Painting(
            (200, 120),
            (Coat((hline(30, 170, 60, pressure=0.0),), "#1d4ed8", 24.0),),
            paper=paper_hex,
        )
    )
    assert ink_energy(zero_im) == 0.0

    # Higher pressure -> wider and stronger
    light_im = paint(
        Painting(
            (200, 120),
            (Coat((hline(30, 170, 60, pressure=0.25),), "#1d4ed8", 24.0),),
            paper=paper_hex,
        )
    )
    heavy_im = paint(
        Painting(
            (200, 120),
            (Coat((hline(30, 170, 60, pressure=0.95),), "#1d4ed8", 24.0),),
            paper=paper_hex,
        )
    )
    assert stroke_width(heavy_im, 100) > stroke_width(light_im, 100) + 4
    assert ink_energy(heavy_im) > ink_energy(light_im) * 1.8

    # Slower speed -> wider / more pigment deposited than fast flick
    slow_im = paint(
        Painting(
            (240, 120),
            (Coat((hline(30, 210, 60, pressure=0.8, duration=1.5),), "#1d4ed8", 24.0),),
            paper=paper_hex,
        )
    )
    fast_im = paint(
        Painting(
            (240, 120),
            (
                Coat(
                    (hline(30, 210, 60, pressure=0.8, duration=0.04),), "#1d4ed8", 24.0
                ),
            ),
            paper=paper_hex,
        )
    )
    assert stroke_width(slow_im, 120) > stroke_width(fast_im, 120)
    assert ink_energy(slow_im) > ink_energy(fast_im) * 1.1


def test_paint_study_outputs(tmp_path: Path):
    from formless.paint_study import build_study

    build_study(tmp_path)
    swatch_png = tmp_path / "swatch.png"
    swatch_json = tmp_path / "swatch.json"
    figure_png = tmp_path / "figure.png"
    assert swatch_png.exists()
    assert swatch_json.exists()
    assert figure_png.exists()

    replayed = paint(Painting.load(swatch_json))
    saved = Image.open(swatch_png).convert("RGB")
    assert replayed.tobytes() == saved.tobytes()

    fig = Image.open(figure_png).convert("RGB")
    w, h = fig.size
    assert w > 0 and h > 0
    assert (
        fig.crop((0, 0, w // 2, h)).tobytes() != fig.crop((w // 2, 0, w, h)).tobytes()
    )


def overlap(under: str, top: str, wet: float, cover: float):
    stroke = hline(10, 110, 30, steps=12)
    im = paint(
        Painting(
            (120, 60),
            (
                Coat((stroke,), under, 24.0),
                Coat((stroke,), top, 24.0, wet=wet, cover=cover),
            ),
        )
    )
    return im.getpixel((60, 30))


def between(under: str, top: str, mixed, shift: bool) -> float:
    """How far the mix leaves what it is allowed, in 0-255 steps.

    Without shift the limit is the range of the two colours, per channel.
    Subtractive mixing of different hues may leave that range, as when yellow
    and blue give a green. With shift each channel may leave it by h times
    0.35, and never by more than 80, where h is the largest minus the smallest
    of the three channel differences. h is 0 when two colours differ only in
    lightness in sRGB, such as two greys, so they get no allowance.
    """
    a, b = hex_rgb(under), hex_rgb(top)
    diff = [x - y for x, y in zip(a, b)]
    allowed = min(80.0, 0.35 * (max(diff) - min(diff))) if shift else 0.0
    out = max(max(min(x, y) - v, v - max(x, y), 0) for v, x, y in zip(mixed, a, b))
    return out - allowed


@pytest.mark.parametrize("wet", [0.0, 1.0])
def test_near_colors_do_not_turn_teal(wet):
    mixed = overlap("#b4bcc2", "#b4b4b4", wet=wet, cover=0.75)
    assert between("#b4bcc2", "#b4b4b4", mixed, shift=False) <= 6, mixed


def random_color(rng: random.Random) -> str:
    return f"#{rng.randrange(1 << 24):06x}"


def near_color(rng: random.Random, color: str) -> str:
    values = (int(v) + rng.randint(-24, 24) for v in hex_rgb(color))
    return "#" + "".join(f"{max(0, min(255, v)):02x}" for v in values)


@pytest.mark.parametrize("near", [False, True])
def test_random_pairs_stay_between(near):
    rng = random.Random(20)
    bad = []
    for _ in range(240):
        under = random_color(rng)
        top = near_color(rng, under) if near else random_color(rng)
        wet, cover = rng.choice((0.0, rng.random(), 1.0)), rng.uniform(0.05, 1.0)
        mixed = overlap(under, top, wet, cover)
        # Near colours get no allowance at all.
        out = between(under, top, mixed, shift=not near)
        if out > 6:
            bad.append((round(out), under, top, round(wet, 2), round(cover, 2)))
    assert not bad, (len(bad), sorted(bad, reverse=True)[:5])


def test_timeout_grows_with_size_and_strokes():
    def timeout(diameter: float, strokes: int, length: float = 1000) -> float:
        coat = Coat((hline(0, length, 50),) * strokes, "#1d4ed8", diameter)
        return _timeout(Painting((2000, 200), (coat,)))

    assert _timeout(Painting((100, 100), ())) == 60
    assert timeout(100, 100) > timeout(100, 10) > 60
    assert timeout(200, 10) > timeout(100, 10)
    assert timeout(100, 10, 2000) > timeout(100, 10, 1000)


def test_paint_gives_the_renderer_the_scaled_timeout(monkeypatch):
    painting = Painting((200, 100), (Coat((hline(0, 200, 50),), "#1d4ed8", 80.0),))
    paint(painting)  # build the binary first
    seen = []
    run = subprocess.run

    def spy(*args, **kwargs):
        seen.append(kwargs["timeout"])
        return run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)
    paint(painting)
    assert seen == [_timeout(painting)]
    assert seen[0] > 60


def test_greys_and_near_greys_stay_between():
    rng = random.Random(8)
    bad = []
    for _ in range(240):
        level = rng.randrange(256)
        under = f"#{level:02x}{level:02x}{level:02x}"
        other = rng.randrange(256)
        grey = f"#{other:02x}{other:02x}{other:02x}"
        top = near_color(rng, under) if rng.random() < 0.7 else grey
        wet, cover = rng.choice((0.0, rng.random(), 1.0)), rng.uniform(0.05, 1.0)
        out = between(under, top, overlap(under, top, wet, cover), shift=False)
        if out > 6:
            bad.append((round(out), under, top, round(wet, 2), round(cover, 2)))
    assert not bad, (len(bad), sorted(bad, reverse=True)[:5])


def alone(color: str):
    im = paint(
        Painting((120, 60), (Coat((hline(10, 110, 30, steps=12),), color, 24.0),))
    )
    return im.getpixel((60, 30))


@pytest.mark.parametrize(
    "color",
    ["#ffffff", "#00ffff", "#ff00ff", "#ffff00", "#ff0000", "#00ff00", "#0000ff"],
)
def test_base_colors_come_back(color):
    assert max(abs(a - b) for a, b in zip(alone(color), hex_rgb(color))) <= 2


def test_any_color_comes_back():
    rng = random.Random(4)
    for color in ["#000000"] + [random_color(rng) for _ in range(400)]:
        got = alone(color)
        assert max(abs(a - b) for a, b in zip(got, hex_rgb(color))) <= 4, (color, got)


@pytest.mark.parametrize(
    ("row", "hues", "saturation"),
    [
        (0, (90, 150), 0.45),  # yellow over blue: green
        (1, (270, 330), 0.40),  # red over blue: purple
        (2, (15, 45), 0.60),  # red over yellow: orange
    ],
)
def test_swatch_crossings_are_vivid(row, hues, saturation):
    from formless.paint_study import swatch_painting

    # The centre of the crossing in the wet=1 column of the swatch.
    im = paint(swatch_painting())
    rgb = im.getpixel((862, 164 + 280 * row))
    hue, sat, _ = colorsys.rgb_to_hsv(*(v / 255 for v in rgb))
    assert hues[0] <= hue * 360 <= hues[1], (rgb, hue * 360)
    assert sat >= saturation, (rgb, sat)


@pytest.mark.parametrize("ink", ["#1d4ed8", "#f2d024", "#d93829", "#5e4638"])
def test_thin_paint_on_paper_keeps_its_hue(ink):
    paper = hex_rgb("#faf8f2")
    for cover in (0.2, 0.5, 0.8):
        im = paint(
            Painting((120, 60), (Coat((hline(10, 110, 30),), ink, 24.0, cover=cover),))
        )
        rgb = im.getpixel((60, 30))
        for v, p, full in zip(rgb, paper, hex_rgb(ink)):
            assert min(p, full) - 1 <= v <= max(p, full) + 1, (ink, cover, rgb)


def saturated_color(rng: random.Random) -> str:
    values = [rng.randrange(180, 256), rng.randrange(180, 256), rng.randrange(64)]
    rng.shuffle(values)
    return "#" + "".join(f"{v:02x}" for v in values)


# Near colours with one dark channel are where a mix first leaves the range.
FOUND = [
    ("#fed331", "#e9e824"),
    ("#e7e11f", "#fecb1d"),
    ("#e1ba2f", "#cdcb18"),
    ("#fede28", "#e7f421"),
    ("#e6c121", "#d1d618"),
]


def test_near_saturated_colors_stay_between():
    rng = random.Random(11)
    pairs = list(FOUND)
    for _ in range(600):
        under = saturated_color(rng)
        pairs.append((under, near_color(rng, under)))
    bad = []
    for under, top in pairs:
        for cover in (0.25, 0.6):
            out = between(under, top, overlap(under, top, 1.0, cover), shift=False)
            if out > 6:
                bad.append((round(out), under, top, cover))
    assert not bad, (len(bad), sorted(bad, reverse=True)[:5])


@pytest.mark.parametrize(
    ("under", "top"),
    [("#1d4ed8", "#f2d024"), ("#1d4ed8", "#d93829"), ("#f2d024", "#d93829")],
)
def test_dry_edges_over_paint_do_not_mix(under, top):
    def linear(color):
        return [
            v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
            for v in (c / 255 for c in color)
        ]

    im = paint(
        Painting(
            (200, 160),
            (
                Coat((vline(100, 20, 140),), under, 44.0),
                Coat((hline(30, 170, 80),), top, 34.0),
            ),
        )
    )
    a, b = linear(hex_rgb(under)), linear(hex_rgb(top))
    step = [y - x for x, y in zip(a, b)]
    bad = []
    # Inside the under stroke, across both edges of the top stroke.
    for x in range(88, 113):
        for y in range(55, 106):
            rgb = im.getpixel((x, y))
            got = linear(rgb)
            share = sum((g - p) * d for g, p, d in zip(got, a, step))
            share = min(1.0, max(0.0, share / sum(d * d for d in step)))
            # Coverage lays the top colour over the under colour in linear light.
            flat = [p + share * d for p, d in zip(a, step)]
            encoded = [
                255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)
                for v in flat
            ]
            if max(abs(v - w) for v, w in zip(rgb, encoded)) > 4:
                bad.append((x, y, rgb))
            hue, sat, _ = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
            # A straight blend of red and blue is purple, but one of yellow and
            # blue is never green.
            if (under, top) == ("#1d4ed8", "#f2d024") and 70 <= hue * 360 <= 190:
                assert sat < 0.2, (x, y, rgb)
    assert not bad, (len(bad), bad[:5])
