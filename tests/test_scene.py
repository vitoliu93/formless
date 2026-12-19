import colorsys
import math
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
from PIL import Image

from formless.paint import Painting, paint
from formless.scene import LABELS, LIGHTS, Light, backdrop, shadow_ink
from formless.stances import GROUND


def hex_rgb(color: str) -> tuple[float, float, float]:
    return tuple(float(int(color[i : i + 2], 16)) for i in (1, 3, 5))


def luma(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def hue_deg(color: str) -> float:
    r, g, b = (c / 255.0 for c in hex_rgb(color))
    h, _, _ = colorsys.rgb_to_hsv(r, g, b)
    return h * 360.0


def hue_dist(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def patch_rgb(
    img: Image.Image, x0: int, y0: int, x1: int, y1: int
) -> tuple[float, float, float]:
    crop = img.crop((x0, y0, x1, y1))
    pixels = list(crop.get_flattened_data())
    n = len(pixels)
    return tuple(sum(p[c] for p in pixels) / n for c in range(3))


def patch_luma_std(img: Image.Image, x0: int, y0: int, x1: int, y1: int) -> float:
    crop = img.crop((x0, y0, x1, y1))
    vals = [luma(p) for p in crop.get_flattened_data()]
    mean = sum(vals) / len(vals)
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))


def rgb_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def test_lights_presets_labels_and_validation():
    for key in ("backlit", "overcast", "side"):
        assert key in LIGHTS
        assert LABELS.get(key)
        lt = LIGHTS[key]
        norm = math.sqrt(sum(v * v for v in lt.sun))
        assert abs(norm - 1.0) < 1e-3
        assert 0.0 <= lt.haze <= 1.0

    # Backlit: sun behind figure (z < 0) and above (y > 0)
    assert LIGHTS["backlit"].sun[2] < 0.0
    assert LIGHTS["backlit"].sun[1] > 0.0
    # Overcast: haze >= 0.8
    assert LIGHTS["overcast"].haze >= 0.8
    # Side: sun clearly to one side horizontally
    assert abs(LIGHTS["side"].sun[0]) > 0.5

    # Invalid Light inputs rejected
    with pytest.raises(ValueError):
        Light((0.0, 0.0, 0.0), "#ffffff", "#88aacc", "#665544", 0.3)
    with pytest.raises(ValueError):
        Light((1.0, 1.0, 0.0), "#ffffff", "#88aacc", "#665544", 0.3)
    with pytest.raises(ValueError):
        Light((0.0, 1.0, 0.0), "white", "#88aacc", "#665544", 0.3)
    with pytest.raises(ValueError):
        Light((0.0, 1.0, 0.0), "#ffffff", "#88aacc", "#665544", -0.1)
    with pytest.raises(ValueError):
        Light((0.0, 1.0, 0.0), "#ffffff", "#88aacc", "#665544", 1.2)


def test_shadow_ink_dark_sky_tinted_and_haze_monotonic():
    for key in ("backlit", "overcast", "side"):
        lt = LIGHTS[key]
        sh = shadow_ink(lt)
        assert sh.startswith("#") and len(sh) == 7
        assert luma(hex_rgb(sh)) < luma(hex_rgb(lt.ground_ink)) - 5.0

    # Hue pulls toward sky_ink when ground and sky have distinct hues
    warm_ground_blue_sky = Light(
        (-0.8, 0.4, 0.4472),
        sun_ink="#fff0d0",
        sky_ink="#4a88d8",
        ground_ink="#9c7e58",
        haze=0.25,
    )
    sh = shadow_ink(warm_ground_blue_sky)
    d_ground = hue_dist(
        hue_deg(warm_ground_blue_sky.ground_ink), hue_deg(warm_ground_blue_sky.sky_ink)
    )
    d_shadow = hue_dist(hue_deg(sh), hue_deg(warm_ground_blue_sky.sky_ink))
    assert d_shadow < d_ground - 5.0, (
        f"Shadow hue did not shift toward sky: {d_shadow:.1f} vs {d_ground:.1f}"
    )

    # Larger haze -> smaller luminance difference between ground and shadow, strictly monotonic
    base = LIGHTS["side"]
    ground_l = luma(hex_rgb(base.ground_ink))
    hazes = [0.0, 0.25, 0.5, 0.75, 1.0]
    diffs = [ground_l - luma(hex_rgb(shadow_ink(replace(base, haze=h)))) for h in hazes]
    assert diffs[-1] > 5.0
    for a, b in pairwise(diffs):
        assert a > b + 3.0, (
            f"Shadow luminance diff not strictly decreasing with haze: {diffs}"
        )


def test_backdrop_strokes_roundtrip_and_determinism(tmp_path: Path):
    p1 = backdrop(LIGHTS["backlit"], size=(400, 584), seed=5)
    p2 = backdrop(LIGHTS["backlit"], size=(400, 584), seed=5)
    p3 = backdrop(LIGHTS["backlit"], size=(400, 584), seed=99)

    assert isinstance(p1, Painting)
    assert p1 == p2
    assert p1 != p3
    assert len(p1.coats) >= 4
    total_strokes = sum(len(c.strokes) for c in p1.coats)
    assert total_strokes >= 20

    # Strokes are jittered, not rigid horizontal straight lines
    y_spans = [
        max(s.y for s in st.samples) - min(s.y for s in st.samples)
        for c in p1.coats
        for st in c.strokes
        if len(st.samples) >= 3
    ]
    assert any(span > 1.0 for span in y_spans)

    im1 = paint(p1)
    path = tmp_path / "bg.json"
    p1.save(path)
    loaded = Painting.load(path)
    assert loaded == p1
    assert paint(loaded).tobytes() == im1.tobytes()


def test_default_size_and_ground_line_inside_ground():
    # Default canvas matches 2000x2920 figure and ground line y = 2 * 1319 lies in ground
    p = backdrop(LIGHTS["backlit"], seed=0)
    assert p.size == (2000, 2920)
    ground_line_y = 2 * GROUND
    assert ground_line_y == 2638

    # Verify on scaled 400x584 that ground line (2638 / 2920 * 584 = 527.6) is painted as ground_ink
    small = backdrop(LIGHTS["backlit"], size=(400, 584), seed=0)
    im = paint(small)
    y_ground_scaled = round(584 * ground_line_y / 2920)
    sky_avg = patch_rgb(im, 40, 40, 360, 260)
    ground_line_rgb = patch_rgb(im, 40, y_ground_scaled - 10, 360, y_ground_scaled + 10)
    target_ground = hex_rgb(LIGHTS["backlit"].ground_ink)
    target_sky = hex_rgb(LIGHTS["backlit"].sky_ink)
    assert rgb_dist(ground_line_rgb, target_ground) < rgb_dist(
        ground_line_rgb, target_sky
    )
    assert luma(sky_avg) > luma(ground_line_rgb) + 40.0


def test_colors_follow_light_changes():
    size = (400, 584)
    im_back = paint(backdrop(LIGHTS["backlit"], size=size, seed=1))
    im_over = paint(backdrop(LIGHTS["overcast"], size=size, seed=1))
    im_side = paint(backdrop(LIGHTS["side"], size=size, seed=1))

    sky_back = patch_rgb(im_back, 20, 20, 380, 360)
    sky_over = patch_rgb(im_over, 20, 20, 380, 360)
    sky_side = patch_rgb(im_side, 20, 20, 380, 360)

    gnd_back = patch_rgb(im_back, 20, 480, 380, 570)
    gnd_over = patch_rgb(im_over, 20, 480, 380, 570)
    gnd_side = patch_rgb(im_side, 20, 480, 380, 570)

    # Distinct lights produce clearly distinct sky and ground colors
    assert rgb_dist(sky_back, sky_over) > 20.0
    assert rgb_dist(sky_back, sky_side) > 25.0
    assert rgb_dist(sky_over, sky_side) > 15.0
    assert rgb_dist(gnd_back, gnd_over) > 35.0
    assert rgb_dist(gnd_back, gnd_side) > 20.0

    # Backlit warm (R > B), bright sky & dark ground; overcast cool-gray & low contrast
    assert sky_back[0] > sky_back[2] + 20.0
    assert luma(sky_back) - luma(gnd_back) > (luma(sky_over) - luma(gnd_over)) * 1.5
    assert luma(gnd_back) < luma(gnd_side) < luma(gnd_over)


def test_backlit_sun_brightest_and_overcast_sky_uniform():
    size = (400, 584)
    w, h = size
    horizon_y = int(h * 0.76)

    # Backlit sky: brightest near sun position, darker as distance from sun grows
    lt_back = LIGHTS["backlit"]
    im_back = paint(backdrop(lt_back, size=size, seed=2))
    sx, sy, _ = lt_back.sun
    sun_x = w * (0.5 + 0.40 * sx)
    sun_y = horizon_y * (1.0 - 0.85 * max(0.0, min(1.0, sy)))

    samples_back = []
    for gy in range(40, horizon_y - 30, 50):
        for gx in range(30, w - 30, 50):
            dist = math.hypot(gx - sun_x, gy - sun_y)
            val = luma(patch_rgb(im_back, gx - 15, gy - 15, gx + 15, gy + 15))
            samples_back.append((dist, val))

    samples_back.sort(key=lambda item: item[0])
    n = len(samples_back)
    near_luma = sum(v for _, v in samples_back[: n // 4]) / (n // 4)
    mid_luma = sum(v for _, v in samples_back[n // 3 : 2 * n // 3]) / (
        2 * n // 3 - n // 3
    )
    far_luma = sum(v for _, v in samples_back[-n // 4 :]) / (n // 4)
    assert near_luma > mid_luma + 10.0 > far_luma + 20.0, (
        f"Backlit sky not fading from sun: near={near_luma:.1f} mid={mid_luma:.1f} far={far_luma:.1f}"
    )

    back_lumas = [v for _, v in samples_back]
    back_span = max(back_lumas) - min(back_lumas)
    assert back_span > 45.0

    # Overcast sky: max - min <= backlit_span / 3
    im_over = paint(backdrop(LIGHTS["overcast"], size=size, seed=2))
    over_lumas = []
    for gy in range(40, horizon_y - 30, 50):
        for gx in range(30, w - 30, 50):
            over_lumas.append(
                luma(patch_rgb(im_over, gx - 15, gy - 15, gx + 15, gy + 15))
            )
    over_span = max(over_lumas) - min(over_lumas)
    assert over_span <= back_span / 3.0, (
        f"Overcast sky span ({over_span:.1f}) exceeds 1/3 of backlit span ({back_span:.1f})"
    )


def test_center_strip_reserved_and_adjustable():
    size = (400, 584)
    p_reserved = backdrop(LIGHTS["side"], size=size, seed=3, clear_width=0.34)
    p_full = backdrop(LIGHTS["side"], size=size, seed=3, clear_width=0.0)

    def strip_stroke_energy(painting: Painting, x0: float, x1: float) -> float:
        total = 0.0
        for coat in painting.coats:
            for st in coat.strokes:
                for a, b in pairwise(st.samples):
                    mx = 0.5 * (a.x + b.x)
                    if x0 <= mx <= x1:
                        seg = math.hypot(b.x - a.x, b.y - a.y)
                        total += seg * 0.5 * (a.pressure + b.pressure) * coat.cover
        return total

    # Center strip (140..260) has significantly less stroke energy than left/right flanks
    center_e = strip_stroke_energy(p_reserved, 140, 260)
    left_e = strip_stroke_energy(p_reserved, 20, 140)
    right_e = strip_stroke_energy(p_reserved, 260, 380)
    flank_avg = 0.5 * (left_e + right_e)
    assert center_e < flank_avg * 0.78, (
        f"Center strip not quieter: center={center_e:.1f} flanks={flank_avg:.1f}"
    )

    # Widening clear_width reduces stroke energy in the center corridor compared to clear_width=0
    full_center_e = strip_stroke_energy(p_full, 140, 260)
    assert center_e < full_center_e * 0.80

    # Rendered ground brushwork contrast/texture is also calmer in the reserved center strip
    im_res = paint(p_reserved)
    center_std = patch_luma_std(im_res, 155, 455, 245, 565)
    flank_std = 0.5 * (
        patch_luma_std(im_res, 25, 455, 115, 565)
        + patch_luma_std(im_res, 285, 455, 375, 565)
    )
    assert center_std < flank_std * 0.85, (
        f"Rendered center ground not calmer than flanks: center_std={center_std:.2f} flank_std={flank_std:.2f}"
    )


def test_scene_study_outputs(tmp_path: Path):
    from formless.scene_study import build_study

    build_study(tmp_path, size=(400, 584))
    for key in ("backlit", "overcast", "side"):
        path = tmp_path / f"{key}.png"
        assert path.exists()
        im = Image.open(path).convert("RGB")
        assert im.size == (400, 584)
    board = tmp_path / "board.png"
    assert board.exists()
    bim = Image.open(board).convert("RGB")
    assert bim.width > 1200 and bim.height > 584


@pytest.mark.parametrize(
    ("name", "ink", "region"),
    [
        ("sky_ink", "#5070a0", (20, 20, 380, 360)),
        ("sun_ink", "#ff7040", (200, 80, 340, 260)),
        ("ground_ink", "#305030", (20, 480, 380, 570)),
    ],
)
def test_each_ink_colors_its_own_part(name, ink, region):
    base = LIGHTS["backlit"]
    before = paint(backdrop(base, size=(400, 584), seed=1))
    after = paint(backdrop(replace(base, **{name: ink}), size=(400, 584), seed=1))
    assert rgb_dist(patch_rgb(before, *region), patch_rgb(after, *region)) > 15.0


@pytest.mark.parametrize(
    "kwargs",
    [{"horizon": 0.0}, {"horizon": 1.0}, {"clear_width": -0.1}, {"clear_width": 1.0}],
)
def test_backdrop_rejects_bad_fractions(kwargs):
    with pytest.raises(ValueError, match="between"):
        backdrop(LIGHTS["side"], size=(100, 146), **kwargs)
