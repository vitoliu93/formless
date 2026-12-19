"""Fit the colour mixing constants of src/formless/paint.c.

Usage, from the repository root (takes about 10 minutes):

    uv run --with numpy --with scipy python tools/paint_fit.py

It prints CURVE, SENSE, STRENGTH and FLOOR as C code, and the largest
difference between each of them and the value now in paint.c. All random
seeds are fixed. It does not write any file.

The fit has three stages. The first searches from ten random starts for curves
that bring a colour back to itself, mix the swatch pairs to clear hues and keep
near colours inside their range. The second adds far pairs at the corners of
the colour cube. The third adds, ten times, the near pairs that still leave
their range.
"""

import os

# More than one thread can change the last digits of the linear algebra.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import colorsys
import re
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

PAINT_C = Path(__file__).parents[1] / "src/formless/paint.c"
N = 8  # bands
NAMES = "rgbcmy"
TARGET = {
    "r": (1, 0, 0),
    "g": (0, 1, 0),
    "b": (0, 0, 1),
    "c": (0, 1, 1),
    "m": (1, 0, 1),
    "y": (1, 1, 0),
}
# Top ink, bottom ink, hue range and least saturation of their mix.
PAIRS = {
    "yb": ("#f2d024", "#1d4ed8", (100, 140), 0.53),
    "rb": ("#d93829", "#1d4ed8", (285, 318), 0.47),
    "ry": ("#d93829", "#f2d024", (18, 36), 0.75),
    "pyb": ("#ffff00", "#0000ff", (100, 145), 0.55),
}
CENTERS = np.linspace(400, 700, N + 1)[:-1] + 150 / N


def gauss(x, mu, s1, s2):
    return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)


def start_sense():
    """CIE response curves (multi-lobe fit) as linear sRGB, averaged per band."""
    wl = np.arange(400, 700.1, 1.0)
    xyz = np.array(
        [
            1.056 * gauss(wl, 599.8, 37.9, 31.0)
            + 0.362 * gauss(wl, 442.0, 16.0, 26.7)
            - 0.065 * gauss(wl, 501.1, 20.4, 26.2),
            0.821 * gauss(wl, 568.8, 46.9, 40.5) + 0.286 * gauss(wl, 530.9, 16.3, 31.1),
            1.217 * gauss(wl, 437.0, 11.8, 36.0) + 0.681 * gauss(wl, 459.0, 26.0, 13.8),
        ]
    )
    matrix = np.array(
        [
            [3.2406, -1.5372, -0.4986],
            [-0.9689, 1.8758, 0.0415],
            [0.0557, -0.2040, 1.0570],
        ]
    )
    bands = np.array_split(matrix @ xyz, N, axis=1)
    sense = np.array([part.sum(axis=1) for part in bands]).T
    return sense / sense.sum(axis=1, keepdims=True)


T0 = start_sense()
# The vector is 6 curves, 8 log strengths, the floor, one unused value that the
# optimiser was run with, and SENSE.
LOW = np.r_[np.zeros(6 * N), -4 * np.ones(8), 2e-4, -1.5, -0.6 * np.ones(3 * N)]
HIGH = np.r_[np.ones(6 * N), 4 * np.ones(8), 0.05, -0.02, 1.2 * np.ones(3 * N)]


def unpack(p):
    curves = np.vstack([np.ones(N), p[: 6 * N].reshape(6, N)])
    strength = np.exp(p[6 * N : 6 * N + 8])
    floor = p[6 * N + 8]
    sense = p[6 * N + 10 :].reshape(3, N)
    return curves, strength, floor, sense


def lin(v):
    s = v / 255
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def linear_hex(color):
    return np.array([lin(int(color[i : i + 2], 16)) for i in (1, 3, 5)])


def linear_rgb(values):
    return np.array([lin(int(v)) for v in values])


def encode(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def weights(c):
    """The one split of a linear colour into white, a secondary and primaries."""
    white = c.min()
    d = c - white
    out = np.zeros(7)
    out[0] = white
    if d[0] == 0:
        s = min(d[1], d[2])
        parts = {"c": s, "g": d[1] - s, "b": d[2] - s}
    elif d[1] == 0:
        s = min(d[0], d[2])
        parts = {"m": s, "r": d[0] - s, "b": d[2] - s}
    else:
        s = min(d[0], d[1])
        parts = {"y": s, "r": d[0] - s, "g": d[1] - s}
    for key, value in parts.items():
        out[1 + NAMES.index(key)] = value
    return out


def black(c):
    return 1 - c.max()


def weights_rows(colors):
    """weights and black for many 8-bit colours at once."""
    s = colors / 255
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    out = np.zeros((len(colors), 7))
    white = linear.min(1)
    d = linear - white[:, None]
    out[:, 0] = white
    low = d.argmin(1)
    for k, (i, j, sec, pi, pj) in enumerate(
        [(1, 2, "c", "g", "b"), (0, 2, "m", "r", "b"), (0, 1, "y", "r", "g")]
    ):
        m = low == k
        shared = np.minimum(d[m, i], d[m, j])
        out[m, 1 + NAMES.index(sec)] = shared
        out[m, 1 + NAMES.index(pi)] = d[m, i] - shared
        out[m, 1 + NAMES.index(pj)] = d[m, j] - shared
    return out, 1 - linear.max(1)


def mix(p, a, b, black_a, black_b, u):
    """The linear colour of a mix with share u of b, as paint.c computes it."""
    curves, strength, floor, sense = unpack(p)
    ra = np.maximum(floor + (1 - 2 * floor) * (a @ curves), 1e-5)
    rb = np.maximum(floor + (1 - 2 * floor) * (b @ curves), 1e-5)
    sa = np.expand_dims(a @ strength[:7] + np.asarray(black_a) * strength[7], -1)
    sb = np.expand_dims(b @ strength[:7] + np.asarray(black_b) * strength[7], -1)
    k = ((1 - u) * sa * ra**-1.0 + u * sb * rb**-1.0) / ((1 - u) * sa + u * sb)
    return (k**-1.0 @ sense.T - floor) / (1 - 2 * floor)


def problem(far_count, corners, far_weight):
    """The residuals to minimise, over random pairs from a fixed seed."""
    rng = np.random.default_rng(1)
    near = []
    for _ in range(150):
        a = rng.integers(0, 256, 3)
        b = np.clip(a + rng.integers(-24, 25, 3), 0, 255)
        near.append((a, b, rng.uniform(0.05, 0.95)))
    near = [(linear_rgb(a), linear_rgb(b), u) for a, b, u in near] + [
        (linear_hex("#b4bcc2"), linear_hex("#b4b4b4"), u) for u in (0.25, 0.5, 0.75)
    ]
    na = np.array([weights(a) for a, _, _ in near])
    nb = np.array([weights(b) for _, b, _ in near])
    nka = np.array([black(a) for a, _, _ in near])
    nkb = np.array([black(b) for _, b, _ in near])
    nu = np.array([u for _, _, u in near])[:, None]
    lo = np.array([np.minimum(encode(a), encode(b)) for a, b, _ in near])
    hi = np.array([np.maximum(encode(a), encode(b)) for a, b, _ in near])

    fa = rng.integers(0, 256, (far_count, 3))
    fb = rng.integers(0, 256, (far_count, 3))
    fu = rng.uniform(0.05, 0.95, far_count)
    if corners:
        cube = np.array(
            [[r, g, b] for r in (0, 255) for g in (0, 255) for b in (0, 255)]
        )
        fa = np.vstack([fa, np.repeat(cube, 8 * 3, axis=0)])
        fb = np.vstack([fb, np.tile(np.repeat(cube, 3, axis=0), (8, 1))])
        fu = np.r_[fu, np.tile([0.2, 0.5, 0.8], 64)]
    wa = np.array([weights(linear_rgb(a)) for a in fa])
    wb = np.array([weights(linear_rgb(b)) for b in fb])
    ka = np.array([black(linear_rgb(a)) for a in fa])
    kb = np.array([black(linear_rgb(b)) for b in fb])
    diff = fa - fb
    allow = (6 + 0.25 * (diff.max(1) - diff.min(1)))[:, None] / 255
    flo = np.minimum(fa, fb) / 255 - allow
    fhi = np.maximum(fa, fb) / 255 + allow

    def residuals(p):
        curves, _, _, sense = unpack(p)
        out = []
        for i, name in enumerate(NAMES):
            out += list((sense @ curves[1 + i] - TARGET[name]) * 2000)
        out += list(np.diff(curves[1:], 2, axis=1).ravel() * 0.15)
        for name, (top, bottom, (h0, h1), least) in PAIRS.items():
            a, b = linear_hex(top), linear_hex(bottom)
            for u in (0.34, 0.4, 0.47, 0.55, 0.6):
                c = encode(mix(p, weights(a), weights(b), black(a), black(b), u))
                h, s, v = colorsys.rgb_to_hsv(*c)
                h *= 360
                out += [
                    max(0, h0 - h) / 15 + max(0, h - h1) / 15,
                    max(0, least - s) * (20 if name == "rb" else 12),
                    max(0, 0.3 - v) * 6,
                ]
        m = encode(mix(p, na, nb, nka, nkb, nu))
        out += list(
            (np.maximum(lo - m, 0) + np.maximum(m - hi, 0) - 2 / 255).clip(0).ravel()
            * 40
        )
        f = encode(mix(p, wa, wb, ka, kb, fu[:, None]))
        out += list(
            (np.maximum(flo - f, 0) + np.maximum(f - fhi, 0)).ravel() * far_weight
        )
        out += list((sense.sum(axis=1) - 1) * 200)
        out += list(np.diff(sense, 2, axis=1).ravel() * 0.3)
        out += list(np.diff(curves[1:], 2, axis=1).ravel() * 0.1)
        return np.array(out)

    return residuals


def solve(residuals, start, evaluations):
    return least_squares(
        residuals,
        np.clip(start, LOW, HIGH),
        bounds=(LOW, HIGH),
        max_nfev=evaluations,
    )


def random_start(rng, trial):
    red = 1 / (1 + np.exp(-(CENTERS - 585) / 15))
    blue = 1 / (1 + np.exp((CENTERS - 495) / 15))
    green = np.clip(1 - red - blue, 0, 1)
    base = np.array([red, green, blue, green + blue, red + blue, red + green])
    return np.r_[
        np.clip(
            base + rng.normal(0, 0.05 + 0.1 * (trial % 3), base.shape), 0, 1
        ).ravel(),
        rng.uniform(-1, 1, 8),
        rng.uniform(0.002, 0.04),
        -rng.uniform(0.05, 1.0),
        np.clip(T0 + rng.normal(0, 0.05 * (trial % 3), T0.shape), -0.6, 1.2).ravel(),
    ]


def sample(seed, n=300000):
    """Near pairs: a third grey, a third with one dark channel, a third any."""
    rng = np.random.default_rng(seed)
    third = n // 3
    a = rng.integers(0, 256, (n, 3))
    a[:third] = rng.integers(0, 256, third)[:, None]
    rng.integers(0, 3, third)  # drawn and not used; keeps the stream
    channel = rng.integers(0, 3, third)
    a[np.arange(2 * third, 3 * third), channel] = rng.integers(0, 64, third)
    b = np.clip(a + rng.integers(-24, 25, (n, 3)), 0, 255)
    return a, b, rng.uniform(0, 1, n)


def excess(p, a, b, u):
    wa, ka = weights_rows(a)
    wb, kb = weights_rows(b)
    m = np.round(encode(mix(p, wa, wb, ka, kb, u[:, None])) * 255)
    return np.maximum(np.minimum(a, b) - m, m - np.maximum(a, b)).max(1)


def fit():
    first = problem(300, corners=False, far_weight=8)
    rng = np.random.default_rng(108)
    best = None
    for trial in range(10):
        found = solve(first, random_start(rng, trial), 250)
        if best is None or found.cost < best.cost:
            best = found
        print(f"stage 1, start {trial + 1} of 10: cost {best.cost:.3f}", flush=True)

    second = problem(900, corners=True, far_weight=4)
    p = solve(second, best.x, 250).x
    print("stage 2 done", flush=True)

    test_a, test_b, test_u = sample(123)
    pa = np.zeros((0, 3), int)
    pb = pa.copy()
    pu = np.zeros(0)
    for round_ in range(10):
        a, b, u = sample(1000 + round_)
        e = excess(p, a, b, u)
        worst = np.argsort(-e)[:500]
        worst = worst[e[worst] > 3]
        pa = np.vstack([pa, a[worst]])
        pb = np.vstack([pb, b[worst]])
        pu = np.r_[pu, u[worst]]
        wa, ka = weights_rows(pa)
        wb, kb = weights_rows(pb)
        lo = np.minimum(pa, pb) / 255
        hi = np.maximum(pa, pb) / 255

        def both(q, pairs=(wa, wb, ka, kb, pu[:, None]), lo=lo, hi=hi):
            m = encode(mix(q, *pairs))
            over = np.maximum(lo - m, 0) + np.maximum(m - hi, 0) - 3 / 255
            return np.r_[first(q), (over.clip(0) * 60).ravel()]

        p = solve(both, p, 150).x
        t = excess(p, test_a, test_b, test_u)
        print(
            f"stage 3, round {round_ + 1} of 10: new near pairs leave their range"
            f" by {t.max():.0f} at most",
            flush=True,
        )
    return p


def report(p):
    curves, strength, floor, sense = unpack(p)
    fitted = {
        "CURVE": curves[1:],
        "SENSE": sense,
        "STRENGTH": strength,
        "FLOOR": np.array(floor),
    }
    fitted = {key: np.where(np.abs(v) < 5e-9, 0, v) for key, v in fitted.items()}

    def row(values):
        return "{" + ", ".join(f"{v:.8f}f" for v in values) + "}"

    for name, size in (("CURVE", "[6][BANDS]"), ("SENSE", "[3][BANDS]")):
        print(f"static const float {name}{size} = {{")
        for values in fitted[name]:
            print(f"    {row(values)},")
        print("};")
    print(f"static const float STRENGTH[8] = {row(fitted['STRENGTH'])};")
    print(f"#define FLOOR {float(fitted['FLOOR']):.8f}f")

    source = PAINT_C.read_text()
    number = r"-?\d+\.\d+(?=f)"
    for name, values in fitted.items():
        if name == "FLOOR":
            text = re.search(r"#define FLOOR (\S+)", source)[1]
        else:
            text = re.search(rf"float {name}\[[^=]*= (\{{.*?\}});", source, re.DOTALL)[
                1
            ]
        now = np.array([float(v) for v in re.findall(number, text)])
        gap = np.abs(np.round(values.ravel(), 8) - now).max()
        print(f"largest difference from paint.c, {name}: {gap:.2g}")


if __name__ == "__main__":
    report(fit())
