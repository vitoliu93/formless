"""Two calibration photographs. Coordinates use the prepared image, not the JPEG."""

import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .measurement import compare
from .single_view import read
from .stances import STANCES, WAITING, build
from .standing import solve_contact

OUT = Path("output/reference")
CASES = {
    "late": (
        13329458,
        "6d411169d2695e5dfa0ae533fa378caf3078453de7cd2c7419aeec6fe6f67df1",
        WAITING["late"],
    ),
    "wind": (
        24301794,
        "1ad98b5098822917d8fe8da6fb53828f30a2d0054f404c715b6842e73a81df89",
        STANCES["wind"],
    ),
}
KEYS = [
    "head",
    "left.shoulder",
    "right.shoulder",
    "left.hip",
    "right.hip",
    "left.elbow",
    "right.elbow",
    "left.wrist",
    "right.wrist",
    "left.knee",
    "right.knee",
    "left.ankle",
    "right.ankle",
]
MARKS = {
    "late": [
        (428, 188),
        (258, 252),
        (483, 324),
        (246, 601),
        (377, 626),
        (195, 414),
        (451, 513),
        (369, 448),
        None,
        (243, 829),
        (366, 838),
        (247, 1102),
        (420, 1131),
    ],
    "wind": [
        (369, 319),
        (284, 454),
        (480, 462),
        (313, 797),
        (427, 793),
        (131, 439),
        (584, 599),
        (234, 310),
        (501, 714),
        None,
        None,
        None,
        None,
    ],
}
EXCLUDE = {"late": set(), "wind": {"right.elbow", "right.wrist"}}


def prepare(case):
    num, checksum, _ = CASES[case]
    path = OUT / f"{num}.jpg"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(
            f"https://images.pexels.com/photos/{num}/pexels-photo-{num}.jpeg?auto=compress&cs=tinysrgb&w=1000",
            timeout=20,
        ) as r:
            data = r.read()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"{path}: 照片版本改变，请重新核对标注")
    if not path.exists():
        path.write_bytes(data)
    with Image.open(path) as photo:
        if case == "late":
            return photo.crop((300, 330, 700, 1210)).resize((600, 1320))
        return ImageOps.mirror(photo).resize((700, 1049))


def angle(points):
    s, e, w = [complex(*points["left." + k]) for k in ("shoulder", "elbow", "wrist")]
    z = (s - e) / (w - e)
    return abs(math.degrees(math.atan2(z.imag, z.real)))


def measure(case, coords, contact=True):
    marks = {k: v for k, v in zip(KEYS, coords, strict=True) if v is not None}
    stance = CASES[case][2]
    if contact and case == "wind":
        stance = solve_contact(stance, "left", "temple")
    r = compare(build(stance), marks, EXCLUDE[case])
    r["marks"] = marks
    r["single_view"] = read(marks)
    r["left_elbow_deg"] = (
        [angle(p) for p in (marks, r["projected"])] if "left.wrist" in marks else None
    )
    return r


BG = "#101921"
INK = "#f6f5ee"
MUTED = "#abbcca"
REAL = "#58f6ef"
RIG = "#ffac46"
LABELS = dict(
    zip(
        KEYS,
        [
            "头心",
            "左肩",
            "右肩",
            "左髋",
            "右髋",
            "左肘",
            "右肘",
            "左腕",
            "右腕",
            "左膝",
            "右膝",
            "左踝",
            "右踝",
        ],
        strict=True,
    )
)


def paint(photo, r, case):
    late = case == "late"
    w, h = photo.size
    board = Image.new("RGB", (2 * w + 490, h + 210), BG)
    board.paste(photo, (30, 120))
    board.paste(
        Image.blend(photo, Image.new("RGB", photo.size, BG), 0.45), (w + 45, 120)
    )
    d = ImageDraw.Draw(board)

    def label(x, y, txt, n=26, c=INK):
        f = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", n)
        d.text((x, y), txt, font=f, fill=c, anchor="lm")

    label(30, 52, "01    低头抱臂" if late else "02    抬手触额", 42)
    label(30, 94, "参考照片" if late else "参考照片  /  已水平翻转", 22, MUTED)
    label(w + 45, 53, "照片标注   ○", 29, REAL)
    label(w + 270, 53, "引擎骨架   ●", 29, RIG)
    label(w + 45, 94, "虚线连接同一关节    /    方框为对齐参考点", 22, MUTED)

    def xy(pt):
        return (pt[0] + w + 45, pt[1] + 120)

    p = {k: xy(v) for k, v in r["projected"].items()}
    m = {k: xy(v) for k, v in r["marks"].items()}

    def stroke(points, color, width):
        d.line(points, BG, width + 4, joint="curve")
        d.line(points, color, width, joint="curve")

    stroke(
        [p["waist"], tuple((a + b) / 2 for a, b in zip(p["left.hip"], p["right.hip"]))],
        RIG,
        5,
    )
    for chain in (
        "head neck waist",
        "left.shoulder right.shoulder",
        "left.hip right.hip",
    ):
        stroke([p[key] for key in chain.split()], RIG, 5)
    for side in ("right.", "left."):
        for chain in (
            "shoulder elbow wrist hand",
            "hip knee ankle" if late else "hip",
            "shoulder hip",
        ):
            if len(chain.split()) < 2:
                continue
            color = MUTED if not late and side == "right." and "elbow" in chain else RIG
            stroke([p[side + key] for key in chain.split()], color, 5)
    for key in r["errors"]:
        a, b = complex(*m[key]), complex(*p[key])
        for i in range(0, int(abs(b - a)), 15):
            z = [a + (b - a) * min(1, t / abs(b - a)) for t in (i, i + 8)]
            stroke([(q.real, q.imag) for q in z], INK, 3)
    for key in [
        *r["errors"],
        "left.hand",
        "right.hand",
        "left.shoulder",
        "right.shoulder",
        "left.hip",
        "right.hip",
        "right.wrist",
        "right.elbow",
    ]:
        d.circle(
            p[key],
            8,
            fill=MUTED
            if key in EXCLUDE[case] or (not late and key == "right.hand")
            else RIG,
            outline=BG,
            width=2,
        )
    for key, (x, y) in m.items():
        if key in EXCLUDE[case]:
            continue
        for col, width in ((BG, 8), (REAL, 4)):
            if key in r["errors"]:
                d.circle((x, y), 11, outline=col, width=width)
            else:
                d.rectangle((x - 8, y - 8, x + 8, y + 8), outline=col, width=width)
    x = 2 * w + 80
    label(x, 154, "偏差  /  躯干长", 32)
    label(x, 206, "按画面肩髋分左右", 23, MUTED)
    for i, (k, v) in enumerate(
        sorted(r["errors"].items(), key=lambda kv: -kv[1]["px"])
    ):
        y = 284 + i * 74
        label(x, y, LABELS[k], 28)
        d.rounded_rectangle((x + 90, y - 5, x + 90 + 240 * v["ratio"], y + 5), 4, RIG)
        label(x + 305, y, f"{v['ratio']:.0%}", 30)
    y += 106
    label(x, y, "左肘内角   /   照片 → 骨架", 24, MUTED)
    label(x, y + 59, "{:.0f}°   →   {:.0f}°".format(*tuple(r["left_elbow_deg"])), 36)
    notes = (
        ["头偏左上，双腿偏左。", "右腕藏在前臂后，不评分。", "左腕按腕部收窄处估计。"]
        if late
        else [
            "左肘偏高，左腕偏右上。",
            "灰色臂与叉腰动作不同，",
            "不评分。手端不计分。",
            "目标是太阳穴，不是额心。",
        ]
    )
    for i, s in enumerate(notes):
        label(x, y + 160 + i * 46, s, 24, MUTED)
    label(
        30,
        h + 165,
        ("迟了  /  late" if late else "迎风  /  wind + left:temple")
        + "     ·     仅按肩、髋中点整体对齐     ·     单张照片，二维投影",
        26,
        MUTED,
    )
    return board


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for k in CASES:
        photo = prepare(k)
        r = measure(k, MARKS[k])
        results[k] = r
        board = paint(photo, r, k)
        board.save(OUT / f"{k}.png")
        board.thumbnail((1050, 980))
        board.save(OUT / f"{k}-preview.png")
    results["wind_raw"] = measure("wind", MARKS["wind"], False)
    (OUT / "report.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
