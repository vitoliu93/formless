"""Compare the model's bone lengths with CMU motion capture. Fixed before the first run:

RANGE: a model ratio passes when it lies inside the range of the captured people.
LIMIT: a joint passes when 95% of its retarget errors stay under 8% of the torso.

FLOOR is the same error when each person wears the mean lengths of the other people.
It is the best a single set of lengths can do. It is above LIMIT, so LIMIT cannot pass.
"""

import hashlib
import json
from math import dist
from pathlib import Path

from .body3d import BODY
from .measurement import landmarks
from .mocap import joints, motion, skeleton
from .rig3d import POSE
from .single_view import SEGMENTS
from .stances import STANCES, build

OUT = Path("output/mocap")
URL = "http://mocap.cs.cmu.edu/subjects/{0}/{1}"
LIMIT = 0.08
STEP = 12
TRIALS = {
    "13": ("26", "eb33390bcbccb739", "deba8139ad7d5b63"),
    "14": ("24", "96a22ac52ac15bd4", "e6b8926fbb14d786"),
    "15": ("06", "70693bac5f31e3b0", "c52ee51b89065e67"),
    "56": ("02", "fd062b152d6faac2", "8dee756d6815f2d7"),
    "77": ("02", "c72f244092c214c2", "110a27cb2c1d1c5b"),
    "79": ("79", "aa7fb254b0e7b915", "6b38a7572f8571ba"),
    "80": ("35", "5fd77816c7506adc", "03ba141ad7848d91"),
    "82": ("08", "32f0f3a53099526e", "aed403d138c0ad33"),
}
CHAINS = {
    f"{side}.{end}": (f"{side}.{root}", f"{side}.{mid}", f"{side}.{end}")
    for side in ("left", "right")
    for root, mid, end in (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle"))
}


def middle(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b, strict=True))


def torso(points):
    return dist(
        middle(points["left.shoulder"], points["right.shoulder"]),
        middle(points["left.hip"], points["right.hip"]),
    )


def ratios(points) -> dict[str, float]:
    """Each segment over the torso. Left and right are averaged."""
    t = torso(points)
    size = {k: dist(points[a], points[b]) / t for k, (a, b) in SEGMENTS.items()}
    return {
        k.split(".")[-1]: (v + size.get(k.replace("left", "right"), v)) / 2
        for k, v in size.items()
        if not k.startswith("right")
    }


MODELS = {
    "rig3d": ratios(POSE),
    "body3d": ratios(BODY),
    "二维预设": ratios(landmarks(build(STANCES["waiting"]))),
}


def retarget(points, model, rest):
    """Keep every captured bone direction, use the model's lengths, return the errors.

    The shoulder and hip midpoints stay where the capture puts them.
    """

    def step(origin, a, b, length):
        d = dist(points[a], points[b])
        return tuple(
            o + (q - p) * length / d
            for o, p, q in zip(origin, points[a], points[b], strict=True)
        )

    fit = {}
    for pair, key in (("shoulder", "shoulders"), ("hip", "hips")):
        left, right = f"left.{pair}", f"right.{pair}"
        centre = middle(points[left], points[right])
        fit[left] = step(centre, right, left, model[key] * rest / 2)
        fit[right] = step(centre, left, right, model[key] * rest / 2)
    errors = {}
    for root, mid, end in CHAINS.values():
        upper, lower = (
            ("upper_arm", "forearm") if "wrist" in end else ("thigh", "shank")
        )
        fit[mid] = step(fit[root], root, mid, model[upper] * rest)
        fit[end] = step(fit[mid], mid, end, model[lower] * rest)
        for name in (mid, end):
            errors[name] = dist(fit[name], points[name]) / rest
    return errors


def load(subject):
    trial, *sums = TRIALS[subject]
    texts = []
    for name, checksum in zip((f"{subject}.asf", f"{subject}_{trial}.amc"), sums):
        path = OUT / name
        if not path.exists():
            raise FileNotFoundError(f"先下载 {URL.format(subject, name)} 到 {path}")
        data = path.read_bytes()
        if not hashlib.sha256(data).hexdigest().startswith(checksum):
            raise ValueError(f"{path}: 文件内容改变")
        texts.append(data.decode("latin-1"))
    return skeleton(texts[0]), motion(texts[1])


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def run():
    people, frames = {}, {}
    for subject in TRIALS:
        sk, clip = load(subject)
        rest = joints(sk)
        people[subject] = ratios(rest)
        frames[subject] = (torso(rest), [joints(sk, f) for f in list(clip)[::STEP]])
    report = {"people": people, "models": {}}
    floor = {}
    for subject, (rest, clip) in frames.items():
        others = [p for s, p in people.items() if s != subject]
        mean = {k: sum(p[k] for p in others) / len(others) for k in others[0]}
        for points in clip:
            for k, v in retarget(points, mean, rest).items():
                floor.setdefault(k, []).append(v)
    floor = {k: percentile(v, 0.95) for k, v in floor.items()}
    for name, model in MODELS.items():
        sizes = {}
        for k, v in model.items():
            seen = [p[k] for p in people.values()]
            sizes[k] = {
                "model": v,
                "low": min(seen),
                "high": max(seen),
                "pass": min(seen) <= v <= max(seen),
            }
        errors = {}
        for rest, clip in frames.values():
            for points in clip:
                for k, v in retarget(points, model, rest).items():
                    errors.setdefault(k, []).append(v)
        reach = {
            k: {
                "p95": percentile(v, 0.95),
                "floor": floor[k],
                "pass": percentile(v, 0.95) <= LIMIT,
            }
            for k, v in errors.items()
        }
        report["models"][name] = {"ratios": sizes, "retarget": reach}
    report["frames"] = sum(len(clip) for _, clip in frames.values())
    return report


def main():
    report = run()
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for name, r in report["models"].items():
        print(name)
        for k, v in r["ratios"].items():
            mark = "通过" if v["pass"] else "不通过"
            print(
                f"  {k:10} {v['model']:.3f}  真人 {v['low']:.3f}–{v['high']:.3f}  {mark}"
            )
        for k, v in r["retarget"].items():
            mark = "通过" if v["pass"] else "不通过"
            print(f"  {k:14} {v['p95']:.1%}  真人均值 {v['floor']:.1%}  {mark}")


if __name__ == "__main__":
    main()
