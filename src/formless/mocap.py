"""Read CMU ASF skeletons and AMC motions. Output in mm, in the capture frame (Y up)."""

from math import cos, radians, sin

MM = 25.4 / 0.45
JOINTS = {
    "pelvis": "root",
    "head": "head",
    **{
        f"{side}.{name}": side[0] + bone
        for side in ("left", "right")
        for name, bone in (
            ("hip", "hipjoint"),
            ("knee", "femur"),
            ("ankle", "tibia"),
            ("shoulder", "clavicle"),
            ("elbow", "humerus"),
            ("wrist", "wrist"),
        )
    },
}


def mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def turn(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(3)) for i in range(3))


def euler(rx, ry, rz):
    """Rotate about X, then Y, then Z. Angles in degrees."""
    (cx, sx), (cy, sy), (cz, sz) = (
        (cos(a), sin(a)) for a in map(radians, (rx, ry, rz))
    )
    return (
        (cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz),
        (cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz),
        (-sy, sx * cy, cx * cy),
    )


def transpose(m):
    return tuple(zip(*m, strict=True))


def skeleton(text: str) -> dict:
    """Return bones by name and each bone's parent."""
    section, bones, parents, bone = None, {}, {}, None
    for line in text.splitlines():
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0].startswith(":"):
            section = words[0]
        elif section == ":root" and words[0] == "order":
            if [w.lower() for w in words[1:]] != ["tx", "ty", "tz", "rx", "ry", "rz"]:
                raise ValueError("不支持的根节点顺序")
        elif section == ":bonedata":
            if words[0] == "begin":
                bone = {"dof": ()}
            elif words[0] == "end":
                bones[bone.pop("name")] = bone
            elif words[0] == "name":
                bone["name"] = words[1]
            elif words[0] == "direction":
                bone["direction"] = tuple(map(float, words[1:4]))
            elif words[0] == "length":
                bone["length"] = float(words[1]) * MM
            elif words[0] == "axis":
                if words[4] != "XYZ":
                    raise ValueError("不支持的轴顺序")
                bone["axis"] = euler(*map(float, words[1:4]))
            elif words[0] == "dof":
                bone["dof"] = tuple(words[1:])
        elif section == ":hierarchy" and words[0] not in ("begin", "end"):
            parents.update(dict.fromkeys(words[1:], words[0]))
    if set(parents) != set(bones):
        raise ValueError("骨骼与层级不一致")
    return {"bones": bones, "parents": parents}


def motion(text: str):
    """Yield one dict of channel values per frame."""
    frame = None
    for line in text.splitlines():
        words = line.split()
        if not words or words[0][0] in "#:":
            continue
        if len(words) == 1 and words[0].isdigit():
            if frame is not None:
                yield frame
            frame = {}
        elif frame is not None:
            frame[words[0]] = tuple(map(float, words[1:]))
    if frame is not None:
        yield frame


def place(sk: dict, frame: dict | None = None) -> dict:
    """Return the far end of every bone. Without a frame, return the rest pose."""
    frame = frame or {}
    root = frame.get("root", (0,) * 6)
    ends = {"root": tuple(v * MM for v in root[:3])}
    turns = {"root": euler(*root[3:])}

    def solve(name):
        if name not in ends:
            bone, parent = sk["bones"][name], sk["parents"][name]
            solve(parent)
            values = dict(zip(bone["dof"], frame.get(name, ()), strict=False))
            local = euler(*(values.get(k, 0) for k in ("rx", "ry", "rz")))
            axis = bone["axis"]
            turns[name] = mul(turns[parent], mul(axis, mul(local, transpose(axis))))
            step = turn(turns[name], bone["direction"])
            ends[name] = tuple(
                p + bone["length"] * d for p, d in zip(ends[parent], step, strict=True)
            )

    for name in sk["bones"]:
        solve(name)
    return ends


def joints(sk: dict, frame: dict | None = None) -> dict:
    """Map bone ends to this project's joint names. The head is the middle of its bone."""
    ends = place(sk, frame)
    points = {name: ends[bone] for name, bone in JOINTS.items()}
    points["head"] = tuple(
        (a + b) / 2 for a, b in zip(ends["upperneck"], ends["head"], strict=True)
    )
    return points
