from math import dist

import pytest

from formless.mocap import MM, euler, joints, motion, place, skeleton, turn
from formless.mocap_check import OUT, TRIALS, load, ratios, retarget, run, torso

ASF = """
:root
   order TX TY TZ RX RY RZ
   axis XYZ
:bonedata
  begin
     name upper
     direction 0 -1 0
     length 2
     axis 0 0 0 XYZ
    dof rx ry rz
  end
  begin
     name lower
     direction 0 -1 0
     length 1
     axis 0 90 0 XYZ
    dof rx
  end
:hierarchy
  begin
    root upper
    upper lower
  end
"""
AMC = """:DEGREES
1
root 1 0 0 0 0 0
upper 0 0 90
lower 90
2
root 0 0 0 0 90 0
upper 0 0 0
lower 0
"""


def test_euler_order():
    assert turn(euler(90, 0, 90), (0, 1, 0)) == pytest.approx((0, 0, 1))
    assert turn(euler(0, 90, 90), (1, 0, 0)) == pytest.approx((0, 0, -1))


def test_rest_and_frames():
    sk = skeleton(ASF)
    assert place(sk)["lower"] == pytest.approx((0, -3 * MM, 0))
    a, b = (place(sk, f) for f in motion(AMC))
    assert a["upper"] == pytest.approx((3 * MM, 0, 0))
    # The axis line turns the hinge from +X to -Z in the parent's frame.
    assert a["lower"] == pytest.approx((3 * MM, -MM, 0))
    assert b["lower"] == pytest.approx((0, -3 * MM, 0))


def test_hierarchy_must_match():
    with pytest.raises(ValueError, match="层级"):
        skeleton(ASF.replace("    upper lower\n", ""))


def person(thigh=400):
    return {
        "left.shoulder": (150, 1400, 0),
        "right.shoulder": (-150, 1400, 0),
        "left.elbow": (150, 1100, 0),
        "right.elbow": (-150, 1100, 0),
        "left.wrist": (150, 1100, 250),
        "right.wrist": (-150, 1100, 250),
        "left.hip": (80, 900, 0),
        "right.hip": (-80, 900, 0),
        "left.knee": (80, 900 - thigh, 0),
        "right.knee": (-80, 900 - thigh, 0),
        "left.ankle": (80, 500 - thigh, 0),
        "right.ankle": (-80, 500 - thigh, 0),
    }


def test_retarget_finds_the_changed_bone():
    points = person()
    rest = torso(points)
    assert rest == pytest.approx(500)
    same = retarget(points, ratios(points), rest)
    assert max(same.values()) == pytest.approx(0, abs=1e-9)
    long = retarget(points, ratios(person(440)), rest)
    assert long["left.knee"] == long["right.ankle"] == pytest.approx(0.08)
    assert long["left.elbow"] == long["left.wrist"] == pytest.approx(0, abs=1e-9)


@pytest.mark.skipif(
    not all((OUT / f"{s}.asf").exists() for s in TRIALS), reason="未下载 CMU 数据"
)
def test_captured_bones_keep_their_length():
    sk, clip = load("79")
    frames = list(clip)
    assert len(frames) == 841
    for frame in frames[::100]:
        p = joints(sk, frame)
        assert dist(p["left.hip"], p["left.knee"]) == pytest.approx(
            sk["bones"]["lfemur"]["length"]
        )
    report = run()
    assert report["frames"] == 1602
    rig = report["models"]["rig3d"]["ratios"]
    assert [k for k, v in rig.items() if not v["pass"]] == ["躯干/腿"]
    flat = report["models"]["二维预设"]["ratios"]
    assert all(not v["pass"] for v in flat.values())
