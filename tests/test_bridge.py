import itertools
import json
import re
from dataclasses import replace
from math import cos, dist, hypot, radians, sin, sumprod

import pytest

from formless import bridge
from formless.body3d import SPINE
from formless.bridge import Fine, cameras, facing, fine, row
from formless.hands3d import cross
from formless.intent import stand
from formless.mannequin import FLAT, Depth, solve, spin
from formless.poses import POSES
from formless.rig3d import HEAD, POSE
from formless.space import INTENTS, TURNED
from formless.stances import STANCES, WAITING
from formless.views import VIEWS, H, W, camera, render

TALL = replace(FLAT, leg=(360, 330), shoulder=70, arm=(150, 160, 50), temple=(50, 36))
DOWN = ((0, 0, 0), (0, 0, 0))
PAIRS = {
    **{k: k for k in ("pelvis", "waist", "chest", "neck", "head")},
    **{
        f"{a}.{k}": f"{b}.{n}"
        for a, b in (("left", "right"), ("right", "left"))
        for k, n in (
            *((k, k) for k in ("shoulder", "elbow", "wrist", "hip", "knee")),
            *((k, k) for k in ("ankle", "heel", "toe")),
            ("hand", "middle.mcp"),
        )
    },
}


def facing_left(**change):
    """A figure that faces picture left, its `right` side nearer the viewer."""
    body = replace(STANCES["waiting"], arms=DOWN, depth=Depth(turn=(90, 90)))
    return replace(body, **change)


def own_left(points):
    """Up cross the way the feet point: no side name is read across the body."""
    toes = [
        tuple(
            t - h for t, h in zip(points[f"{s}.toe"], points[f"{s}.heel"], strict=True)
        )
        for s in ("left", "right")
    ]
    return cross((0, 1, 0), tuple(a + b for a, b in zip(*toes, strict=True)))


@pytest.mark.parametrize("turn", [0, 35, 90, 180, -120])
@pytest.mark.parametrize("raised", ["left", "right"])
def test_one_raised_hand_is_on_the_side_the_facing_says(raised, turn):
    arms = tuple(
        (170, 170, 170) if s == raised else (0, 0, 0) for s in ("left", "right")
    )
    points = solve(spin(facing_left(arms=arms), turn))
    out = fine(points)
    across = sumprod(
        own_left(points),
        [
            a - b
            for a, b in zip(points[f"{raised}.shoulder"], points["chest"], strict=True)
        ],
    )
    own, other = ("left", "right") if across > 0 else ("right", "left")
    assert own == {"right": "left", "left": "right"}[raised]
    assert out[f"{own}.wrist"][1] > out["head"][1] > out[f"{other}.wrist"][1]
    assert out["left.shoulder"][0] > 0 > out["right.shoulder"][0]
    assert out["left.hip"][0] > 0 > out["right.hip"][0]


@pytest.mark.parametrize("name", TURNED)
def test_turning_the_whole_figure_changes_nothing(name):
    here = fine(solve(TURNED[name]))
    for angle in (180, 73, -90):
        there = fine(solve(spin(TURNED[name], angle)))
        assert there.keys() == here.keys()
        for key, p in here.items():
            assert there[key] == pytest.approx(p, abs=1e-6), key


@pytest.mark.parametrize("build", [FLAT, TALL], ids=["flat", "tall"])
@pytest.mark.parametrize("name", TURNED)
def test_one_scale_for_every_distance(name, build):
    points = solve(TURNED[name], build)
    out = fine(points, build)
    assert set(PAIRS) == set(points)
    assert set(PAIRS.values()) == set(out) - out.inferred
    for a, b in itertools.combinations(PAIRS, 2):
        if dist(points[a], points[b]) > 1e-6:
            ratio = dist(out[PAIRS[a]], out[PAIRS[b]]) / dist(points[a], points[b])
            assert ratio == pytest.approx(bridge.MM, abs=1e-6), (a, b)


@pytest.mark.parametrize("name", TURNED)
def test_axes_are_those_of_the_fine_rig(name):
    out = fine(solve(TURNED[name]))
    assert out["pelvis"][0] == out["pelvis"][2] == 0
    for side in ("left", "right"):
        assert out[f"{side}.heel"][1] == out[f"{side}.toe"][1] == 0
        assert out[f"{side}.toe"][2] > out[f"{side}.heel"][2]
        assert POSE[f"{side}.toe"][2] > POSE[f"{side}.heel"][2]
        assert out[f"{side}.hip"][0] * POSE[f"{side}.hip"][0] > 0


def test_an_upright_flat_is_as_tall_as_the_fine_rig():
    upright = facing_left(legs=((0, 0), (0, 0)), spine=(0, 0, 0, 0), shoulders=0)
    assert fine(solve(upright))["head"] == pytest.approx((0, HEAD[1], 0))


def test_inferred_points_are_marked():
    points = solve(TURNED["waiting"])
    out = fine(points)
    assert isinstance(out, Fine)
    assert out.inferred == {"left.index", "right.index", "sacrum", *SPINE}
    assert set(POSE) - set(out) == {"forehead"}
    assert not any(
        k.endswith(("sc", "ac", "medial", "inferior", "ridge", "pip", "dip"))
        for k in out
    )


def test_the_fingertip_lies_past_the_end_of_the_palm():
    out = fine(solve(TURNED["late"]))
    for side in ("left", "right"):
        wrist, palm, tip = (
            out[f"{side}.{k}"] for k in ("wrist", "middle.mcp", "index")
        )
        assert dist(wrist, palm) + dist(palm, tip) == pytest.approx(dist(wrist, tip))
        assert 1.7 < dist(wrist, tip) / dist(wrist, palm) < 2.1


def test_vertebrae_follow_the_bent_spine_in_order():
    out = fine(solve(stand(POSES["laces"])))
    line = [out[k] for k in ("pelvis", "waist", "chest", "neck", "head")]
    chain = [out[k] for k in ("pelvis", "sacrum", *reversed(SPINE), "head")]
    whole = sum(dist(a, b) for a, b in itertools.pairwise(line))
    walked = sum(dist(a, b) for a, b in itertools.pairwise(chain))
    assert 0.97 * whole < walked <= whole + 1e-6
    for p in chain[1:-1]:
        assert min(
            dist(a, p) + dist(p, b) - dist(a, b) for a, b in itertools.pairwise(line)
        ) == pytest.approx(0, abs=1e-6)


def test_names_that_do_not_fit_the_feet_are_refused():
    points = solve(TURNED["waiting"])
    flip = {"left": "right", "right": "left"}
    wrong = {
        ".".join([flip.get(k.split(".")[0], k.split(".")[0]), *k.split(".")[1:]]): p
        for k, p in points.items()
    }
    with pytest.raises(ValueError, match="左右"):
        fine(wrong)


def test_a_figure_without_a_facing_is_refused():
    with pytest.raises(ValueError, match="朝"):
        facing(solve(facing_left(depth=Depth(turn=(0, 180)))))


def test_points_of_another_build_are_refused():
    with pytest.raises(ValueError, match="比例"):
        fine(solve(TURNED["waiting"], TALL))


def test_flat_stances_face_the_viewer():
    for stance in (STANCES | WAITING).values():
        left, ahead = facing(solve(stance))
        assert left == pytest.approx((1, 0, 0))
        assert ahead == pytest.approx((0, 0, 1))


@pytest.mark.parametrize("intent", (INTENTS | POSES).values(), ids=INTENTS | POSES)
def test_every_figure_is_inside_the_five_pictures(intent):
    _, joints, _ = row("", stand(intent))
    cams = cameras([joints])
    assert [(c.yaw, c.pitch) for c in cams] == [v[1:] for v in VIEWS]
    assert len({(c.distance, c.target) for c in cams}) == 1
    for cam in cams:
        for p in joints.values():
            u, v, _ = cam.project(p)
            assert 0 < u < W and 0 < v < H


def test_the_cameras_move_back_for_a_figure_that_is_too_tall():
    build = replace(FLAT, leg=(420, 380))
    joints = fine(solve(facing_left(arms=((180,) * 3, (180,) * 3)), build), build)
    cams = cameras([joints])
    assert cams[0].distance > camera(0, 0).distance
    spots = [cam.project(p) for cam in cams for p in joints.values()]
    assert all(0 < u < W and 0 < v < H for u, v, _ in spots)


@pytest.mark.parametrize("build", [FLAT, TALL], ids=["flat", "tall"])
@pytest.mark.parametrize("turn", [0, 100])
def test_shells_follow_the_body(turn, build):
    look = 60
    stance = spin(
        facing_left(pitch=0, depth=Depth(turn=(90, 90), head=look)), turn, build
    )
    _, joints, how = row("", stance, build)
    assert how["head"](HEAD) == pytest.approx(joints["head"])
    nose = how["head"]((0, HEAD[1], HEAD[2] + 100))
    aim = [a - b for a, b in zip(nose, joints["head"], strict=True)]
    size = dist(nose, joints["head"])
    assert size == pytest.approx(100 * hypot(*build.temple) / hypot(*FLAT.temple))
    # The face turns 30 degrees from the body toward the viewer's side: its own left.
    assert aim[0] / size == pytest.approx(sin(radians(90 - look)))
    assert aim[2] / size == pytest.approx(cos(radians(90 - look)))
    for side in ("left", "right"):
        x = POSE[f"{side}.shoulder"][0]
        assert how["torso"]((x, bridge.SHOULDERS, 0))[0] * x > 0
        assert how["hips"]((x, 935, 0))[0] * x > 0
    assert how["torso"]((0, bridge.SHOULDERS, 0)) == pytest.approx(joints["chest"])
    assert how["hips"]((0, 1100, 0)) == pytest.approx(joints["waist"])
    assert how["hips"]((0, 935, 90))[2] > 0


def test_render_moves_each_shell_alone():
    cam = cameras([fine(solve(TURNED["waiting"]))])[0]

    def blank(tube, ball):
        pass

    def same(p):
        return p

    def aside(p):
        return p[0] + 60, p[1], p[2]

    def draw(**how):
        return render(cam, blank, 1, touching=False, **how).tobytes()

    plain = draw()
    assert draw(torso=same, hips=same, head=same) == plain
    assert draw(torso=aside) == draw(torso=aside, head=aside)
    moved = [draw(torso=aside, head=same), draw(hips=aside), draw(head=aside)]
    assert len({plain, *moved}) == 4


def test_command_draws_any_intent(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bridge, "OUT", tmp_path)
    monkeypatch.setattr(bridge, "builds", lambda: {"standard": FLAT, "tall": TALL})
    bridge.main(["wave"])
    bridge.main(["waiting", "--build", "tall", "--lift"])
    assert (tmp_path / "wave.png").stat().st_size > 0
    assert (tmp_path / "waiting-tall-lift.png").stat().st_size > 0
    report = json.loads((tmp_path / "wave.json").read_text())
    assert set(report["inferred"]) < set(report["points_mm"])
    with pytest.raises(SystemExit):
        bridge.main(["nobody"])
    assert "nobody" in capsys.readouterr().err


def test_no_pose_name_in_the_module():
    with open(bridge.__file__) as source:
        text = source.read()
    assert not [name for name in INTENTS | POSES if re.search(rf"\b{name}\b", text)]
