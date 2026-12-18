from cmath import rect
from dataclasses import replace
from math import dist, radians

import pytest

from formless.measurement import ANCHORS, compare, landmarks
from formless.stances import STANCES, WAITING, build

POSES = {"late": build(WAITING["late"]), "wind": build(STANCES["wind"])}
TURN = rect(0.6, radians(25))


def photo(p):
    result = {}
    for name, q in landmarks(p).items():
        z = complex(*q) * TURN + complex(240, -80)
        result[name] = (z.real, z.imag)
    return result


@pytest.fixture(params=POSES.values(), ids=POSES)
def p(request):
    return request.param


def test_exact_overlap_after_similarity(p):
    marks = photo(p)
    result = compare(p, marks, set())
    assert result["scale"] == pytest.approx(0.6)
    assert result["torso_px"] == pytest.approx(0.6 * dist(p.shoulders, p.pelvis))
    assert set(result["projected"]) == set(marks)
    for name, q in marks.items():
        assert result["projected"][name] == pytest.approx(q)
    assert set(result["errors"]) == set(marks) - set(ANCHORS)
    assert all(e["px"] < 1e-9 for e in result["errors"].values())


def test_known_shift_only_affects_its_joint(p):
    marks = photo(p)
    x, y = marks["left.wrist"]
    marks["left.wrist"] = (x - 30, y + 40)
    result = compare(p, marks, set())
    error = result["errors"].pop("left.wrist")
    assert error == pytest.approx(
        {"px": 50, "ratio": 50 / result["torso_px"], "dx": 30, "dy": -40}
    )
    assert all(e["px"] < 1e-9 for e in result["errors"].values())


def test_left_right_swap_is_not_corrected(p):
    marks = photo(p)
    other = {"left": "right", "right": "left"}
    swapped = {}
    for name, q in marks.items():
        side, dot, joint = name.partition(".")
        swapped[other.get(side, side) + dot + joint] = q
    result = compare(p, swapped, set())
    for joint in ("elbow", "wrist", "hand"):
        expected = dist(marks[f"left.{joint}"], marks[f"right.{joint}"])
        assert expected > 1
        for side in other:
            assert result["errors"][f"{side}.{joint}"]["px"] == pytest.approx(expected)
    assert result["errors"]["head"]["px"] < 1e-9


def test_mirror_is_not_corrected(p):
    marks = {name: (-x, y) for name, (x, y) in landmarks(p).items()}
    assert max(e["ratio"] for e in compare(p, marks, set())["errors"].values()) > 0.1


def test_alignment_uses_midpoints_only(p):
    marks = photo(p)
    before = compare(p, marks, set())["projected"]
    for a, b in (ANCHORS[:2], ANCHORS[2:]):
        marks[a] = (marks[a][0] - 20, marks[a][1] + 7)
        marks[b] = (marks[b][0] + 20, marks[b][1] - 7)
    marks["head"] = (0, 0)
    after = compare(p, marks, set())["projected"]
    for name, q in before.items():
        assert after[name] == pytest.approx(q)


def test_excluded_missing_and_anchors_are_not_scored(p):
    marks = photo(p)
    del marks["right.hand"]
    result = compare(p, marks, {"left.wrist", "left.shoulder"})
    skipped = {*ANCHORS, "left.wrist", "right.hand"}
    assert set(result["errors"]) == set(landmarks(p)) - skipped
    assert result["unscored"] == {
        **dict.fromkeys(ANCHORS, "anchor"),
        "left.wrist": "excluded",
        "right.hand": "missing",
    }
    assert skipped <= set(result["projected"])


@pytest.mark.parametrize("name", ANCHORS)
def test_missing_anchor(p, name):
    marks = photo(p)
    del marks[name]
    with pytest.raises(ValueError, match="缺少锚点"):
        compare(p, marks, set())


def test_zero_torso(p):
    marks = photo(p) | dict.fromkeys(ANCHORS, (5, 5))
    with pytest.raises(ValueError, match="照片躯干"):
        compare(p, marks, set())
    flat = replace(
        p,
        left=replace(p.left, hip=p.left.shoulder),
        right=replace(p.right, hip=p.right.shoulder),
    )
    with pytest.raises(ValueError, match="骨架躯干"):
        compare(flat, photo(p), set())


@pytest.mark.parametrize(
    "bad",
    [(float("nan"), 1), (1, float("inf")), (1,), (1, 2, 3), (True, 1), "12", None],
)
def test_invalid_mark(p, bad):
    with pytest.raises(ValueError, match="有限数字"):
        compare(p, photo(p) | {"head": bad}, set())


def test_unknown_names(p):
    with pytest.raises(ValueError, match="未知关节"):
        compare(p, photo(p) | {"left.wirst": (1, 2)}, set())
    with pytest.raises(ValueError, match="未知关节"):
        compare(p, photo(p), {"left.wirst"})
    with pytest.raises(TypeError, match="excluded"):
        compare(p, photo(p), "head")
