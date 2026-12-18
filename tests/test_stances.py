import json
from dataclasses import asdict, replace
from math import dist

import pytest

from formless.pose import Pose
from formless.stances import GROUND, STANCES, WAITING, build
from formless.triptych import frame

ALL = STANCES | WAITING


@pytest.mark.parametrize("stance", ALL.values(), ids=ALL)
def test_rig(stance, tmp_path):
    p = build(stance)
    assert dist(p.left.hip, p.right.hip) == pytest.approx(114)
    assert dist(p.left.shoulder, p.right.shoulder) == pytest.approx(168)
    for side in [p.left, p.right]:
        assert [
            dist(a, b)
            for a, b in [
                (side.shoulder, side.elbow),
                (side.elbow, side.wrist),
                (side.wrist, side.hand),
                (side.hip, side.knee),
                (side.knee, side.ankle),
                (side.heel, side.toe),
            ]
        ] == pytest.approx([160, 145, 62, 318, 286, 126])
        assert side.heel[1] == side.toe[1] == GROUND
    assert p.projection()[1]
    path = tmp_path / "pose.json"
    path.write_text(json.dumps(asdict(p)))
    restored = Pose.load(path)
    _, stroke = frame(p, stance)
    assert [(q.x / 2, q.y / 2) for q in stroke.samples] == restored.action()


def test_action_does_not_change_contact():
    p = build(STANCES["wind"])
    other = replace(p, lead="left")
    assert p.projection() == other.projection()
    assert p.contact() == other.contact()
    assert p.action()[-1] != other.action()[-1]


def test_impossible_pelvis():
    with pytest.raises(ValueError, match="pelvis"):
        build(replace(STANCES["waiting"], legs=((0, 0), (90, 90))))
