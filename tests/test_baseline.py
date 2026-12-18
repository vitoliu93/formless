import json
from math import dist
from pathlib import Path

import pytest

from formless.mannequin import solve
from formless.space import TURNED

BASELINE = json.loads((Path(__file__).parent / "data/turned_baseline.json").read_text())
MOVED = {"wind": 25}
"""Figures that the balance step may move, with the most a joint may move."""


@pytest.mark.parametrize("name", BASELINE)
def test_turned_figure_keeps_its_joints(name):
    points = solve(TURNED[name])
    worst = max(dist(points[k], BASELINE[name][k]) for k in BASELINE[name])
    assert worst <= MOVED.get(name, 2)
