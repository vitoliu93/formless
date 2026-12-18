import sys

import pytest
from PIL import Image

from formless import poses, triptych
from formless.poses import POSES


def run(monkeypatch, tmp_path, table, labels):
    monkeypatch.setattr(triptych, "POSES", table)
    monkeypatch.setattr(triptych, "LABELS", labels)
    argv = ["formless-stances", "--poses", "--figures", "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    triptych.main()


def test_every_new_figure_is_on_the_boards(monkeypatch, tmp_path):
    run(monkeypatch, tmp_path, POSES, poses.LABELS)
    assert len(POSES) > 3
    for name in ("board", "pencils", "silhouettes"):
        assert Image.open(tmp_path / f"{name}.png").width == 1000 * len(POSES)
    for key in POSES:
        assert (tmp_path / f"{key}-2b.png").is_file()


def test_a_figure_without_a_label_is_drawn_under_its_key(monkeypatch, tmp_path):
    key = next(iter(POSES))
    run(monkeypatch, tmp_path, {key: POSES[key]}, {})
    assert (tmp_path / f"{key}-2b.png").is_file()
    assert (tmp_path / f"{key}-silhouette.png").is_file()


def test_no_figures_is_an_error(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, tmp_path, {}, {})
    assert "POSES 是空的" in capsys.readouterr().err
