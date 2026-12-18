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


def test_a_figure_that_cannot_stand_is_named(monkeypatch, tmp_path, capsys):
    from formless.intent import Hand, Intent
    from formless.stances import Stance

    body = Stance(
        520,
        ((-109, 6), (-56, 70)),
        (-69, -79, -76, -50),
        0,
        -20,
        ((-30, -40, -40),) * 2,
        None,
    )
    with pytest.raises(SystemExit):
        run(
            monkeypatch, tmp_path, {"squat": Intent(body, Hand("hip"), Hand("hip"))}, {}
        )
    assert "squat：站不稳" in capsys.readouterr().err


def test_the_preview_keeps_the_shape_of_the_board(monkeypatch, tmp_path):
    run(monkeypatch, tmp_path, POSES, poses.LABELS)
    for name in ("board", "pencils"):
        full = Image.open(tmp_path / f"{name}.png")
        small = "preview" if name == "board" else f"{name}-preview"
        assert Image.open(tmp_path / f"{small}.png").size == (
            full.width // 2,
            full.height // 2,
        )
