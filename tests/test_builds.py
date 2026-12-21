"""The same intents on figures of other proportions."""

import itertools
import re
from contextlib import suppress
from dataclasses import fields, replace
from functools import cache
from math import dist
from pathlib import Path

import pytest
from test_intent import CROUCH, FOLDED, STAND, check, two

from formless import hands, intent, mannequin, standing, steady
from formless.builds import BUILDS, LABELS
from formless.intent import Hand, Intent, arrange, pose, stand
from formless.mannequin import FLAT, solve, spin
from formless.poses import POSES
from formless.sound import audit, cross, margin
from formless.space import INTENTS
from formless.stances import GROUND
from formless.standing import checked_pose, solve_contact

ALL = INTENTS | POSES
OTHERS = [name for name in BUILDS if name != "standard"]
REFUSED: dict[tuple[str, str], str] = {}
"""Figures that a build cannot make, each with its message. Today there is none."""
TOO_FAR = {("broad", "right", "wrist"), ("child", "right", "wrist")}
"""The right hand does not reach the wrist of a hanging left arm. On the child it
gets there only with the upper arm inside the trunk."""
CASES = list(itertools.product(BUILDS, ALL))
SIDES = ("left", "right")


def bones(build):
    """Every bone of a build with its length."""
    spine = ("pelvis", "waist", "chest", "neck", "head")
    found = dict(zip(itertools.pairwise(spine), build.spine, strict=True))
    found["left.hip", "right.hip"] = build.pelvis
    found["left.shoulder", "right.shoulder"] = 2 * build.shoulder
    for side in SIDES:
        for names, sizes in (
            (("shoulder", "elbow", "wrist", "hand"), build.arm),
            (("hip", "knee", "ankle"), build.leg),
        ):
            joints = [f"{side}.{k}" for k in names]
            found |= dict(zip(itertools.pairwise(joints), sizes, strict=True))
        for end, (x, _, z) in (("heel", build.heel), ("toe", build.toe)):
            size = (x * x + z * z + build.ankle**2) ** 0.5
            found[f"{side}.ankle", f"{side}.{end}"] = size
    return found


@cache
def stood(build, name):
    return stand(ALL[name], build=BUILDS[build])


def height(build):
    return build.ankle + sum(build.leg) + sum(build.spine) + 97 * build.head


def test_the_builds_are_different_people():
    assert BUILDS["standard"] is FLAT
    assert LABELS.keys() == BUILDS.keys() and len(OTHERS) >= 3
    assert all(LABELS.values()) and len(set(LABELS.values())) == len(LABELS)
    shapes = {
        name: (
            height(b) / (173 * b.head),
            sum(b.leg) / height(b),
            b.shoulder / height(b),
            b.limb,
        )
        for name, b in BUILDS.items()
    }
    for i in range(4):
        base = shapes["standard"][i]
        assert any(abs(shapes[k][i] / base - 1) > 0.05 for k in OTHERS)
    for a, b in itertools.combinations(shapes.values(), 2):
        assert max(abs(p / q - 1) for p, q in zip(a, b, strict=True)) > 0.08


def test_the_size_of_the_skull_agrees_with_the_size_of_the_head():
    for build in BUILDS.values():
        want = [c * build.head for c in FLAT.temple]
        assert build.temple == pytest.approx(want)


def test_the_new_fields_have_defaults():
    old = [getattr(FLAT, f.name) for f in fields(FLAT)][:10]
    assert old == [
        (108, 188, 57, 105),
        84,
        114,
        (160, 145, 62),
        (318, 286),
        60,
        (32, 0, 0),
        (-94, 0, 0),
        (57, 38),
        52,
    ]
    assert type(FLAT)(*old) == FLAT
    assert FLAT.head == FLAT.limb == 1


def test_few_figures_are_refused():
    assert REFUSED.keys() <= set(CASES)
    assert len(REFUSED) <= len(CASES) / 10


@pytest.mark.parametrize(("build", "name"), CASES)
def test_every_figure_stands_on_every_build(build, name):
    if message := REFUSED.get((build, name)):
        with pytest.raises(ValueError, match=message):
            stood(build, name)
        return
    sizes, aim = BUILDS[build], ALL[name]
    stance = stood(build, name)
    points = solve(stance, sizes)
    assert audit(points, sizes) == cross(points, sizes) == []
    assert margin(points) >= 15 - 0.01
    working = solve(spin(stance, aim.view, sizes), sizes)
    for side in SIDES:
        check(aim, working, side, sizes)
        assert min(points[f"{side}.{k}"][1] for k in ("elbow", "wrist", "hand")) >= 0
    for (a, b), size in bones(sizes).items():
        assert dist(points[a], points[b]) == pytest.approx(size, abs=0.01)


@pytest.mark.parametrize(("build", "name"), CASES)
def test_every_figure_passes_the_check_before_a_drawing(build, name):
    sizes = BUILDS[build]
    points = solve(stood(build, name), sizes)
    p = checked_pose(stood(build, name), sizes)
    for side, joint in itertools.product(SIDES, ("hand", "knee", "toe", "shoulder")):
        x, y, _ = points[f"{side}.{joint}"]
        assert getattr(p.side(side), joint) == (x, GROUND - y)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("build", OTHERS)
def test_every_place_holds_on_every_build(build, side):
    sizes = BUILDS[build]
    standing_places = ("front", "behind", "brow", "temple", "cheek", "cup", "hip")
    cases = [Intent(STAND, **two(side, Hand(p))) for p in standing_places]
    cases += [Intent(STAND, **two(side, Hand(p))) for p in ("wrist", "elbow")]
    cases += [Intent(STAND, **two(side, Hand("upper_arm")))]
    cases += [Intent(CROUCH, **two(side, Hand(p))) for p in ("knee", "foot")]
    cases += [Intent(STAND, FOLDED, FOLDED)]
    for aim in cases:
        if (build, side, getattr(aim, side).place) in TOO_FAR:
            with pytest.raises(ValueError, match="右手摆不到 wrist：够不到"):
                arrange(aim, sizes)
            continue
        points = solve(arrange(aim, sizes), sizes)
        assert audit(points, sizes) == cross(points, sizes) == []
        for each in SIDES:
            check(aim, points, each, sizes)


@pytest.mark.parametrize("limb", [0.75, 1.6])
def test_the_distances_of_the_table_follow_the_limbs(limb):
    """These limbs are far enough from 1 that a fixed distance fails."""
    build = replace(FLAT, limb=limb)
    for body, place in (
        (STAND, "brow"),
        (STAND, "temple"),
        (STAND, "hip"),
        (STAND, "cup"),
        (STAND, "wrist"),
        (STAND, "elbow"),
        (STAND, "upper_arm"),
        (CROUCH, "knee"),
        (CROUCH, "foot"),
    ):
        aim = Intent(body, Hand(place))
        check(aim, solve(arrange(aim, build), build), "left", build)
    aim = Intent(STAND, FOLDED, FOLDED)
    points = solve(arrange(aim, build), build)
    for side in SIDES:
        check(aim, points, side, build)


@pytest.mark.parametrize("head", [0.7, 1.4])
def test_the_jaw_follows_the_head(head):
    build = replace(FLAT, head=head, temple=tuple(c * head for c in FLAT.temple))
    aim = Intent(STAND, Hand("cheek"))
    check(aim, solve(arrange(aim, build), build), "left", build)


@pytest.mark.parametrize("head", [0.7, 1.4])
def test_a_hand_at_the_jaw_is_judged_by_the_size_of_the_head(head):
    build = replace(FLAT, head=head, temple=tuple(c * head for c in FLAT.temple))
    hand = Hand("cheek")
    stance = arrange(Intent(STAND, hand), build)
    points = solve(stance, build)
    ends = points["left.wrist"], points["left.hand"]
    palm = [(a + b) / 2 for a, b in zip(*ends, strict=True)]
    face, beside, chin = intent.nod(stance, "left")
    for far, held in ((43, False), (47, True), (83, True), (87, False)):
        points["head"] = tuple(
            p - 10 * f - 10 * b - far * head * c
            for p, f, b, c in zip(palm, face, beside, chin, strict=True)
        )
        assert intent.fits(stance, points, "left", hand, build) == held


def test_thick_limbs_meet_sooner():
    points = solve(stood("standard", "waiting"))
    x, y, z = (
        (a + b) / 2
        for a, b in zip(points["right.hip"], points["right.knee"], strict=True)
    )
    points["right.elbow"] = (x - 70, y, z + 23)
    points["right.wrist"] = (x + 70, y, z + 23)
    points["right.hand"] = (x + 130, y, z + 23)
    assert "右前臂穿过右大腿" not in cross(points)
    assert "右前臂穿过右大腿" in cross(points, replace(FLAT, limb=1.25))


def test_the_audit_reads_the_trunk_and_the_head():
    for name, part, size in (
        ("waiting", "躯干", {"trunk": 110}),
        ("wind", "头", {"temple": (80, 50)}),
    ):
        points = solve(stood("standard", name))
        assert not any(part in f for f in audit(points))
        assert any(part in f for f in audit(points, replace(FLAT, **size)))


@pytest.mark.parametrize("build", OTHERS)
def test_no_step_falls_back_to_the_standard_build(build, monkeypatch):
    sizes = BUILDS[build]
    seen = set()

    def watched(module, name):
        real = getattr(module, name)

        def call(first, given=FLAT, *rest, **named):
            assert named.get("build", given) is sizes, f"{module.__name__}.{name}"
            seen.add((module.__name__.split(".")[-1], name))
            return real(first, given, *rest, **named)

        monkeypatch.setattr(module, name, call)

    for module in (intent, hands, mannequin, standing, steady):
        for name in ("solve", "audit", "cross"):
            if hasattr(module, name):
                watched(module, name)
    for aim in (
        *(ALL[k] for k in ("looking", "quiet", "late", "akimbo", "chin", "laces")),
        ALL["wave_side"],
    ):
        pose(aim, sizes)
        checked_pose(stand(aim, build=sizes), sizes)
    ready = stand(ALL["waiting"], build=sizes)
    for target in ("wrist", "elbow", "temple"):
        with suppress(ValueError):
            solve_contact(ready, "right", target, sizes)
    steady.steady(ready, margin(solve(ready, sizes)) + 1, sizes)
    assert len(seen) == 12


@pytest.mark.parametrize("side", SIDES)
def test_arms_that_are_too_short_are_named(side):
    build = replace(FLAT, arm=(60, 50, 30))
    label = {"left": "左", "right": "右"}[side]
    for place in ("brow", "knee"):
        with pytest.raises(ValueError, match=f"{label}手摆不到 {place}"):
            stand(Intent(STAND, **two(side, Hand(place))), build=build)


def test_the_solver_knows_no_figure_by_name():
    names = "|".join([*ALL, *(k for k in BUILDS if k != "standard")])
    for module in (intent, hands, steady, mannequin, standing):
        source = Path(module.__file__).read_text()
        assert not re.search(rf"[\"'](?:{names})[\"']", source)
