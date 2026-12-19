"""Numerical tests for the continuous walking contract in docs/motion.md."""

import itertools
from dataclasses import replace
from functools import cache
from math import acos, cos, degrees, dist, hypot, radians, sin

import pytest

from formless.builds import BUILDS
from formless.intent import stand
from formless.mannequin import FLAT, solve
from formless.motion import Key, check, play
from formless.moves import MOVES
from formless.sound import centre, planted

FPS = 30
SIDES = ("left", "right")
WALK_MOVES = ("walk", "stroll")


@cache
def played(name, build="standard"):
    return play(MOVES[name], FPS, BUILDS[build])


@cache
def joints(name, build="standard"):
    return [solve(s, BUILDS[build]) for s in played(name, build)]


def ahead_of(view: float) -> tuple[float, float, float]:
    angle = radians(view)
    return (-cos(angle), 0.0, sin(angle))


def dot3(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def spans(keys):
    return [(k, round(k.at * FPS), round((k.at + k.hold) * FPS)) for k in keys]


def transitions(row, keys):
    """For each continuous step pair, return (landing_frame, liftoff_frame, landing_foot, next_foot, prev_mid, next_mid)."""
    bounds = spans(keys)
    found = []
    for i in range(1, len(keys) - 1):
        prev_key, next_key = keys[i], keys[i + 1]
        if not (prev_key.step and next_key.step and prev_key.hold == 0):
            continue
        s0, e0 = bounds[i - 1][2], bounds[i][1]
        s1, e1 = bounds[i][2], bounds[i + 1][1]
        up0 = [f for f in range(s0, e0 + 1) if prev_key.step not in planted(row[f])]
        up1 = [f for f in range(s1, e1 + 1) if next_key.step not in planted(row[f])]
        assert up0 and up1
        land = up0[-1] + 1
        lift = up1[0]
        found.append(
            (
                land,
                lift,
                prev_key.step,
                next_key.step,
                (up0[0] + up0[-1]) // 2,
                (up1[0] + up1[-1]) // 2,
            )
        )
    return found


def ground_angle(v, u) -> float:
    mag = hypot(v[0], v[2]) * hypot(u[0], u[2])
    assert mag > 1e-9
    c = (v[0] * u[0] + v[2] * u[2]) / mag
    return degrees(acos(max(-1.0, min(1.0, c))))


# Rule 1: at least four steps, pelvis does not stall between adjacent steps


def test_walk_has_at_least_four_steps():
    steps = [k.step for k in MOVES["walk"] if k.step]
    assert len(steps) >= 4
    assert steps[:4] == ["left", "right", "left", "right"]


@pytest.mark.parametrize("name", WALK_MOVES)
@pytest.mark.parametrize("build", BUILDS)
def test_pelvis_keeps_moving_between_steps(name, build):
    keys = MOVES[name]
    row = joints(name, build)
    ahead = ahead_of(keys[0].intent.view)
    bounds = spans(keys)
    start, end = bounds[0][2], bounds[-1][1]
    pos = [dot3(p["pelvis"], ahead) for p in row]
    mean_speed = (pos[end] - pos[start]) / ((end - start) / FPS)
    assert mean_speed > 0
    trans = transitions(row, keys)
    assert len(trans) >= 3
    for _, _, _, _, m0, m1 in trans:
        speeds = [(pos[f + 1] - pos[f]) * FPS for f in range(m0, m1)]
        assert min(speeds) >= 0.3 * mean_speed


def test_check_catches_pelvis_pause_between_steps():
    keys = MOVES["walk"]
    frames = list(played("walk"))
    k1 = round(keys[1].at * FPS)
    frames[k1 - 1] = frames[k1]
    frames[k1 + 1] = frames[k1]
    found = check(frames, keys)
    assert any("骨盆" in f and "三成" in f for f in found), found[:5]


# Rule 2: weight shift starts at or before landing; other foot lifts within 0.4s


@pytest.mark.parametrize("name", WALK_MOVES)
@pytest.mark.parametrize("build", BUILDS)
def test_weight_shifts_early_and_double_support_within_limit(name, build):
    keys = MOVES[name]
    row = joints(name, build)
    trans = transitions(row, keys)
    assert len(trans) >= 3
    for land, lift, land_foot, next_foot, _, _ in trans:
        assert (lift - land) / FPS <= 0.4 + 1e-9
        assert land_foot in planted(row[land])
        assert next_foot not in planted(row[lift])
        c_before = centre(row[land - 1])
        c_at = centre(row[land])
        move = (c_at[0] - c_before[0], 0.0, c_at[2] - c_before[2])
        toward = (
            row[land][f"{land_foot}.ankle"][0] - row[land][f"{next_foot}.ankle"][0],
            0.0,
            row[land][f"{land_foot}.ankle"][2] - row[land][f"{next_foot}.ankle"][2],
        )
        assert dot3(move, toward) > 0
        ahead = ahead_of(keys[0].intent.view)
        side_dir = (
            toward[0] - dot3(toward, ahead) * ahead[0],
            0.0,
            toward[2] - dot3(toward, ahead) * ahead[2],
        )
        assert dot3(move, side_dir) > 0


def shifted(keys, seconds):
    return tuple(replace(k, at=k.at + seconds) for k in keys)


def test_check_takes_the_mean_speed_of_one_walk_and_not_of_the_rest_after_it():
    keys = MOVES["walk"]
    still = replace(keys[-1], at=keys[-1].at + 60, hold=0, step=None)
    frames = list(played("walk"))
    frames += [frames[-1]] * (round(still.at * FPS) + 1 - len(frames))
    keys = (*keys, still)
    assert check(frames, keys) == []
    start, k1, end = spans(keys)[0][2], spans(keys)[1][1], spans(keys)[4][1]
    mean = (frames[start].hip_x - frames[end].hip_x) / (end - start)
    frames[k1 - 1] = replace(frames[k1], hip_x=frames[k1].hip_x + 0.2 * mean)
    found = [f for f in check(frames, keys) if "三成" in f]
    assert found and "0.20" in found[0]


def test_a_walk_back_does_not_stop_between_the_steps():
    ahead = MOVES["walk"]
    last = ahead[-1].at + ahead[-1].hold
    keys = (
        replace(ahead[-1], at=0, hold=0.2, step=None),
        *(
            Key(b.intent, last - b.at - b.hold, b.hold, a.step)
            for b, a in zip(ahead[-2::-1], ahead[:0:-1], strict=True)
        ),
    )
    frames = list(reversed(played("walk")))
    frames = frames[round((ahead[-1].hold - 0.2) * FPS) :]
    keys = (keys[0], *shifted(keys[1:], 0.2 - ahead[-1].hold))
    assert not any("三成" in f or "行进方向" in f for f in check(frames, keys))
    k1 = round(keys[1].at * FPS)
    frames[k1 - 1] = frames[k1]
    assert any("三成" in f for f in check(frames, keys))


def test_check_catches_long_double_support():
    keys = MOVES["walk"]
    frames = list(played("walk"))
    row = [solve(s) for s in frames]
    land, lift, _, _, _, _ = transitions(row, keys)[0]
    extra = land + round(0.4 * FPS) + 2
    for f in range(lift, extra + 1):
        s = frames[f]
        frames[f] = replace(s, depth=replace(s.depth, lift=(0, 0), droop=(0, 0)))
    found = check(frames, keys)
    assert any("双脚同时着地" in f and "0.4" in f for f in found), found[:5]


def test_check_catches_late_weight_shift_at_landing():
    keys = MOVES["walk"]
    frames = list(played("walk"))
    row = [solve(s) for s in frames]
    land, _, _, _, _, _ = transitions(row, keys)[0]
    prev = frames[land - 1]
    frames[land] = replace(prev, depth=replace(prev.depth, lift=(0, 0), droop=(0, 0)))
    found = check(frames, keys)
    assert any("重心" in f and "落地" in f for f in found), found[:5]


# Rule 3: view != 0 walks along its own facing direction; keyframes ground-translated


def test_oblique_walk_exists_with_nonzero_view():
    assert "stroll" in MOVES
    views = {k.intent.view for k in MOVES["stroll"]}
    assert len(views) == 1
    assert next(iter(views)) != 0


@pytest.mark.parametrize("build", BUILDS)
def test_oblique_walk_follows_facing_direction_in_x_and_z(build):
    keys = MOVES["stroll"]
    row = joints("stroll", build)
    view = keys[0].intent.view
    ahead = ahead_of(view)
    first, last = row[0]["pelvis"], row[-1]["pelvis"]
    delta = (last[0] - first[0], 0.0, last[2] - first[2])
    assert abs(delta[0]) > 100
    assert abs(delta[2]) > 100
    assert ground_angle(delta, ahead) <= 5.0
    size = sum(BUILDS[build].leg) / sum(FLAT.leg)
    start_x = keys[0].intent.body.hip_x
    for key, start, _ in spans(keys):
        want = solve(stand(key.intent, build=BUILDS[build]), BUILDS[build])
        travel = size * (key.intent.body.hip_x - start_x)
        dx = start_x + travel * cos(radians(view)) - key.intent.body.hip_x
        dz = -travel * sin(radians(view))
        shifted = {k: (p[0] + dx, p[1], p[2] + dz) for k, p in want.items()}
        assert max(dist(shifted[k], row[start][k]) for k in shifted) <= 0.5


@pytest.mark.parametrize("build", BUILDS)
def test_zero_view_walk_moves_only_along_x(build):
    row = joints("walk", build)
    first, last = row[0]["pelvis"], row[-1]["pelvis"]
    assert abs(last[2] - first[2]) <= 0.5
    assert first[0] - last[0] >= 0.3 * sum(BUILDS[build].leg)
    assert ground_angle((last[0] - first[0], 0.0, last[2] - first[2]), (-1, 0, 0)) <= 5


@pytest.mark.parametrize("view", [-30, 50])
def test_other_nonzero_views_follow_their_own_heading(view):
    keys = tuple(
        replace(k, intent=replace(k.intent, view=view, look=84 - view))
        for k in MOVES["walk"][:3]
    )
    frames = play(keys, FPS)
    assert check(frames, keys, FPS) == []
    first, last = solve(frames[0])["pelvis"], solve(frames[-1])["pelvis"]
    delta = (last[0] - first[0], 0.0, last[2] - first[2])
    assert abs(delta[0]) > 50 and abs(delta[2]) > 50
    assert ground_angle(delta, ahead_of(view)) <= 5.0


def test_check_catches_wrong_travel_direction():
    keys = MOVES["stroll"]
    frames = [replace(s, depth=replace(s.depth, hip_z=0.0)) for s in played("stroll")]
    found = check(frames, keys)
    assert any("行进方向" in f and "5°" in f for f in found), found[:5]


def test_check_looks_at_the_direction_of_every_step():
    keys = MOVES["stroll"]
    frames = list(played("stroll"))
    start, end = spans(keys)[1][2], spans(keys)[2][1]
    assert start < end
    s = frames[end]
    frames[end] = replace(s, depth=replace(s.depth, hip_z=s.depth.hip_z + 20))
    found = [f for f in check(frames, keys) if "行进方向" in f]
    assert found and found[0].startswith(f"第 {end} 帧")


# Rule 4: all four builds pass check cleanly without relaxing original guards


@pytest.mark.parametrize("name", WALK_MOVES)
@pytest.mark.parametrize("build", BUILDS)
def test_all_builds_pass_check_and_original_foot_and_com_rules(name, build):
    keys = MOVES[name]
    frames = played(name, build)
    assert check(frames, keys, FPS, BUILDS[build]) == []
    row = joints(name, build)
    for (_, _, s0), (key, e0, _) in itertools.pairwise(spans(keys)):
        if not key.step:
            continue
        other = "left" if key.step == "right" else "right"
        way = row[s0 : e0 + 1]
        for k in ("ankle", "heel", "toe"):
            spot = way[0][f"{other}.{k}"]
            assert max(dist(p[f"{other}.{k}"], spot) for p in way) <= 0.5
        high = max(p[f"{key.step}.ankle"][1] for p in way)
        assert high >= BUILDS[build].ankle + 10
        for p in way:
            if key.step not in planted(p):
                assert planted(p) == [other]
                mass = centre(p)
                for axis in (0, 2):
                    ends = sorted(p[f"{other}.{k}"][axis] for k in ("heel", "toe"))
                    assert ends[0] - 1e-6 <= mass[axis] <= ends[1] + 1e-6
