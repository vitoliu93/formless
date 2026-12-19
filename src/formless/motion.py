"""Play a movement that is written as a few keyed intents. docs/motion.md is the contract.

Frames count from 0. Frame i shows the time i / fps.
"""

import argparse
import itertools
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from math import (
    acos,
    asin,
    atan2,
    ceil,
    cos,
    degrees,
    dist,
    floor,
    hypot,
    isfinite,
    pi,
    radians,
    sin,
    sqrt,
)
from pathlib import Path

from PIL import Image, ImageDraw

from .builds import BUILDS
from .intent import (
    DENT,
    LABELS,
    SIDES,
    Intent,
    crowd,
    dot,
    faults,
    fits,
    middle,
    minus,
    nod,
    opposite,
    plus,
    stand,
    unit,
)
from .mannequin import FLAT, Build, elbow, heading, solve, spin
from .sound import (
    LEG_BONES,
    OVERLAP,
    SOLE,
    audit,
    centre,
    cross,
    mix,
    over,
    planted,
    reach,
    span,
)
from .stances import Stance
from .steady import pole

NEAR = 0.5
"""How far a key figure or a foot that stays may be off."""
BONE = 0.01
FAST, SUDDEN = 40, 20
"""The most a joint may move in one frame, and the most that move may change."""
CLEARANCE = 10
RAISE = 0.1
"""Height of a foot on its way, as a share of the leg."""
LEAVE, LAND = 0.36, 0.76
"""When a foot leaves the ground and comes down, as a share of the way between keys."""
HALF_SHIFT = 0.13
"""Half of the double-support handoff in seconds between chained steps."""
DOUBLE_LIMIT = 0.4
"""Most seconds both feet may stay down between chained steps."""
HEADING_LIMIT = 5.0
"""Most degrees by which ground travel may differ from facing."""
MIN_PACE = 0.3
"""Lowest share of mean speed allowed for the pelvis between chained steps."""
DIP = 0.012
"""How much shorter the legs get in the middle of a way with a raised foot."""
WAITS = (
    ((0, 1), (0, 1)),
    *(((0, b), (1 - b, 1)) for b in (0.75, 0.6)),
    *(((1 - b, 1), (0, b)) for b in (0.75, 0.6)),
)
"""The part of the time that each arm uses: together, or one arm ahead."""
OUT = Path("output/motion")


@dataclass(frozen=True)
class Key:
    intent: Intent
    at: float
    hold: float = 0
    step: str | None = None


type Points = dict[str, tuple[float, float, float]]


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (10 - 15 * t + 6 * t * t)


def line(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def arc(a, b, t: float):
    """The direction at the share t of the turn from a to b."""
    a, b = unit(a), unit(b)
    angle = acos(max(-1, min(1, dot(a, b))))
    if angle < 1e-6:
        return b if t >= 1 else a
    side = plus(b, a, -dot(a, b))
    if hypot(*side) < 1e-6:
        side = (a[1], -a[0], 0) if hypot(a[0], a[1]) > 0.1 else (1, 0, 0)
    return plus(tuple(cos(angle * t) * c for c in a), unit(side), sin(angle * t))


@lru_cache(maxsize=256)
def stood(intent: Intent, build: Build) -> Stance:
    return stand(intent, build=build)


def ticks(keys: Sequence[Key], fps: int) -> list[tuple[int, int]]:
    """The first and the last frame in which each key figure stands."""
    return [(floor(k.at * fps + 0.5), floor((k.at + k.hold) * fps + 0.5)) for k in keys]


def refuse(keys: Sequence[Key], fps: int):
    """Raise for keys that make no sequence."""
    if not keys:
        raise ValueError("至少需要一个关键姿态")
    if not fps > 0:
        raise ValueError("fps 必须大于 0")
    for i, key in enumerate(keys, 1):
        if not (isfinite(key.at) and key.at >= 0):
            raise ValueError(f"第 {i} 个姿态的 at 不能小于 0")
        if not (isfinite(key.hold) and key.hold >= 0):
            raise ValueError(f"第 {i} 个姿态的 hold 不能小于 0")
        if key.step not in (None, *SIDES):
            raise ValueError(f"第 {i} 个姿态的 step 只能是 left 或 right")
    if keys[0].step:
        raise ValueError("第 1 个姿态之前没有动作，不能带 step")
    for i, (a, b) in enumerate(itertools.pairwise(keys), 2):
        if not b.at > a.at:
            raise ValueError(f"第 {i} 个姿态的 at 没有递增")
        if a.at + a.hold > b.at:
            raise ValueError(f"第 {i - 1} 个姿态的 hold 超过了下一个姿态的 at")
        if a.intent.view != b.intent.view:
            raise ValueError(f"第 {i} 个姿态的 view 与前一个不同")
    for i, (a, b) in enumerate(itertools.pairwise(ticks(keys, fps)), 2):
        if b[0] <= a[1]:
            raise ValueError(f"第 {i} 个姿态与前一个落在同一帧")


def hermite(t: float, m0: float, m1: float) -> float:
    t = max(0.0, min(1.0, t))
    t2 = t * t
    return (m0 + m1 - 2) * t2 * t + (3 - 2 * m0 - m1) * t2 + m0 * t


def facing(view: float) -> tuple[float, float, float]:
    angle = radians(view)
    return -cos(angle), 0.0, sin(angle)


def placed(key: Key, start_x: float, build: Build) -> Stance:
    """Stand the key figure and shift it along its ground heading."""
    stance = stood(key.intent, build)
    share = sum(build.leg) / sum(FLAT.leg)
    travel = share * (key.intent.body.hip_x - start_x)
    turn = radians(key.intent.view)
    dx = start_x + travel * cos(turn) - key.intent.body.hip_x
    dz = -travel * sin(turn)
    if not dx and not dz:
        return stance
    depth = replace(stance.depth, hip_z=stance.depth.hip_z + dz)
    return replace(stance, hip_x=stance.hip_x + dx, depth=depth)


def chains(keys: Sequence[Key]) -> list[bool]:
    """Which interior keys link two steps without a hold."""
    return [
        0 < i < len(keys) - 1
        and keys[i].hold == 0
        and keys[i].step is not None
        and keys[i + 1].step is not None
        for i in range(len(keys))
    ]


def slopes_for(
    keys: Sequence[Key],
    ends: Sequence[Stance],
    times: Sequence[tuple[int, int]],
    fps: int,
) -> list[tuple[float, float]]:
    """Normalized pelvis endpoint slopes for each segment between keys."""
    flow = chains(keys)
    ahead = facing(keys[0].intent.view)
    vel = [0.0] * len(keys)
    i = 0
    while i < len(keys) - 1:
        if not flow[i + 1]:
            i += 1
            continue
        end = i + 1
        while end < len(keys) - 1 and flow[end]:
            end += 1
        n = end - i
        h = [(times[i + j][0] - times[i + j - 1][1]) / fps for j in range(1, n + 1)]
        pos = [
            dot((ends[i + j].hip_x, 0.0, ends[i + j].depth.hip_z), ahead)
            for j in range(n + 1)
        ]
        avg = [(pos[j + 1] - pos[j]) / h[j] for j in range(n)]
        m = n - 1
        lo = [h[j + 1] for j in range(m)]
        mid = [2 * (h[j] + h[j + 1]) for j in range(m)]
        hi = [h[j] for j in range(m)]
        rhs = [3 * (h[j + 1] * avg[j] + h[j] * avg[j + 1]) for j in range(m)]
        for j in range(1, m):
            factor = lo[j] / mid[j - 1]
            mid[j] -= factor * hi[j - 1]
            rhs[j] -= factor * rhs[j - 1]
        solved = [0.0] * m
        solved[m - 1] = rhs[m - 1] / mid[m - 1]
        for j in range(m - 2, -1, -1):
            solved[j] = (rhs[j] - hi[j] * solved[j + 1]) / mid[j]
        for j in range(m):
            vel[i + 1 + j] = solved[j]
        i = end
    out = []
    for j in range(1, len(keys)):
        span_s = (times[j][0] - times[j - 1][1]) / fps
        s0 = dot((ends[j - 1].hip_x, 0.0, ends[j - 1].depth.hip_z), ahead)
        s1 = dot((ends[j].hip_x, 0.0, ends[j].depth.hip_z), ahead)
        avg_v = (s1 - s0) / span_s
        if (flow[j - 1] or flow[j]) and abs(avg_v) > 1e-6:
            m0 = max(0.0, min(2.5, vel[j - 1] / avg_v))
            m1 = max(0.0, min(2.5, vel[j] / avg_v))
            out.append((m0, m1))
        else:
            out.append((0.0, 0.0))
    return out


def same_feet(i: int, a: Points, b: Points, step: str | None):
    """Raise if a foot that may not move has another place in key figure i."""
    for side in SIDES:
        off = max(dist(a[f"{side}.{k}"], b[f"{side}.{k}"]) for k in FOOT)
        if side != step and off > NEAR:
            raise ValueError(
                f"第 {i} 个姿态的{LABELS[side]}脚与前一个相差 {off:.1f}，但 step 没有点名这只脚"
            )


FOOT = ("ankle", "heel", "toe")
ARM = ("shoulder", "elbow", "wrist", "hand")


def arm_bones(points, side):
    return [
        unit(minus(points[f"{side}.{b}"], points[f"{side}.{a}"]))
        for a, b in itertools.pairwise(ARM)
    ]


def hold_on(points, side, hand):
    """The line on the body that a hand keeps to. A point is a line of no length."""
    other, leg = opposite(side), hand.of or side
    ends = {
        "hip": ("pelvis", "waist"),
        "front": ("pelvis",),
        "behind": ("pelvis",),
        "wrist": (f"{other}.wrist",),
        "elbow": (f"{other}.elbow",),
        "upper_arm": (f"{other}.shoulder", f"{other}.elbow"),
        "knee": (f"{leg}.knee",),
        "foot": (f"{leg}.ankle", f"{leg}.toe"),
    }.get(hand.place, ("head",))
    return points[ends[0]], points[ends[-1]]


def axes(stance, side, hand):
    """The frame in which a hand keeps its direction: the head, or the world."""
    if hand.place in ("brow", "temple", "cheek"):
        return nod(stance, side)
    return (1, 0, 0), (0, 1, 0), (0, 0, 1)


def inward(v, frame):
    return tuple(dot(v, a) for a in frame)


def outward(v, frame):
    return tuple(sum(c * a[i] for c, a in zip(v, frame, strict=True)) for i in range(3))


def foot_of(p, a, b):
    """The share of the line from a to b that is nearest to p."""
    along = minus(b, a)
    size = dot(along, along)
    return max(0, min(1, dot(minus(p, a), along) / size)) if size > 1e-9 else 0


@dataclass(frozen=True)
class Route:
    """How an arm leaves the straight way between two keys."""

    upper: tuple[float, float, float] = (0, 0, 0)
    fore: tuple[float, float, float] = (0, 0, 0)
    """Pushes on the bones, as (ahead, to its own side, up)."""

    def length(self):
        return hypot(*self.upper) + hypot(*self.fore)


def routes() -> list[Route]:
    ways = [w for w in itertools.product((0, 1), (0, 1), (-1, 0, 1)) if any(w)]
    sizes = [
        tuple(k * c / hypot(*w) for c in w) for w in ways for k in (0.35, 0.8, 1.4)
    ]
    pairs = itertools.product([(0, 0, 0), *sizes], repeat=2)
    return sorted((Route(*p) for p in pairs), key=Route.length)


ROUTES = routes()


class Way:
    """Everything between two key figures. `at` gives the figure at a share of it."""

    def __init__(
        self,
        first: Key,
        last: Key,
        build: Build,
        ends: tuple[Stance, Stance],
        count: int,
        fps: int,
        flow_in: bool = False,
        flow_out: bool = False,
        slopes: tuple[float, float] = (0.0, 0.0),
    ):
        self.build, self.step = build, last.step
        self.keys = first, last
        self.view = first.intent.view
        self.ends = a, _b = list(ends)
        self.flow_in = bool(self.step and flow_in)
        self.flow_out = bool(self.step and flow_out)
        self.slopes = slopes
        span_s = count / fps
        leave = min(LEAVE, HALF_SHIFT / span_s) if self.flow_in else LEAVE
        land = max(LAND, 1 - HALF_SHIFT / span_s) if self.flow_out else LAND
        if land - leave < 0.2:
            leave, land = LEAVE, LAND
        self.leave, self.land = leave, land
        self.t_up = (floor(leave * count) + 1) / count if count > 1 else leave
        self.t_down = (ceil(land * count) - 1) / count if count > 1 else land
        self.points = [solve(s, build) for s in self.ends]
        self.bones = [{s: arm_bones(p, s) for s in SIDES} for p in self.points]
        self.poles = [{s: unit(pole(p, s)) for s in SIDES} for p in self.points]
        self.legs = [
            {s: dist(p[f"{s}.hip"], p[f"{s}.ankle"]) for s in SIDES}
            for p in self.points
        ]
        hands = [{"left": k.intent.left, "right": k.intent.right} for k in self.keys]
        self.held = {
            s: hands[0][s]
            for s in SIDES
            if hands[0][s].place == hands[1][s].place != "free"
            and (hands[0][s].of or s) == (hands[1][s].of or s)
        }
        self.grips = [
            {s: self.grip(stance, p, s) for s in self.held}
            for stance, p in zip(self.ends, self.points, strict=True)
        ]
        turn = radians(a.depth.turn[0])
        self.ahead = (-sin(turn), 0, cos(turn))
        self.right = (cos(turn), 0, sin(turn))
        if self.step:
            rest = opposite(self.step)
            self.stands = [
                max(
                    0.25,
                    min(
                        0.75,
                        foot_of(
                            (centre(p)[0], 0, centre(p)[2]),
                            p[f"{rest}.heel"],
                            p[f"{rest}.toe"],
                        ),
                    ),
                )
                for p in self.points
            ]

    def grip(self, stance, points, side):
        hand = self.held[side]
        a, b = hold_on(points, side, hand)
        palm = middle(points, side)
        share = foot_of(palm, a, b)
        out = minus(palm, mix(a, b, share))
        frame = axes(stance, side, hand)
        tip = arm_bones(points, side)[2]
        return share, hypot(*out), inward(unit(out), frame), inward(tip, frame)

    def push(self, side, way):
        beside = self.right if side == "right" else tuple(-c for c in self.right)
        ahead, out, up = way
        return plus(
            plus(tuple(ahead * c for c in self.ahead), beside, out), (0, 1, 0), up
        )

    def trunk(self, t):
        a, b = self.ends
        u = ease(t)
        spine, leans = [], []
        for i in range(4):
            ends = []
            for s in self.ends:
                limb, lean = radians(s.spine[i]), radians(s.depth.spine[i])
                ends.append((sin(limb) * cos(lean), cos(limb) * cos(lean), sin(lean)))
            limb, lean = heading((0, 0, 0), arc(*ends, u))
            spine.append(180 - limb if limb >= 0 else -180 - limb)
            leans.append(lean)
        depth = replace(
            a.depth,
            spine=tuple(leans),
            turn=tuple(map(partial(line, t=u), a.depth.turn, b.depth.turn)),
            head=line(a.depth.head, b.depth.head, u),
            tilt=line(a.depth.tilt, b.depth.tilt, u),
        )
        still = None in (a.breeze, b.breeze)
        return replace(
            a if t < 0.5 else b,
            spine=tuple(spine),
            shoulders=line(a.shoulders, b.shoulders, u),
            pitch=line(a.pitch, b.pitch, u),
            breeze=a.breeze if still else line(a.breeze, b.breeze, u),
            depth=depth,
        )

    def pace(self, t: float) -> float:
        if self.flow_in or self.flow_out:
            return hermite(t, *self.slopes)
        return ease(t)

    def weight(self, t: float) -> float:
        if self.flow_in:
            w_in = sin(pi / 2 * min(1.0, t / self.t_up))
        else:
            w_in = ease(t / self.leave)
        if self.flow_out:
            w_out = sin(pi / 2 * min(1.0, (1 - t) / (1 - self.t_down)))
        else:
            w_out = ease((1 - t) / (1 - self.land))
        return min(w_in, w_out)

    def feet(self, t):
        """Each ankle, the turn of each foot, how high it is and how its toe hangs."""
        a, b = self.points
        u, air = ease(t), (t - self.leave) / (self.land - self.leave)
        ankles, turns, lifts, droops = {}, [], [], []
        for i, side in enumerate(SIDES):
            share, lift = u, 0.0
            if side == self.step:
                share = ease(air)
                if 0 < air < 1:
                    lift = RAISE * sum(self.build.leg) * sin(pi * air) ** 2
            x, _, z = mix(a[f"{side}.ankle"], b[f"{side}.ankle"], share)
            ankles[side] = (x, self.build.ankle + lift, z)
            turns.append(
                line(self.ends[0].depth.feet[i], self.ends[1].depth.feet[i], share)
            )
            lifts.append(lift)
            droops.append(degrees(asin(min(0.5, 0.45 * lift / hypot(*self.build.toe)))))
        return ankles, tuple(turns), tuple(lifts), tuple(droops)

    def lower(self, stance, t, x, z):
        """Put the pelvis over (x, z) and solve both legs to the feet."""
        build, u = self.build, ease(t)
        ankles, turns, lifts, droops = self.feet(t)
        bend = 1 - DIP * sin(pi * t) ** 2 if self.step else 1
        # A leg that is quite straight has no knee to solve for.
        most = sum(build.leg) * (1 - 1e-7)
        sizes = {
            s: min(most, line(self.legs[0][s], self.legs[1][s], u) * bend)
            for s in SIDES
        }
        low = radians(stance.depth.turn[0])
        across = (cos(low), 0, sin(low))
        drop = 0.0
        hips = {}

        def rise(side, ankle):
            flat = hypot(hips[side][0] - ankle[0], hips[side][2] - ankle[2])
            return build.ankle + sqrt(max(sizes[side] ** 2 - flat**2, 1))

        for _ in range(40):
            half = sqrt(max(build.pelvis**2 - drop**2, 1)) / 2
            for side, sign in zip(SIDES, (-1, 1), strict=True):
                hips[side] = plus((x, 0, z), across, sign * half)
            if not self.step:
                tall = {s: rise(s, ankles[s]) for s in SIDES}
            else:
                # While its foot is on the way, the hip goes from the height that the
                # old foothold gives to the height that the new foothold gives.
                rest = opposite(self.step)
                tall = {rest: rise(rest, ankles[rest])}
                before, after = (
                    rise(self.step, p[f"{self.step}.ankle"]) for p in self.points
                )
                way = ease((t - self.leave) / (self.land - self.leave))
                tall[self.step] = line(before, after, way)
            new = tall["right"] - tall["left"]
            if abs(new) >= 0.8 * build.pelvis:
                raise ValueError("两侧的髋高低相差太大")
            done, drop = abs(new - drop) < 1e-10, new
            if done:
                break
        angles, leans = [], []
        for side in SIDES:
            hip = (hips[side][0], tall[side], hips[side][2])
            hint = plus(hip, arc(self.poles[0][side], self.poles[1][side], u), 100)
            try:
                knee = elbow(hip, ankles[side], *build.leg, hint)
            except ValueError as error:
                raise ValueError(f"{LABELS[side]}腿够不到落脚的地方") from error
            (a, ta), (b, tb) = heading(hip, knee), heading(knee, ankles[side])
            angles.append((a, b))
            leans.append((ta, tb))
        depth = replace(
            stance.depth,
            legs=tuple(leans),
            feet=turns,
            lift=lifts,
            droop=droops,
            hip_z=z,
        )
        return replace(stance, hip_x=x, legs=tuple(angles), depth=depth)

    def reach(self, stance, t, plan, waits):
        """Move both arms. An arm that keeps its place follows that place."""

        def put(stance, i, bones):
            pairs = [heading((0, 0, 0), b) for b in bones]
            arms, leans = list(stance.arms), list(stance.depth.arms)
            arms[i] = tuple(a for a, _ in pairs)
            leans[i] = tuple(lean for _, lean in pairs)
            depth = replace(stance.depth, arms=tuple(leans))
            return replace(stance, arms=tuple(arms), depth=depth)

        shares = []
        for i, side in enumerate(SIDES):
            start, end = waits[i]
            u = ease((t - start) / (end - start))
            shares.append(u)
            bump = sin(pi * u)
            pushes = (plan[i].upper, plan[i].fore, plan[i].fore)
            bones = [
                unit(plus(arc(a, b, u), self.push(side, way), bump))
                for a, b, way in zip(
                    self.bones[0][side], self.bones[1][side], pushes, strict=True
                )
            ]
            stance = put(stance, i, bones)
        order = sorted(
            self.held,
            key=lambda s: self.held[s].place in ("wrist", "elbow", "upper_arm"),
        )
        for _ in range(8 if len(order) == 2 else 1):
            for side in order:
                i, hand = SIDES.index(side), self.held[side]
                points = solve(stance, self.build)
                u = ease(t)
                old, new = (g[side] for g in self.grips)
                a, b = hold_on(points, side, hand)
                frame = axes(stance, side, hand)
                share = line(old[0], new[0], u)
                out = outward(arc(old[2], new[2], u), frame)
                way = self.push(side, plan[i].fore)
                bump = sin(pi * u)
                out = unit(plus(out, way, bump))
                if 0 < share < 1:
                    along = unit(minus(b, a))
                    out = unit(plus(out, along, -dot(out, along)))
                    share += 0.4 * bump * dot(way, along)
                    share = max(0.02, min(0.98, share))
                # The hand keeps its angle to the surface.
                tip = outward(arc(old[3], new[3], u), frame)
                rise = line(dot(old[2], old[3]), dot(new[2], new[3]), u)
                flat = unit(plus(tip, out, -dot(tip, out)))
                tip = plus(tuple(sqrt(1 - rise * rise) * c for c in flat), out, rise)
                palm = plus(mix(a, b, share), out, line(old[1], new[1], u))
                wrist = plus(palm, tip, -self.build.arm[2] / 2)
                shoulder = points[f"{side}.shoulder"]
                try:
                    joint = elbow(
                        shoulder, wrist, *self.build.arm[:2], points[f"{side}.elbow"]
                    )
                except ValueError as error:
                    raise ValueError(f"{LABELS[side]}手离开了 {hand.place}") from error
                bones = minus(joint, shoulder), minus(wrist, joint), tip
                stance = put(stance, i, [unit(b) for b in bones])
        return stance

    def at(self, t, plan=(Route(), Route()), waits=WAITS[0]) -> Stance:
        u = self.pace(t)
        x = line(self.ends[0].hip_x, self.ends[1].hip_x, u)
        z = line(self.ends[0].depth.hip_z, self.ends[1].depth.hip_z, u)
        body = self.trunk(t)

        def put_at(x, z):
            return self.reach(self.lower(body, t, x, z), t, plan, waits)

        stance = put_at(x, z)
        if not self.step:
            return stance
        # The mass is over the foot that stays for as long as the other one is up.
        weight = self.weight(t)
        points = solve(stance, self.build)
        rest = opposite(self.step)
        heel, toe = points[f"{rest}.heel"], points[f"{rest}.toe"]
        if self.flow_in or self.flow_out:
            now_mass = centre(points)
            share = max(
                0.02, min(0.98, foot_of((now_mass[0], 0, now_mass[2]), heel, toe))
            )
        else:
            share = line(
                *self.stands, ease((t - self.leave) / (self.land - self.leave))
            )
        goal = mix(heel, toe, share)
        goal = mix(centre(points), goal, weight)
        for _ in range(40):
            now = centre(solve(stance, self.build))
            dx, dz = goal[0] - now[0], goal[2] - now[2]
            if hypot(dx, dz) < 1e-7:
                break
            x, z = x + 1.1 * dx, z + 1.1 * dz
            stance = put_at(x, z)
        return stance

    def arm_faults(self, stance, points, side):
        found = faults(points, side, self.build, wide=True)
        found += crowd(points, side, False, self.build)
        found += sunk(points, side)
        if side in self.held and not holds(
            stance, points, side, self.held[side], self.view, self.build
        ):
            found.append(f"{LABELS[side]}手离开了 {self.held[side].place}")
        return found

    def fill(self, count: int) -> list[Stance]:
        """The figures inside the way, with the arms led around the body."""
        times = [i / count for i in range(1, count)]
        if not times:
            return []
        most = min(FAST * count, SUDDEN * (count / 2 + 1) ** 2)
        if any(dist(p, self.points[1][k]) > most for k, p in self.points[0].items()):
            # No way is slow enough. The check names the joint and the frame.
            return [self.at(t) for t in times]
        tries = times[:: max(1, count // 14)]

        def look(plan, waits, times, judge, stop):
            """How many times show a fault. Stop when it is no better than `stop`."""
            bad = 0
            for t in times:
                try:
                    stance = self.at(t, plan, waits)
                except ValueError:
                    bad += 1
                else:
                    bad += bool(judge(stance, solve(stance, self.build)))
                if bad >= stop:
                    break
            return bad

        def smooth(plan, judge):
            """Does this plan hold in every frame, without a jump?"""
            frames = [self.at(t, plan) for t in times]
            row = [solve(s, self.build) for s in frames]
            ends = self.points[0], *row, self.points[1]
            return not (any(map(judge, frames, row)) or jumps(ends))

        choice = []
        for i, side in enumerate(SIDES):
            judge = partial(self.arm_faults, side=side)
            good, best = [], (len(tries) + 1, Route())
            for route in ROUTES:
                plan = (route, Route()) if i == 0 else (Route(), route)
                bad = look(plan, WAITS[0], tries, judge, best[0])
                if bad < best[0]:
                    best = bad, route
                if bad == 0:
                    best = 1, route
                    if not smooth(plan, judge):
                        continue
                    good.append(route)
                    if len(good) == 8 or not route.length():
                        break
            choice.append(good or [best[1]])

        def clean(stance, points):
            return audit(points, self.build) + cross(points, self.build)

        pairs = sorted(
            itertools.product(*choice), key=lambda p: p[0].length() + p[1].length()
        )
        best = len(tries) + 1, pairs[0], WAITS[0]
        for plan, waits in itertools.product(pairs, WAITS):
            bad = look(plan, waits, tries, clean, best[0])
            if bad < best[0]:
                best = bad, plan, waits
            if bad == 0:
                frames = [self.at(t, plan, waits) for t in times]
                row = [solve(s, self.build) for s in frames]
                row = [self.points[0], *row, self.points[1]]
                arms = [
                    f
                    for s, p in zip(frames, row[1:-1], strict=True)
                    for side in SIDES
                    for f in self.arm_faults(s, p, side)
                ]
                if not (arms or jumps(row) or any(clean(None, p) for p in row)):
                    return frames
                best = 1, plan, waits
                # Look at every figure from now on.
                tries = times
        return [self.at(t, *best[1:]) for t in times]


def sunk(points, side) -> list[str]:
    names = {"elbow": "肘", "wrist": "腕", "hand": "手"}
    return [
        f"{LABELS[side]}{label}低于地面"
        for k, label in names.items()
        if points[f"{side}.{k}"][1] < 0
    ]


def holds(stance, points, side, hand, view, build) -> bool:
    """Is the hand where its place says? The table is for a figure that faces -X."""
    body = spin(stance, view, build)
    return fits(body, solve(body, build), side, hand, build)


def jumps(row: Sequence[Points]) -> list[tuple[int, str]]:
    """Joints that move too far in one frame or change their speed too much."""
    found = []
    for i in range(1, len(row)):
        for k, p in row[i].items():
            if (far := dist(p, row[i - 1][k])) > FAST:
                found.append((i, f"{k} 一帧移动 {far:.1f}"))
            if i + 1 < len(row):
                ahead, back = minus(row[i + 1][k], p), minus(p, row[i - 1][k])
                if (change := dist(ahead, back)) > SUDDEN:
                    found.append((i, f"{k} 速度变化 {change:.1f}"))
    return found


LINKS = (
    *itertools.pairwise(("pelvis", "waist", "chest", "neck", "head")),
    ("left.shoulder", "right.shoulder"),
    ("left.hip", "right.hip"),
    *(
        (f"{side}.{a}", f"{side}.{b}")
        for side in SIDES
        for a, b in (
            *itertools.pairwise(ARM),
            ("hip", "knee"),
            ("knee", "ankle"),
            ("ankle", "heel"),
            ("ankle", "toe"),
            ("heel", "toe"),
        )
    ),
)


def dent(points, side):
    """The distance from the centre of the head to the upper arm."""
    return reach(points["head"], points[f"{side}.shoulder"], points[f"{side}.elbow"])


def tangled(points, build) -> list[str]:
    """Where a leg on its way passes through the other leg."""
    return [
        f"左{n}穿过右{m}"
        for (n, a, b, r), (m, c, d, s) in itertools.product(LEG_BONES, repeat=2)
        if span(
            *(points[f"left.{k}"] for k in (a, b)),
            *(points[f"right.{k}"] for k in (c, d)),
        )
        < OVERLAP * (r + s) * build.limb
    ]


def gait(
    row: Sequence[Points],
    keys: Sequence[Key],
    times: Sequence[tuple[int, int]],
    fps: int,
) -> list[tuple[int, str]]:
    """What is wrong with the way the figure walks on over the ground."""
    found = []
    ahead = facing(keys[0].intent.view)
    for a, b in itertools.pairwise(range(len(keys))):
        gone = keys[a].intent.body.hip_x - keys[b].intent.body.hip_x
        if not keys[b].step or abs(gone) <= NEAR:
            continue
        way = minus(row[times[b][0]]["pelvis"], row[times[a][1]]["pelvis"])
        along = dot(way, ahead) * (1 if gone > 0 else -1)
        across = way[0] * ahead[2] - way[2] * ahead[0]
        off = abs(degrees(atan2(across, along)))
        if off > HEADING_LIMIT:
            what = f"行进方向与朝向相差 {off:.1f}°，超过 {HEADING_LIMIT:g}°"
            found.append((times[b][0], what))
    flow = chains(keys)
    place = [dot(p["pelvis"], ahead) for p in row]
    for i in range(1, len(keys) - 1):
        if not flow[i]:
            continue
        first, last = i - 1, i + 1
        while flow[first]:
            first -= 1
        while flow[last]:
            last += 1
        start, end = times[first][1], times[last][0]
        mean = (place[end] - place[start]) * fps / (end - start)
        one, two = keys[i].step, keys[i + 1].step
        ups = [
            [
                f
                for f in range(times[k - 1][1], times[k][0] + 1)
                if keys[k].step not in planted(row[f])
            ]
            for k in (i, i + 1)
        ]
        if not all(ups):
            continue
        middles = [(up[0] + up[-1]) // 2 for up in ups]
        if abs(mean) * (end - start) / fps > NEAR:
            for f in range(*middles):
                share = (place[f + 1] - place[f]) * fps / mean
                if share < MIN_PACE:
                    what = f"相邻两步之间骨盆速度只有平均速度的 {share:.2f}，低于三成"
                    found.append((f, what))
        if one == two:
            continue
        land, leave = ups[0][-1] + 1, ups[1][0]
        wait = (leave - land) / fps
        if wait > DOUBLE_LIMIT + 1e-9:
            what = f"换脚时双脚同时着地 {wait:.2f} 秒，超过 {DOUBLE_LIMIT:g} 秒"
            found.append((leave, what))
        move = minus(centre(row[land]), centre(row[land - 1]))
        toward = minus(row[land][f"{one}.ankle"], row[land][f"{two}.ankle"])
        side = plus(toward, ahead, -dot(toward, ahead))
        # The body goes ahead all the time. The shift to the side shows the new foot.
        ground = (move[0], 0, move[2])
        if dot(ground, side if hypot(*side) > 1e-6 else toward) <= 0:
            found.append((land, f"{LABELS[one]}脚落地时重心尚未向它移动"))
    return found


def check(
    frames: Sequence[Stance], keys: Sequence[Key], fps: int = 30, build: Build = FLAT
) -> list[str]:
    """Return what is wrong with a whole movement. An empty list means nothing."""
    refuse(keys, fps)
    start_x = keys[0].intent.body.hip_x
    times = ticks(keys, fps)
    if len(frames) != times[-1][1] + 1:
        return [f"共 {len(frames)} 帧，应为 {times[-1][1] + 1} 帧"]
    row = [solve(s, build) for s in frames]
    ideal = [solve(placed(k, start_x, build), build) for k in keys]
    found: list[tuple[int, str]] = jumps(row)
    skull = hypot(*build.temple) - DENT
    room = {s: min(skull, *(dent(p, s) for p in ideal)) - 1e-6 for s in SIDES}
    for i, points in enumerate(row):
        found += [(i, f) for f in audit(points, build) + cross(points, build)]
        for side in SIDES:
            found += [(i, f) for f in sunk(points, side)]
            if dent(points, side) < room[side]:
                found.append((i, f"{LABELS[side]}上臂穿过头"))
        for a, b in LINKS:
            off = abs(dist(points[a], points[b]) - dist(row[0][a], row[0][b]))
            if off > BONE:
                found.append((i, f"{a} 到 {b} 的长度变了 {off:.2f}"))
        if len(planted(points)) < 2:
            found += [(i, f) for f in tangled(points, build)]

    def still(start, end, names, most, what):
        for i in range(start, end + 1):
            off = max(dist(row[i][k], row[start][k]) for k in names)
            if off > most:
                found.append((i, f"{what}动了 {off:.1f}"))

    still(0, times[0][0], row[0], SOLE, "开始之前关节")
    for n, ((start, end), points) in enumerate(zip(times, ideal, strict=True), 1):
        off, name = max((dist(row[start][k], p), k) for k, p in points.items())
        if off > NEAR:
            found.append((start, f"{name} 与第 {n} 个姿态相差 {off:.1f}"))
        still(start, end, points, SOLE, "保持期间关节")
    for n, (a, b) in enumerate(itertools.pairwise(range(len(keys))), 2):
        same_feet(n, ideal[a], ideal[b], keys[b].step)
        start, end = times[a][1], times[b][0]
        for side in SIDES:
            feet = [f"{side}.{k}" for k in FOOT]
            if side != keys[b].step:
                still(start, end, feet, NEAR, f"{LABELS[side]}脚")
            old, new = (getattr(keys[k].intent, side) for k in (a, b))
            if old.place != new.place or old.place == "free":
                continue
            for i in range(start, end + 1):
                places = {h.of or side: h for h in (old, new)}.values()
                if not any(
                    holds(frames[i], row[i], side, h, keys[a].intent.view, build)
                    for h in places
                ):
                    found.append((i, f"{LABELS[side]}手离开了 {old.place}"))
        if not (foot := keys[b].step):
            continue
        tops = [(row[i][f"{foot}.ankle"][1], i) for i in range(start, end + 1)]
        if max(tops)[0] < build.ankle + CLEARANCE:
            up = max(tops)[0] - build.ankle
            found.append((max(tops)[1], f"{LABELS[foot]}脚只抬高 {up:.1f}"))
        for i in range(start, end + 1):
            if foot not in planted(row[i]) and over(row[i], opposite(foot)) < -SOLE:
                found.append((i, f"{LABELS[foot]}脚离地时重心不在另一只脚上"))
    found += gait(row, keys, times, fps)
    return [f"第 {i} 帧：{what}" for i, what in sorted(dict.fromkeys(found))]


def play(keys: Sequence[Key], fps: int = 30, build: Build = FLAT) -> list[Stance]:
    """Every frame of the movement, in the same place as the figures of `stand`."""
    refuse(keys, fps)
    start_x = keys[0].intent.body.hip_x
    ends = []
    for i, key in enumerate(keys, 1):
        try:
            ends.append(placed(key, start_x, build))
        except ValueError as error:
            raise ValueError(f"第 {i} 个姿态：{error}") from error
    for i, (a, b) in enumerate(itertools.pairwise(ends), 2):
        same_feet(i, solve(a, build), solve(b, build), keys[i - 1].step)
    times = ticks(keys, fps)
    flow = chains(keys)
    slopes = slopes_for(keys, ends, times, fps)
    frames = [ends[0]] * times[0][0]
    for i, stance in enumerate(ends):
        if i:
            first, last = times[i - 1][1], times[i][0]
            try:
                way = Way(
                    keys[i - 1],
                    keys[i],
                    build,
                    (ends[i - 1], stance),
                    last - first,
                    fps,
                    flow[i - 1],
                    flow[i],
                    slopes[i - 1],
                )
                frames += way.fill(last - first)
            except ValueError as error:
                raise ValueError(f"第 {first} 至 {last} 帧：{error}") from error
        frames += [stance] * (times[i][1] - times[i][0] + 1)
    if found := check(frames, keys, fps, build):
        more = f"（共 {len(found)} 处）" if len(found) > 1 else ""
        raise ValueError(found[0] + more)
    return frames


def pencil(stance: Stance, build: Build) -> Image.Image:
    from .figure import figure
    from .mypaint import render
    from .standing import checked_pose

    # Sort every frame by depth, so that no frame changes to another way of drawing.
    _, recording = figure(checked_pose(stance, build), stance, build=build, sort=True)
    im = render(recording)
    return im.resize((im.width // 4, im.height // 4), Image.Resampling.LANCZOS)


def axis(row: Sequence[Points]) -> tuple[float, float]:
    """The middle of the ground that the whole movement covers, (x, z)."""
    spots = [(p[0], p[2]) for points in row for p in points.values()]
    x, z = ((min(v) + max(v)) / 2 for v in zip(*spots, strict=True))
    return x, z


def moved(stance: Stance, first: Stance, build: Build):
    """One frame for the five cameras, in the place that the first frame sets.

    The fine rig puts each pelvis over the origin. Here the ground must stay.
    """
    from .bridge import MM, Fine, facing, row, sticks

    points, start = solve(stance, build), solve(first, build)
    own, fixed = facing(points), facing(start)
    off = minus(points["pelvis"], start["pelvis"])

    def carry(q):
        v = plus((0, 0, 0), own[0], q[0])
        v = plus(plus(v, own[1], q[2]), off, MM)
        return dot(v, fixed[0]), q[1], dot(v, fixed[1])

    _, joints, how = row("", stance, build)
    joints = Fine({k: carry(p) for k, p in joints.items()}, joints.inferred)
    shells = {
        k: (lambda q, f=f: carry(f(q))) for k, f in how.items() if k != "skeleton"
    }
    return joints, {"skeleton": partial(sticks, joints), **shells}


def five(stance: Stance, first: Stance, build: Build, cams) -> Image.Image:
    from .views import BG, VIEWS, H, W, render

    _, how = moved(stance, first, build)
    page = Image.new("RGB", (W * len(cams) // 2, H // 2 + 30), BG)
    for i, ((name, yaw, pitch), cam) in enumerate(zip(VIEWS, cams, strict=True)):
        im = render(cam, scale=1, touching=False, **how)
        page.paste(
            im.resize((W // 2, H // 2), Image.Resampling.LANCZOS), (i * W // 2, 30)
        )
        caption(page, (i * W // 2 + W // 4, 16), f"{name}  {abs(pitch or yaw)}°", 16)
    return page


def caption(page, spot, text, size, ink="#e4edf0"):
    from .lift_movie import font

    ImageDraw.Draw(page).text(spot, text, ink, font=font(size), anchor="mm")


def animate(images, path: Path, fps: int):
    """Save a GIF. Its delays are whole hundredths, so they share out the rounding."""
    ends = [round(100 * (i + 1) / fps) for i in range(len(images))]
    waits = [10 * (b - a) for a, b in itertools.pairwise([0, *ends])]
    shared = {id(im): im for im in images}
    small = {k: im.quantize(64, dither=Image.Dither.NONE) for k, im in shared.items()}
    first, *rest = (small[id(im)] for im in images)
    first.save(path, save_all=True, append_images=rest, duration=waits, loop=0)


def contact_sheet(images, fps: int) -> Image.Image:
    """Eight frames at equal distances, each with its number and its time."""
    picks = [round(i * (len(images) - 1) / 7) for i in range(8)]
    w, h = images[0].size
    page = Image.new("RGB", (4 * w, 2 * (h + 40)), "#faf8f2")
    for n, i in enumerate(picks):
        x, y = n % 4 * w, n // 4 * (h + 40)
        page.paste(images[i], (x, y))
        caption(
            page,
            (x + w // 2, y + h + 18),
            f"第 {i} 帧  {i / fps:.2f} 秒",
            22,
            "#25232b",
        )
    return page


def main(argv=None):
    from .bridge import cameras
    from .lens import shot
    from .moves import MOVES

    parser = argparse.ArgumentParser(description="Draw a movement frame by frame.")
    parser.add_argument("name", choices=MOVES)
    parser.add_argument("--build", choices=BUILDS, default="standard")
    parser.add_argument("--yaw", type=float)
    args = parser.parse_args(argv)
    build, fps = BUILDS[args.build], 30
    try:
        frames = play(MOVES[args.name], fps, build)
    except ValueError as error:
        parser.error(f"{args.name}（{args.build}）：{error}")
    name = args.name if args.build == "standard" else f"{args.name}-{args.build}"
    unique = list({id(s): s for s in frames}.values())
    row = [solve(s, build) for s in unique]
    if args.yaw is None:
        turned = unique
    else:
        name += f"-yaw{args.yaw:g}"
        try:
            about = axis(row)
            turned = [shot(s, args.yaw, build, about=about) for s in unique]
        except ValueError as error:
            parser.error(str(error))
    joints = dict(zip(map(id, unique), row, strict=True))
    OUT.mkdir(parents=True, exist_ok=True)
    data = {
        "fps": fps,
        "build": args.build,
        "frames": [joints[id(s)] for s in frames],
    }
    (OUT / f"{name}-frames.json").write_text(json.dumps(data))
    cams = cameras([moved(s, frames[0], build)[0] for s in unique])
    with ProcessPoolExecutor() as pool:
        drawn = pool.map(partial(pencil, build=build), turned)
        seen = pool.map(partial(five, first=frames[0], build=build, cams=cams), unique)
        pencils, views = (
            dict(zip(map(id, unique), images, strict=True)) for images in (drawn, seen)
        )
    drawn = [pencils[id(s)] for s in frames]
    animate(drawn, OUT / f"{name}.gif", fps)
    contact_sheet(drawn, fps).save(OUT / f"{name}.png")
    animate([views[id(s)] for s in frames], OUT / f"{name}-views.gif", fps)
    for end in (".gif", ".png", "-views.gif", "-frames.json"):
        print(OUT / f"{name}{end}")


if __name__ == "__main__":
    main()
