"""Arrange a figure in space from data: a body, and a place for each hand.

The figure is arranged facing -X, its `right` side toward +Z, and then turned
toward the viewer. docs/intent.md is the contract.
"""

import itertools
from dataclasses import dataclass, replace
from math import cos, dist, hypot, pi, radians, sin, sqrt

from .hands import ARM, SKIN, clear, near, retreat, tuck
from .mannequin import FLAT, Build, Depth, aim, heading, lay, solve, spin
from .sound import audit, bend, cross, mix, reach
from .stances import Stance
from .steady import shift, steady

SIDES = ("left", "right")
NECK = 90
TILT = 35
SPREAD = -30, 150
SWAY = 0.5
"""How far the pelvis may move sideways, in widths of the pelvis."""
BEND = 30
DENT = 4
"""How deep an arm may press into the head."""
LABELS = {"left": "左", "right": "右"}
LEANING = ("wrist", "elbow", "upper_arm")
LEGWARD = ("knee", "foot")
PLACES = (
    *("free", "front", "behind", "brow", "temple", "cheek", "cup", "hip"),
    *LEANING,
    *LEGWARD,
)
GRIP = ARM + SKIN
JAW = 76
"""From the centre of the head down to the end of the jaw, on a head of size 1."""
SLACK = 25
"""Wrists that bend less than this are equally good. Then the elbow decides."""
PROP = 50
"""The same for a wrist that holds the jaw up: it bends back."""
FOLD = 30
"""The angle between the upper arm and the forearm of hands that cup the chin."""
ROUNDS = 4
"""How often the hands and the balance may take turns."""


type Lean = float | tuple[float, float, float]


@dataclass(frozen=True)
class Hand:
    place: str = "free"
    of: str | None = None


@dataclass(frozen=True)
class Intent:
    body: Stance
    left: Hand = Hand()
    right: Hand = Hand()
    look: float = 55
    view: float = 35
    twist: float = 12
    spread: tuple[Lean, Lean] = (0, 0)
    tilt: float = 0
    sway: float = 0
    bend: float = 0


def plus(p, d, k=1.0):
    return tuple(a + k * b for a, b in zip(p, d, strict=True))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def unit(v):
    return tuple(c / hypot(*v) for c in v)


def minus(a, b):
    return plus(a, b, -1)


def across(v, axis):
    """The part of v that is square to the axis, at length one."""
    return unit(plus(v, axis, -dot(v, axis)))


def ring(a, b, count=12):
    """Directions square to the bone from a to b."""
    axis = unit(minus(b, a))
    u = across((1, 0, 0) if abs(axis[0]) < 0.7 else (0, 0, 1), axis)
    v = (
        axis[1] * u[2] - axis[2] * u[1],
        axis[2] * u[0] - axis[0] * u[2],
        axis[0] * u[1] - axis[1] * u[0],
    )
    for k in range(count):
        t = 2 * pi * k / count
        yield plus(tuple(cos(t) * c for c in u), v, sin(t))


def outward(side):
    return 1 if side == "right" else -1


def opposite(side):
    return "left" if side == "right" else "right"


def middle(points, side):
    return mix(points[f"{side}.wrist"], points[f"{side}.hand"], 0.5)


def level(stance, side):
    """Where the face points, and the side of a head that is upright."""
    h = radians(stance.depth.head)
    s = outward(side)
    return (-sin(h), 0, cos(h)), (s * cos(h), 0, s * sin(h))


def roll(stance, v, tilt):
    """Turn v about the nose, so that the crown goes to the `right` side."""
    if not tilt:
        return v
    face, _ = level(stance, "right")
    c, s = cos(radians(stance.pitch)), sin(radians(stance.pitch))
    x, y, z = nose = plus((0, s, 0), face, c)
    turn = (v[1] * z - v[2] * y, v[2] * x - v[0] * z, v[0] * y - v[1] * x)
    c, s = cos(radians(tilt)), sin(radians(tilt))
    return plus(plus(tuple(c * a for a in v), turn, s), nose, dot(v, nose) * (1 - c))


def ways(stance, side):
    """Where the face points, this side of the head, and its crown."""
    axes = *level(stance, side), (0, 1, 0)
    return tuple(roll(stance, v, stance.depth.tilt) for v in axes)


def nod(stance, side):
    """The face, this side and the underside of a head that is lifted by its pitch."""
    face, beside, up = ways(stance, side)
    c, s = cos(radians(stance.pitch)), sin(radians(stance.pitch))
    nose = plus(tuple(s * a for a in up), face, c)
    return nose, beside, plus(tuple(-c * a for a in up), face, s)


def lean(stance, tilt):
    """Tilt the bone from the neck to the head. Nothing else moves."""
    a = radians(stance.spine[3])
    limb, out = heading((0, 0, 0), roll(stance, (sin(a), cos(a), 0), tilt))
    depth = replace(stance.depth, spine=(*stance.depth.spine[:3], out), tilt=tilt)
    return replace(stance, spine=(*stance.spine[:3], 180 - limb), depth=depth)


def curve(stance, bend):
    """Bend the waist, chest and neck to the `right` side, each more than the last.

    The line of the shoulders turns with the chest.
    """
    leans = (bend / 3, 2 * bend / 3, bend)
    depth = replace(stance.depth, spine=(*leans, stance.depth.spine[3]))
    return replace(stance, shoulders=stance.shoulders + leans[1], depth=depth)


def sway(stance, dz, build):
    """Move the pelvis to the `right` side over feet that stay.

    The pelvis sinks as little as it must for both legs to reach.
    """
    for sink in range(0, round(build.pelvis), 2):
        try:
            moved = shift(stance, 0, dz, build, dy=-sink)
        except ValueError:
            continue
        if not any("反折" in f for f in audit(solve(moved, build), build)):
            return moved
    raise ValueError(f"骨盆侧移 {dz:g} 时腿够不到脚")


def spread(intent):
    """The depth angles of both arms, each bone toward its own side."""
    rows = []
    for side, given in zip(SIDES, intent.spread, strict=True):
        leans = given if isinstance(given, tuple) else (given,) * 3
        low, high = SPREAD
        if len(leans) != 3 or not all(low <= a <= high for a in leans):
            raise ValueError(
                f"{LABELS[side]}手臂的 spread 需要一个或三个 {low} 至 {high} 之间的数"
            )
        place = getattr(intent, side).place
        if place != "free" and any(leans):
            raise ValueError(f"{LABELS[side]}手 {place} 不用 spread")
        rows.append(tuple(outward(side) * a for a in leans))
    return tuple(rows)


def trunk(points, p):
    """Distance from p to the line of the spine."""
    spine = [points[k] for k in ("pelvis", "waist", "chest")]
    return min(reach(p, a, b) for a, b in itertools.pairwise(spine))


def fits(stance, points, side, hand, build):
    """Is the palm where its place says it is, and the arm above the ground?"""
    if min(points[f"{side}.{k}"][1] for k in ("elbow", "wrist", "hand")) < 0:
        return False
    palm = middle(points, side)
    pelvis, head = points["pelvis"], points["head"]
    other, leg = opposite(side), hand.of or side
    face, beside, _ = ways(stance, side)
    out, k = minus(palm, head), build.limb
    touches = abs(dist(palm, head) - hypot(*build.temple) - SKIN * k) <= k
    match hand.place:
        case "free":
            return True
        case "front" | "behind":
            ahead = palm[0] < pelvis[0]
            level = abs(palm[1] - pelvis[1]) <= 80 * k
            return level and ahead == (hand.place == "front")
        case "brow":
            return touches and out[1] > 0 and dot(out, face) > 0
        case "temple":
            return touches and dot(out, beside) > 0
        case "cheek":
            face, beside, below = nod(stance, side)
            return (
                45 * build.head <= dot(out, below) <= 85 * build.head
                and dot(out, face) > 0
                and dot(out, beside) > 0
                and points[f"{side}.elbow"][1] < points[f"{side}.shoulder"][1]
            )
        case "cup":
            face, beside, below = nod(stance, side)
            shoulder, elbow, wrist, tip = (
                points[f"{side}.{j}"] for j in ("shoulder", "elbow", "wrist", "hand")
            )
            aside = unit(minus(shoulder, points[f"{other}.shoulder"]))
            end = minus(tip, head)
            jaw, wide = JAW * build.head, build.temple[0]
            return (
                0.6 * jaw <= dot(end, below) <= 1.15 * jaw
                and dot(end, face) > 0
                and -0.3 * wide <= dot(end, beside) <= wide
                and dot(out, below) > dot(end, below)
                and unit(minus(tip, wrist))[1] > 0.3
                and unit(minus(elbow, shoulder))[1] <= -0.2
                and dot(minus(elbow, shoulder), aside) > 0
                and dot(minus(wrist, elbow), aside) < 0
                and bend(shoulder, elbow, wrist) >= 120
            )
        case "hip":
            return (
                abs(trunk(points, palm) - build.trunk - SKIN * k) <= 2 * k
                and pelvis[1] <= palm[1] <= points["waist"][1]
                and trunk(points, points[f"{side}.elbow"])
                > trunk(points, points[f"{side}.wrist"])
            )
        case "wrist" | "elbow":
            return 22 * k <= dist(palm, points[f"{other}.{hand.place}"]) <= 30 * k
        case "upper_arm":
            bone = points[f"{other}.shoulder"], points[f"{other}.elbow"]
            return 20 * k <= reach(palm, *bone) <= 24 * k
        case "knee":
            return 20 * k <= dist(palm, points[f"{leg}.knee"]) <= 32 * k
        case "foot":
            bone = points[f"{leg}.ankle"], points[f"{leg}.toe"]
            return 14 * k <= reach(palm, *bone) <= 30 * k


def spots(stance, points, side, hand, build):
    """Points where the palm may lie, each with the way out of the surface."""
    s, other, leg = outward(side), opposite(side), hand.of or side
    pelvis, waist = points["pelvis"], points["waist"]
    skin, grip, hold = (a * build.limb for a in (SKIN, GRIP, ARM + 2))
    match hand.place:
        case "front" | "behind":
            x = -1 if hand.place == "front" else 1
            for lift, y, z in itertools.product(
                (0, 20, 40), (-60, -30, 0, 30, 60), (12, 30, 50)
            ):
                away = x * (build.trunk + skin + lift)
                yield plus(pelvis, (away, y, s * z)), (x, 0, 0)
        case "brow" | "temple":
            face, beside, top = ways(stance, side)
            ahead, aside, up = {
                "brow": ((0.7, 0.85), (0.1, 0.3, 0.5), (0.3, 0.45, 0.6)),
                "temple": ((0.1, 0.3, 0.5), (0.8,), (0.05, 0.2, 0.35)),
            }[hand.place]
            for f, c, u in itertools.product(ahead, aside, up):
                n = unit(plus(plus(tuple(u * a for a in top), face, f), beside, c))
                yield plus(points["head"], n, hypot(*build.temple) + skin), n
        case "cheek":
            face, beside, below = nod(stance, side)
            wide, jaw = build.temple[0], JAW * build.head
            for low, turn in itertools.product((0.6, 0.7, 0.8, 0.9), (20, 40, 60, 80)):
                a, flat = radians(turn), sqrt(1 - low * low)
                side_on = plus(tuple(cos(a) * c for c in face), beside, sin(a))
                on = plus(tuple(jaw * low * c for c in below), side_on, wide * flat)
                n = unit(
                    plus(tuple(low / jaw * c for c in below), side_on, flat / wide)
                )
                yield plus(plus(points["head"], on), n, skin), n
        case "cup":
            face, beside, below = nod(stance, side)
            wide, jaw = build.temple[0], JAW * build.head
            for low, aside, ahead in itertools.product(
                (1.2, 1.3, 1.4), (0.1, 0.3, 0.5, 0.7), (1.1, 1.4, 1.7)
            ):
                on = plus(tuple(jaw * low * c for c in below), beside, wide * aside)
                on = plus(on, face, wide * ahead)
                yield plus(points["head"], on), unit(on)
        case "hip":
            axis = unit(minus(waist, pelvis))
            for t, a in itertools.product((0.3, 0.5, 0.7, 0.9), range(-60, 61, 20)):
                n = across((sin(radians(a)), 0, s * cos(radians(a))), axis)
                yield plus(mix(pelvis, waist, t), n, build.trunk + skin), n
        case "wrist" | "elbow":
            names = ("shoulder", "elbow", "wrist", "hand")
            k = names.index(hand.place)
            joint = points[f"{other}.{hand.place}"]
            for end in (names[k - 1], names[k + 1]):
                for n in ring(joint, points[f"{other}.{end}"]):
                    yield plus(joint, n, grip), n
        case "upper_arm":
            bone = points[f"{other}.shoulder"], points[f"{other}.elbow"]
            for t in (0.45, 0.6, 0.75, 0.9):
                for n in ring(*bone):
                    yield plus(mix(*bone, t), n, hold), n
        case "knee":
            hip, knee, ankle, toe = (
                points[f"{leg}.{k}"] for k in ("hip", "knee", "ankle", "toe")
            )
            ahead = across(minus(toe, ankle), (0, 1, 0))
            for n in (*ring(hip, knee), *ring(knee, ankle)):
                if dot(n, ahead) > -0.1:
                    yield plus(knee, n, grip), n
        case "foot":
            bone = points[f"{leg}.ankle"], points[f"{leg}.toe"]
            for t in (0.2, 0.4, 0.6, 0.8):
                for n in ring(*bone):
                    yield plus(mix(*bone, t), n, hold), n


def crowd(points, side, met, build):
    """Where one arm passes through a leg, or through the other arm if it is set."""
    return [
        f
        for f in cross(points, build)
        if (f.startswith(LABELS[side]) if f.endswith("腿") else met)
    ]


def faults(points, side, build, wide=False):
    """What the space check says against one arm. A wide arm also clears the head."""
    bone = points[f"{side}.shoulder"], points[f"{side}.elbow"]
    inside = hypot(*build.temple) - reach(points["head"], *bone)
    return [f"{LABELS[side]}上臂穿过头"] * (wide and inside > DENT) + [
        f
        for f in audit(points, build)
        if f.startswith(LABELS[side]) and ("穿过" in f or "肘" in f or "腕" in f)
    ]


def sound(stance, side, hand, build, met, wide=False):
    points = solve(stance, build)
    return (
        fits(stance, points, side, hand, build)
        and not faults(points, side, build, wide)
        and not crowd(points, side, met, build)
    )


def strain(points, side):
    """How awkward the elbow is: raised, crossed inward or pulled far back."""
    shoulder = points[f"{side}.shoulder"]
    upper = unit(minus(points[f"{side}.elbow"], shoulder))
    out = dot(upper, unit(minus(shoulder, points[f"{opposite(side)}.shoulder"])))
    return upper[1] - 0.5 * out + 3 * max(0, -out) + 3 * max(0, upper[0] - 0.6)


def cost(points, side, hand):
    """How awkward the arm is. The lowest cost wins."""
    elbow, wrist, tip = (points[f"{side}.{k}"] for k in ("elbow", "wrist", "hand"))
    turn = bend(elbow, wrist, tip)
    if hand.place == "cup":
        shoulder = points[f"{side}.shoulder"]
        angle = 180 - bend(shoulder, elbow, wrist)
        upper = unit(minus(elbow, shoulder))
        return abs(angle - FOLD) / 10 + max(turn, PROP) / 40 + 2 * upper[1]
    if hand.place != "cheek":
        return max(turn, SLACK) / 40 + strain(points, side)
    rise = unit(minus(wrist, elbow))[1]
    above = (middle(points, side)[1] - points["head"][1]) / 10
    return max(turn, PROP) / 40 + strain(points, side) - 3 * rise + above


def rest(stance, side, palm, normal, push, build):
    return retreat(
        lambda p: lay(stance, side, p, normal, build, push), stance, side, palm, build
    )


def free(stance, side, step, build, wide=False):
    """Move the hand along `step` until the arm no longer passes through the body."""
    return clear(
        stance,
        side,
        step,
        tuple(3 * d for d in step),
        lambda points: any("穿过" in f for f in faults(points, side, build, wide)),
        build,
    )


def known(stance, side, hand, back, build):
    """The arrangement to try first. It starts from the arm that the body gives."""
    s, points = outward(side), solve(stance, build)
    match hand.place:
        case "front" | "behind":
            x = -1 if hand.place == "front" else 1
            a, b, _ = points[f"{side}.hand"]
            push = (-20 if x < 0 else 30, 0, 60 * s)
            stance = near(stance, side, (a, b, 12 * s), push, build)
            return free(stance, side, (6 * x, 0, 0), build)
        case "brow":
            face, beside, up = ways(stance, side)
            out = plus(plus(tuple(0.36 * a for a in up), face, 0.8), beside, 0.48)
            out = tuple((hypot(*build.temple) + SKIN * build.limb) * c for c in out)
            spot = plus(points["head"], out)
            return rest(stance, side, spot, out, (-40, 0, 40 * s), build)
        case "wrist":
            k = build.limb
            out = (k * (GRIP if back else -GRIP), 0, 14 * k * s)
            spot = plus(points[f"{opposite(side)}.wrist"], out)
            push = (30 if back else -20, 0, 60 * s)
            stance = rest(stance, side, spot, out, push, build)
            return free(stance, side, (4 if back else -6, 0, 3 * s), build)
    raise ValueError("没有现成的摆法")


def search(stance, side, hand, build, met):
    """Try every spot with every direction of the elbow.

    Keep the arm with the lowest cost.
    """
    i, s = SIDES.index(side), outward(side)
    arms, leans = list(stance.arms), list(stance.depth.arms)
    arms[i], leans[i] = (0, -10, -10), (0, 0, 0)
    stance = replace(
        stance, arms=tuple(arms), depth=replace(stance.depth, arms=tuple(leans))
    )
    points = solve(stance, build)
    ways_out = (0, -200, 200), (0, 200), (0, 200)
    if hand.place == "cheek":
        ways_out = ((0, -200, 200),) * 3
    if hand.place == "cup":
        ways_out = (-200, -100, 0), (-200, -100, 0), (-100, 0, 100, 200, 300)
    pushes = [(x, y, s * z) for x, y, z in itertools.product(*ways_out)]
    best = None
    for (palm, normal), push in itertools.product(
        spots(stance, points, side, hand, build), pushes
    ):
        try:
            tried = lay(stance, side, palm, normal, build, push)
        except ValueError:
            continue
        found = solve(tried, build)
        score = cost(found, side, hand)
        if (best is None or score < best[0]) and sound(tried, side, hand, build, met):
            best = score, tried
    if best is None:
        raise ValueError("够不到，或者会穿过身体")
    return best[1]


def place(stance, side, hand, back, build, met):
    if hand.place == "free":
        s, depth = outward(side), stance.depth
        wide = any(depth.arms[SIDES.index(side)]) or depth.tilt != 0
        for step in ((-6, 0, 3 * s), (0, 0, 6 * s), (6, 0, 3 * s)):
            try:
                tried = free(stance, side, step, build, wide)
            except ValueError:
                continue
            for _ in range(20):
                points = solve(tried, build)
                if not crowd(points, side, met, build):
                    break
                x, y, z = points[f"{side}.hand"]
                goal = (x, y, z + 6 * s)
                for _ in range(12):
                    try:
                        tried = aim(tried, side, goal, build, (0, 0, 18 * s))
                        break
                    except ValueError:
                        goal = mix(goal, points[f"{side}.shoulder"], 0.03)
                else:
                    break
            if sound(tried, side, hand, build, met, wide):
                return tried
        raise ValueError("手臂无法移出身体或腿，或者会伸进地面")
    try:
        tried = known(stance, side, hand, back, build)
    except ValueError:
        return search(stance, side, hand, build, met)
    if sound(tried, side, hand, build, met):
        return tried
    return search(stance, side, hand, build, met)


def clasp(stance, build):
    """Fold both arms: set the upper arms, then turn the forearms only."""
    hanging = ((0, -10, -10),) * 2
    for arms, ahead, down in itertools.product(
        (stance.arms, hanging), (0, 20, 40), (0, 40, 80)
    ):
        tried = replace(stance, arms=arms)
        points = solve(tried, build)
        try:
            for side, t, lift, push in (
                ("right", 0.75, GRIP * build.limb, (-80, -20, 30)),
                ("left", 0.7, 2 * GRIP * build.limb, (-120, -20, -30)),
            ):
                other = opposite(side)
                hold = mix(points[f"{other}.shoulder"], points[f"{other}.elbow"], t)
                spot = plus(hold, (-lift - ahead, -down, 10 * outward(side)))
                tried = rest(tried, side, spot, (-1, 0, 0), push, build)
            tried = tuck(tuck(tried, "right", build=build), "left", build=build)
        except ValueError:
            continue
        if all(sound(tried, side, Hand("upper_arm"), build, True) for side in SIDES):
            return tried
    raise ValueError("左手和右手摆不到 upper_arm：两臂抱不起来")


def settle(stance, hands, build):
    """Put both hands where they belong on a body that already has its depth."""
    both = f"左手 {hands['left'].place}、右手 {hands['right'].place}"
    leaning = [side for side in SIDES if hands[side].place in LEANING]
    if [h.place for h in hands.values()] == ["upper_arm"] * 2:
        stance = clasp(stance, build)
    else:
        order = sorted(SIDES, key=leaning.__contains__)
        for met, side in enumerate(order):
            back = hands[opposite(side)].place == "behind"
            try:
                stance = place(stance, side, hands[side], back, build, bool(met))
            except ValueError as error:
                raise ValueError(
                    f"{LABELS[side]}手摆不到 {hands[side].place}：{error}"
                ) from error
    points = solve(stance, build)
    if found := audit(points, build) + cross(points, build):
        raise ValueError(f"{both} 时这个身体摆不成：{'、'.join(found)}")
    return stance


def arrange(intent: Intent, build: Build = FLAT) -> Stance:
    """The figure in its own frame: front is -X, the `right` side is +Z."""
    if intent.body.depth is not None:
        raise ValueError("body 不能带 depth：深度由意图决定")
    hands = {"left": intent.left, "right": intent.right}
    for side, hand in hands.items():
        if hand.place not in PLACES:
            raise ValueError(f"{LABELS[side]}手的位置未知：{hand.place}")
        if hand.of not in (None, *SIDES):
            raise ValueError(
                f"{LABELS[side]}手 {hand.place} 的 of 只能是 left 或 right"
            )
        if hand.of and hand.place not in LEGWARD:
            raise ValueError(f"{LABELS[side]}手 {hand.place} 不用 of")
    if abs(intent.look + intent.view + intent.twist - 90) > NECK:
        raise ValueError(f"头相对肩的转动超过 {NECK}°")
    if not abs(intent.tilt) <= TILT:
        raise ValueError(f"头歪的角度 tilt 不能超过 {TILT}°")
    if not abs(intent.sway) <= SWAY * build.pelvis:
        raise ValueError(f"骨盆侧移 sway 不能超过 {SWAY * build.pelvis:g}")
    if not abs(intent.bend) <= BEND:
        raise ValueError(f"脊柱侧弯 bend 不能超过 {BEND}°")
    turn, head = (90, 90 - intent.twist), intent.look + intent.view
    depth = Depth(arms=spread(intent), turn=turn, head=head)
    stance = replace(intent.body, depth=depth)
    if intent.bend:
        stance = curve(stance, intent.bend)
    if intent.sway:
        stance = sway(stance, intent.sway, build)
    if intent.tilt:
        stance = lean(stance, intent.tilt)
    wanted = [hand.place for hand in hands.values()]
    if all(p in LEANING for p in wanted) and wanted != ["upper_arm"] * 2:
        raise ValueError(f"左手 {wanted[0]} 和右手 {wanted[1]} 互相依赖，排不出先后")
    return settle(stance, hands, build)


def pose(intent: Intent, build: Build = FLAT) -> Stance:
    """The arranged figure, turned toward the viewer."""
    return spin(arrange(intent, build), -intent.view, build)


def stand(intent: Intent, least: float = 15.0, build: Build = FLAT) -> Stance:
    """The figure ready to draw: posed, then moved over its feet until it is steady.

    The move can take a hand off a leg. Then both hands are put back on the moved body.
    """
    hands = {"left": intent.left, "right": intent.right}

    def astray(body):
        points = solve(body, build)
        return [
            side
            for side, hand in hands.items()
            if not fits(body, points, side, hand, build)
        ]

    stance = steady(pose(intent, build), least, build)
    body = spin(stance, intent.view, build)
    for _ in range(ROUNDS):
        if not astray(body):
            break
        arms = replace(body.depth, arms=spread(intent))
        body = replace(body, arms=intent.body.arms, depth=arms)
        try:
            body = settle(body, hands, build)
        except ValueError as error:
            raise ValueError(f"站稳之后{error}") from error
        stance = steady(spin(body, -intent.view, build), least, build)
        body = spin(stance, intent.view, build)
    if off := astray(body):
        names = "、".join(f"{LABELS[side]}手摆不到 {hands[side].place}" for side in off)
        raise ValueError(f"站稳之后{names}")
    points = solve(stance, build)
    if found := audit(points, build) + cross(points, build):
        raise ValueError(f"站稳之后摆不成：{'、'.join(found)}")
    return stance
