"""Asymmetric limbs, jointed hands and the contact between them."""

from math import cos, dist, hypot, pi, sin

from .pose import Side, between


def add(o, *terms):
    x, y = o
    for k, v in terms:
        x, y = x + k * v[0], y + k * v[1]
    return x, y


def unit(a, b):
    d = hypot(b[0] - a[0], b[1] - a[1]) or 1
    return (b[0] - a[0]) / d, (b[1] - a[1]) / d


def smooth(pts, closed=True, n=6):
    m = len(pts)
    out = []
    for i in range(m if closed else m - 1):
        if closed:
            p, q, r, u = (pts[(i + k) % m] for k in (-1, 0, 1, 2))
        else:
            p, q, r, u = (pts[min(max(i + k, 0), m - 1)] for k in (-1, 0, 1, 2))
        for j in range(n):
            t = j / n
            out.append(
                tuple(
                    q[k]
                    + 0.5
                    * t
                    * (
                        r[k]
                        - p[k]
                        + t
                        * (
                            2 * p[k]
                            - 5 * q[k]
                            + 4 * r[k]
                            - u[k]
                            + t * (3 * (q[k] - r[k]) + u[k] - p[k])
                        )
                    )
                    for k in (0, 1)
                )
            )
    if not closed:
        out.append(pts[-1])
    return out


def forward(side: Side) -> int:
    """Horizontal direction the foot points to: -1 is left, 1 is right."""
    return -1 if side.toe[0] < side.heel[0] else 1


def normals(a, b, front):
    d = unit(a, b)
    return d, (d[1] * front, -d[0] * front)


def limb(a, b, fore, back, front, bow=0.0):
    """Round-ended segment; fore and back list radii from a to b on each side."""
    length = dist(a, b) or 1
    d, n = normals(a, b, front)

    def edge(radii, sign):
        knots = smooth([(i, r) for i, r in enumerate(radii)], False, 4)
        last = len(knots) - 1
        return [
            add(
                a,
                (length * i / last, d),
                (sign * r + bow * length * sin(pi * i / last), n),
            )
            for i, (_, r) in enumerate(knots)
        ]

    def cap(o, r0, r1, sign):
        return [
            add(
                o,
                ((r0 + (r1 - r0) * j / 6) * cos(pi * j / 6) * sign, n),
                ((r0 + r1) / 2 * sin(pi * j / 6) * sign, d),
            )
            for j in range(1, 6)
        ]

    return (
        edge(fore, 1)
        + cap(b, fore[-1], back[-1], 1)
        + edge(back, -1)[::-1]
        + cap(a, back[0], fore[0], -1)
    )


def reach(q, a, b):
    """Distance from q to the segment a-b."""
    span = dist(a, b) ** 2 or 1
    t = ((q[0] - a[0]) * (b[0] - a[0]) + (q[1] - a[1]) * (b[1] - a[1])) / span
    return dist(q, between(a, b, min(1.0, max(0.0, t))))


def grip(side: Side, other: Side) -> float:
    """0 when the hand is clear of the other forearm, 1 when it rests on it."""
    gap = min(
        reach(between(side.wrist, side.hand, t), other.elbow, other.wrist)
        for t in (0.6, 0.8, 1.0)
    )
    return min(1.0, max(0.0, (45 - gap) / 25))


def hand(side: Side, front: int, hold: float = 0.0):
    """Palm, joined fingers and thumb; hold straightens and spreads the fingers."""
    d, n = normals(side.wrist, side.hand, front)

    def loc(t, b):
        past = max(0.0, t - 32)
        return add(
            side.wrist,
            (t, d),
            (b * (1 + 0.15 * hold) + (1 - hold) * past * past / 190, n),
        )

    outline = [
        (-4, -9),
        (12, -12),
        (30, -15),
        (46, -14),
        (57, -11),
        (62, -7),
        (67, -3),
        (68, 2),
        (63, 6),
        (58, 9),
        (46, 11),
        (34, 12),
        (38, 18),
        (44, 23),
        (41, 27),
        (30, 24),
        (18, 17),
        (8, 11),
        (-4, 9),
    ]
    seams = [((35, -8), (56, -7)), ((33, -1), (62, -2)), ((35, 5), (60, 4))]
    return (
        smooth([loc(*q) for q in outline], n=4),
        [[loc(*between(a, b, i / 6)) for i in range(7)] for a, b in seams],
    )


def arm(side: Side, origin, front: int, hold: float = 0.0):
    """Upper arm, forearm and hand outlines, then the finger lines."""
    palm, seams = hand(side, front, hold)
    return [
        limb(
            origin,
            side.elbow,
            [17, 23, 24, 25, 28, 17, 16, 14, 14],
            [17, 24, 26, 27, 28, 18, 16, 15, 15],
            front,
        ),
        limb(side.elbow, side.wrist, [14, 17, 15, 11, 9], [15, 16, 13, 10, 9], front),
        palm,
    ], seams


def leg(side: Side, front: int):
    """Thigh and shin outlines: shin and kneecap in front, calf behind."""
    return [
        limb(side.hip, side.knee, [35, 38, 35, 27, 25], [35, 34, 29, 23, 21], front),
        limb(
            side.knee,
            side.ankle,
            [25, 21, 19, 16, 13, 11, 11],
            [21, 27, 31, 27, 18, 12, 12],
            front,
            -0.015,
        ),
    ]
