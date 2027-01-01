"""EV6 HUD patch v59, mode 3 in R: the camera rises from behind our car until it looks straight down, what belongs to driving fades out and what
parking needs fades in: the way our rear takes, how near something is behind it, blind spots, the gear and the steering wheel. Back again when R
is left. Drawn by ev6_mode3_draw.py. v60, in D (Near): while the car warns of something close before us the camera rises part of the way and the same line
is drawn on the road before our car; everything else stays.

What is around us is the car's own warning (its CAN, read by ev6_ha_bridge.py on the comma): steps, no distances. A zone that nobody tells of,
and one where the car finds nothing, have no line at all: "nothing there" is never claimed.
"""
from __future__ import annotations

import math

import numpy as np

import ev6_mode3 as M

AFTER_S, TAKES_S = 0.25, 0.8       # so long in R before it begins (from P to D the lever passes through it); how long the camera takes
ROW, SCALE = 270.0, 50.0           # from above: where our rear bumper is on the panel, px of a metre
STEER_RATIO, WHEELBASE_M, AXLE_M, HALF_M = 16.0, 2.90, 0.90, 0.95      # as the reversing screen of v15
GUIDE_M, MARKS = 3.4, ((1.0, M.DANGER), (2.0, M.AMBER), (3.0, M.GREEN))
GUIDE, FLOOR, BESIDE = (96, 165, 250), (46, 62, 92), (255, 138, 0)
RED, ORANGE, GREEN = (255, 69, 58), (255, 159, 10), (122, 205, 84)
# the EV6's manual: green from 120 cm (in the middle only), orange from 60 cm, red from 30 cm. Here the middle of each step
STAGE_M = {1: 0.90, 2: 0.45, 3: 0.22}
PAINT = ((0.0, RED), (0.30, RED), (0.36, ORANGE), (0.58, ORANGE), (0.70, GREEN), (9.0, GREEN))
FRONT_PX = 9.0, 42.0                                         # as the next two, before our car, where there is less room
FAR_M, NEAR_PX, FAR_PX, POWER = 1.6, 20.0, 128.0, 0.75       # where a line comes from; how far behind the bumper 0 m and FAR_M are drawn
# v60: how steep the camera gets in D, where our bumper is then and how large things are; the line has more room there than in R
NEAR_E, NEAR_ROW, NEAR_SCALE, NEAR_LINE_PX = 0.62, 430.0, 62.0, (20.0, 128.0)
NEAR_AFTER_S, NEAR_STAYS_S, NEAR_TAKES_S, NEAR_KPH = 0.6, 2.0, 0.9, 15.0    # something passing is no reason; the car tells of it below 10 km/h
GEARS_CY, GEARS_PX, WHEEL = 292.0, 74.0, (1650.0, 232.0, 74.0)


def told() -> tuple | None:
    """The steps of the car's warning: left, middle, right behind us, then the same before us. 0 nothing .. 3 nearest, None: not known"""
    import cluster_renderer as cr
    ask = getattr(cr, "EV6_AROUND", None)
    if ask is None:
        return None
    front, rear = ask()
    return tuple(v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3 else None
                 for end in (rear, front) for v in (end if isinstance(end, (list, tuple)) and len(end) == 3 else (None,) * 3))


class Above(M.Eye):
    """Between the camera from behind (e 0) and the one from above (e 1); both look at our rear bumper."""

    def __init__(self, ln, pitch, yaw, bumper, e, row=ROW, px=SCALE) -> None:
        off = (pitch - M.TILT) * (1.0 - e)
        pitch = pitch + (math.radians(89.9) - pitch) * e
        scale = math.exp(math.log(M.BUMPER_SCALE * math.exp(-ln)) * (1.0 - e) + math.log(px) * e)
        yaw, bumper = yaw * (1.0 - e), bumper + (row - bumper) * e
        away, tilt = M.FOCAL / scale / math.cos(off), pitch - off
        ct, st, cy, sy = math.cos(tilt), math.sin(tilt), math.cos(yaw), math.sin(yaw)
        self.place = np.array([-away * math.cos(pitch) * sy, M.REAR_M - away * math.cos(pitch) * cy, away * math.sin(pitch)])
        self.axis, self.rise, self.across = np.array([sy * ct, cy * ct, -st]), np.array([sy * st, cy * st, ct]), np.array([cy, -sy, 0.0])
        self.row = bumper - M.FOCAL * math.tan(off)
        self.start = -float(self.axis @ self.place)
        lift = (self.row - M.H - 12.0) / M.FOCAL
        reach = self.place[2] / max(1e-3, -(self.axis[2] + lift * self.rise[2]))
        self.near = float(np.clip(self.place[1] + reach * (self.axis[1] + lift * self.rise[1]) - 1.0, M.NEAR_M, M.REAR_M))
        if self.axis[1] > 0.25:
            self.rows = (1.0 / np.linspace(1.0 / self.deep(self.near), 1.0 / self.deep(M.FAR_M), 56) - self.start) / self.axis[1]
        else:
            self.rows = np.linspace(self.near, 30.0, 56)


class Lines:
    """Of each zone: how far its line is, how much of it is there."""

    def __init__(self, zones: int) -> None:
        self.k, self.since, self.last = 0.0, None, None
        self.metres, self.seen = np.full(zones, FAR_M), np.zeros(zones)

    def step(self, now: float) -> float:
        dt, self.last = 0.0 if self.last is None else min(0.3, max(0.0, now - self.last)), now
        return dt

    def follow(self, stages: tuple | None, dt: float) -> None:
        for i, stage in enumerate(stages if stages is not None else (None,) * len(self.seen)):
            if stage:
                if self.seen[i] <= 0.0:
                    self.metres[i] = FAR_M
                self.metres[i] += (STAGE_M[stage] - self.metres[i]) * (1.0 - math.exp(-dt / 0.10))
            self.seen[i] = min(1.0, max(0.0, self.seen[i] + (dt if stage else -dt) / 0.25))


class Anim(Lines):
    def __init__(self) -> None:
        super().__init__(6)                # as told()
        self.steer = None

    def update(self, back: bool, stages: tuple | None, steer, now: float) -> None:
        dt = self.step(now)
        self.since = None if not back else now if self.since is None else self.since
        on = self.since is not None and now - self.since >= AFTER_S
        self.k = float(np.clip(self.k + (dt if on else -dt) / TAKES_S, 0.0, 1.0))
        self.follow(stages if on else None, dt)
        steer = float(steer) if isinstance(steer, (int, float)) and math.isfinite(steer) else 0.0
        self.steer = steer if self.steer is None else self.steer + (steer - self.steer) * (1.0 - math.exp(-dt / 0.08))

    @property
    def e(self) -> float:
        return float(M.smooth(self.k))

    @property
    def leaves(self) -> float:
        """how much of the driving screen is still there"""
        return 1.0 - float(M.smooth(self.k / 0.5))

    @property
    def comes(self) -> float:
        return float(M.smooth((self.k - 0.45) / 0.55))

    @property
    def marks(self) -> float:
        """the metres on the ground make room for the car's own warning"""
        return self.comes * (1.0 - float(self.seen[:3].max()))


class Near(Lines):
    """v60, in D: up once the car has warned for a moment, down again when it has not for a while."""

    def __init__(self) -> None:
        super().__init__(3)                # left, middle, right before us
        self.up, self.warned = False, -math.inf

    def update(self, drives: bool, stages: tuple | None, now: float) -> None:
        dt = self.step(now)
        stages = stages[3:] if drives and stages is not None else None
        if stages is not None and any(stages):
            self.since, self.warned = now if self.since is None else self.since, now
        elif now - self.warned > 0.3:      # between two steps it may say nothing for a moment
            self.since = None
        self.up = drives and (self.up and now - self.warned < NEAR_STAYS_S or self.since is not None and now - self.since >= NEAR_AFTER_S)
        self.k = float(np.clip(self.k + (dt if self.up else -dt) / NEAR_TAKES_S, 0.0, 1.0))
        self.follow(stages if self.k > 0.0 else None, dt)

    @property
    def e(self) -> float:
        return NEAR_E * float(M.smooth(self.k))


def camera(eye, back: Anim, near: Near):
    """Where it is between the three places: behind our car, risen part of the way in D, straight above in R"""
    if back.k <= 0.0 and near.k <= 0.0:
        return eye
    share = back.e / max(1e-6, back.e + near.e)
    return Above(*eye.stands, 1.0 - (1.0 - back.e) * (1.0 - near.e), NEAR_ROW + (ROW - NEAR_ROW) * share, NEAR_SCALE + (SCALE - NEAR_SCALE) * share)


def way_back(steer_deg: float, length: float = GUIDE_M, steps: int = 28):
    """The middle of the rear bumper's way when the wheel stays as it is: [(right, ahead, heading)], from the rear axle on, as v15's"""
    curve = math.tan(math.radians(max(-720.0, min(720.0, steer_deg)) / STEER_RATIO)) / WHEELBASE_M
    x, y, h, out, step = 0.0, M.REAR_M + AXLE_M, 0.0, [], (length + AXLE_M) / steps / 4
    for i in range(steps * 4 + 1):
        if i % 4 == 0:
            out.append((x, y, h))
        x, y, h = x - math.sin(h) * step, y - math.cos(h) * step, h + curve * step
    return np.array(out)


def on_way(way, far: float) -> list:
    """(right, ahead, heading) so many metres behind the bumper"""
    return [float(np.interp(far + AXLE_M, np.arange(len(way)) * (GUIDE_M + AXLE_M) / (len(way) - 1), v)) for v in way.T]


def glow(eye, right, ahead, wide, long, rgb, alpha, power=1.0):
    """A soft light on the road, brightest in its middle."""
    turns, out = np.linspace(0.0, 2 * math.pi, 49), np.linspace(0.0, 1.0, 12)
    points = eye.project(right + wide * np.outer(out, np.cos(turns)), ahead + long * np.outer(out, np.sin(turns)))
    return points, M.rgba(rgb, alpha * np.repeat(((1.0 - M.smooth(out)) ** power)[:, None], 49, axis=1))


def guides(eye, steer: float, alpha: float, marks: float) -> list:
    way = way_back(steer)
    x, y, h = way.T
    beside = lambda off: (x + np.cos(h) * off, y - np.sin(h) * off)  # noqa: E731
    half = HALF_M * M.CAR_SCALE
    gone = np.hypot(x - x[0], y - y[0])
    fade = np.clip((gone - AXLE_M * 0.9) / 0.15, 0.0, 1.0) * (1.0 - M.smooth((gone - 1.2) / (GUIDE_M + AXLE_M - 1.2)) * (1.0 - 0.55 * marks))
    out = [(np.stack([eye.project(*beside(s)) for s in (-half, half)], axis=1), M.rgba(GUIDE, alpha * 0.16 * np.repeat(fade[:, None], 2, axis=1)))]
    for side in (-half, half):
        edges = [eye.project(*beside(side + v)) for v in (-0.045, -0.025, 0.025, 0.045)]
        out.append((np.stack(edges, axis=1), M.rgba(GUIDE, alpha * 0.95 * fade[:, None] * np.array([0.0, 1.0, 1.0, 0.0])[None])))
    for far, rgb in MARKS if marks > 0.0 else ():
        x, y, h = on_way(way, far)
        across = np.linspace(-half, half, 9)
        rows = [eye.project(x + math.cos(h) * across - math.sin(h) * v, y - math.sin(h) * across - math.cos(h) * v) for v in (-0.05, -0.025, 0.025, 0.05)]
        out.append((np.stack(rows), M.rgba(rgb, alpha * marks * np.repeat(np.array([0.0, 1.0, 1.0, 0.0])[:, None], 9, axis=1))))
    return out


def paint(metres):
    at, rgb = zip(*PAINT)
    return np.stack([np.interp(metres, at, [c[i] for c in rgb]) for i in range(3)], axis=-1)


def wave(metres, seen, alpha: float, front: bool = False, room: tuple | None = None) -> list:
    """One line around our rear or our front, only where something is: the nearer that is the closer it lies to the bumper, in the colour of its step. In px:
    near the bumper the same distance takes more room than further away."""
    shown = seen > 0.0
    if alpha <= 0.0 or not shown.any():
        return []
    n = len(metres)
    # a zone that is not there has no distance of its own: the line ends there at its neighbour's
    metres = np.interp(np.arange(n), np.flatnonzero(shown), metres[shown])
    at = np.linspace(-0.62, n - 0.38, 90)
    left = np.clip(np.floor(at).astype(int), 0, n - 2)
    part = M.smooth(np.clip((np.clip(at, 0, n - 1) - left - 0.18) / 0.64, 0.0, 1.0))

    def between(values):
        line = values[left] + (values[left + 1] - values[left]) * part
        for _ in range(2):
            line = np.convolve(np.pad(line, 4, mode="edge"), np.ones(9) / 9, mode="valid")
        return line
    far, there = between(metres), between(M.smooth(seen))
    nearest, furthest = room or (FRONT_PX if front else (NEAR_PX, FAR_PX))
    px = nearest + (furthest - nearest) * np.clip(far / FAR_M, 0.0, 1.0) ** POWER
    turn = np.radians(np.interp(at, (at[0], at[-1]), (172.0, 8.0)))
    # from a flat curve just behind the bumper to a round one that also goes round the corners
    way = -1.0 if front else 1.0
    cx, cy, rx, ry = M.CENTER_X, (ROW - (M.NOSE_M - M.REAR_M) * SCALE if front else ROW) - way * 30.0, 52.0 + px * 0.98, way * (30.0 + px)
    points = np.stack([cx + rx * np.cos(turn), cy + ry * np.sin(turn)], axis=1)
    step = np.gradient(points, axis=0)
    across = np.stack([-step[:, 1], step[:, 0]], axis=1) / np.hypot(step[:, 0], step[:, 1])[:, None]
    if across[len(across) // 2, 1] * way < 0:
        across = -across
    strength = there * M.smooth(np.minimum(at - at[0], at[-1] - at) / 0.5)
    rgb = paint(far)

    def band(offs, shares):
        colors = np.empty((len(points), len(offs), 4))
        colors[..., :3] = rgb[:, None]
        colors[..., 3] = 255.0 * alpha * strength[:, None] * np.array(shares)[None]
        return np.stack([points + across * v for v in offs], axis=1), colors
    return [band((0.0, 10.0, 24.0, 44.0), (0.42, 0.22, 0.07, 0.0)), band((-4.2, -3.0, 3.0, 4.2), (0.0, 1.0, 1.0, 0.0))]


def before(eye, near: Near) -> list:
    """v60: the line before our car, on the road: the one from above, seen from where the camera is"""
    lines = wave(near.metres, near.seen, float(M.smooth(near.k / 0.5)), True, NEAR_LINE_PX)
    return [(eye.project((points[..., 0] - M.CENTER_X) / SCALE, M.REAR_M - (points[..., 1] - ROW) / SCALE), colors) for points, colors in lines]


def ground(eye, anim: Anim, left: bool, right: bool) -> list:
    """On the road, from the bottom to the top"""
    out = [glow(eye, side * 1.9, M.REAR_M + 0.9, 1.5, 2.6, BESIDE, 0.75 * anim.comes, 0.8) for lit, side in ((left, -1), (right, 1)) if lit]
    if anim.comes > 0.0:
        out += guides(eye, anim.steer, anim.comes, anim.marks / anim.comes)
        out += wave(anim.metres[:3], anim.seen[:3], anim.comes) + wave(anim.metres[3:], anim.seen[3:], anim.comes, front=True)
    return out
