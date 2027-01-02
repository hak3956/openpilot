"""EV6 HUD patch v27: the "mode 3" driving layout - what to show and where, without raylib (see ev6_mode3_draw.py).

Adapted from HUD layout 3 of https://github.com/leehyuk1108/carrotpilot (branch WIP-FR: cluster_layout3.py, cluster_road.py,
cluster_lanes.py; v36: cluster_ffsd_camera.py, cluster_ffsd_draw.py), MIT License, Copyright (c) 2018, Comma.ai, Inc. and the openpilot / carrotpilot contributors:
  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
  files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
  modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
  Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice
  shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY
  OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
  PURPOSE AND NONINFRINGEMENT.
Only measurements, colours and the sign table are taken over; that layout's pictures (turn icons, symbols, cars) are not.

Everything here is worked out from ClusterUiState, so a Jetson that receives the comma's services shows the same screen.
What only the comma knows (battery %, weather) comes in as Extras: without it those two places stay empty.
"""
from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

W, H = 1920.0, 480.0

BG = (6, 9, 15)
WHITE = (255, 255, 255)
MUTED = (148, 158, 172)
GREEN = (48, 209, 88)
OFF = (118, 122, 130)
TRACK = (38, 44, 54)
ACCENT = (78, 168, 232)
OVERSPEED = (255, 92, 108)
DANGER = (239, 68, 68)
AMBER = (255, 176, 32)
SIGN_RING = (225, 29, 72)
INFO_RING = (37, 99, 235)
CAUTION_FILL = (250, 204, 21)
INK = (17, 24, 39)

LEFT_X, LEFT_W, LEFT_CX = 90.0, 360.0, 270.0
SPEED_CY, SET_CY, BAR_Y, TICK_CY, GAP_Y = 175.0, 284.0, 327.0, 346.0, 372.0
SIGN_CX, SIGN_R = 562.0, 61.0
TURN_X, TURN_RIGHT = 1470.0, 1830.0
GAUGE_MAX_KPH = 200.0


# --- signs ------------------------------------------------------------------------------------------------------------
class Sign(NamedTuple):
    style: str               # "limit", "enforce" (red ring), "info" (blue ring), "caution" (yellow triangle)
    distance_m: int | None
    limit: int | None = None  # as shown (km/h or mph)
    label: str = ""
    icon: str = ""           # "camera", "signal", "bump", "!" or ""
    caption: str = ""


LIMIT_SIGNS = {
    0: "신호·과속", 1: "과속단속", 2: "구간단속 시작", 3: "구간단속 끝", 4: "구간단속 중", 7: "이동식 단속",
    8: "박스형 단속", 75: "후면 단속", 76: "후면 신호·과속",
}
_ACCIDENT = ("caution", "사고다발", "!", "")
SIGNS = {   # TMAP's sdiType: (style, label, icon, caption); a kind that is not here has no sign
    5: ("enforce", "꼬리물기", "camera", ""), 6: ("enforce", "", "signal", "신호단속"),
    9: ("enforce", "BUS", "camera", "버스전용차로"), 10: ("enforce", "가변차로", "camera", ""),
    11: ("enforce", "갓길", "camera", "갓길단속"), 12: ("enforce", "끼어들기", "camera", ""),
    13: ("info", "교통수집", "camera", ""), 14: ("info", "", "camera", "방범 CCTV"),
    15: ("enforce", "과적", "camera", "과적단속"), 16: ("enforce", "적재불량", "camera", ""),
    17: ("enforce", "P", "", "주차단속"), 18: ("caution", "일방통행", "!", ""),
    19: ("caution", "철길", "!", "철길건널목"), 20: ("caution", "어린이", "!", "어린이보호구역"),
    22: ("caution", "", "bump", "과속방지턱"), 24: ("info", "터널", "", ""), 25: ("info", "휴게소", "", ""),
    26: ("info", "톨게이트", "", ""), 27: ("caution", "안개", "!", "안개주의"), 28: ("caution", "유해물질", "!", ""),
    29: _ACCIDENT, 30: ("caution", "급커브", "!", ""), 31: ("caution", "급커브", "!", ""), 32: ("caution", "급경사", "!", ""),
    33: ("caution", "야생동물", "!", ""), **dict.fromkeys((34, 35, 36), ("caution", "시야불량", "!", "")),
    37: ("caution", "신호위반", "!", "신호위반다발"), 38: ("caution", "과속다발", "!", ""), 39: ("caution", "교통혼잡", "!", ""),
    40: ("caution", "차로선택", "!", "방향별 차로"), 41: ("caution", "무단횡단", "!", ""),
    **dict.fromkeys((42, 43, 44, 45, 46, 47, 59, 60, 61, 84), _ACCIDENT),
    48: ("caution", "낙석", "!", "낙석주의"), 49: ("caution", "결빙", "!", "결빙주의"), 63: ("info", "졸음쉼터", "", ""),
    64: ("enforce", "노후경유", "camera", "노후경유차 단속"), 65: ("enforce", "터널차로", "camera", "터널 차로변경"),
    **dict.fromkeys((66, 68, 70), ("caution", "교통약자", "!", "보호구역")), 77: ("caution", "홍수주의", "!", ""),
    78: ("caution", "댐방류", "!", "댐 방류 주의"), 79: ("caution", "보행자", "!", "보행자 주의"),
    81: ("caution", "홍수", "!", "홍수 심각"), 82: ("caution", "산사태", "!", "산사태 위험"), 83: ("caution", "침수주의", "!", ""),
}


def shown_speed(kph, metric: bool = True) -> int | None:
    if kph is None or not math.isfinite(kph):
        return None
    return int(math.floor(max(0.0, kph if metric else kph / 1.609344) + 0.5))


def sign_ahead(state, metric: bool = True) -> Sign | None:
    speed = getattr(state.navi_live, "speed", None)
    if speed is None:
        return None
    if speed.section_active and speed.section_speed_limit_kph:
        average = shown_speed(speed.section_average_kph, metric)
        left = speed.section_remaining_distance_m
        return Sign("limit", int(left) if left else None, shown_speed(speed.section_speed_limit_kph, metric),
                    caption=f"구간 평균 {average}" if average else "구간단속 중")
    kind, distance = speed.sdi_type, speed.sdi_distance_m
    if kind is None or kind < 0 or not distance or distance <= 0:
        return None
    if kind in LIMIT_SIGNS:
        limit = shown_speed(speed.sdi_speed_limit_kph, metric)
        if not limit:
            return Sign("enforce", int(distance), icon="camera", caption=LIMIT_SIGNS[kind])
        return Sign("limit", int(distance), limit, caption=LIMIT_SIGNS[kind])
    spec = SIGNS.get(kind)
    return None if spec is None else Sign(spec[0], int(distance), None, spec[1], spec[2], spec[3])


def overspeed(state, sign: Sign | None, metric: bool = True) -> bool:
    speed = shown_speed(ego_kph(state), metric)
    return sign is not None and sign.limit is not None and speed > sign.limit


STOP_LAMP = [-math.inf, False]       # v50: when the car said last whether its stop lights are on, and whether; jetson/ev6_jetson_hud.py


def stop_lights(state) -> bool:
    """Also when it slows down by its motors alone: the car says so itself. If it does not, by how it slows down."""
    if time.monotonic() - STOP_LAMP[0] < 1.0:
        return STOP_LAMP[1]
    return bool(state.brake > 0.02 or state.accel_mps2 < -0.9 or (state.speed_kph < 1.0 and state.cruise_display_state == "engaged"))


def ego_kph(state) -> float:
    kph = state.speed_kph if state.display_speed_kph is None else state.display_speed_kph
    return kph if math.isfinite(kph) else 0.0


# --- texts ------------------------------------------------------------------------------------------------------------
def distance_text(metres: float, metric: bool = True) -> tuple[str, str]:
    metres = max(0.0, float(metres))
    if not metric:
        miles = metres / 1609.344
        return (f"{miles:.1f}", "mi") if miles >= 0.1 else (str(int(metres * 0.328084 + 0.5) * 10), "ft")
    tens = int(metres / 10.0 + 0.5) * 10
    return (f"{metres / 1000.0:.1f}", "km") if tens >= 1000 else (str(tens), "m")


def minutes_text(seconds: float) -> str:
    minutes = max(0, int(seconds / 60.0 + 0.5))
    return f"{minutes}분" if minutes < 60 else f"{minutes // 60}시간 {minutes % 60}분"


def seconds_of_day() -> float | None:
    """Of the local time. None while the clock is not set. On a Jetson, which has none, the comma's (jetson/ev6_jetson_hud.py)."""
    at = time.localtime()
    return at.tm_hour * 3600.0 + at.tm_min * 60.0 + at.tm_sec if at.tm_year >= 2025 else None


clock = seconds_of_day


def clock_text(later: float = 0.0, now: float | None = None) -> str:
    now = clock() if now is None else now
    if now is None:
        return ""
    minutes = int((now + max(0.0, later)) / 60.0) % 1440
    return f"{minutes // 60 % 12 or 12}:{minutes % 60:02d}"


TURN_LABELS = {
    11: "직진", 12: "좌회전", 13: "우회전", 14: "유턴", 15: "P턴", 16: "좌회전", 17: "왼쪽 방향", 18: "오른쪽 방향", 19: "우회전",
    **dict.fromkeys((6, 43, 73, 74, 117, 101, 104, 111, 114, 123, 124), "오른쪽 방향"),
    **dict.fromkeys((7, 44, 75, 76, 118, 102, 105, 112, 115), "왼쪽 방향"),
    **dict.fromkeys(range(131, 143), "회전교차로"), 119: "지하차도", 120: "고가도로", 121: "터널",
    151: "휴게소", 152: "휴게소", 153: "요금소", 154: "요금소", 249: "요금소", 200: "출발", 201: "도착",
}


def turn_icon(code: int) -> str:
    """One of the icons that ev6_mode3_draw draws."""
    if code in (12, 16, 102, 105, 112, 115, 1000):
        return "left" if code in (12, 16, 1000) else "slight_left"
    if code in (13, 19, 1001):
        return "right"
    if code in (14, 15):
        return "uturn"
    if code in (7, 17, 44, 75, 76, 118, 1002, 1006):
        return "slight_left"
    if code in (6, 18, 43, 73, 74, 101, 104, 111, 114, 117, 123, 124, 1003, 1007):
        return "slight_right"
    if 131 <= code <= 142:
        return "rotary"
    if code in (153, 154, 249):
        return "toll"
    if code == 201:
        return "goal"
    return "straight"


class Turn(NamedTuple):
    icon: str
    distance_m: int
    road: str
    next_icon: str = ""
    next_m: int = 0


def turn_ahead(state) -> Turn | None:
    navi = state.navi_live
    now = getattr(navi, "current", None)
    if now is None or now.distance_m <= 0 or now.turn_type < 0:
        return None
    road = " ".join((now.road_name or now.main_text or "").split()) or TURN_LABELS.get(now.turn_type, "")
    after = navi.next
    if after is not None and after.distance_m > 0 and turn_icon(after.turn_type) != "straight":
        return Turn(turn_icon(now.turn_type), now.distance_m, road, turn_icon(after.turn_type), after.distance_m)
    return Turn(turn_icon(now.turn_type), now.distance_m, road)


# --- lanes at the next guidance point -----------------------------------------------------------------------------------
UTURN, LEFT, SLIGHT_LEFT, AHEAD, SLIGHT_RIGHT, RIGHT = 1, 2, 4, 8, 16, 32   # TMAP's bits
LANE_ARROWS = {UTURN: -150.0, LEFT: -90.0, SLIGHT_LEFT: -45.0, AHEAD: 0.0, SLIGHT_RIGHT: 45.0, RIGHT: 90.0}   # degrees


class Lane(NamedTuple):
    arrows: int
    take: bool


def guided_lanes(state) -> tuple[Lane, ...]:
    """The lanes with the ones to be in, from the left. Empty: not told, or all of them are as good."""
    navi = state.navi_live
    if navi is None:
        return ()
    told = navi.lane_current if navi.lane_current is not None and navi.lane_current.visible else next(
        (lane for lane in navi.lane_ahead if lane.visible and 0 <= lane.distance_m <= 1000), None)
    if told is None or not 2 <= told.count <= 12 or len(told.available) < told.count:
        return ()
    turns = told.turn_info if len(told.turn_info) >= told.count else (AHEAD,) * told.count
    lanes = tuple(Lane((turns[i] & 63) or AHEAD, told.available[i] > 0) for i in range(told.count))
    takes = sum(lane.take for lane in lanes)
    return lanes if 0 < takes < len(lanes) else ()


# --- what fades ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Extras:
    """Only the comma has the first two; host: on a Jetson its temperature, a text and a colour."""
    battery_percent: float | None = None
    outside_c: float | None = None
    host: tuple | None = None
    load: tuple = ()          # v38: and how busy it is, (what, percent) each


class Load:
    """v38: how busy the Jetson is, by what its own program measures once a second (tools/jetlink/host_performance.py): the last few seconds."""
    SAMPLES, OLD_S = 5, 5.0

    def __init__(self) -> None:
        self.kept: list[tuple[float, dict]] = []

    def __call__(self, health, now: float) -> tuple:
        told = health.get("performance") if isinstance(health, dict) else None
        at = told.get("sample_mono") if isinstance(told, dict) else None
        if at is not None and (not self.kept or at != self.kept[-1][0]):
            self.kept = [*self.kept, (at, self.read(told))][-self.SAMPLES:]
        self.kept = [one for one in self.kept if 0.0 <= now - one[0] < self.OLD_S + self.SAMPLES]
        if not self.kept or now - self.kept[-1][0] > self.OLD_S:
            return ()
        out = []
        for name in ("CPU", "GPU", "RAM"):
            values = [one[name] for _, one in self.kept if name in one]
            if values:
                out.append((name, sum(values) / len(values)))
        return tuple(out)

    @staticmethod
    def read(told: dict) -> dict:
        def good(value) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 100.0
        out = {}
        busy = [one.get("busy_pct") for one in told.get("cpu") or () if isinstance(one, dict) and one.get("online")]
        busy = [value for value in busy if good(value)]
        if busy:
            out["CPU"] = sum(busy) / len(busy)
        gpu = [one.get("load_pct") for one in (told.get("gpu") or {}).values() if isinstance(one, dict)]
        gpu = [value for value in gpu if good(value)]
        if gpu:
            out["GPU"] = max(gpu)
        memory = told.get("memory") or {}
        whole, free = memory.get("MemTotal_kb"), memory.get("MemAvailable_kb")
        if whole and free is not None and good(100.0 * (1.0 - free / whole)):
            out["RAM"] = 100.0 * (1.0 - free / whole)
        return out


def approach(value: float, target: float, dt: float, seconds: float) -> float:
    step = dt / seconds
    return min(target, value + step) if value < target else max(target, value - step)


def smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


@dataclass
class Animator:
    """What of one frame depends on those before it."""
    last: float | None = None
    odometer_m: float = 0.0
    sign: Sign | None = None
    sign_a: float = 0.0
    turn: Turn | None = None
    turn_a: float = 0.0
    lanes: tuple[Lane, ...] = ()
    lanes_a: float = 0.0
    side: tuple[float, float] = (0.0, 0.0)       # how much of the blind spot's light there is, left and right
    curtain: tuple[float, float] = (0.0, 0.0)    # the same for the turn signal's
    target: tuple[int, str] | None = None
    target_a: float = 0.0
    low: bool | None = None                      # something stands under our car: it moves up
    low_a: float = 0.0
    view: AutoView = field(default_factory=lambda: AutoView())
    paints: Paints = field(default_factory=lambda: Paints())

    def update(self, state, metric: bool, now: float, low: bool = False) -> None:
        # a pause (P or R screen, HUD restart) is no reason to run a second's worth of animation at once
        dt = 0.0 if self.last is None else min(0.3, max(0.0, now - self.last))
        first, self.last = self.last is None, now
        self.odometer_m = (self.odometer_m + ego_kph(state) / 3.6 * dt) % 4000.0

        def fade(name: str, value, seconds: float) -> None:
            present = value is not None and value != ()
            if present:
                setattr(self, name, value)
            alpha = float(present) if first else approach(getattr(self, name + "_a"), float(present), dt, seconds)
            setattr(self, name + "_a", alpha)

        fade("sign", sign_ahead(state, metric), 0.3)
        fade("turn", turn_ahead(state), 0.3)
        fade("lanes", guided_lanes(state) if self.turn_a > 0.0 or self.turn is not None else (), 0.3)
        lower = state.cruise_override_kph if state.cruise_kph is not None and state.cruise_display_state != "off" else None
        fade("target", None if lower is None else (shown_speed(lower, metric), (state.cruise_override_label or "").strip()), 0.25)
        fade("low", low or None, 0.5)
        self.paints.update(state, dt)
        blind = (state.left_blindspot, state.right_blindspot)
        near = tuple(getattr(state, "corner_blocked", None) or (False, False))
        self.side = tuple(approach(a, 1.0 if b else 0.4 if n else 0.0, dt or 1.0, 0.25)
                          for a, b, n in zip(self.side, blind, near))
        self.curtain = tuple(approach(a, float(on), dt or 1.0, 0.35) for a, on in zip(self.curtain, going(state)))


def going(state) -> tuple[bool, bool]:
    """Whether we signal or change lanes to the left, to the right. Hazard lights are neither."""
    if state.left_signal and state.right_signal:
        return False, False
    return bool(state.left_signal or state.lane_change == "left"), bool(state.right_signal or state.lane_change == "right")


class Slowly:
    """v43: the traffic light, and the crosswalks and stop lines that ev6_cars.py finds, are shown only while we drive slowly; faster they are more
    often wrong than of use. Those of ev6_road.py are shown at any speed at which it looks for them, up to 86 km/h (v44)."""

    ON_KPH, OFF_KPH, FADE_S = 40.0, 45.0, 0.4

    def __init__(self) -> None:
        self.on, self.share = None, 0.0

    def update(self, kph: float, dt: float) -> None:
        first = self.on is None
        self.on = kph <= (self.OFF_KPH if self.on else self.ON_KPH)
        self.share = float(self.on) if first else approach(self.share, float(self.on), dt, self.FADE_S)

    def marks(self, marks: list) -> list:
        """marks: of ev6_cars.py. The lane posts stay: they stand along fast roads too."""
        return [m if m["kind"] == "post" else {**m, "shade": m["shade"] * self.share} for m in marks if m["kind"] == "post" or self.share > 0.0]


class Light:
    """v51: the driving model's traffic light, calmly. It is no colour that is seen but what the model makes of how we shall drive: it comes and goes
    many times a second or two, and slowing down for a turn to the right looks like a red light to it. So a colour counts once it has stayed, is kept
    over short gaps, and is not shown while we signal to the right."""

    COMES_S, GOES_S, PAUSE_S = 0.3, 1.0, 2.0

    def __init__(self) -> None:
        self.last, self.shown, self.heard, self.since = None, 0, 0, 0.0

    def update(self, state, now: float) -> None:
        heard = state.traffic_state if state.traffic_state in (1, 2) else 0
        if going(state)[1]:
            heard = self.shown = 0
        if self.last is None or not 0.0 <= now - self.last < self.PAUSE_S:
            self.shown, self.heard, self.since = heard, heard, now
        self.last = now
        if heard != self.heard:
            self.heard, self.since = heard, now
        if now - self.since >= (self.COMES_S if heard else self.GOES_S):
            self.shown = heard


# --- the camera (v36) ------------------------------------------------------------------------------------------------------
# Metres: x to the right and y ahead of the model's origin (the device behind the windscreen), as modelV2 gives them.
CENTER_X = 960.0
REAR_M, FRONT_M = -3.2, 1.48                      # our car: 4.68 m from its rear to its front bumper
NEAR_M, FAR_M = -12.0, 130.0
FIELD_LEFT, FIELD_RIGHT, FIELD_FADE = 604.0, 1316.0, 60.0
FADE_FROM_M = 40.0
FOCAL = 620.0
BUMPER_SCALE = 77.7                               # px a metre has at our rear bumper from behind, twice as many as before v36
CAR_SCALE = 0.9                                   # cars are drawn a little smaller than they are, from their rear on
NOSE_M = REAR_M + (FRONT_M - REAR_M) * CAR_SCALE
KIND_SCALE = {"moto": 1.05, "ped": 1.15}          # as big as they are they would hardly be seen
TILT = math.radians(23.0)                         # the camera's own axis, from behind
LEVEL = math.radians(36.0)                        # it never looks down more than this at our car
BUMPER_Y, HORIZON_Y = (408.0, 370.0), (46.0, 70.0)     # with nothing under our car, and with the arrival or an alert there
HORIZON_UP, HORIZON_DOWN = (16.0, 2.0), 14.0      # what the speed makes of that, at most

STOP_KPH, STOP_AFTER_S = 1.0, 1.5
SLOW_S = 2.5                                      # what speed and width ask for on the way
SPEED_ZOOM = ((0.0, 0.82), (30.0, 0.90), (55.0, 1.0), (80.0, 1.14), (110.0, 1.35))
WIDTH_ZOOM = ((3.5, 0.90), (7.0, 0.95), (10.5, 1.0), (14.0, 1.07), (17.5, 1.14))
SPEED_PITCH = ((30.0, 3.0), (55.0, 0.0), (110.0, -4.0))
YAW_DEG = 4.0                                     # to where the road or the turn signal goes
BEND_GAIN, BEND_FREE, BEND_MOST = 1.7, math.radians(4.0), math.radians(40.0)     # into a bend it turns further


def between_points(table, x: float) -> float:
    return float(np.interp(x, *zip(*table)))


class Eye:
    """A camera that looks at our rear bumper, which is always on the row `bumper`. ln: the logarithm of its share of the usual
    distance; pitch, yaw: how far down and to the right it looks, radians."""

    def __init__(self, ln: float, pitch: float, yaw: float, bumper: float) -> None:
        self.stands = ln, pitch, yaw, bumper              # v59
        # From behind its axis always points as far down, whatever it looks at; the further down that is the more it turns to it
        off = pitch - TILT
        away = FOCAL / BUMPER_SCALE * math.exp(ln) / math.cos(off)
        tilt = pitch - off
        ct, st, cy, sy = math.cos(tilt), math.sin(tilt), math.cos(yaw), math.sin(yaw)
        # right, ahead, up
        self.place = np.array([-away * math.cos(pitch) * sy, REAR_M - away * math.cos(pitch) * cy, away * math.sin(pitch)])
        self.axis, self.rise, self.across = np.array([sy * ct, cy * ct, -st]), np.array([sy * st, cy * st, ct]), np.array([cy, -sy, 0.0])
        self.row = bumper - FOCAL * math.tan(off)
        self.start = -float(self.axis @ self.place)
        # the road under the panel's lower edge, and places on it that are even steps apart on the panel
        lift = (self.row - H - 12.0) / FOCAL
        reach = self.place[2] / max(1e-3, -(self.axis[2] + lift * self.rise[2]))
        self.near = float(np.clip(self.place[1] + reach * (self.axis[1] + lift * self.rise[1]) - 1.0, NEAR_M, REAR_M))
        self.rows = (1.0 / np.linspace(1.0 / self.deep(self.near), 1.0 / self.deep(FAR_M), 56) - self.start) / self.axis[1]

    def deep(self, ahead):
        """How far away the road in the middle is, along the way the camera looks."""
        return np.maximum(self.start + self.axis[1] * np.asarray(ahead, float), 1.0)

    def project(self, right, ahead, up=0.0) -> np.ndarray:
        x, y, z = (np.asarray(v, float) - p for v, p in zip((right, ahead, up), self.place))
        k = FOCAL / np.maximum(self.axis[0] * x + self.axis[1] * y + self.axis[2] * z, 1.0)
        px = CENTER_X + k * (self.across[0] * x + self.across[1] * y)
        py = self.row - k * (self.rise[0] * x + self.rise[1] * y + self.rise[2] * z)
        return np.stack(np.broadcast_arrays(px, py), axis=-1)


class AutoView:
    """Where the camera stands: behind our car, at a stop too (v39), further away the faster we drive and the wider the road is."""

    def __init__(self) -> None:
        self.slow_for = 0.0
        self.slow: np.ndarray | None = None      # ln, pitch, yaw
        self.bend = 0.0
        self.last: float | None = None

    def update(self, state, now: float, low: float) -> Eye:
        dt = 0.0 if self.last is None else min(0.3, max(0.0, now - self.last))
        self.last = now
        kph = ego_kph(state)
        self.slow_for = self.slow_for + dt if kph < STOP_KPH else 0.0

        line = way(state.model_path)
        aim = np.array([between_points(SPEED_ZOOM, kph) * between_points(WIDTH_ZOOM, road_width(state)),
                        math.radians(between_points(SPEED_PITCH, kph)), math.radians(YAW_DEG) * road_bend(state, line)])
        aim[0] = math.log(min(1.27, max(0.8, aim[0])))
        self.slow = aim if self.slow is None else self.slow + (aim - self.slow) * (1.0 - math.exp(-dt / SLOW_S))
        # slower than 8 km/h it stays as far round as it is, and at a stop it is straight again
        turn, follow = (0.0, 1.0) if self.slow_for >= STOP_AFTER_S else (bend_turn(state, line, kph), min(1.0, max(0.0, (kph - 8.0) / 8.0)))
        self.bend += (turn - self.bend) * (1.0 - math.exp(-dt * follow / 0.7))

        k = float(smooth(low))
        bumper, horizon, up = (a + (b - a) * k for a, b in (BUMPER_Y, HORIZON_Y, HORIZON_UP))
        most, usual, least = (min(LEVEL, TILT + math.atan((bumper - y) / FOCAL - math.tan(TILT))) for y in (horizon - up, horizon, horizon + HORIZON_DOWN))
        drive = np.array([self.slow[0], min(most, max(least, usual + self.slow[1])), self.slow[2] + self.bend])
        return Eye(*drive, bumper)


def road_width(state) -> float:
    left, right = way(state.left_road_edge_points), way(state.right_road_edge_points)
    if left is None or right is None:
        return 10.5
    wide = float(np.interp(10.0, *right) - np.interp(10.0, *left))
    return wide if 2.0 < wide < 80.0 else 10.5


def road_bend(state, line) -> float:
    """-1 left .. 1 right: the turn signal, else the way that we drive."""
    left, right = going(state)
    if left != right:
        return 1.0 if right else -1.0
    return 0.0 if line is None or line[0][-1] < 30.0 else max(-1.0, min(1.0, float(np.interp(30.0, *line)) / 5.0))


def bend_turn(state, line, kph: float) -> float:
    if line is None or line[0][-1] < 4.0:
        return 0.0
    ahead = min(float(line[0][-1]), max(6.0, min(14.0, 1.6 * kph / 3.6)))
    turn = math.atan2(float(np.interp(ahead, *line)), ahead)
    share = 1.0
    if state.lane_change:                        # which takes the way to the side where the road does not bend
        share = min(1.0, max(0.0, (abs(math.degrees(turn)) - 12.0) / 8.0))
    return math.copysign(max(0.0, min(BEND_MOST, BEND_GAIN * abs(turn)) - BEND_FREE), turn) * share


# --- the road --------------------------------------------------------------------------------------------------------------
ROAD, ROAD_ALPHA = (16, 17, 20), 0.55
EDGE = (128, 114, 98)
PATHS = {"both": ((78, 168, 232), (46, 140, 218)), "steer": ((124, 240, 208), (72, 200, 160)),
         "hand": ((205, 212, 222), (150, 158, 170))}


def side_fade(px) -> np.ndarray:
    return smooth(np.minimum(px - FIELD_LEFT, FIELD_RIGHT - px) / FIELD_FADE)


def far_fade(ahead) -> np.ndarray:
    return np.clip(1.0 - (np.asarray(ahead) - FADE_FROM_M) / (FAR_M - FADE_FROM_M), 0.0, 1.0) ** 1.2


# What our car's own camera tells of the lines beside us (carState.leftLaneLine): tens 1 white, 2 yellow, 3 blue; ones 0 dashed, 1 solid,
# 4, 5, 6 a double line whose inner one is solid, dashed, not known.
WHITE_PAINT, YELLOW_PAINT, BLUE_PAINT = (232, 226, 216), (238, 172, 40), (70, 140, 255)
PAINTS = {1: WHITE_PAINT, 2: YELLOW_PAINT, 3: BLUE_PAINT}
PAINT_KEPT_S, PAINT_FADE_S = 2.0, 0.35
VOTES_S, TURNS_S, MOVED_M = 8.0, 1.5, 1.5    # v53: what was told counts so long; what is told for so long may win; lines that jump so far are others


class Paint(tuple):
    """A colour as Carrot's screens know it, which also says what was told: they have no blue and no double lines."""
    code = 0


def lane_color(plain, code: int):
    """Instead of cluster_route_replay.lane_color_from_code (plain): the same for a screen that does not know Paint."""
    color = plain(code)
    if not 10 <= code < 40:
        return color
    told = Paint(color or BLUE_PAINT)
    told.code = code
    return told


class Paints:
    """The colours of the two lines beside us and whether they are double, without flicker. v53: the car's camera takes a white line for a yellow
    one and back, every few seconds in rain or in a tunnel, even while it stands. So what it says is counted: another colour or kind has to be
    told longer than the one that is shown, of what was told in the last seconds, and hardly anything counts twice while the car stands."""

    def __init__(self) -> None:
        self.colors = [np.array(WHITE_PAINT, float) for _ in range(2)]
        self.codes, self.unknown = [10, 10], [math.inf, math.inf]
        self.votes: list[tuple[dict, dict]] = [({}, {}), ({}, {})]     # for each side: {colour: s}, {kind: s}
        self.since: list[list] = [[None, 0.0, None, 0.0], [None, 0.0, None, 0.0]]
        self.places: list[float | None] = [None, None]
        self.seen: dict[int, int] = {}            # {side: colour} that the Jetson has just measured in the comma's picture for certain: it was right
                                                  # in the tunnel where the car's camera took two white lines for yellow ones

    def update(self, state, dt: float) -> None:
        ours = [(int(mark.offset > state.ego_lane_offset), mark) for mark in state.lanes
                if abs(abs(mark.offset - state.ego_lane_offset) - 0.5) < 0.3 and mark.width == 7]
        self.other_lane(state)
        standing = abs(getattr(state, "speed_kph", 0.0) or 0.0) < 1.0
        for i, mark in ours:
            code = getattr(mark.color, "code", 0)
            self.unknown[i] = 0.0 if code else self.unknown[i] + dt
            if code:
                fresh = not self.votes[i][0]
                color = self.vote(i, 0, self.seen.get(i, code // 10), self.codes[i] // 10, dt, standing, fresh)
                kind = self.vote(i, 1, code % 10, self.codes[i] % 10, dt, standing, fresh)
                self.codes[i] = color * 10 + kind
            elif self.unknown[i] > PAINT_KEPT_S:
                self.codes[i], self.votes[i] = 10, ({}, {})
        for i, code in enumerate(self.codes):
            self.colors[i] += (np.array(PAINTS[code // 10], float) - self.colors[i]) * (1.0 - math.exp(-3.0 * dt / PAINT_FADE_S) if dt else 1.0)

    def vote(self, side: int, which: int, told: int, shown: int, dt: float, standing: bool, fresh: bool) -> int:
        votes, since = self.votes[side][which], self.since[side]
        if fresh:
            votes[told] = 0.5
            return told
        since[2 * which + 1] = since[2 * which + 1] + dt if since[2 * which] == told else 0.0
        since[2 * which] = told
        if not standing:                                         # it looks at the same few metres again and again
            for key in votes:
                votes[key] *= math.exp(-dt / VOTES_S)
        votes[told] = votes.get(told, 0.0) + dt * (0.1 if standing else 1.0)
        return told if votes[told] > votes.get(shown, 0.0) and since[2 * which + 1] >= TURNS_S else shown

    def other_lane(self, state) -> None:
        """We change lanes: the line that we cross is now the one on the other side, and of the new one nothing is known."""
        places: list[float | None] = [None, None]
        for line, mark in road_lines(state)[0]:
            if mark.width == 7:
                places[int(mark.offset > state.ego_lane_offset)] = float(np.interp(8.0, *line))
        if None in places or None in self.places:
            self.places = places if None not in places else self.places
            return
        moved = (places[0] - self.places[0] + places[1] - self.places[1]) * 0.5
        self.places = places
        if abs(moved) < MOVED_M:
            return
        new, old = (0, 1) if moved < 0.0 else (1, 0)             # to the left: our new left line was not ours
        self.codes[old], self.votes[old], self.since[old] = self.codes[new], self.votes[new], self.since[new]
        self.colors[old] = self.colors[new].copy()
        self.votes[new], self.since[new] = ({}, {}), [None, 0.0, None, 0.0]

    def told(self, side: int) -> bool:
        """Whether our car's own camera tells of the line on that side."""
        return self.unknown[side] <= PAINT_KEPT_S


def way(points, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray] | None:
    """(ahead, right) of a line of the model, going on straight behind us and level past its end."""
    if len(points) < 2:
        return None
    ahead = np.array([p.forward_m for p in points], float)
    right = np.array([p.lateral_m for p in points], float) + shift
    good = np.isfinite(ahead) & np.isfinite(right)
    ahead, right = ahead[good], right[good]
    good = np.concatenate([[True], np.diff(np.maximum.accumulate(ahead)) > 1e-3]) if len(ahead) else np.zeros(0, bool)
    ahead, right = ahead[good], right[good]
    if len(ahead) < 2:
        return None
    slope = float(np.clip((right[1] - right[0]) / (ahead[1] - ahead[0]), -0.1, 0.1))
    if ahead[0] > NEAR_M:
        right = np.concatenate([[right[0] - slope * (ahead[0] - NEAR_M)], right])
        ahead = np.concatenate([[NEAR_M], ahead])
    return ahead, right


def level(right: float) -> tuple[np.ndarray, np.ndarray]:
    return np.array([NEAR_M, 60.0]), np.array([right, right])


def rgba(color, alpha) -> np.ndarray:
    """Colours of the alphas' shape (0..1), 0..255."""
    alpha = np.asarray(alpha, float)
    out = np.empty((*alpha.shape, 4))
    out[..., :3] = color
    out[..., 3] = np.clip(alpha, 0.0, 1.0) * 255.0
    return out


Grid = tuple[np.ndarray, np.ndarray]   # rows x columns x 2 places on the panel, and their colours


def ribbon(eye: Eye, line, half_m: float, color, alpha: float, ahead: np.ndarray | None = None, aside: float = 0.0,
           thinnest: float = 0.6) -> Grid:
    """A painted line, aside m to the right of the given one: at least so many px to each side, thinner ones only get paler."""
    y = eye.rows if ahead is None else ahead
    y = y[y <= line[0][-1]]
    x, slope = np.interp(y, *line) + aside, np.interp(y + 0.5, *line) - np.interp(y - 0.5, *line)
    middle, step = eye.project(x, y), eye.project(x + slope * 0.25, y + 0.25) - eye.project(x - slope * 0.25, y - 0.25)
    across = np.stack([-step[:, 1], step[:, 0]], axis=1) / np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-6)[:, None]
    long = np.hypot(1.0, slope)
    edge = eye.project(x + half_m / long, y - half_m * slope / long) - middle
    half = np.abs((edge * across).sum(axis=1))
    wide = np.maximum(half, thinnest)
    points = middle[:, None] + across[:, None] * wide[:, None, None] * np.array([1.0, -1.0])[:, None]
    seen = alpha * far_fade(y) * side_fade(middle[:, 0]) * np.sqrt(half / wide)
    return points, rgba(color, np.repeat(seen[:, None], 2, axis=1))


DASH_M, DASH_EVERY_M = 4.0, 6.4


def runs(line, gaps, near: float) -> list[tuple[float, float]]:
    """From where to where a line is drawn when it is left out in the gaps [(from, to)]."""
    out, at = [], near
    for a, b in sorted(gaps):
        if a > at:
            out.append((at, a))
        at = max(at, b)
    end = float(line[0][-1])
    if at < end:
        out.append((at, end))
    return [(a, min(b, end)) for a, b in out if min(b, end) - a > 0.3]


def ribbons(eye: Eye, line, half_m: float, color, alpha: float, gaps=(), aside: float = 0.0) -> list[Grid]:
    if not gaps:
        return [ribbon(eye, line, half_m, color, alpha, aside=aside)]
    out = []
    for a, b in runs(line, gaps, eye.near):
        rows = eye.rows[(eye.rows > a) & (eye.rows < b)]
        out.append(ribbon(eye, line, half_m, color, alpha, np.concatenate([[a], rows, [b]]), aside))
    return out


def dashed(eye: Eye, line, odometer_m: float, color=WHITE_PAINT, aside: float = 0.0, gaps=(), shade: float = 1.0) -> Grid:
    """Strokes which pass by as we drive: one ribbon that cannot be seen between them."""
    end = min(float(line[0][-1]), 100.0)
    first = eye.near - DASH_M
    starts = np.arange(first - (odometer_m + first) % DASH_EVERY_M, end, DASH_EVERY_M)
    for low, high in gaps:
        starts = starts[(starts + DASH_M * 0.5 < low) | (starts + DASH_M * 0.5 > high)]
    if not len(starts):
        return np.empty((0, 2, 2)), np.empty((0, 2, 4))
    a, b = np.clip(starts, eye.near, end), np.clip(starts + DASH_M, eye.near, end)
    points, colors = ribbon(eye, line, 0.08, color, 0.92 * shade, (a[:, None] + (b - a)[:, None] * np.array([0.0, 0.0, 0.5, 1.0, 1.0])).reshape(-1), aside)
    colors[0::5, :, 3] = colors[4::5, :, 3] = 0.0
    return points, colors


def between(eye: Eye, left, right, color, alpha: float, end: float | None = None) -> Grid:
    """The ground between two lines."""
    y = eye.rows[eye.rows <= min(left[0][-1], right[0][-1], 1e9 if end is None else end)]
    a, b = eye.project(np.interp(y, *left), y), eye.project(np.interp(y, *right), y)
    b[:, 0] = np.maximum(a[:, 0], b[:, 0])
    columns = np.linspace(FIELD_LEFT, FIELD_RIGHT, 13)[None]
    px = np.concatenate([a[:, :1], np.clip(columns, a[:, :1], b[:, :1]), b[:, :1]], axis=1)
    py = a[:, 1:] + (b[:, 1:] - a[:, 1:]) * (px - a[:, :1]) / np.maximum(b[:, :1] - a[:, :1], 1e-6)
    return np.stack([px, py], axis=-1), rgba(color, alpha * side_fade(px) * far_fade(y)[:, None])


class Trip:
    """v53: of this drive, for the screen in P: how often the automatic driving ended while we drove, and the longest way that it drove in one go.
    The rest Carrot's trip report knows (state.trip_report), and with it a new drive begins here as well."""
    LEAST_MPS, SHORT_S = 2.0, 1.0            # slower it may end as it likes; gone for so short it has not ended

    def __init__(self) -> None:
        self.begin()
        self.total_m: float | None = None     # what was driven before we looked is not ours to tell

    def begin(self) -> None:
        self.ended, self.longest_m, self.way_m, self.total_m, self.gone, self.speed = 0, 0.0, 0.0, 0.0, None, 0.0

    def see(self, state, now: float) -> None:
        report = getattr(state, "trip_report", None)
        if report is None:
            return
        if self.total_m is None:
            self.total_m = report.distance_m
        if report.distance_m < self.total_m - 1.0:
            self.begin()
        drove, self.total_m = max(0.0, report.distance_m - self.total_m), report.distance_m
        speed = abs(getattr(state, "speed_kph", 0.0) or 0.0) / 3.6
        if state.cruise_display_state == "engaged" and state.onroad:
            self.way_m, self.gone = self.way_m + drove, None
            self.longest_m, self.speed = max(self.longest_m, self.way_m), speed
        elif self.way_m > 0.0:
            self.gone = now if self.gone is None else self.gone
            if now - self.gone >= self.SHORT_S:
                self.ended += self.speed > self.LEAST_MPS
                self.way_m, self.gone = 0.0, None

    def text(self, metric: bool = True) -> str:
        if self.longest_m < 100.0:
            return ""
        far = f"{self.longest_m / 1000:.1f} km" if metric else f"{self.longest_m / 1609.344:.1f} mi"
        return f"해제 {self.ended}번 · 최장 {far}"


def path_kind(state) -> str:
    if not state.lfa_active:
        return "hand"
    return "both" if state.cruise_display_state == "engaged" else "steer"


def path_grid(eye: Eye, state, stop_m: float | None) -> Grid | None:
    line = way(state.model_path)
    if line is None:
        return None
    end = min(float(line[0][-1]), 95.0 if stop_m is None else max(9.0, stop_m))
    start = NOSE_M - 0.3                                            # under our bonnet
    if end - start < 1.0:
        return None
    along = np.linspace(0.0, 1.0, 36) ** 1.8
    y = start + (end - start) * along
    x = np.interp(y, *line)
    points = eye.project(x[:, None] + np.array([-0.79, -0.75, 0.75, 0.79]), y[:, None])
    near, far = PATHS[path_kind(state)]
    k = smooth((y - 2.6) / 5.4)[:, None, None]
    colors = np.empty((*points.shape[:2], 4))
    colors[..., :3] = np.asarray(near, float) * (1.0 - k) + np.asarray(far, float) * k
    alpha = (0.92 if path_kind(state) != "hand" else 0.40) * (1.0 - smooth((along - 0.05) / 0.95)) ** 0.8
    colors[..., 3] = 255.0 * alpha[:, None] * np.array([0.0, 1.0, 1.0, 0.0]) * side_fade(points[..., 0])
    return points, colors


BAR_M, BAR_EVERY_M = 0.5, 1.0
PAINT_NAMES = {"white": WHITE_PAINT, "yellow": YELLOW_PAINT, "blue": BLUE_PAINT}
COLOR_CODES = {"white": 1, "yellow": 2, "blue": 3}        # the tens of what our car's camera tells
GUIDES = {"pink": (232, 96, 150), "green": (66, 190, 110)}


def shape_parts(mark) -> np.ndarray:
    """v44: an arrow, a sign or a stripe of hatched ground (jetson/ev6_road.py) as n x 4 corners x (ahead, right), as it lies there now."""
    p = np.asarray(mark["parts"], float).reshape(-1, 4, 2)
    turned = -mark["way"]
    return np.stack([mark["x"] + p[..., 0] - p[..., 1] * turned, mark["y"] + p[..., 1] + p[..., 0] * turned], axis=-1)


def shape_grids(eye: Eye, mark) -> list[Grid]:
    out, alpha = [], (0.5 if mark.get("faint") else 0.85) * mark["shade"]
    for corners in shape_parts(mark):
        if corners[:, 0].max() <= eye.near + 0.05 or corners[:, 0].min() > 90.0:
            continue
        ahead, right = np.maximum(corners[[[0, 1], [3, 2]], 0], eye.near), corners[[[0, 1], [3, 2]], 1]
        points = eye.project(right, ahead)
        out.append((points, rgba(PAINT_NAMES.get(mark["color"], WHITE_PAINT), alpha * far_fade(ahead) * side_fade(points[..., 0]))))
    return out


def both(ours: list, road: list) -> list:
    """v44: the marks of ev6_cars.py and those of ev6_road.py. A crosswalk or stop line that both have found is drawn as the first tells it."""
    out = list(ours)
    for one in road:
        if one["kind"] in ("walk", "stop"):
            seen = max((m["shade"] for m in ours if m["kind"] == one["kind"] and abs(m["x"] - one["x"]) < 6.0), default=0.0)
            if seen >= 1.0:
                continue
            one = {**one, "shade": one["shade"] * (1.0 - seen)}
        out.append(one)
    return out


def paint_grids(eye: Eye, marks) -> list[Grid]:
    """v38: the crosswalks and stop lines that the Jetson has found (jetson/ev6_cars_paint.py). The bars' number and places are not measured."""
    out = []
    for mark in marks:
        if mark["kind"] == "post":
            continue
        if mark["kind"] == "shape":
            out.extend(shape_grids(eye, mark))
            continue
        slope, c = math.tan(mark["way"]), math.cos(mark["way"])
        left, right = mark["y"] + mark["left"] * c, mark["y"] + mark["right"] * c
        if mark["kind"] == "walk":
            count = max(2, int((right - left - BAR_M) / BAR_EVERY_M + 0.5) + 1)
            middles = (left + right) / 2 + (np.arange(count) - (count - 1) / 2) * BAR_EVERY_M
            bars, alpha = [(at - BAR_M / 2, at + BAR_M / 2) for at in middles], 0.62
        else:
            bars, alpha = [(left, right)], 0.92
        for a, b in bars:
            x = np.linspace(a, b, 2 if mark["kind"] == "walk" else 9)
            middle = mark["x"] + slope * (x - mark["y"])
            along = np.linspace(-0.5, 0.5, 7 if mark["kind"] == "walk" else 2)[:, None] * mark["long"]
            y = np.maximum(middle + along, eye.near)
            if y.max() - y.min() < 0.05 or middle.max() + mark["long"] / 2 <= eye.near + 0.05:
                continue
            points = eye.project(np.broadcast_to(x, y.shape), y)
            out.append((points, rgba(WHITE_PAINT, alpha * mark["shade"] * far_fade(y) * side_fade(points[..., 0]))))
    return out


POST_ORANGE, POST_WHITE = (232, 92, 36), (236, 236, 232)
POST_BANDS = ((0.0, 0.46, POST_ORANGE), (0.46, 0.6, POST_WHITE), (0.6, 0.72, POST_ORANGE), (0.72, 0.86, POST_WHITE), (0.86, 1.0, POST_ORANGE))


def post_parts(marks) -> list:
    """v41: the orange posts between lanes that the Jetson has found (jetson/ev6_cars_posts.py): [(ahead, right, from and to which height,
    radius, colour)]. Somewhat thicker than they are, the more so far away: they would hardly be seen."""
    out = []
    for mark in marks:
        if mark["kind"] == "post" and NEAR_M < mark["x"] < 60.0:
            radius = 0.065 + 0.0022 * max(0.0, mark["x"])
            shade = mark["shade"] * float(far_fade(mark["x"]))
            for low, high, rgb in POST_BANDS:
                out.append((mark["x"], mark["y"], low * mark["long"], high * mark["long"], radius,
                            tuple(b + (c - b) * shade for b, c in zip(BG, rgb))))
    return out


def side_lines(one) -> list:
    """v63: what is painted along each road that goes off: [(its places, colour, dashed), ...] for one of them after the other. As many lanes as the map
    has there; traffic keeps to the right. Without that only a large road's middle"""
    out = []
    for (side, near, far, rank), many in zip(one.roads, getattr(one, "many", None) or [None] * len(one.roads)):
        near, far = near[-6:], far[-6:]
        if not getattr(one, "own", False):
            out.append([])
        elif many is None:
            out.append([((near + far) * 0.5, YELLOW_PAINT, False)] if rank > 1 else [])
        else:
            onward, back = many
            first = onward if side > 0 else back                          # seen from us those on its near side
            total, lines = onward + back, []
            for k in range(1, total):
                u = (0.5 + 3.2 * k) / (1.0 + 3.2 * total)
                middle = k == first
                if middle and total == 2 and rank < 2:                    # an alley has none
                    continue
                lines.append((near * (1.0 - u) + far * u, YELLOW_PAINT if middle else WHITE_PAINT, not middle))
            out.append(lines)
    return out


def side_road_grids(eye: Eye, junctions) -> list[Grid]:
    """v41: the ground and the kerbs of the roads that go off (jetson/ev6_junctions.py)."""
    ground, kerbs = [], []
    for one in junctions:
        for (_side, near, far, _rank), painted in zip(one.roads, side_lines(one)):
            if max(near[:, 0].max(), far[:, 0].max()) < eye.near + 1.0:
                continue
            gone = np.concatenate([np.ones(len(near) - 5), np.linspace(1.0, 0.0, 6)[1:]]) * one.shade
            share = np.linspace(0.0, 1.0, 9)[None, :, None]
            flat = near[:, None] * (1.0 - share) + far[:, None] * share
            ahead = np.maximum(flat[..., 0], eye.near)
            points = eye.project(flat[..., 1], ahead)
            ground.append((points, rgba(ROAD, ROAD_ALPHA * gone[:, None] * far_fade(ahead) * side_fade(points[..., 0]))))
            lines = [(near, gone, 0.09, EDGE, 0.5), (far, gone, 0.09, EDGE, 0.5)]
            for line, paint, dashed in painted:                      # v62, v63
                if not dashed:
                    lines.append((line, gone[-6:], 0.07, paint, 0.6))
                    continue
                at = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
                for start in np.arange(1.0, at[-1] - 3.0, 8.0):
                    s = np.array([start, start + 1.5, start + 3.0])
                    lines.append((np.stack([np.interp(s, at, line[:, 0]), np.interp(s, at, line[:, 1])], 1), np.interp(s, at, gone[-6:]), 0.07, paint, 0.6))
            for line, seen, half, paint, alpha in lines:
                keep = line[:, 0] > eye.near
                if keep.sum() < 2:
                    continue
                line, seen = line[keep], seen[keep]
                step = np.gradient(line, axis=0)
                across = np.stack([-step[:, 1], step[:, 0]], axis=1) / np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-6)[:, None]
                sides = line[:, None] + across[:, None] * np.array([-half, half])[:, None]
                points = eye.project(sides[..., 1], np.maximum(sides[..., 0], eye.near))
                thin = np.hypot(*(points[:, 1] - points[:, 0]).T)                 # px: thinner than one it only gets paler
                push = np.maximum(0.0, 1.2 - thin) * 0.5
                points[:, 0, 1] -= push
                points[:, 1, 1] += push
                kerbs.append((points, rgba(paint, alpha * seen[:, None] * np.minimum(1.0, np.maximum(thin, 0.3))[:, None] * far_fade(line[:, :1]) *
                                           side_fade(points[..., 0]))))
    return ground + kerbs


def without(line, gaps):
    """A kerb of the model that does not follow the side road's: straight across the gaps."""
    if line is None or not gaps:
        return line
    keep = np.ones(len(line[0]), bool)
    for a, b in gaps:
        if b < 500.0:
            keep &= (line[0] < a) | (line[0] > b)
    return (line[0][keep], line[1][keep]) if keep.sum() >= 2 else line


def road_lines(state):
    """[(line, mark)] from left to right, and our road's two kerbs, None where they are not seen"""
    lane = max(2.4, min(4.6, state.lane_width_m or 3.5))
    lines = []
    for mark in state.lanes:
        if mark.visible:
            line = way(mark.model_points, mark.model_lateral_shift_m) if mark.model_points else level(mark.offset * lane)
            if line is not None:
                lines.append((line, mark))
    lines.sort(key=lambda item: float(np.interp(8.0, *item[0])))
    return (lines, way(state.left_road_edge_points, state.left_road_edge_lateral_shift_m or 0.0),
            way(state.right_road_edge_points, state.right_road_edge_lateral_shift_m or 0.0))


def road_gaps(junctions):
    """What of our own road is not drawn at the junctions: the left kerb, the right one, the lines of the lanes, and where it ends."""
    junctions = [one for one in junctions if one.shade > 0.5]
    sides = [[gap for one in junctions for gap in one.gaps[i]] for i in (0, 1)]
    ends = [one.end for one in junctions if one.end is not None]
    return (*sides, [one.box for one in junctions if one.box is not None], min(ends) if ends else None)


def beyond(line, lines):
    """A line of the seen road (v44), which ends 60 m ahead, goes on as the driving model's line beside us does."""
    ours = next((one for one, mark in lines if mark.width == 7), None)
    ahead, right = line
    if ours is None or ours[0][-1] <= ahead[-1] + 1.0:
        return line
    more = np.linspace(ahead[-1], min(float(ours[0][-1]), 110.0), 5)[1:]
    return np.concatenate([ahead, more]), np.concatenate([right, right[-1] + np.interp(more, *ours) - np.interp(ahead[-1], *ours)])


def whole_road(state, paints: Paints, junctions=(), road=None) -> SimpleNamespace:
    """What there is of the road, for this screen and for the page in a browser, places as (ahead, right). road: ev6_road.Roads.look(). As far as
    that is there (its share) it takes the place of the lines that the driving model sees; nothing is guessed that neither of them sees.
    lines: from left to right (number, line, color, kind: 0 dashed, 1 solid, 4 double, 5 double with a dashed one on the side `side`,
    shade, gaps), ground: its left and right end or None, kerbs: (line or None, gaps, shade) each, end, guides: (number, line, color, shade)"""
    model, left, right = road_lines(state)
    gaps_left, gaps_right, gaps, end = road_gaps(junctions)
    left, right = without(left, gaps_left), without(right, gaps_right)
    share = 0.0 if road is None else road.share
    lines, guides = [], []
    for n, (line, mark) in enumerate(model if share < 1.0 else ()):
        ours = mark.width == 7                                       # the lines beside us, which our car's camera tells of
        side = int(mark.offset > state.ego_lane_offset)
        color, kind = (paints.colors[side], paints.codes[side] % 10) if ours else (WHITE_PAINT, 0)
        if not (ours and kind in (4, 5, 6)):
            kind = int(mark.style == "solid")
        lines.append(SimpleNamespace(number=n, line=line, color=color, kind=kind, side=side if ours else -1, shade=1.0 - share, gaps=gaps))
    seen = []
    for one in road.lines if share > 0.0 else ():
        side, color, kind = one.side, PAINT_NAMES.get(one.color, WHITE_PAINT), one.kind
        if one.place in (0, 1) and paints.told(one.place):           # it knows them better, above all in the dark
            code = paints.codes[one.place] % 10
            color = paints.colors[one.place]
            side, kind = (one.place, code) if code in (0, 1, 4, 5, 6) else (side, kind)
        line = beyond((road.ahead, one.right), model)
        own = [gap for gap in ((-100.0, one.begin), (one.end, 1000.0)) if gap[1] > gap[0] and gap[0] < 200.0]
        lines.append(SimpleNamespace(number=1000 + one.number, line=line, color=color, kind=kind, side=side, shade=share * one.shade,
                                     gaps=sorted([*gaps, *road.open, *own]) if own or road.open else gaps))
        if one.shade > 0.3:
            seen.append((one.place, line))
    ends = [left or (model[0][0] if model else None), right or (model[-1][0] if model else None)]
    kerbs = [(left, gaps_left, 1.0), (right, gaps_right, 1.0)]
    for i, sign in ((0, -1.0), (1, 1.0)):
        if not seen:
            break
        line = (min if sign < 0 else max)(seen, key=lambda item: item[0])[1]
        if ends[i] is None:
            ends[i] = line
            continue
        ahead = np.unique(np.concatenate([line[0], ends[i][0][ends[i][0] <= line[0][-1]]]))
        out, now = np.interp(ahead, *line) * sign + 0.25, np.interp(ahead, *ends[i]) * sign
        if kerbs[i][0] is not None and float(np.interp(10.0, ahead, out - now)) > 0.6:     # there are lanes beyond what it took for the kerb
            kerbs[i] = (kerbs[i][0], kerbs[i][1], 1.0 - share)
        ends[i] = ahead, sign * (now + np.maximum(out - now, 0.0) * share)
    for one in road.guides if share > 0.0 else ():
        guides.append(SimpleNamespace(number=one.number, line=(road.ahead, one.right), color=GUIDES.get(one.color, GUIDES["pink"]), shade=share * one.shade))
    return SimpleNamespace(lines=lines, ground=None if ends[0] is None or ends[1] is None else ends, kerbs=kerbs, end=end, guides=guides)


def road_grids(eye: Eye, state, paints: Paints, odometer_m: float, stop_m: float | None, marks=(), junctions=(), road=None) -> list[Grid]:
    """The ground from the bottom to the top layer. Nothing here is guessed: a line that is not seen is not drawn."""
    there = whole_road(state, paints, junctions, road)
    out = []
    if there.ground is not None:
        out.append(between(eye, *there.ground, ROAD, ROAD_ALPHA, there.end))
    out.extend(side_road_grids(eye, junctions))
    for edge, own, shade in there.kerbs:
        if edge is not None and shade > 0.0:
            out.extend(ribbons(eye, edge, 0.09, EDGE, 0.5 * shade, own))
    for one in there.guides:
        out.append(ribbon(eye, one.line, 0.24, one.color, 0.6 * one.shade, np.concatenate([[2.0], eye.rows[eye.rows > 2.0]])))
    for one in there.lines:
        inner, alpha = -0.15 if one.side > 0 else 0.15, 0.95 * one.shade
        if alpha < 0.01:
            continue
        if one.kind in (4, 5, 6):
            out.extend(ribbons(eye, one.line, 0.06, one.color, alpha, one.gaps, -inner))
            out.extend([dashed(eye, one.line, odometer_m, one.color, inner, one.gaps, one.shade)] if one.kind == 5 else
                       ribbons(eye, one.line, 0.06, one.color, alpha, one.gaps, inner))
        elif one.kind == 1:
            out.extend(ribbons(eye, one.line, 0.06, one.color, alpha, one.gaps))
        else:
            out.append(dashed(eye, one.line, odometer_m, one.color, gaps=one.gaps, shade=one.shade))
    out.extend(paint_grids(eye, marks))
    path = path_grid(eye, state, stop_m)
    if path is not None:
        out.append(path)
    return [grid for grid in out if len(grid[0]) >= 2]


def rear_of(longitudinal_m: float, lateral_m: float) -> float:
    """Where the near end of a road user is. The radar counts from our front bumper; in the next lane a car at about 0 is
    beside us."""
    ahead = longitudinal_m + FRONT_M
    if longitudinal_m >= 7.0:
        return ahead
    beside = float(np.interp(longitudinal_m, [-4.5, 0.5, 7.0], [REAR_M - 5.2, REAR_M, 7.0 + FRONT_M]))
    return ahead + (beside - ahead) * float(smooth((abs(lateral_m) - 1.7) / 0.9))


def drawn(box, middle: float) -> tuple[float, tuple[float, float, float]]:
    """Where the middle of a road user is drawn and how large, its rear end being where it is."""
    scale = KIND_SCALE.get(getattr(box, "kind", ""), CAR_SCALE)
    return middle - box.length_m * 0.5 * (1.0 - scale), (box.width_m * scale, box.length_m * scale, box.height_m * scale)


# v54: where the wheels of the coloured cars are, as shares of their length and height: the front and the rear axle ahead of the middle, how long
# and how high a wheel is from its middle (jetson/web/app.js has the same)
WHEELS = {"carnival": (0.3898, -0.2552, 0.0775, 0.250), "ev9": (0.3792, -0.2796, 0.0820, 0.270), "ioniq5": (0.3057, -0.3370, 0.0795, 0.260),
          "sportage": (0.3042, -0.2835, 0.0800, 0.260), "staria": (0.4212, -0.2649, 0.0755, 0.250), "tucson": (0.3024, -0.2871, 0.0768, 0.246)}
# v55: a truck's and a motorcycle's are one piece with the rest: wheels of our own are put over them. Ahead of the middle as shares of the length,
# how high from its middle as a share of the height, the outer side and how wide as shares of the width; 0 outside: one in the middle
PUT_ON = {"truck": ((0.296, -0.241), 0.218, 0.452, 0.17), "moto": ((0.344, -0.363), 0.186, 0.0, 0.29)}
ROLL_KPH, ROLL_RPS = 110.0, 0.42          # a wheel turns that often in a second at that speed: more, and ten pictures a second show it going backwards
STANDS_KPH = 1.5


def rolls(kph: float) -> float:
    """v54: how fast a wheel is shown to turn, 0 to 1. The real one is too fast for a screen from walking speed on. Each speed has its own, up to
    ROLL_KPH; before, all above 5 km/h looked the same."""
    return min(1.0, max(0.0, abs(kph) / ROLL_KPH)) ** 0.7


def put_on(kind: str, size, forward, place, right) -> list:
    """(to the right, ahead, its middle's height and how large it is, how wide) in m of each wheel that is put on, in the drawing's metres"""
    if kind not in PUT_ON:
        return []
    hubs, high, outside, wide = PUT_ON[kind]
    long = math.hypot(*forward) or 1.0
    fx, fy = forward[0] / long, forward[1] / long
    sides = (-(outside - wide * 0.5), outside - wide * 0.5) if outside else (0.0,)
    return [(right + fx * hub * size[1] + fy * side * size[0], place + fy * hub * size[1] - fx * side * size[0], high * size[2], wide * size[0])
            for hub in hubs for side in sides]


def round_wheel(steps: int = 40, spokes: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """A wheel 1 m wide (x) and from its middle 1 m large, with bright spokes and a tread: (triangles, 3, 3), their colours (triangles, 3)"""
    points, colors = [], []
    angle = np.arange(steps + 1) * math.tau / steps
    ring = np.stack([np.cos(angle), np.sin(angle)], 1)
    for i in range(steps):
        a, b = ring[i], ring[i + 1]
        tread = 108 if i % 5 < 2 else 16
        quads = [((-0.5, *a), (0.5, *a), (0.5, *b), (-0.5, *b), tread)]
        for side in (-0.5, 0.5):
            spoke = 205 if (i * spokes / steps) % 1.0 < 0.5 else 14
            for near, far, grey in ((0.0, 0.2, 205), (0.2, 0.72, spoke), (0.72, 1.0, 16)):
                quads.append(((side, *(near * a)), (side, *(far * a)), (side, *(far * b)), (side, *(near * b)), grey))
        for p, q, r, s, grey in quads:
            points += [(p, q, r), (p, r, s)]
            colors += [(grey, grey, grey)] * 2
    return np.array(points, np.float32), np.array(colors, np.uint8)


def wheel_corners(points, wheels) -> np.ndarray:
    """points: (n, 3 corners, 3) of a car of 1 x 1 x 1. For each triangle: 0 part of the body, 1 of a front wheel, 2 of a rear one"""
    front, rear, long, high = wheels
    out = np.zeros(len(points), np.uint8)
    beside = (points[:, :, 0].min(1) > 0.28) | (points[:, :, 0].max(1) < -0.28)           # not the axle, which reaches from one side to the other
    for number, hub in ((1, front), (2, rear)):
        out[beside & (np.hypot((points[:, :, 1] - hub) / long, points[:, :, 2] / high - 1.0).max(1) < 1.05)] = number
    return out


class Other:
    """Somebody the Jetson has found (v32), with what is drawn of a cluster_scene.VehicleBox."""
    __slots__ = ("kind", "width_m", "length_m", "height_m", "forward_x", "forward_y", "primary", "cut_in", "body_color", "shade",
                 "model_key", "label", "source", "told_by", "absolute_speed_kph")

    def __init__(self, kind: str, size, forward=(0.0, 1.0), box=None, shade: float = 1.0, number: int = 0, speed: float | None = None) -> None:
        self.kind, self.shade = kind, shade
        self.width_m, self.length_m, self.height_m = size
        self.forward_x, self.forward_y = forward if box is None or not box.primary else (box.forward_x, box.forward_y)
        self.primary, self.cut_in = box is not None and box.primary, box is not None and box.cut_in
        self.body_color = (255, 255, 255) if box is None else box.body_color
        self.model_key, self.label, self.source = number, "", "picture"       # which of the coloured cars: always the same one
        self.told_by = "picture" if box is None else getattr(box, "source", "")               # v54: who knows his place, and how fast he is
        self.absolute_speed_kph = speed if box is None else getattr(box, "absolute_speed_kph", None)


class Kinds:
    """v37: what the picture has shown of those that the car's own sensors follow. A bus right before us fills the picture, and is found only now and
    then (in the EV6, 4 m behind one: not for 0.7 s and more, again and again). While the sensors follow the same one it stays a truck."""
    NEAR_M = 10.0             # so near it is kept as long as it is followed,
    KEPT_S, LOST_S = 10.0, 0.5   # farther off so long; and so long it may be missing altogether
    CAR_S = 1.0               # so long the picture must show somebody else

    def __init__(self) -> None:
        self.known: list[dict] = []

    def update(self, now: float, seen: list) -> list:
        """seen: (its rear end ahead, to the right, the kind that the picture shows now or None) each; what each is drawn as, or None"""
        pairs = sorted((abs(rear - one["rear"]) + 2.0 * abs(right - one["right"]), i, k) for i, (rear, right, _) in enumerate(seen)
                       for k, one in enumerate(self.known) if abs(rear - one["rear"]) < 2.0 and abs(right - one["right"]) < 1.0)
        met, taken = {}, set()
        for _, i, k in pairs:
            if i not in met and k not in taken:
                met[i] = self.known[k]
                taken.add(k)
        out = []
        for i, (rear, right, kind) in enumerate(seen):
            one = met.get(i)
            if one is None:
                if kind != "truck":
                    out.append(kind)
                    continue
                one = dict(shown=now, car=None)
                self.known.append(one)
            one.update(rear=rear, right=right, at=now)
            if kind == "truck" or kind is None and rear < self.NEAR_M:
                one["shown"] = now
            one["car"] = None if kind in (None, "truck") else now if one["car"] is None else one["car"]
            if one["car"] is not None and now - one["car"] >= self.CAR_S or now - one["shown"] > self.KEPT_S:
                self.known.remove(one)
                out.append(kind)
            else:
                out.append("truck")
        self.known = [one for one in self.known if 0.0 <= now - one["at"] <= self.LOST_S]
        return out


class Vans:
    """v53: a van or a minibus is no truck. The network takes one for a truck or for a car, but how large it is, the picture tells once the radar knows
    how far off: in the EV6 a Starex was 1.85 m wide and as high, a bus 2.55 m wide, and cars are a fifth wider than high."""
    LEAST = 5                                 # looks
    STAYS, COMES = (0.88, 1.5), (0.96, 1.12)   # how high for its width it is to stay one, and to become one; a small lorry is narrower
    WIDE, TALL = (1.5, 2.2), ((1.7, 2.9), (1.8, 2.4))    # m; the height to stay one: on a wet road he seems to go on below his
                                              # wheels; and to become one: an SUV is 1.75 m high at times
    CAR = 1.6, 0.9                            # no lorry is so low, and so low for its width
    LORRY = 0.15                              # so often the network has to call it one: a Range Rover is as large as a van, and hardly ever was
    SURE, SUV = 20, 2.1                       # and after so many looks one so low (m) that hardly ever was is none
    KEPT_S = 3.0

    def __init__(self) -> None:
        self.known: dict[int, dict] = {}

    def kind(self, now: float, one: dict, rear: float | None) -> str:
        """What he is, by what the network says and by his size"""
        van = self.update(now, one, rear)
        if van:
            return "van"
        size = self.known.get(one.get("id"))
        if one["kind"] != "truck" or size is None or size["looks"] < self.LEAST or size["wide"] >= self.WIDE[1]:
            return one["kind"]
        low = size["high"] < min(self.CAR[0], self.CAR[1] * size["wide"])
        slip = size["looks"] >= self.SURE and size["lorry"] < self.LORRY * size["looks"] and size["high"] < self.SUV
        return "car" if low or slip else "truck"

    def update(self, now: float, one: dict, rear: float | None) -> bool | None:
        """one: of ev6_cars.Others.view(); rear: how far off he is by the radar. Whether it is a van; None: not known"""
        self.known = {i: v for i, v in self.known.items() if now - v["at"] < self.KEPT_S}
        size, number = one.get("size"), one.get("id")
        if number not in self.known:              # he was lost for a moment, and has got another number
            before = [i for i, v in self.known.items() if now - v["at"] > 0.15 and abs(v["x"] - one["x"]) < 3.0 + 0.1 * one["x"] and abs(v["y"] - one["y"]) < 1.3]
            if before:
                self.known[number] = self.known.pop(before[0])
        old = self.known.get(number)
        if size and one["kind"] in ("car", "truck") and one["faces"] and (old is None or old["seen"] != one["seen"]) and 5.0 < (rear or size[2]) < 35.0:
            wide, high = size[0] * (rear or size[2]), size[1] * (rear or size[2])
            if old is None:
                old = self.known[number] = dict(wide=wide, high=high, looks=0, lorry=0, van=None, at=now, seen=None)
            part = max(0.15, 1.0 / (old["looks"] + 1))
            old["wide"], old["high"] = old["wide"] + (wide - old["wide"]) * part, old["high"] + (high - old["high"]) * part
            old["looks"], old["seen"], old["lorry"] = old["looks"] + 1, one["seen"], old["lorry"] + (one["kind"] == "truck")
            if old["looks"] >= self.LEAST:
                fits = self.WIDE[0] < old["wide"] < self.WIDE[1] and self.TALL[not old["van"]][0] < old["high"] < self.TALL[not old["van"]][1]
                least, most = self.STAYS if old["van"] else self.COMES
                taken = bool(old["van"]) or old["lorry"] >= self.LORRY * old["looks"]
                old["van"] = fits and taken and least < old["high"] / old["wide"] < most
        if old is None:
            return None
        old.update(at=now, x=one["x"], y=one["y"])
        return old["van"]


VAN = 1 << 30                 # instead of a number: he is a van and drawn as the coloured one


class Looks:
    """v48: which of the coloured cars somebody is drawn as. That went by the number of whoever followed him: the radar and the picture have numbers of
    their own, and give him a new one when they had lost him, so that an SUV became a van. Here it goes by his place."""
    KEPT_S = 3.0              # so long he may be missing

    def __init__(self) -> None:
        self.known: list[dict] = []

    def update(self, now: float, places: list, van: int | None = None, back=None) -> list:
        """places: (ahead, to the right, his number) each; the number that he is drawn by. van: the one that VAN stands for. back: {which of them: his
        number} of those who are known to go on from where they were drawn (v55)"""
        self.known = [one for one in self.known if 0.0 <= now - one["at"] <= self.KEPT_S]
        pairs = sorted((abs(x - one["x"]) + 2.0 * abs(y - one["y"]), i, k) for i, (x, y, _) in enumerate(places) for k, one in enumerate(self.known)
                       if abs(x - one["x"]) < 2.5 + 0.1 * max(x, 0.0) and abs(y - one["y"]) < 1.5)
        met, taken = {}, set()
        for _, i, k in pairs:
            if i not in met and k not in taken:
                met[i] = self.known[k]
                taken.add(k)
        out = []
        for i, (x, y, number) in enumerate(places):
            one = met.get(i)
            if one is None:
                one = dict(number=number if number == VAN or not back else back.get(i, number))
                self.known.append(one)
            elif number == VAN:
                one["number"] = VAN
            elif back and i in back:
                one["number"] = back[i]
            one.update(x=x, y=y, at=now)
            out.append(van if one["number"] == VAN and van is not None else one["number"])
        return out


class Places:
    """v54: where somebody is drawn. The radar and the picture take turns in telling of him and differ by metres, and the corner radars let those who
    stand wander about. He goes on from where he was drawn, and while he and we stand he stays there."""
    LOST_S, EASE_S = 0.65, 0.4
    KNOWN_S, STAYS_S = 0.4, 0.35              # v55: whoever was there so long is drawn on so long when nobody tells of him, and is gone after LOST_S
    STILL_KPH, GOES_KPH = 2.0, 5.0            # he stands below the one, and goes above the other
    JUMP_M = 1.5                              # the same one tells of him, but farther off than he can have gone

    def __init__(self) -> None:
        self.known: list[dict] = []
        self.last: float | None = None
        self.ones: list[dict] = []
        self.back: dict = {}                      # v55: whoever was drawn before: as he was
        self.wheels: list[tuple[float, float]] = []        # of each of the last update: how far his wheels have turned, rad; his speed, km/h

    def update(self, now: float, places: list, standing: bool, kph: float = 0.0) -> list:
        """places: (his rear end ahead, to the right, by whom, his speed in km/h or None, whether he is the one before us) each; where he is drawn. kph: our speed"""
        dt = 0.0 if self.last is None else min(max(now - self.last, 0.0), 0.3)
        self.last = now
        self.known = [one for one in self.known if 0.0 <= now - one["at"] <= self.LOST_S]

        def goes_on(one) -> None:                 # v55: where he is by now, when nobody tells of him
            goes = 0.0 if one["still"] else (one["pace"] or 0.0) * dt
            one.update(x=one["x"] + goes, raw=(one["raw"][0] + goes, one["raw"][1]), lost=True)
            one["turned"] = (one["turned"] + math.tau * ROLL_RPS * rolls(one["goes"]) * dt) % math.tau
        before = [one for one in self.known if not one["lost"]]
        for one in self.known:
            if one["lost"]:
                goes_on(one)
        pairs = sorted((abs(x - one["x"]) + 2.0 * abs(y - one["y"]), i, k) for i, (x, y, *_) in enumerate(places) for k, one in enumerate(self.known)
                       if abs(x - one["x"]) < 2.0 + 0.15 * max(x, 0.0) and abs(y - one["y"]) < 1.3)
        met, taken = {}, set()
        for _, i, k in pairs:
            if i not in met and k not in taken:
                met[i] = self.known[k]
                taken.add(k)
        here = {id(one) for one in met.values()}
        self.back = {i: one["box"] for i, one in met.items() if one["box"] is not None}
        for one in before:
            if id(one) not in here:
                goes_on(one)
        out, self.wheels, self.ones = [], [], []
        for i, (x, y, by, speed, lead) in enumerate(places):
            one = met.get(i)
            if one is None:
                one = dict(off=[0.0, 0.0], pace=None, still=False, kph=None, turned=0.0, goes=0.0, since=now, box=None, beside=())
                self.known.append(one)
            else:
                moved = x - one["raw"][0], y - one["raw"][1]
                one["still"] = standing and not lead and speed is not None and abs(speed) < (self.GOES_KPH if one["still"] else self.STILL_KPH)
                far = math.hypot(one["off"][0] - moved[0], one["off"][1] - moved[1]) > 2.0 + 0.15 * max(x, 0.0)
                held = one["still"] and not far
                usual = one["pace"] * dt if one["pace"] is not None else moved[0]
                jump = abs(moved[0] - usual) > self.JUMP_M + 0.6 * abs(usual) or abs(moved[1]) > 0.5 * self.JUMP_M
                if held:
                    one["off"] = [off - m for off, m in zip(one["off"], moved)]
                elif jump or by != one["by"]:
                    one["off"] = [one["off"][0] - moved[0] + usual, one["off"][1] - moved[1]]
                elif dt > 0.0:
                    pace = moved[0] / dt
                    one["pace"] = pace if one["pace"] is None else one["pace"] + (pace - one["pace"]) * min(1.0, dt / 0.3)
                if not held:
                    one["off"] = [off * math.exp(-dt / self.EASE_S) for off in one["off"]]
            one.update(raw=(x, y), x=x + one["off"][0], y=y + one["off"][1], by=by, at=now, lost=False)
            out.append((one["x"], one["y"]))
            self.ones.append(one)
            if speed is None:                     # nobody tells: as he comes nearer or not, else as we do
                speed = kph + 3.6 * (one["pace"] or 0.0)
            one["kph"] = speed if one["kph"] is None else one["kph"] + (speed - one["kph"]) * min(1.0, dt / 0.3)
            goes = 0.0 if one["still"] or abs(one["kph"]) < STANDS_KPH else abs(one["kph"])
            one["turned"] = (one["turned"] + math.tau * ROLL_RPS * rolls(goes) * dt) % math.tau
            one["goes"] = goes
            self.wheels.append((one["turned"], goes))
        return out

    @staticmethod
    def instead(one: dict, middle: float, other: dict, there: tuple) -> bool:
        """Whether the other is where he would be, or is he himself, farther on than was to be expected"""
        box, m, y = there
        aside = abs(one["y"] - y)
        if any(other is his for his in one["beside"]):       # the two were told of together: one behind the other, or the same one twice
            return abs(middle - m) < 0.35 * (one["box"].length_m + box.length_m) and aside < 0.5 * (one["box"].width_m + box.width_m)
        return (abs(middle - m) < 0.5 * (one["box"].length_m + box.length_m) + 0.5 and aside < 0.5 * (one["box"].width_m + box.width_m)
                or other["since"] == other["at"] and abs(middle - m) < 12.0 and aside < 1.5)

    def missing(self, now: float, drawn: list) -> list:
        """v55, after update(): (one like him, his middle ahead, to the right, his wheels) of those whom nobody has told of for a moment. The radar and
        the picture lose somebody for 0.1 to 0.4 s again and again. drawn: (box, middle, right) of the others, in the order of update()"""
        for one, (box, *_) in zip(self.ones, drawn):
            one.update(box=box, beside=self.ones)
        out = []
        for one in self.known:
            box, gone = one["box"], now - one["at"]
            if not one["lost"] or box is None or one["at"] - one["since"] < self.KNOWN_S:
                continue
            middle = one["x"] + box.length_m * 0.5
            if middle < NEAR_M or any(self.instead(one, middle, *there) for there in zip(self.ones, drawn)):
                one["box"] = None                 # until he is told of again
                continue
            shade = min(1.0, (self.LOST_S - gone) / (self.LOST_S - self.STAYS_S)) * getattr(box, "shade", 1.0)
            if shade <= 0.02:
                continue
            like = Other(getattr(box, "kind", "car"), (box.width_m, box.length_m, box.height_m), (box.forward_x, box.forward_y), None, shade, box.model_key,
                         one["goes"])
            like.body_color, like.label = box.body_color, box.label
            out.append((like, middle, one["y"], (one["turned"], one["goes"])))
        return out


class Roadside:
    """v54: what the corner radars tell of beside the road is often a post or a wall, and was drawn as a car on the pavement, in turn with whoever
    walked by there. What stands beyond the road's edge is a car only when the picture shows one, or lately did."""
    STANDS_KPH, BEYOND_M, KEPT_S = 3.0, 0.3, 3.0

    def __init__(self) -> None:
        self.cars: list[tuple[float, float, float]] = []       # when, ahead, to the right

    def update(self, now: float, vehicles: list, kinds: list, edges: tuple) -> list:
        """kinds: what the picture shows of each now, or None; edges: the left and the right one, lines or None. Which of them are to be drawn"""
        self.cars = [one for one in self.cars if 0.0 <= now - one[0] <= self.KEPT_S]
        out = []
        for (box, middle, right), kind in zip(vehicles, kinds):
            speed = getattr(box, "absolute_speed_kph", None)
            beyond = any(edge is not None and edge[0][0] <= middle <= edge[0][-1] and (right - float(np.interp(middle, *edge))) * sign > self.BEYOND_M
                         for edge, sign in zip(edges, (-1.0, 1.0)))
            if kind not in (None, "ped"):
                self.cars.append((now, middle, right))
            out.append(box.source != "cornerRadar" or box.primary or box.cut_in or speed is None or abs(speed) > self.STANDS_KPH or not beyond or
                       any(abs(x - middle) < 3.0 + 0.1 * middle and abs(y - right) < 1.2 for _, x, y in self.cars))
        return out


def pair(vehicles: list, found: list) -> dict:
    """{number in vehicles: number in found} of those who are in both"""
    near = []
    for i, (box, middle, right) in enumerate(vehicles):
        rear = middle - box.length_m * 0.5
        for k, one in enumerate(found):
            ahead, aside = abs(rear - one["x"]) / (3.5 + 0.18 * max(rear, 0.0)), abs(right - one["y"]) / (1.3 + 0.02 * max(rear, 0.0))
            if ahead < 1.0 and aside < 1.0:
                near.append((ahead + aside, i, k))
    pairs, taken = {}, set()
    for _, i, k in sorted(near):
        if i not in pairs and k not in taken:
            pairs[i] = k
            taken.add(k)
    return pairs


def joined(vehicles: list, found: list, sizes: dict, kinds: Kinds | None = None, now: float = 0.0, vans: Vans | None = None) -> list:
    """vehicles: (box, its middle ahead, to the right) that the car's own sensors tell of; found: ev6_cars.Others.view(). Who is in both
    keeps his place, which the radar knows better, and is drawn as what the picture shows; who is only in the picture is added."""
    pairs = pair(vehicles, found)
    taken = set(pairs.values())
    if vans is not None:
        rears = {k: vehicles[i][1] - vehicles[i][0].length_m * 0.5 for i, k in pairs.items()}
        found = [dict(one, kind=vans.kind(now, one, rears.get(k))) for k, one in enumerate(found)]
    shown = [found[pairs[i]]["kind"] if i in pairs else None for i in range(len(vehicles))]
    if kinds is not None:
        shown = kinds.update(now, [(middle - box.length_m * 0.5, right, kind) for (box, middle, right), kind in zip(vehicles, shown)])
    out = []
    for (box, middle, right), kind in zip(vehicles, shown):
        if kind == "van":
            out.append((dataclasses.replace(box, model_key=VAN), middle, right))
        elif kind in (None, "car"):
            out.append((box, middle, right))
        else:
            other = Other(kind, sizes[kind], (box.forward_x, box.forward_y), box)
            out.append((other, middle + (other.length_m - box.length_m) * 0.5, right))
    for k, one in enumerate(found):
        if k in taken:
            continue
        size = sizes[one["kind"]]
        forward = (0.0, float(one["faces"])) if one["faces"] else (0.0, 1.0) if one["kind"] == "ped" else \
                  (math.copysign(1.0, one["across"]), 0.0)
        deep = size[1] if one["faces"] or one["kind"] == "ped" else size[0]     # seen from the side
        middle = one["x"] + deep * 0.5
        # the same one twice, a little farther apart than above, is worse than one too few
        double = any(abs(middle - m) < 0.5 * (size[1] + box.length_m) + 1.0 and abs(one["y"] - r) < 0.5 * (size[0] + box.width_m)
                     for box, m, r in vehicles)
        if not double and NEAR_M < middle < 110.0 and abs(one["y"]) < 9.0:
            van = one["kind"] == "van"
            out.append((Other("car" if van else one["kind"], size, forward, None, one["shade"], VAN if van else int(one.get("id", 0)),
                              math.hypot(one.get("speed", 0.0), one["across"]) * 3.6), middle, one["y"]))
    return out


def grid_triangles(grid: Grid) -> Grid:
    """The corners of a grid's triangles."""
    points, colors = grid
    rows, columns = points.shape[:2]
    first = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).reshape(-1, 1)
    index = (first + np.array([0, 1, columns + 1, 0, columns + 1, columns])).reshape(-1)
    return points.reshape(-1, 2)[index], colors.reshape(-1, 4)[index]
