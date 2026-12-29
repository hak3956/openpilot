"""EV6 HUD patch v27: the "mode 3" driving layout - what to show and where, without raylib (see ev6_mode3_draw.py).

Adapted from HUD layout 3 of https://github.com/leehyuk1108/carrotpilot (branch WIP-FR: cluster_layout3.py, cluster_road.py,
cluster_lanes.py), MIT License, Copyright (c) 2018, Comma.ai, Inc. and the openpilot / carrotpilot contributors:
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

import math
import time
from dataclasses import dataclass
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


def arrival_text(seconds: float, now: float | None = None) -> str:
    at = time.localtime((time.time() if now is None else now) + max(0.0, seconds))
    return f"{at.tm_hour % 12 or 12}:{at.tm_min:02d}"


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

    def update(self, state, metric: bool, now: float) -> None:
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


# --- the road --------------------------------------------------------------------------------------------------------------
# Metres: x to the right and y ahead of the model's origin (the device behind the windscreen), as modelV2 gives them.
CENTER_X, HORIZON_Y = 960.0, 112.0
EYE_UP = 7.0
REAR_M, FRONT_M = -3.2, 1.48                      # our car: 4.68 m from its rear to its front bumper
EYE_BACK = 13.2                                    # the eye is so far behind our rear
FOCAL = (370.0 - HORIZON_Y) * EYE_BACK / EYE_UP    # which puts our rear's lower edge at y 370
EYE_Y = REAR_M - EYE_BACK
NEAR_M, FAR_M = -7.4, 130.0
FIELD_LEFT, FIELD_RIGHT, FIELD_FADE = 604.0, 1316.0, 118.0
# even steps on the panel, not on the road
_Z = 1.0 / np.linspace(1.0 / (NEAR_M - EYE_Y), 1.0 / (FAR_M - EYE_Y), 56)
AHEAD_M = _Z + EYE_Y

ROAD = (22, 25, 31)
EDGE = (128, 114, 98)
LINE = (226, 232, 240)
PATHS = {"both": ((78, 168, 232), (46, 140, 218)), "steer": ((124, 240, 208), (72, 200, 160)),
         "hand": ((205, 212, 222), (150, 158, 170))}


def project(right, ahead, up=0.0) -> np.ndarray:
    z = np.maximum(np.asarray(ahead, float) - EYE_Y, 0.5)
    right, z, up = np.broadcast_arrays(np.asarray(right, float), z, np.asarray(up, float))
    return np.stack([CENTER_X + FOCAL * right / z, HORIZON_Y + FOCAL * (EYE_UP - up) / z], axis=-1)


def side_fade(px) -> np.ndarray:
    return smooth(np.minimum(px - FIELD_LEFT, FIELD_RIGHT - px) / FIELD_FADE)


def far_fade(ahead) -> np.ndarray:
    return np.clip(1.0 - (np.asarray(ahead) - 26.0) / (FAR_M - 26.0), 0.0, 1.0) ** 1.7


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


def ribbon(line, half_m: float, color, alpha: float, ahead: np.ndarray = AHEAD_M, thinnest: float = 0.8) -> Grid:
    """A painted line: at least so many px to each side, thinner ones only get paler."""
    y = ahead[ahead <= line[0][-1]]
    x = np.interp(y, *line)
    middle = project(x, y)
    half = FOCAL * half_m / (y - EYE_Y)
    wide = np.maximum(half, thinnest)
    points = np.repeat(middle[:, None], 2, axis=1)
    points[:, 0, 0] -= wide
    points[:, 1, 0] += wide
    seen = alpha * far_fade(y) * side_fade(middle[:, 0]) * np.sqrt(half / wide)
    return points, rgba(color, np.repeat(seen[:, None], 2, axis=1))


def dashed(line, odometer_m: float) -> Grid:
    """Strokes of 3 m every 8 m, which pass by as we drive: one ribbon that cannot be seen between them."""
    end = min(float(line[0][-1]), 90.0)
    starts = np.arange(NEAR_M - 3.0 - (odometer_m + NEAR_M - 3.0) % 8.0, end, 8.0)
    a, b = np.clip(starts, NEAR_M, end), np.clip(starts + 3.0, NEAR_M, end)
    points, colors = ribbon(line, 0.07, LINE, 0.80, (a[:, None] + (b - a)[:, None] * np.array([0.0, 0.0, 0.5, 1.0, 1.0])).reshape(-1))
    colors[0::5, :, 3] = colors[4::5, :, 3] = 0.0
    return points, colors


def between(left, right, color, alpha: float) -> Grid:
    """The ground between two lines."""
    y = AHEAD_M[AHEAD_M <= min(left[0][-1], right[0][-1])]
    a, b = project(np.interp(y, *left), y), project(np.interp(y, *right), y)
    columns = np.linspace(FIELD_LEFT, FIELD_RIGHT, 13)[None]
    px = np.concatenate([a[:, :1], np.clip(columns, a[:, :1], np.maximum(a[:, :1], b[:, :1])), b[:, :1]], axis=1)
    points = np.stack([px, np.broadcast_to(a[:, 1:], px.shape)], axis=-1)
    return points, rgba(color, alpha * side_fade(px) * far_fade(y)[:, None])


def path_kind(state) -> str:
    if not state.lfa_active:
        return "hand"
    return "both" if state.cruise_display_state == "engaged" else "steer"


def path_grid(state, stop_m: float | None) -> Grid | None:
    line = way(state.model_path)
    if line is None:
        return None
    end = min(float(line[0][-1]), 85.0 if stop_m is None else stop_m)
    start = FRONT_M + 0.2
    if end - start < 1.0:
        return None
    y = start + (end - start) * np.linspace(0.0, 1.0, 36) ** 1.8
    x = np.interp(y, *line)
    across = np.array([-0.86, -0.78, -0.78, 0.78, 0.78, 0.86])       # its rails are brighter than what is between
    light = np.array([0.0, 1.0, 0.55, 0.55, 1.0, 0.0])
    points = project(x[:, None] + across, y[:, None])
    near, far = PATHS[path_kind(state)]
    k = np.linspace(0.0, 1.0, len(y))[:, None, None]
    colors = np.empty((*points.shape[:2], 4))
    colors[..., :3] = np.asarray(near, float) * (1.0 - k) + np.asarray(far, float) * k
    seen = smooth((y - start) / 1.5) * np.clip((end - y) / max(2.0, (end - start) * 0.35), 0.0, 1.0) ** 0.8
    alpha = 0.85 if path_kind(state) != "hand" else 0.34
    colors[..., 3] = 255.0 * alpha * seen[:, None] * light * side_fade(points[..., 0])
    return points, colors


def road_grids(state, odometer_m: float, stop_m: float | None) -> list[Grid]:
    """The ground from the bottom to the top layer. Nothing here is guessed: a line the model does not see is not drawn."""
    lane = max(2.4, min(4.6, state.lane_width_m or 3.5))
    lines = []
    for mark in state.lanes:
        if mark.visible:
            line = way(mark.model_points, mark.model_lateral_shift_m) if mark.model_points else level(mark.offset * lane)
            if line is not None:
                lines.append((line, mark.style))
    lines.sort(key=lambda item: float(np.interp(8.0, *item[0])))
    left = way(state.left_road_edge_points, state.left_road_edge_lateral_shift_m or 0.0)
    right = way(state.right_road_edge_points, state.right_road_edge_lateral_shift_m or 0.0)
    out = []
    a, b = left or (lines[0][0] if lines else None), right or (lines[-1][0] if lines else None)
    if a is not None and b is not None:
        out.append(between(a, b, ROAD, 0.85))
    out.extend(ribbon(edge, 0.09, EDGE, 0.55) for edge in (left, right) if edge is not None)
    for line, style in lines:
        if style == "solid":
            out.append(ribbon(line, 0.07, LINE, 0.80))
        else:
            out.append(dashed(line, odometer_m))
    # Road marks (crosswalk, stop line, arrows) found by a Jetson belong here, above the lines and below the path.
    path = path_grid(state, stop_m)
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


class Other:
    """Somebody the Jetson has found (v32), with what is drawn of a cluster_scene.VehicleBox."""
    __slots__ = ("kind", "width_m", "length_m", "height_m", "forward_x", "forward_y", "primary", "cut_in", "body_color", "shade")

    def __init__(self, kind: str, size, forward=(0.0, 1.0), box=None, shade: float = 1.0) -> None:
        self.kind, self.shade = kind, shade
        self.width_m, self.length_m, self.height_m = size
        self.forward_x, self.forward_y = forward if box is None or not box.primary else (box.forward_x, box.forward_y)
        self.primary, self.cut_in = box is not None and box.primary, box is not None and box.cut_in
        self.body_color = (255, 255, 255) if box is None else box.body_color


def joined(vehicles: list, found: list, sizes: dict) -> list:
    """vehicles: (box, its middle ahead, to the right) that the car's own sensors tell of; found: ev6_cars.Others.view(). Who is in both
    keeps his place, which the radar knows better, and is drawn as what the picture shows; who is only in the picture is added."""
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
    out = []
    for i, (box, middle, right) in enumerate(vehicles):
        one = found[pairs[i]] if i in pairs else None
        if one is None or one["kind"] == "car":
            out.append((box, middle, right))
        else:
            other = Other(one["kind"], sizes[one["kind"]], (box.forward_x, box.forward_y), box)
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
            out.append((Other(one["kind"], size, forward, None, one["shade"]), middle, one["y"]))
    return out


def grid_triangles(grid: Grid) -> Grid:
    """The corners of a grid's triangles."""
    points, colors = grid
    rows, columns = points.shape[:2]
    first = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).reshape(-1, 1)
    index = (first + np.array([0, 1, columns + 1, 0, columns + 1, columns])).reshape(-1)
    return points.reshape(-1, 2)[index], colors.reshape(-1, 4)[index]
