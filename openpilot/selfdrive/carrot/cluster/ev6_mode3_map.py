"""EV6 HUD patch v29: the small road map of the "mode 3" layout - roads around the car, its place on them and its route.

Two programs. This file run by itself ("reader") listens to the car's position and the route, unpacks the map's tiles and follows
the car on them; a tile of a city takes 50 ms and more, and the drawing must not wait for it. Feed starts it and hands its
answers to ev6_mode3_draw.py. Without the map's file nothing is started and nothing is drawn. Get the file (80 MB) once:
    python3 /data/openpilot/openpilot/selfdrive/carrot/cluster/ev6_mode3_map.py download
Off, with the file there: touch /data/ev6_map_off

The map is made from OpenStreetMap data, (c) OpenStreetMap contributors, Open Database License (openstreetmap.org/copyright).
CarOnMap, Roads, tile_roads and what is drawn of them are adapted from https://github.com/leehyuk1108/carrotpilot (branch WIP-FR:
cluster_map.py, cluster_ar_draw.py, tools/jetlink/hud_map.py), MIT License, see ev6_mode3.py.

Places are in tiles of the map at zoom 15, x east and y south; ahead and right are metres.
"""
from __future__ import annotations

import hashlib
import math
import os
import pickle
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

MAP_FILE = Path(os.environ.get("EV6_MAP_FILE", "/data/navigation/kr-roads.pmtiles"))   # where that fork has it as well
OFF_FILE = Path("/data/ev6_map_off")
MAP_URL = "https://github.com/leehyuk1108/carrotpilot/releases/download/road-map-kr-20261222/kr-roads.pmtiles"
MAP_SIZE, MAP_SHA256 = 81551863, "f731b9b367f17fc59705f0de072a5e8571202809dcf39b298a9ea2759e0145c3"
KEEP_FREE = 3 << 30      # openpilot does not engage with a full disk
ZOOM = 15
EARTH_M = 40075016.686
TILES = 1 << 15
STEP_M = 22.0            # a road's points are at most this far apart, so that it can fade along its length
HOLD_S = 60.0            # without a position (a tunnel) the car goes on by its speed and yaw rate for so long
FIX_S = 2.5              # a position older than this says nothing about now
BLIND_S = 2.0            # driven so long without its turning being told, and where it heads is not known
GAP_S = 3.0              # longer without being drawn, and where it went meanwhile is not known
BEARING_MPS = 2.5        # slower, a position's bearing is noise
SURE, SURE_ANGLE, STEADY_RATE = 5, math.radians(12.0), math.radians(4.0)
FAR_M, FAR_S = 25.0, 1.0           # so far off and for so long: it is there. Before it has driven at a third of it, at once
ROUTE_M = 25.0           # nearer to its route than this, the car is on it
# (width px, brightness) at the car; the ways through parks and yards are left out
ROADS = {"trunk": (8.0, 140), "primary": (7.0, 135), "secondary": (6.0, 120), "tertiary": (4.6, 100),
         "residential": (2.6, 62), "unclassified": (2.6, 62), "living_street": (2.2, 50)}
HIGHWAY = (9.0, 150)
TUNNEL = 0.45
# v64: with a route the larger roads are only this bright, so that it stands out; the alleys are as always
ALLEYS, DIM = ("residential", "unclassified", "living_street"), 0.7
LANES_PX = (2.4, 1.15, 10.0)     # how wide a road is when the number of its lanes is known: so much, for each lane, at most


def metres_per_tile(latitude: float) -> float:
    return EARTH_M * math.cos(math.radians(latitude)) / TILES


@dataclass(frozen=True)
class Roads:
    """Every road around as one set of points; first are those with their road's next point behind them, thin roads first."""
    places: np.ndarray       # N x 2
    normals: np.ndarray      # N x 2, to the right of the road's direction, 1 tile long
    widths: np.ndarray
    lights: np.ndarray       # 0..1
    first: np.ndarray
    alleys: np.ndarray       # whether it is of a small road (v64)

    @staticmethod
    def join(parts: list[Roads]) -> Roads:
        parts = [part for part in parts if len(part.places)]
        if not parts:
            return NO_ROADS
        starts = np.cumsum([0, *(len(part.places) for part in parts[:-1])])
        first = np.concatenate([part.first + start for part, start in zip(parts, starts, strict=True)])
        widths = np.concatenate([part.widths for part in parts])
        return Roads(np.concatenate([part.places for part in parts]), np.concatenate([part.normals for part in parts]), widths,
                     np.concatenate([part.lights for part in parts]), first[np.argsort(widths[first], kind="stable")],
                     np.concatenate([part.alleys for part in parts]))


NO_ROADS = Roads(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), np.empty(0), np.empty(0, int), np.empty(0, bool))


def tile_roads(place: tuple[int, int], roads, lanes=None) -> Roads:
    """roads: vector_tile.decode_roads' of that tile. lanes: takes a place on a road and its direction there, gives how many lanes it has (v64)"""
    step = STEP_M / (EARTH_M * 0.8 / TILES)
    places, normals, widths, lights, first, alleys, count = [], [], [], [], [], [], 0
    for road in roads:
        style = HIGHWAY if road.kind == "highway" else ROADS.get(road.detail.removesuffix("_link"))
        if style is None:
            continue
        points = np.asarray(place, float) + np.asarray(road.points, float) / road.extent
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        if along[-1] <= 1e-6:
            continue
        keep = np.concatenate([[True], np.diff(along) > 1e-9])
        points, along = points[keep], along[keep]
        alley, wide = road.kind != "highway" and road.detail.removesuffix("_link") in ALLEYS, style[0]
        if lanes is not None and not alley and not road.detail.endswith("_link") and len(points) > 1:      # a ramp has those of the road beside it
            k = min(int(np.searchsorted(along, along[-1] / 2, "right")), len(points) - 1)
            number = lanes((points[k - 1] + points[k]) / 2, points[k] - points[k - 1])
            wide = min(LANES_PX[0] + LANES_PX[1] * number, LANES_PX[2]) if number else wide
        at = np.union1d(along, np.arange(0.0, along[-1], step))
        points = np.stack([np.interp(at, along, points[:, 0]), np.interp(at, along, points[:, 1])], axis=1)
        way = np.gradient(points, axis=0)
        way /= np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-12)[:, None]
        n = len(points)
        places.append(points)
        normals.append(np.stack([-way[:, 1], way[:, 0]], axis=1))
        widths.append(np.full(n, wide))
        alleys.append(np.full(n, alley))
        lights.append(np.full(n, style[1] / 255.0 * (TUNNEL if road.tunnel else 1.0)))
        first.append(np.arange(count, count + n - 1))
        count += n
    if not places:
        return NO_ROADS
    return Roads(np.concatenate(places), np.concatenate(normals), np.concatenate(widths), np.concatenate(lights), np.concatenate(first),
                 np.concatenate(alleys))


@dataclass(frozen=True)
class Here:
    t: float                 # on the comma's clock, as the pictures' own
    place: tuple[float, float]
    latitude: float
    bearing: float           # degrees from north, clockwise
    speed: float             # m/s
    arrived: float           # on this computer's clock


class CarOnMap:
    """The car's place and heading on the map. It goes by its own speed and turning, which are smooth and on time; the positions,
    which are late and point anywhere while it stands, only correct where it was when they were taken. It never slides: what is
    corrected to its side is a small part of the way it goes meanwhile."""

    def __init__(self) -> None:
        self.reset()
        self.blind = 0.0         # s driven while nobody told its turning
        self.seeing: float | None = None    # until when its heading was known then
        self.place: np.ndarray | None = None
        self.heading = 0.0       # radians from north, clockwise
        self.latitude = 0.0

    def reset(self) -> None:
        """It begins anew with the next position. The place stays, as the map may still be fading out."""
        self.lost = True
        self.last: float | None = None
        self.sure = 0            # positions in a row whose bearing was the heading while it drove
        self.fixed: float | None = None     # when the last position was taken
        self.far: float | None = None       # since when they say that it is somewhere else
        self.off, self.turn = np.zeros(2), 0.0       # still to be corrected
        self.moved, self.turned = np.zeros(2), 0.0   # corrected so far
        self.past: deque[tuple[float, np.ndarray, float, float]] = deque()   # t, place and heading without that, turn rate

    def update(self, here: Here | None, t: float, now: float, speed: float, yaw_rate: float | None, route: np.ndarray | None = None) -> bool:
        """t: now on the comma's clock; speed: negative in reverse; yaw_rate: None when it is not told. False: nobody knows where the car is."""
        if here is None or now - here.arrived >= HOLD_S:   # it may have come since now was read
            self.reset()
            return False
        if self.last is not None and not -1.0 < t - self.last < GAP_S:
            self.reset()
        dt = max(0.0, t - self.last) if self.last is not None else 0.0
        fresh = -1.0 < t - here.t < FIX_S            # the comma may have begun anew since
        if yaw_rate is None:
            yaw_rate, self.blind = 0.0, self.blind + (dt if abs(speed) > 0.3 else 0.0)
            self.seeing = t - dt if self.seeing is None else self.seeing
        elif self.blind < BLIND_S:
            self.blind, self.seeing = 0.0, None
        if self.blind > 0.5:
            old = self.fixed
            if here.t != old and here.t > self.seeing and here.speed > BEARING_MPS:   # taken since while it drove: it tells where it heads
                self.reset()
                self.blind, self.seeing, dt = max(0.0, t - here.t), here.t, 0.0
            elif self.blind >= BLIND_S:
                self.reset()
                self.fixed = old
                return False
        if self.lost and not fresh:   # where it went on since then is not known any more
            return False
        self.last, self.latitude = t if self.last is None else max(t, self.last), here.latitude
        metre = 1.0 / metres_per_tile(here.latitude)
        if self.lost:
            self.lost, self.place, self.heading = False, np.asarray(here.place, float), math.radians(here.bearing)
            if here.t < self.last:   # it was there then, and is further on by now
                self.past.append((here.t, self.place, self.heading, yaw_rate))
                self.place = self.place + here.speed * (t - here.t) * metre * _way(self.heading)
        else:
            self.place = self.place + speed * dt * metre * _way(self.heading + yaw_rate * dt * 0.5)
            self.heading += yaw_rate * dt
        self.past.append((self.last, self.place - self.moved, self.heading - self.turned, yaw_rate))
        while self.past[-1][0] - self.past[0][0] > FIX_S + 1.0:
            self.past.popleft()
        if fresh and here.t != self.fixed:
            self.fixed = here.t
            self._fix(here, speed, yaw_rate, metre, route)
        self._correct(dt, speed, metre)
        return True

    def _then(self, t: float, speed: float, yaw_rate: float, metre: float) -> tuple[np.ndarray, float]:
        """Where it was, or will be, at t."""
        late = t - self.past[-1][0]
        if late >= 0.0:
            return self.place + speed * min(late, 0.5) * metre * _way(self.heading), self.heading + yaw_rate * min(late, 0.5)
        after = next((i for i, one in enumerate(self.past) if one[0] >= t), 0)
        (t0, place0, heading0, _), (t1, place1, heading1, _) = self.past[max(0, after - 1)], self.past[after]
        k = (t - t0) / (t1 - t0) if t1 > t0 and t > t0 else 0.0
        return place0 + (place1 - place0) * k + self.moved, heading0 + (heading1 - heading0) * k + self.turned

    def _fix(self, here: Here, speed: float, yaw_rate: float, metre: float, route: np.ndarray | None) -> None:
        place, heading = self._then(here.t, speed, yaw_rate, metre)
        bearing, target = math.radians(here.bearing), np.asarray(here.place, float)
        lane = None
        if route is not None:
            lane = beside_route(target, bearing if here.speed > BEARING_MPS else heading if self.sure >= SURE else None, route, metre)
        if here.speed > BEARING_MPS and speed > BEARING_MPS * 0.5:
            # Its bearing is that of the last second or so: in a turn it says where the car no longer goes.
            if self.sure < SURE or max(abs(one[3]) for one in self.past if one[0] > here.t - 1.5) < STEADY_RATE:
                self.turn = _angle(bearing - heading)
                self.sure = min(SURE, self.sure + 1) if abs(self.turn) < SURE_ANGLE else self.sure if self.sure >= SURE else 0
        elif self.sure < SURE and lane is not None and abs(speed) < 0.3:   # it has not driven yet: along its route, as nothing else says
            self.turn = _angle(lane[1] - heading)
        if lane is not None:
            target = target + lane[0]
        self.off = target - place
        away = float(np.hypot(*self.off)) / metre
        if away <= (FAR_M if self.sure >= SURE else FAR_M / 3.0):
            self.far = None
        elif self.far is None:
            self.far = here.t
        if self.far is not None and (here.t - self.far >= FAR_S or self.sure < SURE):
            self.moved, self.place, self.off, self.far = self.moved + self.off, self.place + self.off, np.zeros(2), None

    def _correct(self, dt: float, speed: float, metre: float) -> None:
        turn = self.turn * (1.0 - math.exp(-dt / (1.5 if self.sure >= SURE and abs(self.turn) < math.radians(25.0) else 0.25)))
        way = _way(self.heading)
        side = np.array([-way[1], way[0]])
        went, k = abs(speed) * dt * metre, 1.0 - math.exp(-dt / 1.0)
        ahead, right = float(self.off @ way) * k, float(self.off @ side) * k
        share = min(0.2, 0.05 + 0.006 * abs(float(self.off @ side)) / metre)      # of its way: 3 to 11 degrees
        move = min(max(ahead, -0.4 * went), 0.4 * went) * way + min(max(right, -share * went), share * went) * side
        self.place, self.moved, self.off = self.place + move, self.moved + move, self.off - move
        self.heading, self.turned, self.turn = self.heading + turn, self.turned + turn, self.turn - turn

    def flat(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Metres ahead of the car and to its right."""
        away = (places - self.place) * metres_per_tile(self.latitude)
        s, c = math.sin(self.heading), math.cos(self.heading)
        return away[:, 0] * s - away[:, 1] * c, away[:, 0] * c + away[:, 1] * s


def part_of(roads: Roads, first: np.ndarray) -> Roads:
    """Only the pieces that begin at first."""
    used = np.zeros(len(roads.places), bool)
    used[first] = used[first + 1] = True
    used = np.flatnonzero(used)
    place = np.empty(len(roads.places), int)
    place[used] = np.arange(len(used))
    return Roads(roads.places[used], roads.normals[used], roads.widths[used], roads.lights[used], place[first], roads.alleys[used])


def _way(heading: float) -> np.ndarray:
    return np.array([math.sin(heading), -math.cos(heading)])


def _angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def beside_route(place: np.ndarray, heading: float | None, route: np.ndarray, metre: float) -> tuple[np.ndarray, float] | None:
    """The way from a position to the route beside it, and the route's heading there; None away from it or going another way."""
    if len(route) < 2:
        return None
    a, step = route[:-1] - place, np.diff(route, axis=0)
    share = np.clip(-(a * step).sum(axis=1) / np.maximum((step ** 2).sum(axis=1), 1e-18), 0.0, 1.0)
    near = a + share[:, None] * step
    away = np.hypot(near[:, 0], near[:, 1]) / metre
    way = np.arctan2(step[:, 0], -step[:, 1])
    i = int(np.argmin(away if heading is None else away + 2.0 * ROUTE_M * (np.cos(way - heading) < 0.6)))
    if away[i] >= ROUTE_M or (heading is not None and math.cos(way[i] - heading) < 0.6):
        return None
    return near[i] * min(1.0, (ROUTE_M - away[i]) / 8.0), float(way[i])


ROUND = np.hanning(9)[1:-1] / np.hanning(9).sum()     # over 21 m of a corner


def route_ahead(car: CarOnMap, route: np.ndarray, end_m: float = 620.0, off_m: float = 40.0) -> np.ndarray | None:
    """(ahead, right) every 3 m from the car on along its route, its corners round; None when the car is not on it."""
    if len(route) < 2:
        return None
    points = np.stack(car.flat(route), axis=1)
    a, step = points[:-1], np.diff(points, axis=0)
    long2 = np.maximum((step ** 2).sum(axis=1), 1e-9)
    share = np.clip(-(a * step).sum(axis=1) / long2, 0.0, 1.0)
    away = np.hypot(*(a + share[:, None] * step).T)
    away = away + 25.0 * (step[:, 0] < 0.0)        # rather the part that goes the car's way, where the route comes back beside itself
    i = int(np.argmin(away))
    if np.hypot(*(a[i] + share[i] * step[i])) > off_m:
        return None
    # Onto it at a flat angle: the next point may be half a kilometre on.
    size = math.sqrt(long2[i])
    onto = share[i] + max(12.0, 4.0 * float(np.hypot(*(a[i] + share[i] * step[i])))) / size
    rest = np.concatenate([[[0.0, 0.0]], [a[i] + onto * step[i]] if onto < 1.0 else np.empty((0, 2)), points[i + 1:]])
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rest, axis=0).T))])
    if along[-1] < 3.0:
        return None
    at = np.arange(0.0, min(along[-1], end_m), 3.0)
    line = np.stack([np.interp(at, along, rest[:, 0]), np.interp(at, along, rest[:, 1])], axis=1)
    wide = np.concatenate([line[:1].repeat(3, axis=0), line, line[-1:].repeat(3, axis=0)])
    return np.stack([np.convolve(wide[:, k], ROUND, "valid") for k in (0, 1)], axis=1)
# --- how it looks -----------------------------------------------------------------------------------------------------------
CX, CY = 1650.0, 396.0             # the car on the panel
EYE_M, SCALE = 135.0, 1.7           # the map leans: seen from so far behind the car; px a metre has there (v36: closer than before)
RISE, TOP, TOP_FADE = (400.0, 250.0), (84.0, 184.0), (40.0, 26.0)     # how high it goes: alone, and below the next turn
ROAD_RGB, ROUTE_RGB, GROUND_RGB = (206, 216, 232), (92, 170, 255), (6, 9, 15)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def on_panel(ahead: np.ndarray, right: np.ndarray, low: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points on the panel, how large things are there (1 at the car) and how much of them is seen.
    low: 1 below a turn, 0 with the whole height."""
    rise, top, fade = (a + (b - a) * low for a, b in (RISE, TOP, TOP_FADE))
    size = EYE_M / np.maximum(EYE_M + ahead, 20.0)
    x, y = CX + right * size * SCALE, CY - (1.0 - size) * rise
    seen = ((1.0 - smoothstep((ahead - 230.0) / 260.0)) * smoothstep((y - top) / fade) * smoothstep((ahead + 34.0) / 30.0)
            * (1.0 - smoothstep((np.abs(x - CX) - 150.0) / 105.0)))
    return np.stack([x, y], axis=1), size, seen


def band(points, half, rgb, alpha) -> tuple[np.ndarray, np.ndarray]:
    """A line of so many px to each side as a grid (ev6_mode3.Grid)."""
    way = np.gradient(points, axis=0)
    way /= np.maximum(np.hypot(way[:, 0], way[:, 1]), 1e-6)[:, None]
    side = np.stack([-way[:, 1], way[:, 0]], axis=1) * np.broadcast_to(half, len(points))[:, None]
    colors = np.empty((len(points), 2, 4))
    colors[..., :3], colors[..., 3] = rgb, 255.0 * np.asarray(alpha)[:, None]
    return np.stack([points - side, points + side], axis=1), colors


@dataclass(frozen=True)
class View:
    """The car's place and heading at one moment, as CarOnMap has them."""
    place: np.ndarray
    heading: float
    latitude: float

    flat = CarOnMap.flat


class Quiet:
    """v64: how quiet the map is, 0 to 1: with a route its larger roads are dim. A route that is made anew changes nothing."""
    SURE_S, HOLD_S, FADE_S = 0.5, 5.0, 0.8

    def __init__(self) -> None:
        self.k, self.wanted, self.other = 0.0, False, 0.0

    def update(self, dt: float, route: bool) -> float:
        self.other = 0.0 if route == self.wanted else self.other + dt
        if self.other >= (self.SURE_S if route else self.HOLD_S):
            self.wanted, self.other = route, 0.0
        step = dt / self.FADE_S
        self.k = min(1.0, self.k + step) if self.wanted else max(0.0, self.k - step)
        return self.k


def road_triangles(car, roads: Roads, alpha: float, low: float = 1.0, quiet: float = 0.0) -> tuple[np.ndarray, np.ndarray] | None:
    """The corners of all triangles and their colours."""
    if quiet > 0.0:
        roads = replace(roads, lights=roads.lights * np.where(roads.alleys, 1.0, 1.0 - (1.0 - DIM) * quiet))
    if not len(roads.first):
        return None
    ahead, right = car.flat(roads.places)
    near = (ahead > -40.0) & (ahead < 495.0) & (np.abs(right) < 640.0)
    first = roads.first[near[roads.first] | near[roads.first + 1]]
    if not len(first):
        return None
    points, size, seen = on_panel(ahead, right, low)
    first = first[(seen[first] > 0.0) | (seen[first + 1] > 0.0)]
    if not len(first):
        return None
    # the road's own right-hand side as it looks there, a metre of it
    s, k = math.sin(car.heading), math.cos(car.heading)
    nx, ny = roads.normals.T
    side = on_panel(ahead + nx * s - ny * k, right + nx * k + ny * s, low)[0] - points
    side /= np.maximum(np.hypot(side[:, 0], side[:, 1]), 1e-6)[:, None]
    side *= (roads.widths * np.clip(size * 1.6, 0.4, 2.5) * 0.5)[:, None]
    a, b = points - side, points + side
    ground = np.asarray(GROUND_RGB, float)      # mixed here, not by the GPU: no knots at the crossings
    paint = np.empty((len(points), 4))
    paint[:, :3] = ground + (np.asarray(ROAD_RGB, float) - ground) * roads.lights[:, None]
    paint[:, 3] = 255.0 * alpha * seen
    then = first + 1
    corners = np.stack([a[first], b[first], b[then], a[first], b[then], a[then]], axis=1).reshape(-1, 2)
    return corners, paint[np.stack([first, first, then, first, then, then], axis=1).reshape(-1)]


def route_grids(car, route: np.ndarray, alpha: float, low: float = 1.0) -> list:
    line = route_ahead(car, route)
    if line is None:
        return []
    points, size, seen = on_panel(line[:, 0], line[:, 1], low)
    last = int(np.count_nonzero(np.cumsum(seen <= 0.0) == 0))
    if last < 2:
        return []
    points, size, seen = points[:last], np.clip(size[:last], 0.3, 2.0), seen[:last] * alpha
    return [band(points, 13.0 * size, ROUTE_RGB, 0.22 * seen), band(points, 7.5 * size, ROUTE_RGB, seen)]


# --- the drawing program's side ------------------------------------------------------------------------------------------------
class Feed:
    """What the reader told last. view() never waits. The reader is started when somebody looks and ends when nobody does."""
    FRESH_S, IDLE_S, AGAIN_S, LONGEST_S = 1.5, 20.0, 30.0, 600.0

    def __init__(self) -> None:
        self.pose = None         # (when, place, heading, latitude, m/s, rad/s to the right)
        self.roads = NO_ROADS
        self.route = np.empty((0, 2))
        self.junctions = None    # v41, on a Jetson: jetson/ev6_junctions.py
        self.process = None
        self.asked = self.look_at = self.start_at = -math.inf
        self.wait = self.AGAIN_S
        self.wanted = False

    def view(self, now: float) -> View | None:
        """Where the car is now; None: not known, or there is no map."""
        self.asked = now
        if now >= self.look_at:
            self.look_at = now + 5.0
            self.wanted = os.path.isfile(MAP_FILE) and not os.path.exists(OFF_FILE)      # closed to a Jetson's HUD (v33)
        if not self.wanted:
            self.stop()
            return None
        if self.process is None:
            if now >= self.start_at:
                self._start(now)
        elif self.process.poll() is not None:      # it ended by itself
            self.stop()
            self.start_at, self.wait = now + self.wait, min(self.LONGEST_S, self.wait * 2.0)
        pose = self.pose
        if pose is None or not -1.0 < now - pose[0] < self.FRESH_S:
            return None
        t, place, heading, latitude, speed, yaw_rate = pose
        dt = max(0.0, now - t)
        way = _way(heading + yaw_rate * dt * 0.5)
        return View(place + way * (speed * dt / metres_per_tile(latitude)), heading + yaw_rate * dt, latitude)

    def rest(self, now: float) -> None:
        """Another screen is there."""
        if self.process is not None and now - self.asked > self.IDLE_S:
            self.stop()

    def _start(self, now: float) -> None:
        root = str(Path(__file__).resolve().parents[4])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))}
        try:
            self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "reader"], cwd=root, env=env,
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except OSError as exc:
            print(f"EV6 map: {exc!r}", flush=True)
            self.start_at = now + self.LONGEST_S
            return
        threading.Thread(target=self._listen, args=(self.process,), name="ev6-map", daemon=True).start()

    def _listen(self, process) -> None:
        try:
            while True:
                kind, value = pickle.load(process.stdout)
                if process is not self.process:
                    return
                if kind == "pose":
                    self.pose = value
                elif kind == "roads":
                    self.roads = Roads(*value)
                elif kind == "route":
                    self.route = value
                elif kind == "junctions":
                    self.junctions = value
        except (EOFError, OSError, ValueError, pickle.UnpicklingError):
            pass                 # it has ended, view() sees to it
        finally:
            process.stdout.close()

    def stop(self) -> None:
        process, self.process, self.pose, self.junctions = self.process, None, None, None
        if process is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
            process.kill()       # it keeps nothing
            process.wait()


# --- the reader ----------------------------------------------------------------------------------------------------------------
SERVICES = ("carrotMan", "gpsLocation", "gpsLocationExternal", "navRoute", "carState", "cameraOdometry")
METRES = 6371000.0 * math.pi / 180.0    # a degree of latitude, as carrot_serv.estimate_position has it
MAX_TILE = 4 << 20


def tile_place(latitude, longitude):
    """Where it is on the map; numbers or arrays."""
    return ((np.asarray(longitude, float) + 180.0) / 360.0 * TILES,
            (1.0 - np.arcsinh(np.tan(np.radians(latitude))) / math.pi) / 2.0 * TILES)


class FileSource:
    """For navigation/pmtiles.py."""
    def __init__(self, path) -> None:
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size

    def read(self, offset, length):
        return os.pread(self.fd, length, offset)

    def prefetch(self, ranges):
        pass

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class Reader:
    ROUTE_S, NEW_M, REACH_M, ROUTE_AHEAD_M = 8.0, 60.0, 900.0, 1500.0

    def __init__(self, archive, decode, position, tell) -> None:
        """archive: PMTiles, decode: vector_tile.decode_roads, position: helpers.navigation_position, tell: takes (kind, value)."""
        self.archive, self.decode, self.position, self.tell = archive, decode, position, tell
        self.car, self.here = CarOnMap(), None
        self.tiles: dict[tuple[int, int], Roads] = {}
        self.told_at = None              # around which place the roads were told last
        self.route_id, self.route, self.route_told = 0, np.empty((0, 2)), 0.0
        self.junctions, self.junctions_at = None, 0.0        # v41: a finder of them, and when it is asked next

    def step(self, sm, now: float) -> None:
        self._position(sm, now)
        self._route(sm, now)
        speed, yaw_rate = self._goes(sm, now)
        if not self.car.update(self.here, now, now, speed, yaw_rate, self.route if len(self.route) else None):
            return
        self._tiles()
        place = (int(self.car.place[0]), int(self.car.place[1]))
        if place in self.tiles and any(len(roads.places) for roads in self.tiles.values()):
            self.tell(("pose", (now, self.car.place.copy(), self.car.heading, self.car.latitude, speed, yaw_rate or 0.0)))
        if now >= self.route_told + 1.0:
            self.route_told = now
            self.tell(("route", self._route_part()))
        if self.junctions is not None and now >= self.junctions_at:
            self._junctions(now)

    def _junctions(self, now: float) -> None:
        size = metres_per_tile(self.car.latitude)
        try:
            if not self.junctions.ready(self.car.place, size):
                return
            self.junctions_at = now + 1.0
            found = self.junctions.ahead(self.car.place, size, self.car.heading) if self.car.sure >= SURE else None
        except Exception as exc:                     # the map does without them
            print(f"EV6 map: junctions: {exc!r}", file=sys.stderr, flush=True)
            self.junctions_at, found = now + 30.0, None
        self.tell(("junctions", found))

    def _position(self, sm, now: float) -> None:
        position = self.position(sm)
        if position is None or (self.here is not None and position.fix_time == self.here.t):
            return
        # Carrot moves a position on by its last bearing, in a turn to the side of the road: back to where it was seen
        back = min(3.0, max(0.0, position.time - position.fix_time)) * position.speed
        bearing = math.radians(position.bearing)
        latitude = position.latitude - back * math.cos(bearing) / METRES
        longitude = position.longitude - back * math.sin(bearing) / (METRES * math.cos(math.radians(position.latitude)))
        self.here = Here(position.fix_time, tuple(map(float, tile_place(latitude, longitude))), latitude, position.bearing,
                         position.speed, now)

    @staticmethod
    def _goes(sm, now: float) -> tuple[float, float | None]:
        """m/s, less than 0 in reverse, and rad/s to the right, None: nobody tells."""
        speed, yaw_rate = 0.0, None
        if sm.valid["carState"] and now - sm.recv_time["carState"] < 1.0 and math.isfinite(sm["carState"].vEgo):
            speed = max(0.0, float(sm["carState"].vEgo))
            if str(sm["carState"].gearShifter) == "reverse":
                speed = -speed
        turn = sm["cameraOdometry"].rot
        if sm.valid["cameraOdometry"] and now - sm.recv_time["cameraOdometry"] < 1.0 and len(turn) == 3 and math.isfinite(turn[2]):
            yaw_rate = float(turn[2]) if abs(speed) > 0.3 else 0.0       # it does not turn where it stands
        return speed, yaw_rate

    def _route(self, sm, now: float) -> None:
        route = sm["navRoute"]
        fresh = sm.valid["navRoute"] and now - sm.recv_time["navRoute"] < self.ROUTE_S
        number = route.carrotRouteId if fresh and len(route.coordinates) >= 2 else 0
        if number == self.route_id:
            return
        self.route_id, self.route = number, np.empty((0, 2))
        if number:
            points = np.array([(c.latitude, c.longitude) for c in route.coordinates], float)
            if np.isfinite(points).all() and (np.abs(points) <= (85.0, 180.0)).all():
                self.route = np.stack(tile_place(points[:, 0], points[:, 1]), axis=1)

    def _route_part(self) -> np.ndarray:
        """From shortly behind the car on: the drawing need not go through all of a long one."""
        if len(self.route) < 2:
            return self.route
        metre = 1.0 / metres_per_tile(self.car.latitude)
        a, step = self.route[:-1] - self.car.place, np.diff(self.route, axis=0)
        share = np.clip(-(a * step).sum(axis=1) / np.maximum((step ** 2).sum(axis=1), 1e-18), 0.0, 1.0)
        away = np.hypot(*(a + share[:, None] * step).T) / metre
        way = np.arctan2(step[:, 0], -step[:, 1])
        first = int(np.argmin(away + 50.0 * (np.cos(way - self.car.heading) < 0.0)))
        along = np.cumsum(np.hypot(*step[first:].T)) / metre
        last = first + 2 + int(np.searchsorted(along, self.ROUTE_AHEAD_M))
        return self.route[max(0, first - 1):last]

    def _tiles(self) -> None:
        """Reads at most one tile and tells the roads around when there are others by now."""
        px, py = self.car.place
        around = sorted(((x, y) for x in range(int(px) - 1, int(px) + 2) for y in range(int(py) - 1, int(py) + 2)),
                        key=lambda tile: math.hypot(tile[0] + 0.5 - px, tile[1] + 0.5 - py))
        for tile in [tile for tile in self.tiles if tile not in around]:
            del self.tiles[tile]
        missing = next((tile for tile in around if tile not in self.tiles), None)
        if missing is not None:
            self.tiles[missing] = self._read(missing)
        reach = 1.0 / metres_per_tile(self.car.latitude)
        if missing is not None or self.told_at is None or np.abs(self.car.place - self.told_at).max() > self.NEW_M * reach:
            self.told_at = self.car.place
            roads = Roads.join(list(self.tiles.values()))
            near = (np.abs(roads.places - self.car.place) < self.REACH_M * reach).all(axis=1)
            part = part_of(roads, roads.first[near[roads.first] | near[roads.first + 1]]) if len(roads.first) else roads
            self.tell(("roads", (part.places, part.normals, part.widths, part.lights, part.first, part.alleys)))

    def _lanes(self):
        """v64: for tile_roads, where there is a map of lanes (v63, on a Jetson)"""
        links, size = getattr(self.junctions, "links", None), metres_per_tile(self.car.latitude)
        if links is None:
            return None

        def lanes(place, way) -> int:
            try:
                return sum(links.at(place, math.atan2(-way[1], way[0]), size, None) or (0,))
            except Exception as exc:             # then it is as wide as roads of its kind
                print(f"EV6 map: lanes: {exc!r}", file=sys.stderr, flush=True)
                return 0
        return lanes

    def _read(self, tile: tuple[int, int]) -> Roads:
        try:
            found = self.archive.locate(ZOOM, *tile)
            if not found:
                return NO_ROADS
            unpack = zlib.decompressobj(wbits=31)
            data = unpack.decompress(self.archive.read(*found), MAX_TILE)
            return tile_roads(tile, self.decode(data), self._lanes()) if unpack.eof else NO_ROADS
        except (ValueError, IndexError, EOFError, zlib.error, UnicodeDecodeError) as exc:
            print(f"EV6 map: tile {tile}: {exc!r}", file=sys.stderr, flush=True)
            return NO_ROADS


def read_forever() -> None:
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                    # whatever a library prints must not come between the answers

    def end_with_parent() -> None:
        while sys.stdin.buffer.read(64):
            pass
        os._exit(0)

    threading.Thread(target=end_with_parent, daemon=True).start()
    if sys.platform == "linux":      # like mapsd: never beside the camera, the model or the controls
        try:
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            os.sched_setaffinity(0, os.sched_getaffinity(0) & {0, 1, 2, 3} or {0, 1, 2, 3})
        except OSError:
            pass
        os.nice(19)
    remote = os.environ.get("EV6_MAP_REMOTE")
    if remote:                       # v30, on a Jetson: from what the comma sends
        sys.path.insert(0, remote)
        from ev6_jetson_hud import map_source
        sm, navigation_position = map_source(SERVICES)
    else:
        import openpilot.cereal.messaging as messaging
        from openpilot.selfdrive.navigation.helpers import navigation_position
        sm = messaging.SubMaster(list(SERVICES))
    from openpilot.selfdrive.navigation.pmtiles import PMTiles
    from openpilot.selfdrive.navigation.vector_tile import decode_roads

    def tell(message) -> None:
        pickle.dump(message, out, pickle.HIGHEST_PROTOCOL)
        out.flush()

    reader = Reader(PMTiles(FileSource(MAP_FILE)), decode_roads, navigation_position, tell)
    if remote:
        from ev6_junctions import Junctions, lanes_beside
        reader.junctions = Junctions(reader.archive, decode_roads, ZOOM)
        reader.junctions.links = lanes_beside(MAP_FILE)      # v63
    while True:
        started = time.monotonic()
        sm.update(0)
        reader.step(sm, time.monotonic())
        time.sleep(max(0.02, 0.1 - (time.monotonic() - started)))


# --- the map's file --------------------------------------------------------------------------------------------------------------
def digest(path: Path) -> str:
    out = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            out.update(block)
    return out.hexdigest()


def download(path: Path = MAP_FILE, url: str = MAP_URL) -> int:
    if path.is_file() and path.stat().st_size == MAP_SIZE and digest(path) == MAP_SHA256:
        print("지도 파일이 이미 있습니다.")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    space = os.statvfs(path.parent)
    if space.f_bavail * space.f_frsize < KEEP_FREE + MAP_SIZE:
        print("저장 공간이 부족해서 받지 않았습니다.")
        return 1
    part = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=30) as answer, part.open("wb") as out:
            done = 0
            while block := answer.read(1 << 20):
                out.write(block)
                done += len(block)
                print(f"\r{done / 1e6:.0f} / {MAP_SIZE / 1e6:.0f} MB", end="", flush=True)
                if done > MAP_SIZE:
                    break
            out.flush()
            os.fsync(out.fileno())
        print()
        if part.stat().st_size != MAP_SIZE or digest(part) != MAP_SHA256:
            print("받은 파일이 올바르지 않아 지웠습니다. 다시 시도해 주세요.")
            return 1
        os.replace(part, path)
    except OSError as exc:
        print(f"\n받지 못했습니다: {exc}")
        return 1
    finally:
        part.unlink(missing_ok=True)
    print("완료: 모드 3 화면 오른쪽에 지도가 나옵니다.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["reader"]:
        read_forever()
    elif sys.argv[1:] == ["download"]:
        sys.exit(download())
    else:
        sys.exit("ev6_mode3_map.py download | reader")
