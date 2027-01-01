#!/usr/bin/env python3
"""EV6 HUD patch v20: send the car's status and finished trips to Home Assistant (webhook over HTTPS).

Installed as openpilot/selfdrive/carrot/ev6_ha_bridge.py and started by the manager (always_run).
Does nothing until /data/ev6_ha.json exists:

  {"url": "https://<home assistant>/api/webhook/<webhook id>"}

optional keys: "interval_s" (driving, default 15), "parked_interval_s" (default 120), "live_interval_s" (default 60).
- status  -> POST <url>        every interval while driving, every parked interval otherwise
- trips   -> POST <url>_trip   the trip so far every live interval while driving ("ended": false), again when the car
                               is switched off, and twice more once it is final, at least 20 min apart: Home
                               Assistant answers 200 even while it is starting and drops the data. Every trip has
                               an "id", so Home Assistant replaces it instead of adding it again.
- the last 100 trips stay in /data/ev6_ha_queue.jsonl; `touch /data/ev6_ha_resend` sends all of them again
- the comma can boot with a clock that is days behind: trips are timed with the monotonic clock and only sent after
  the time was checked against GPS or the server; "warn" lists what could not be checked (time, start_gps, end_gps)
- state of charge comes from CAN (message 762 byte 15 = SoC x 2, same as the parked HUD screen, v18)
- `touch /data/ev6_ha_off` stops sending (checked every few seconds)
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from email.utils import parsedate_to_datetime

CONFIG_PATH = "/data/ev6_ha.json"
OFF_FLAG = "/data/ev6_ha_off"
RESEND_FLAG = "/data/ev6_ha_resend"
STATE_PATH = "/data/ev6_ha_state.json"  # total distance, last position and the trip in progress (survives restarts)
QUEUE_PATH = "/data/ev6_ha_queue.jsonl"  # finished trips; keys starting with "_" are ours and are not sent
BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"

DEFAULT_INTERVAL_S = 15.0
DEFAULT_PARKED_INTERVAL_S = 120.0
DEFAULT_LIVE_INTERVAL_S = 60.0
CONFIG_READ_S = 5.0
HTTP_TIMEOUT_S = 8.0
TRIPS_KEPT = 100  # delivered trips kept on the device
QUEUE_MAX_TRIPS = 200  # including the ones not delivered yet
SEND_TIMES = 2
RESEND_GAP_S = 1200.0  # longer than Home Assistant takes to start and to save its states (every 15 min)
STATE_SAVE_S = 10.0
TRIP_RESUME_S = 600.0  # a restart within 10 min continues the same trip
TRIP_END_S = 60.0  # the trip is final after this long switched off; shorter gaps belong to the same trip
TRIP_MIN_KM = 0.1
CLOCK_STEP_S = 5.0
TIME_MIN, TIME_MAX = 1740096000.0, 2051222400.0  # 2025-02-21 .. 2035-01-01, same limits as timed.py
PATH_SPACING_M = 50.0
PATH_MAX_POINTS = 200  # keeps the trip attributes well under Home Assistant's 16 KB recorder limit

WARNING_CAN_ADDR, WARNING_CAN_BUS, WARNING_BYTES, WARNING_FROM = 0x165, 0, 24, 5       # v59
WARNING_MAX_AGE_S = 0.5
SOC_CAN_ADDR = 762  # 0x2FA, bus 0, byte 15 = SoC x 2 (0.5 % steps); see Ev6Battery in cluster_renderer.py
SOC_CAN_BUS = 0
SOC_BYTE = 15
SOC_REFRESH_S = 30.0
SOC_MAX_AGE_S = 600.0

GPS_MAX_AGE_S = 5.0
GPS_MAX_ERROR_M = 50.0
GPS_MAX_SPEED = 70.0  # m/s
GPS_JUMP_M = 30.0
GPS_SETTLE_FIXES = 3  # consecutive fixes that agree with each other
GPS_GAP_M = 200.0  # driving further than this without GPS makes the start / end position an estimate

KPH = 3.6
ENGAGED_MIN_SPEED = 1.0  # m/s; standing still does not count towards the auto-driving share


def soc_from_can(frames) -> float | None:
  for frame in frames:
    if frame.address == SOC_CAN_ADDR and frame.src == SOC_CAN_BUS and len(frame.dat) > SOC_BYTE:
      soc = frame.dat[SOC_BYTE] * 0.5
      if 0.0 <= soc <= 100.0:
        return soc
  return None


def warning_from_can(frames) -> tuple | None:
  """v59: the parking distance warning: the steps, 0 nothing .. 3 nearest or None, of the front left, middle, right and the rear left, middle,
  right. None: not in these frames. Found in recordings: 1 from about 120 cm on (only in the middle), 2 from 60, 3 from 30."""
  for frame in frames:
    if frame.address == WARNING_CAN_ADDR and frame.src == WARNING_CAN_BUS and len(frame.dat) == WARNING_BYTES:
      bits = int.from_bytes(frame.dat[WARNING_FROM:WARNING_FROM + 3], "little")
      steps = (bits >> shift & 7 for shift in (0, 3, 8, 11, 16, 19))
      return tuple(step if step <= 3 else None for step in steps)
  return None


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
  lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
  h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
  return 2 * 6371000.0 * math.asin(math.sqrt(h))


def load_json(path: str, default):
  try:
    with open(path, encoding="utf-8") as f:
      return json.load(f)
  except (OSError, ValueError):
    return default


def save_json(path: str, data) -> None:
  tmp = path + ".tmp"
  with open(tmp, "w", encoding="utf-8") as f:
    f.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False))
    f.flush()
    os.fsync(f.fileno())  # otherwise a power cut can leave an empty file behind
  os.replace(tmp, path)


def boot_id() -> str:
  try:
    with open(BOOT_ID_PATH, encoding="utf-8") as f:
      return f.read().strip()
  except OSError:
    return os.urandom(16).hex()


class Clock:
  """Wall-clock time on top of the monotonic clock, corrected once GPS or the server told the real time.

  The system clock itself can be days behind after booting and jumps when it gets corrected, so it is only the
  starting point. The server outranks GPS.
  """

  RANK = {"gps": 1, "server": 2}

  def __init__(self):
    self.offset = time.time() - time.monotonic()
    self.source = ""

  @property
  def verified(self) -> bool:
    return self.source != ""

  def now(self) -> float:
    return time.monotonic() + self.offset

  def sync(self, epoch: float, mono: float, source: str) -> float:
    """Returns by how many seconds the times taken so far have to be moved."""
    if self.RANK[source] <= self.RANK.get(self.source, 0) or not TIME_MIN < epoch < TIME_MAX:
      return 0.0
    self.source = source
    delta = epoch - mono - self.offset
    if abs(delta) < CLOCK_STEP_S:
      return 0.0
    self.offset += delta
    return delta


class GpsFilter:
  """Drops fixes that cannot be right: (0, 0), poor accuracy, or a jump no car can make."""

  def __init__(self):
    self._last: tuple[float, tuple[float, float]] | None = None
    self._agreeing = 0

  def update(self, mono: float, gps) -> tuple[float, float] | None:
    pos = (float(gps.latitude), float(gps.longitude))
    if (not gps.hasFix or not all(map(math.isfinite, pos)) or (abs(pos[0]) < 0.01 and abs(pos[1]) < 0.01)
        or gps.horizontalAccuracy > GPS_MAX_ERROR_M):  # 0 = not reported (gpsLocation)
      return None
    if self._last is not None:
      last_mono, last_pos = self._last
      agrees = haversine_m(last_pos, pos) <= GPS_MAX_SPEED * (mono - last_mono) + GPS_JUMP_M
      self._agreeing = self._agreeing + 1 if agrees else 0
    self._last = (mono, pos)
    return pos if self._agreeing >= GPS_SETTLE_FIXES - 1 else None


class Trip:
  """Accumulates one drive (ignition on -> off) from speed, GPS and the engaged state."""

  def __init__(self, trip_id: str, start_ts: float, soc: float | None, parked_pos: tuple[float, float] | None,
               time_ok: bool):
    self.id = trip_id
    self.start_ts = start_ts
    self.end_ts = start_ts
    self.time_ok = time_ok  # start_ts / end_ts are based on a checked clock
    self.ended = False
    self.distance_m = 0.0
    self.moving_s = 0.0
    self.engaged_m = 0.0
    self.max_speed = 0.0
    self.soc_start = soc
    self.soc_end = soc
    self.parked_pos = parked_pos  # where the car stood before; the start when GPS comes up late
    self.start_pos: tuple[float, float] | None = None
    self.end_pos: tuple[float, float] | None = None
    self.start_gps_ok = False
    self.no_gps_m = 0.0  # driven since the last fix
    self.path: list[list[float]] = []
    self._spacing = PATH_SPACING_M

  def update(self, now: float, dt: float, speed: float, engaged: bool, soc: float | None,
             pos: tuple[float, float] | None) -> None:
    self.end_ts = now
    step = max(speed, 0.0) * dt
    self.distance_m += step
    if speed > 0.3:
      self.moving_s += dt
    if engaged and speed > ENGAGED_MIN_SPEED:
      self.engaged_m += step
    self.max_speed = max(self.max_speed, speed)
    if soc is not None:
      if self.soc_start is None:
        self.soc_start = soc
      self.soc_end = soc
    if pos is None:
      self.no_gps_m += step
      return
    if self.start_pos is None:
      self._set_start(pos)
    self.end_pos = pos
    self.no_gps_m = 0.0
    if not self.path or haversine_m((self.path[-1][0], self.path[-1][1]), pos) >= self._spacing:
      self._add_to_path([pos])

  def _set_start(self, pos: tuple[float, float]) -> None:
    """First fix. After a longer way without GPS (garage) the parked position is the better start, if the distance
    driven since then fits."""
    self.start_pos = pos
    self.start_gps_ok = self.distance_m <= GPS_GAP_M
    if (not self.start_gps_ok and self.parked_pos is not None
        and haversine_m(self.parked_pos, pos) <= self.distance_m * 1.1 + 100.0):
      self.start_pos = self.parked_pos
      self._add_to_path([self.parked_pos])

  def _add_to_path(self, points) -> None:
    self.path += [[round(p[0], 5), round(p[1], 5)] for p in points]
    while len(self.path) > PATH_MAX_POINTS:
      self.path = self.path[::2] + ([self.path[-1]] if len(self.path) % 2 == 0 else [])
      self._spacing *= 2

  def shift(self, seconds: float) -> None:
    self.start_ts += seconds
    self.end_ts += seconds
    self.time_ok = True

  def join(self, later: Trip) -> None:
    """Continue this trip with the part recorded after the comma rebooted on the way."""
    self.end_ts, self.ended = later.end_ts, later.ended
    self.distance_m += later.distance_m
    self.moving_s += later.moving_s
    self.engaged_m += later.engaged_m
    self.max_speed = max(self.max_speed, later.max_speed)
    self.soc_start = later.soc_start if self.soc_start is None else self.soc_start
    self.soc_end = later.soc_end if later.soc_end is not None else self.soc_end
    if self.start_pos is None:
      self.start_pos, self.start_gps_ok = later.start_pos, False
    self.no_gps_m = later.no_gps_m if later.end_pos else self.no_gps_m + later.no_gps_m
    self.end_pos = later.end_pos or self.end_pos
    self._spacing = max(self._spacing, later._spacing)
    self._add_to_path(later.path)

  def report(self) -> dict:
    km = self.distance_m / 1000.0
    duration = max(self.end_ts - self.start_ts, 0.0)
    soc_used = None
    if self.soc_start is not None and self.soc_end is not None:
      soc_used = round(self.soc_start - self.soc_end, 1)
    start_pos = self.start_pos or self.parked_pos
    warn = [name for name, bad in (("time", not self.time_ok), ("start_gps", not self.start_gps_ok),
                                   ("end_gps", self.end_pos is None or self.no_gps_m > GPS_GAP_M)) if bad]
    return {
      "type": "trip",
      "id": self.id,
      "ended": self.ended,
      "warn": warn,
      "start_ts": round(self.start_ts),
      "end_ts": round(self.end_ts),
      "distance_km": round(km, 2),
      "duration_s": round(duration),
      "avg_kph": round(km / (self.moving_s / 3600.0), 1) if self.moving_s > 0 else 0.0,
      "max_kph": round(self.max_speed * KPH),
      "auto_pct": round(100.0 * self.engaged_m / self.distance_m) if self.distance_m > 0 else 0,
      "soc_start": self.soc_start,
      "soc_end": self.soc_end,
      "soc_used": soc_used,
      "start_lat": start_pos[0] if start_pos else None,
      "start_lon": start_pos[1] if start_pos else None,
      "end_lat": self.end_pos[0] if self.end_pos else None,
      "end_lon": self.end_pos[1] if self.end_pos else None,
      "path": self.path,
    }

  def to_dict(self) -> dict:
    return dict(self.__dict__)

  @classmethod
  def from_dict(cls, d: dict) -> Trip:
    # defaults first: a trip saved by an earlier version has fewer fields
    trip = cls(f"ts{round(d['start_ts'])}", d["start_ts"], None, None, False)
    trip.__dict__.update(d)
    for name in ("parked_pos", "start_pos", "end_pos"):
      pos = getattr(trip, name)
      setattr(trip, name, tuple(pos) if pos else None)
    return trip


class Sender:
  """Posts in its own thread so a slow hotspot never stalls the distance integration."""

  def __init__(self, clock: Clock, boot: str):
    self._clock = clock
    self._boot = boot
    self._lock = threading.Lock()
    self._wake = threading.Event()
    self._status: dict | None = None
    self._live: dict | None = None
    self._trips = self._read_queue()
    self.url = ""
    self.server_time: tuple[float, float] | None = None  # (epoch, monotonic) of the last answer
    threading.Thread(target=self._run, name="ev6-ha-send", daemon=True).start()

  def send_status(self, payload: dict) -> None:
    with self._lock:
      self._status = payload
    self._wake.set()

  def send_live(self, report: dict) -> None:
    """The trip so far; only the newest one matters, so it is not queued."""
    with self._lock:
      self._live = report
    self._wake.set()

  def queue_trip(self, report: dict) -> None:
    with self._lock:
      if self._live is not None and self._live["id"] == report["id"]:
        self._live = None
      self._trips = [t for t in self._trips if t["id"] != report["id"]]
      self._trips.append(report | {"_sent": 0, "_sent_ts": 0, "_boot": self._boot})
      delivered = [t["id"] for t in self._trips if t["_sent"] >= SEND_TIMES]
      drop = delivered[:max(len(self._trips) - TRIPS_KEPT, 0)]
      self._trips = [t for t in self._trips if t["id"] not in drop][-QUEUE_MAX_TRIPS:]
      self._write_queue()
    self._wake.set()

  def shift(self, seconds: float) -> None:
    """The clock was corrected: also move the finished trips of this boot that were timed before that."""
    with self._lock:
      trips = [t for t in self._trips if t["_boot"] == self._boot and "time" in t["warn"]]
      for t in trips:
        t["start_ts"] += round(seconds)
        t["end_ts"] += round(seconds)
        t["warn"].remove("time")
      if trips:
        self._write_queue()

  @staticmethod
  def _read_queue() -> list[dict]:
    trips = []
    try:
      with open(QUEUE_PATH, encoding="utf-8", errors="replace") as f:
        for line in f:
          try:
            t = json.loads(line)
            trips.append({"id": f"ts{t['start_ts']}", "ended": True, "warn": [], "_sent": 0, "_sent_ts": 0,
                          "_boot": ""} | t)
          except (ValueError, KeyError, TypeError):
            continue  # a damaged line must not take the other trips with it
    except OSError:
      pass
    return trips

  def _write_queue(self) -> None:
    save_json(QUEUE_PATH, "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in self._trips))

  def _next_trip(self, after: int) -> tuple[int, dict | None]:
    """Oldest trip that still has to be sent (again), from position 'after' on."""
    now = self._clock.now()
    with self._lock:
      for i, t in enumerate(self._trips[after:], after):
        if t["_sent"] < SEND_TIMES and (t["_sent"] == 0 or abs(now - t["_sent_ts"]) >= RESEND_GAP_S):
          return i, t
    return 0, None

  def _post(self, url: str, payload: dict) -> None:
    data = {k: v for k, v in payload.items() if not k.startswith("_")}
    req = urllib.request.Request(url, data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
      resp.read()
      mono = time.monotonic()
      try:
        epoch = parsedate_to_datetime(resp.headers["Date"]).timestamp()
      except (TypeError, ValueError):
        epoch = time.time()  # no usable header: online, so the system clock is the best there is
    self.server_time = (epoch, mono)

  def _check_resend_flag(self) -> None:
    if os.path.exists(RESEND_FLAG):
      os.remove(RESEND_FLAG)
      with self._lock:
        for t in self._trips:
          t["_sent"] = 0
        self._write_queue()

  def step(self) -> None:
    with self._lock:
      url, status, live = self.url, self._status, self._live
      self._status = self._live = None
    if not url:
      return
    if status is not None:
      self._post(url, status)  # first, because its answer also tells the time
    if not self._clock.verified:
      return
    self._check_resend_flag()
    i, trip = self._next_trip(0)
    while trip is not None:  # oldest first; each one counts as sent only after it was delivered
      self._post(url + "_trip", trip)
      with self._lock:
        trip["_sent"] += 1
        trip["_sent_ts"] = round(self._clock.now())
        self._write_queue()
      i, trip = self._next_trip(i)
    if live is not None and all(t["id"] != live["id"] for t in self._trips):  # not finished in the meantime
      self._post(url + "_trip", live)

  def _run(self) -> None:
    while True:
      self._wake.wait(30.0)
      self._wake.clear()
      try:
        self.step()
      except Exception as exc:
        print(f"ev6_ha_bridge: send failed: {exc}", flush=True)


class SocReader:
  """Latest state of charge from the 'can' stream; same sampling as the parked HUD screen."""

  def __init__(self):
    self._lock = threading.Lock()
    self._soc: float | None = None
    self._soc_time = 0.0
    threading.Thread(target=self._run, name="ev6-ha-soc", daemon=True).start()

  def get(self) -> tuple[float | None, float | None]:
    with self._lock:
      if self._soc is None:
        return None, None
      age = time.monotonic() - self._soc_time
      return (self._soc, age) if age <= SOC_MAX_AGE_S else (None, None)

  def _run(self) -> None:
    import openpilot.cereal.messaging as messaging

    sock = None
    while True:
      soc = None
      try:
        if sock is None:
          sock = messaging.sub_sock("can", conflate=True, timeout=200)
        deadline = time.monotonic() + 3.0  # the message comes at 10 Hz, one in ~10 'can' batches
        while soc is None and time.monotonic() < deadline:
          msg = messaging.recv_one(sock)
          if msg is not None:
            soc = soc_from_can(msg.can)
        if soc is not None:
          with self._lock:
            self._soc, self._soc_time = soc, time.monotonic()
      except Exception as exc:
        print(f"ev6_ha_bridge: CAN read failed: {exc}", flush=True)
        sock = None
      time.sleep(SOC_REFRESH_S if soc is not None else 5.0)


class CarReader(SocReader):
  """v59, for the Jetson's HUD: the state of charge and, while it is asked to watch, the warning around the car. One reader of 'can' for both."""

  def __init__(self):
    self._watched = threading.Event()
    self._steps: tuple | None = None
    self._steps_time = -math.inf
    super().__init__()

  def watch(self, on: bool) -> None:
    if on != self._watched.is_set():
      self._watched.set() if on else self._watched.clear()

  def warning(self) -> tuple | None:
    """As warning_from_can(). None: not watched, or the car does not tell."""
    with self._lock:
      steps, age = self._steps, time.monotonic() - self._steps_time
    return steps if self._watched.is_set() and age < WARNING_MAX_AGE_S else None

  def _run(self) -> None:
    import openpilot.cereal.messaging as messaging

    sock, due = None, time.monotonic()
    while True:
      try:
        if sock is None:
          sock = messaging.sub_sock("can", conflate=True, timeout=200)
        now = time.monotonic()
        if not self._watched.is_set() and now < due:
          self._watched.wait(min(5.0, due - now))
          continue
        msg = messaging.recv_one(sock)
        now = time.monotonic()
        if now >= due:
          soc = soc_from_can(msg.can) if msg is not None else None
          if soc is not None:
            with self._lock:
              self._soc, self._soc_time = soc, now
            due = now + SOC_REFRESH_S
          elif now >= due + 3.0:
            due = now + 5.0
        if self._watched.is_set() and msg is not None:
          told = warning_from_can(msg.can)
          if told is not None:
            with self._lock:
              self._steps, self._steps_time = told, now
            time.sleep(0.04)              # 50 a second come, the HUD draws 10
      except Exception as exc:
        print(f"ev6_ha_bridge: CAN read failed: {exc}", flush=True)
        sock = None
        time.sleep(5.0)


def last_gps_position() -> tuple[float, float] | None:
  try:
    from openpilot.common.params import Params
    for params in (Params("/dev/shm/params"), Params()):
      raw = params.get("LastGPSPosition")
      if raw:
        pos = json.loads(raw)
        return float(pos["latitude"]), float(pos["longitude"])
  except Exception:
    pass
  return None


def jetson_watch():
  """EV6 HUD patch v30: keeps the HUD on a Jetson up to date while parked; does nothing until it was switched on."""
  try:
    from openpilot.selfdrive.carrot.ev6_jetson import Watch
    return Watch()
  except Exception:
    return None


def main() -> None:
  import openpilot.cereal.messaging as messaging

  # wakes up with deviceState (2 Hz); the other services are read then, without waiting for them
  sm = messaging.SubMaster(["deviceState", "carState", "selfdriveState", "peripheralState", "pandaStates",
                            "gpsLocationExternal", "gpsLocation"], poll="deviceState")
  boot = boot_id()
  clock = Clock()
  sender = Sender(clock, boot)
  soc_reader = SocReader()
  gps_filter = GpsFilter()
  jetson = jetson_watch()

  saved = load_json(STATE_PATH, {})
  total_m = float(saved.get("total_m", 0.0))
  last_pos = tuple(saved["last_pos"]) if saved.get("last_pos") else last_gps_position()
  same_boot = saved.get("boot") == boot
  if same_boot:  # only the process restarted, the monotonic clock went on
    clock.offset, clock.source = saved["clock"]
  trip: Trip | None = None  # in progress
  prev: Trip | None = None  # left unfinished by the previous boot; joined or finished below
  unfinished = [Trip.from_dict(d) for d in (saved.get("prev"), saved.get("trip")) if d]
  if unfinished:
    if same_boot and saved.get("trip") and time.monotonic() - saved["mono"] < TRIP_RESUME_S:
      trip = unfinished.pop()
    elif not unfinished[-1].ended:
      prev = unfinished.pop()

  def finish(t: Trip) -> None:
    t.ended = True
    if t.distance_m >= TRIP_MIN_KM * 1000.0:
      sender.queue_trip(t.report())

  for t in unfinished:
    finish(t)

  config, url = None, ""
  last_save = last_send = last_live = last_config = -math.inf  # -inf: due right away
  last_tick = off_since = time.monotonic()
  was_started = trip is not None and not trip.ended
  fix, fix_time = None, -math.inf

  while True:
    sm.update(1000)
    if sm.recv_frame["deviceState"] == 0:
      continue  # 'started' is unknown until the first deviceState; a resumed trip must not end here
    tick = time.monotonic()
    dt = min(tick - last_tick, 5.0)
    last_tick = tick

    if tick - last_config >= CONFIG_READ_S:
      last_config = tick
      config = load_json(CONFIG_PATH, None) if not os.path.exists(OFF_FLAG) else None
      url = str(config.get("url", "")).strip() if isinstance(config, dict) else ""
      sender.url = url

    started = bool(sm["deviceState"].started)
    soc, soc_age = soc_reader.get()

    times = [(*sender.server_time, "server")] if sender.server_time else []
    for gps_name in ("gpsLocationExternal", "gpsLocation"):
      gps = sm[gps_name]
      if started and sm.updated[gps_name] and gps.hasFix:
        good = gps_filter.update(tick, gps)
        if good is not None:
          fix, fix_time = good, tick
          times.append((gps.unixTimestampMillis / 1000.0, tick, "gps"))
        break
    pos = fix if started and tick - fix_time < GPS_MAX_AGE_S else None

    save_now = started != was_started
    for epoch, mono, source in times:
      was_verified = clock.verified
      delta = clock.sync(epoch, mono, source)
      if delta or clock.verified != was_verified:
        print(f"ev6_ha_bridge: clock checked with {source}, off by {delta:.0f} s", flush=True)
        if trip is not None:
          trip.shift(delta)
        if not was_verified:
          sender.shift(delta)
        save_now = True
    now = clock.now()

    cs = sm["carState"]
    speed = float(cs.vEgo) if started and tick - sm.recv_time["carState"] < 2.0 else 0.0
    engaged = bool(sm["selfdriveState"].enabled) if started else False
    if jetson is not None:
      try:
        jetson.tick(not started or (tick - sm.recv_time["carState"] < 2.0 and str(cs.gearShifter) == "park" and abs(cs.vEgo) < 0.1), tick)
      except Exception as exc:
        print(f"ev6_ha_bridge: Jetson HUD updates stopped: {exc!r}", flush=True)
        jetson = None

    if started:
      if trip is None:
        trip = Trip(f"{boot[:8]}-{round(tick)}", now, soc, last_pos, clock.verified)
        last_live = tick
      trip.ended = False
      trip.update(now, dt, speed, engaged, soc, pos)
      total_m += max(speed, 0.0) * dt
    elif was_started:
      off_since = tick
      if trip is not None:
        trip.ended = True  # may still go on: only final after TRIP_END_S
      last_send = last_live = -math.inf  # report "parked" and the end of the trip right away
    if pos is not None:
      last_pos = pos
    was_started = started
    parked_long = not started and tick - off_since >= TRIP_END_S

    if prev is not None and (parked_long or (started and clock.verified)):
      if started and prev.time_ok and 0 <= trip.start_ts - prev.end_ts < TRIP_RESUME_S:
        prev.join(trip)
        trip = prev
      else:
        finish(prev)
      prev, save_now = None, True
    if parked_long and trip is not None:
      finish(trip)
      trip, save_now = None, True

    if save_now or tick - last_save >= (STATE_SAVE_S if started else math.inf):
      last_save = tick
      save_json(STATE_PATH, {"total_m": total_m, "last_pos": last_pos, "boot": boot, "mono": tick,
                             "clock": [clock.offset, clock.source], "trip": trip.to_dict() if trip else None,
                             "prev": prev.to_dict() if prev else None})

    if not url:
      continue
    if (trip is not None and prev is None and clock.verified and trip.distance_m >= TRIP_MIN_KM * 1000.0
        and tick - last_live >= (float(config.get("live_interval_s", DEFAULT_LIVE_INTERVAL_S)) if started else math.inf)):
      last_live = tick
      sender.send_live(trip.report())

    interval = float(config.get("interval_s", DEFAULT_INTERVAL_S) if started
                     else config.get("parked_interval_s", DEFAULT_PARKED_INTERVAL_S))
    if tick - last_send < interval:
      continue
    last_send = tick

    if sm.recv_frame["peripheralState"] > 0 and sm["peripheralState"].voltage > 0:
      v12 = sm["peripheralState"].voltage / 1000.0
    elif sm.recv_frame["pandaStates"] > 0 and len(sm["pandaStates"]) > 0:
      v12 = sm["pandaStates"][0].voltage / 1000.0
    else:
      v12 = None
    gear = str(cs.gearShifter) if started else "off"
    tpms = cs.tpms if started else None
    current = trip if started else None
    payload = {
      "type": "status",
      "ts": round(now),
      "started": started,
      "status": ("주행중" if speed > 0.5 else "정차중") if started else "주차중",
      "gear": gear,
      "speed_kph": round(speed * KPH, 1),
      "engaged": engaged,
      "soc": soc,
      "soc_age_s": round(soc_age) if soc_age is not None else None,
      "v12": round(v12, 2) if v12 else None,
      "lat": round(last_pos[0], 6) if last_pos else None,
      "lon": round(last_pos[1], 6) if last_pos else None,
      "gps_fix": pos is not None,
      "total_km": round(total_m / 1000.0, 2),
      "trip_km": round(current.distance_m / 1000.0, 2) if current else None,
      "trip_s": round(current.end_ts - current.start_ts) if current else None,
      "tpms_fl": round(tpms.fl, 1) if tpms and tpms.fl > 0 else None,
      "tpms_fr": round(tpms.fr, 1) if tpms and tpms.fr > 0 else None,
      "tpms_rl": round(tpms.rl, 1) if tpms and tpms.rl > 0 else None,
      "tpms_rr": round(tpms.rr, 1) if tpms and tpms.rr > 0 else None,
    }
    sender.send_status(payload)


if __name__ == "__main__":
  main()
