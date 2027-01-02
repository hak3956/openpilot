#!/usr/bin/env python3
"""EV6 HUD patch v32, on the comma: puts the EV6 HUD on a Jetson that has the panel, and sends it what only the comma knows.

Nothing happens until `on` (or `install`) was used once; it makes /data/ev6_jetson/on. Then
- the display snapshot that goes to the Jetson anyway also has the battery %, the position (for the map and the weather) and which of
  them are switched off (extras(), called by tools/jetlink/hud_protocol.py);
- while the car is parked, ev6_ha_bridge.py starts `auto` now and then: it installs or updates the package on the Jetson over SSH.
  Then the HUD is started anew, once and only while the car is parked (v40), which takes about 10 s.

usage: python3 ev6_jetson.py key       this comma's public key, as the setup.json for the Jetson's card
                             install [address] [--now]   install at once; --now restarts the HUD (only while parked)
                             cars on | cars off          people, two-wheelers, cars and trucks in mode 3, found by the Jetson (v32)
                             road on | road off          with those: all lanes, arrows and more as painted (v44); on unless switched off
                             web on | web off | web new   the road in 3D in a browser of a phone or tablet in the same Wi-Fi (v41);
                                                         new: another PIN, whoever was let in must enter it again
                             cabin on | stop | park | off  a USB camera on the second row (v58), on the HUD where the map is: on: always,
                                                         stop: in P and while the car stands, park: in P only; with `web on` also in a browser
                             cabin turn                  the camera hangs upside down: turned by 180 degrees, and back
                             log [address]               v47: what happened, on both, in one file of /data/ev6_jetson/logs
                             status [address] | on | off | remove [address] | forget (after the card was written again)
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import ipaddress
import io
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tarfile
import time

HOME = Path(os.environ.get("EV6_JETSON_HOME", "/data/ev6_jetson"))
ON, KEY, KNOWN, LAST = HOME / "on", HOME / "id_ed25519", HOME / "known_hosts", HOME / "last.json"
LOGS, LOGS_KEPT = HOME / "logs", 10            # v47
WEB, WEB_PORT = HOME / "web.json", 8088       # v41: {"pin": ..., "key": ...}
CABIN = HOME / "cabin.json"                   # v58: {"mode": "on", "stop", "park" or null, "turn": 0 or 180}
RESTARTED = HOME / "restarted"                # v40: for what the HUD was started anew last
PACKAGE = Path(__file__).resolve().with_name("ev6_jetson.tar.gz")
SEND = {"park_car.png": Path("/data/ev6_park_car.png"), "kr-roads.pmtiles": Path("/data/navigation/kr-roads.pmtiles"),
        "ev6_lanes.bin": Path(__file__).resolve().with_name("ev6_lanes.bin")}      # v63
CARS_ON = HOME / "cars"                       # v32
ROAD_OFF = HOME / "road-off"                  # v44
CARS_NAMES = ("yolox_tiny.1.trt10.3.0.engine", "yolox_tiny.2.trt10.3.0.engine")
CARS_FROM = Path(__file__).resolve().with_name("ev6_cars")
BATTERY_OFF, WEATHER_OFF, MAP_OFF = Path("/data/ev6_battery_off"), Path("/data/ev6_weather_off"), Path("/data/ev6_map_off")
REMOTE_HOST = "/opt/carrot-jetlink/ev6/current/host.py"
PARKED_S, AGAIN_S, LATER_S = 20.0, 60.0, 1800.0


class Problem(Exception):
  """For the person at the keyboard."""


def remember(text: str) -> None:
  """v47: the comma's own part of the log. Never an exception."""
  try:
    LOGS.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = LOGS / "comma.log"
    if path.exists() and path.stat().st_size > 200_000:
      os.replace(path, path.with_suffix(".old"))
    with path.open("a") as f:
      f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {time.monotonic():9.1f} {text}\n")
  except OSError:
    pass


def fetch_log(address: str, name: str) -> tuple[Path, list[str]]:
  """(the file with everything, the Jetson's own lines)"""
  value = remote(address, "log", timeout=120.0)
  if not value.get("log"):
    raise Problem("젯슨에 아직 기록 기능이 없습니다. 주차 중 자동 설치(v47)가 끝난 뒤 다시 하세요.")
  text = gzip.decompress(base64.b64decode(value.pop("log"))).decode(errors="replace")
  LOGS.mkdir(mode=0o700, parents=True, exist_ok=True)
  own = "".join((LOGS / n).read_text(errors="replace") for n in ("comma.old", "comma.log") if (LOGS / n).exists())
  path = LOGS / name
  temporary = path.with_suffix(".new")
  temporary.write_text(f"=== status {time.strftime('%Y-%m-%d %H:%M:%S')}, the comma's clock {time.monotonic():.1f} ===\n{describe(value)}\n\n=== comma ===\n{own}\n{text}")
  os.replace(temporary, path)
  for old in sorted(LOGS.glob("ev6-log-*.txt"))[:-LOGS_KEPT]:
    old.unlink(missing_ok=True)
  return path, text.split("\n===", 1)[0].splitlines()[1:]


def web_access() -> list[str] | None:
  """[PIN, key] of the page for a browser, None while it is off."""
  try:
    value = json.loads(WEB.read_text())
    return [str(value["pin"]), str(value["key"])]
  except (OSError, ValueError, KeyError, TypeError):
    return None


def web_set(on: bool) -> None:
  HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
  if not on:
    WEB.unlink(missing_ok=True)
    return
  temporary = WEB.with_suffix(".new")
  temporary.unlink(missing_ok=True)
  with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
    json.dump({"pin": f"{secrets.randbelow(1000000):06d}", "key": secrets.token_hex(32)}, f)
  os.replace(temporary, WEB)


def web_text(address: str | None) -> str:
  access = web_access()
  if access is None:
    return "웹 3D 화면: 꺼짐"
  return f"웹 3D 화면: 켜짐, 주소 http://ev6.local:{WEB_PORT} , PIN {access[0]}\n  이름으로 안 열리면 http://{address or '젯슨주소'}:{WEB_PORT}"


CABIN_SHOWS = {"on": "주행 중에도", "stop": "P 와 정차 중에만", "park": "P 에서만"}


def cabin_set_up() -> dict:
  try:
    value = json.loads(CABIN.read_text())
    return {"mode": value["mode"] if value["mode"] in CABIN_SHOWS else None, "turn": 180 if value["turn"] == 180 else 0}
  except (OSError, ValueError, KeyError, TypeError):
    return {"mode": None, "turn": 0}


def cabin_wanted() -> list | None:
  """What the Jetson is told; None: nobody may look."""
  value = cabin_set_up()
  return [value["mode"], value["turn"]] if value["mode"] else None


def cabin_change(**what) -> dict:
  HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
  value = {**cabin_set_up(), **what}
  temporary = CABIN.with_suffix(".new")
  temporary.write_text(json.dumps(value))
  os.replace(temporary, CABIN)
  return value


CABIN_SAYS = {"none": "카메라를 찾지 못함", "waits": "카메라를 켜는 중", "hot": "젯슨이 뜨거워 쉬는 중"}


def cabin_text(state: dict) -> str:
  value, seen = cabin_set_up(), state.get("cabin") or {}
  if value["mode"] is None:
    return "2열 카메라: 꺼짐"
  size = "×".join(map(str, seen.get("size", ())))
  return ("2열 카메라: 켜짐 (HUD 에는 " + CABIN_SHOWS[value["mode"]] + (", 180도 돌림" if value["turn"] else "") + "), " +
          ("아직 켜 본 적 없음" if "looks" not in seen else f"마지막에 잘 나옴 ({seen.get('camera')} {size})" if seen["looks"] == "yes" else
           CABIN_SAYS.get(seen["looks"], str(seen["looks"])) + (f" ({seen['fault']})" if seen.get("fault") else "")))


WATCH_FROM_MPS, WATCH_TO_MPS = 12 / 3.6, 15 / 3.6


# --- sent along with the display snapshot -------------------------------------------------------------------------------------
class Sender:
  def __init__(self, messaging, position, car) -> None:
    self.sm = messaging.SubMaster(["carrotMan", "gpsLocation", "gpsLocationExternal", "carState"])
    self.position, self.car = position, car
    self.look_at, self.flags, self.slow = -math.inf, {}, False

  def value(self, now: float) -> dict:
    if now >= self.look_at:
      self.look_at = now + 2.0
      self.flags = {"map": not MAP_OFF.exists(), "weather": not WEATHER_OFF.exists(), "battery": not BATTERY_OFF.exists(), "cars": CARS_ON.exists(), "road": not ROAD_OFF.exists(),
                    "web": web_access(), "cabin": cabin_wanted()}
    self.sm.update(0)
    p = self.position(self.sm)
    gear, speed = str(self.sm["carState"].gearShifter), abs(self.sm["carState"].vEgo)
    self.slow = speed < (WATCH_TO_MPS if self.slow else WATCH_FROM_MPS)
    self.car.watch(gear == "reverse" or gear == "drive" and self.slow)            # v59: in R; v60: in D as well, the car warns below 10 km/h
    around = self.car.warning()
    at = time.localtime()                 # v36: the Jetson has neither a clock nor the time zone; seconds of the day
    clock = at.tm_hour * 3600 + at.tm_min * 60 + at.tm_sec if at.tm_year >= 2025 else None
    place = None if p is None else [round(p.latitude, 6), round(p.longitude, 6), round(p.bearing, 1), round(p.speed, 2), p.time, p.fix_time]
    return {"battery": self.car.get()[0] if self.flags["battery"] else None, "position": place,
            "clock": clock, "date": time.strftime("%Y-%m-%d", at) if clock is not None else None, "map": self.flags["map"], "weather": self.flags["weather"], "cars": self.flags.get("cars", False),
            "road": self.flags.get("road", True),
            "web": self.flags.get("web"), "cabin": self.flags.get("cabin"), "front": around and list(around[:3]), "rear": around and list(around[3:])}


_sender: Sender | None = None
_look_at = -math.inf
_on = False


def extras() -> dict:
  """{"ev6": ...} for the snapshot, {} while this is not in use. Never an exception: the snapshot must go out."""
  global _sender, _look_at, _on
  now = time.monotonic()
  try:
    if now >= _look_at:
      _look_at = now + 5.0
      _on = ON.exists()
    if not _on:
      return {}
    if _sender is None:
      from openpilot.cereal import messaging
      from openpilot.selfdrive.carrot.ev6_ha_bridge import CarReader
      from openpilot.selfdrive.navigation.helpers import navigation_position
      _sender = Sender(messaging, navigation_position, CarReader())
    return {"ev6": _sender.value(now)}
  except Exception as exc:
    print(f"ev6_jetson: nothing sent for a while: {exc!r}", file=sys.stderr, flush=True)
    remember(f"nothing sent to the Jetson for a minute: {exc!r}")
    _on, _look_at = False, now + 60.0
    return {}


# --- the small road picture (v35) ---------------------------------------------------------------------------------------------
class Picture:
  """The road picture for the HUD, 384 x 240, for a network to look at as well. Carrot's own takes single points and packs them so hard
  that dark cars melt into the road. Here each point is the mean of its place, and what is thrown away is the same for coarse and
  fine, which costs less for as much to be found. As large as Carrot's HUD takes it (MOST), coarser when there is more to see."""
  SIZE, MOST = (384, 240), 20 * 1024
  STEPS = (4, 6), (6, 8), (8, 10), (11, 14), (16, 20), (24, 30), (36, 44), (60, 70)   # how coarse brightness and colour become, of 255

  def __init__(self) -> None:
    self.step = 1

  def small(self, frame):
    import numpy as np
    from PIL import Image
    wide, high = self.SIZE
    raw = np.frombuffer(frame.data, np.uint8)
    light = raw[:frame.uv_offset].reshape(-1, frame.stride)[:frame.height, :frame.width]
    color = raw[frame.uv_offset:frame.uv_offset + frame.height // 2 * frame.stride].reshape(-1, frame.stride)
    rows = np.arange(high // 2) * (frame.height // 2) // (high // 2)
    columns = np.arange(wide // 2) * (frame.width // 2) // (wide // 2) * 2
    parts = [Image.fromarray(light).resize(self.SIZE, Image.Resampling.BOX)]
    parts += [Image.fromarray(color[np.ix_(rows, columns + k)]).resize(self.SIZE, Image.Resampling.NEAREST) for k in (0, 1)]
    return Image.merge("YCbCr", parts)

  def jpeg(self, frame) -> bytes | None:
    """None: there is too much to see in this one"""
    image = self.small(frame)
    while True:
      out = io.BytesIO()
      image.save(out, format="JPEG", qtables=[[v] * 64 for v in self.STEPS[self.step]])
      size = out.tell()
      if size <= self.MOST:
        if size < .6 * self.MOST and self.step > 0:
          self.step -= 1               # the next one
        return out.getvalue()
      if self.step == len(self.STEPS) - 1:
        return None
      self.step += 1


_picture: Picture | None = None
_picture_at = -math.inf


def road_picture(name: str, frame, plain) -> bytes:
  """For Carrot's tools/jetlink/hud_camera.py: a better one while the Jetson looks for cars in it, else plain(frame). Runs in its process
  for the previews, away from the driving model."""
  global _picture, _picture_at
  if name != "road":
    return plain(frame)
  now = time.monotonic()
  try:
    if now >= _picture_at:
      _picture_at = now + 5.0
      _picture = (_picture or Picture()) if ON.exists() and CARS_ON.exists() else None
    if _picture is not None:
      return _picture.jpeg(frame) or plain(frame)
  except Exception as exc:
    print(f"ev6_jetson: the plain road picture for a while: {exc!r}", file=sys.stderr, flush=True)
    remember(f"the plain road picture for a while: {exc!r}")
    _picture, _picture_at = None, now + 60.0
  return plain(frame)


# --- now and then while parked (ev6_ha_bridge.py) -----------------------------------------------------------------------------
class Watch:
  def __init__(self) -> None:
    self.process: subprocess.Popen | None = None
    self.parked_since: float | None = None
    self.next = -math.inf

  def tick(self, parked: bool, now: float) -> None:
    if not parked:
      self.parked_since = None
      if self.process is not None:
        self.process.kill()          # a package or a file counts on the Jetson only when it is there as a whole
        self.process.wait()
        self.process = None
      return
    if self.parked_since is None:
      self.parked_since = now
    if self.process is not None:
      result = self.process.poll()
      if result is not None:
        self.process, self.next = None, now + (LATER_S if result == 0 else AGAIN_S)
    elif now - self.parked_since >= PARKED_S and now >= self.next:
      self.next = now + AGAIN_S
      if ON.exists() and KEY.exists() and PACKAGE.exists():
        root = str(Path(__file__).resolve().parents[3])
        self.process = subprocess.Popen(["nice", "-n", "19", sys.executable, str(Path(__file__).resolve()), "auto"], cwd=root,
                                        env={**os.environ, "PYTHONPATH": root}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)


# --- the way to the Jetson ----------------------------------------------------------------------------------------------------
def make_key() -> str:
  HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
  if not KEY.exists():
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "ev6-comma", "-f", str(KEY)], check=True)
  return KEY.with_suffix(".pub").read_text().strip()


def link_trouble(link: dict) -> str | None:
  """v59: why Carrot's own link to the Jetson does not say where that is. None: no reason is known."""
  error, state = str(link.get("error") or ""), link.get("state")
  if "mismatch" in error.lower():
    return ("콤마와 젯슨의 당근 버전이 서로 다릅니다. 주차한 상태에서 젯슨 전원을 껐다 켜세요 (콤마만 재부팅해서는 바뀌지 않습니다).\n"
            "젯슨이 켜지면서 새 버전을 인터넷에서 받습니다. 몇 분 걸리고, 그동안 콤마와 젯슨이 Wi-Fi 에 연결되어 있어야 합니다.")
  if state == "updating":
    return "젯슨이 당근 새 버전을 받고 있습니다. 전원을 끄지 말고 몇 분 뒤에 다시 확인하세요."
  if state in ("connecting", "loading", "retrying"):
    return ("젯슨과 연결하는 중입니다. 1~2분 뒤에 다시 확인하세요. 계속 이러면 주차한 상태에서 젯슨 전원을 껐다 켜세요." +
            (f"\n이유: {error[:200]}" if error else ""))
  return None


def find_address(given: str | None) -> str:
  if given:
    try:
      return str(ipaddress.ip_address(given))
    except ValueError:
      raise Problem(f"주소가 올바르지 않습니다: {given}") from None
  from openpilot.common.jetlink_status import LINK_STATUS, diagnostics
  found = diagnostics() or {}
  if found.get("label") != "jetSON" or not found.get("addresses"):
    try:
      link = json.loads(Path(LINK_STATUS).read_text())
    except (OSError, ValueError):
      link = None
    why = link_trouble(link if isinstance(link, dict) else {})
    if why:
      raise Problem(why)
    raise Problem("젯슨의 Wi-Fi 주소를 모릅니다. 젯슨이 콤마에 연결되어 있고 콤마와 같은 Wi-Fi 에 있는지 확인하거나, 주소를 직접 적어 주세요.")
  return found["addresses"][0]


def ssh(address: str, command: str, stdin=subprocess.DEVNULL, timeout: float = 60.0) -> str:
  if not KEY.exists():
    raise Problem("콤마의 키가 없습니다. 먼저 `key` 를 실행해 젯슨에 등록하세요.")
  try:
    result = subprocess.run(
      ["ssh", "-i", str(KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
       "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={KNOWN}", "-o", "HostKeyAlias=ev6-jetson",
       "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3", f"jetlink@{address}", command],
      stdin=stdin, capture_output=True, text=True, timeout=timeout)
  except subprocess.TimeoutExpired:
    raise Problem("젯슨이 응답하지 않습니다.") from None
  except FileNotFoundError:
    raise Problem("이 콤마에는 ssh 프로그램이 없습니다.") from None
  if result.returncode == 255:
    text = result.stderr.strip()
    if "IDENTIFICATION HAS CHANGED" in text or "Host key verification failed" in text:
      raise Problem("전에 알던 젯슨이 아닙니다. 카드를 새로 기록했다면 `forget` 을 실행한 뒤 다시 하세요.")
    if "Permission denied" in text:
      raise Problem("젯슨에 이 콤마의 키가 등록되어 있지 않습니다. `key` 가 보여 주는 내용으로 setup.json 을 만드세요.")
    raise Problem("젯슨에 연결하지 못했습니다: " + text[-300:])
  if result.returncode:
    raise Problem("젯슨에서 실패했습니다: " + (last_json(result.stdout).get("error") or result.stderr.strip()[-300:] or f"코드 {result.returncode}"))
  return result.stdout


def last_json(text: str) -> dict:
  try:
    value = json.loads(text.strip().splitlines()[-1])
    return value if isinstance(value, dict) else {}
  except (ValueError, IndexError):
    return {}


def remote(address: str, arguments: str, **more) -> dict:
  return last_json(ssh(address, f"sudo -n /usr/bin/python3 {REMOTE_HOST} {arguments}", **more))


def state_of(address: str) -> dict:
  return last_json(ssh(address, f"if [ -f {REMOTE_HOST} ]; then sudo -n /usr/bin/python3 {REMOTE_HOST} status; else echo '{{}}'; fi"))


def digest(path: Path) -> str:
  value = hashlib.sha256()
  with path.open("rb") as source:
    while block := source.read(1 << 20):
      value.update(block)
  return value.hexdigest()


INSTALL = ("umask 077; d=$(mktemp -d) && cat > $d/package && tar -xzf $d/package -C $d host.py && "
           "sudo -n /usr/bin/python3 $d/host.py install $d/package; r=$?; rm -rf $d; exit $r")


def bring_up_to_date(address: str) -> tuple[dict, list[str]]:
  """Package first, then the photo and the map. (the state after it, what was sent)"""
  if not PACKAGE.exists():
    raise Problem("이 버전에는 젯슨용 HUD 묶음이 없습니다. 당근이 바뀐 직후일 수 있으니 나중에 업데이트하세요.")
  state, sent = state_of(address), []
  if state.get("package") != digest(PACKAGE)[:16]:
    with PACKAGE.open("rb") as source:
      state = last_json(ssh(address, INSTALL, stdin=source, timeout=300.0))
    sent.append("HUD")
  cars = {name: CARS_FROM / name for name in CARS_NAMES} if CARS_ON.exists() else {}
  for name, path in {**SEND, **cars}.items():
    if not path.is_file() or not path.stat().st_size:
      continue
    size, there = path.stat().st_size, state.get("files", {}).get(name)
    sha256 = digest(path)
    if there == [size, sha256]:
      continue
    with path.open("rb") as source:
      state = remote(address, f"put {name} {size} {sha256}", stdin=source, timeout=1200.0)
    sent.append(name)
  return state, sent


def runs_another(state: dict) -> bool:
  """v40: the package that is there is not the one on the panel (one from before v40 does not say which it is)."""
  running = state.get("running") or {}
  return bool(state.get("fits") and running and running.get("package") != state.get("package"))


def start_anew(address: str, state: dict, sent: list[str]) -> bool:
  """v40: has the panel show what is new. For the same thing never twice, whatever comes of it; never while the car is driven."""
  if not state.get("fits") or not (sent or runs_another(state)):
    return False
  what = json.dumps([state.get("package"), state.get("files")], sort_keys=True)
  if RESTARTED.exists() and RESTARTED.read_text() == what or not parked_now():
    return False
  RESTARTED.write_text(what)
  remote(address, "restart", timeout=90.0)
  return True


def parked_now() -> bool:
  """Off, or in P and standing still."""
  from openpilot.cereal import messaging
  sm = messaging.SubMaster(["deviceState", "carState"])
  end = time.monotonic() + 3.0
  while time.monotonic() < end:
    sm.update(200)
    if sm.recv_frame["deviceState"] > 0 and (not sm["deviceState"].started or sm.recv_frame["carState"] > 0):
      break
  if sm.recv_frame["deviceState"] == 0:
    return False
  cs = sm["carState"]
  return not sm["deviceState"].started or (sm.recv_frame["carState"] > 0 and str(cs.gearShifter) == "park" and abs(cs.vEgo) < 0.1)


WAITS = {"for the driving model and a picture": "주행 모델과 사진을 기다림", "for pictures": "사진을 기다림", "late pictures": "사진이 늦게 옴",
         "no lines from the driving model": "주행 모델의 차선이 아직 없음", "no calibration of the camera": "카메라 보정값이 아직 없음",
         "no movement from the driving model": "주행 모델의 움직임 정보가 끊김", "old lines from the driving model": "주행 모델의 차선이 끊김",
         "a gap in the movement": "움직임 정보가 잠깐 끊김"}          # ev6_road.py


def ended(value: dict) -> str:
  """v46: a search that has ended by itself is started again, but that is not as it should be"""
  return f", 스스로 꺼졌다 켜짐 {value['ended'][0]}번 (코드 {value['ended'][1]})" if value.get("ended") else ""


def describe(state: dict) -> str:
  if not state.get("package"):
    return "젯슨에 EV6 HUD 가 설치되어 있지 않습니다."
  lines = [f"설치됨: 묶음 {state['package']}, 당근 젯슨 버전 {str(state.get('release'))[:10]}"]
  if not state.get("fits"):
    lines.append("이 당근 버전용 HUD 가 묶음에 없습니다 → 순정 HUD 로 표시됩니다.")
  running = state.get("running") or {}
  if running:
    lines.append("지금 화면: " + ("EV6 HUD" if running.get("shown") == "ev6" else f"순정 HUD ({running.get('reason')})"))
  if runs_another(state):
    lines.append("새 버전은 저장됐고, 아직 이전 화면이 돌고 있습니다. P 에 두면 곧 바뀝니다 (바로 하려면 install --now).")
  files = state.get("files", {})
  lines.append(f"주차 사진: {'있음' if 'park_car.png' in files else '없음'}, 지도: {'있음' if 'kr-roads.pmtiles' in files else '없음'}, "
               f"차로 수 지도: {'있음' if 'ev6_lanes.bin' in files else '없음'}")
  if CARS_ON.exists():
    there, cars = all(name in files for name in CARS_NAMES), state.get("cars") or {}
    lines.append("차종 표시: 켜짐, " + ("젯슨에 아직 파일이 없습니다" if not there else f"중단됨 ({cars['off']})" if "off" in cars else
                 f"대기 중 ({cars['waits']})" if "waits" in cars else "찾는 중" if cars.get("looks") == "yes" else
                 f"못 찾는 중 ({cars['looks']})" if "looks" in cars else "아직 시작 전") + ended(cars))
    road = state.get("road") or {}
    lines.append("도로 전체 표시: " + ("꺼짐" if ROAD_OFF.exists() else f"찾는 중 (사진 한 장에 {road['ms']} ms, 오류 {road['faults']}번)" if "ms" in road else
                 f"중단됨 ({road['off']})" if "off" in road else f"대기 중 ({WAITS.get(road['waits'], road['waits'])})" if "waits" in road else "아직 시작 전") + ended(road))
  else:
    lines.append("차종 표시: 꺼짐 (도로 전체 표시도 함께 꺼집니다)")
  lines.append(cabin_text(state))
  return "\n".join(lines)


def note(value: dict) -> None:
  HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
  temporary = LAST.with_suffix(".tmp")
  temporary.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **value}, ensure_ascii=False))
  os.replace(temporary, LAST)


def run(arguments: list[str]) -> int:
  action = arguments[0] if arguments else ""
  options = [a for a in arguments[1:] if a.startswith("--")]
  given = next((a for a in arguments[1:] if not a.startswith("--")), None)
  if action == "key":
    print("젯슨 카드(또는 SSD)의 CARROTSETUP 드라이브에 아래 한 줄을 setup.json 으로 저장하세요:\n")
    print(json.dumps({"ssh_public_keys": [make_key()]}))
    print("\nPC 에서도 접속하려면 PC 의 공개키를 목록에 함께 넣어야 합니다. 새 목록이 이전 목록을 대신합니다.")
  elif action == "on":
    make_key()
    ON.touch()
    print("켰습니다. 주차 중에 젯슨과 연결되면 자동으로 설치·업데이트합니다.")
  elif action == "off":
    ON.unlink(missing_ok=True)
    print("껐습니다. 젯슨에 설치된 것은 그대로입니다 (지우려면 remove).")
  elif action == "cars" and given in ("on", "off"):
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    if given == "on":
      if not all((CARS_FROM / name).is_file() for name in CARS_NAMES):
        raise Problem("이 버전에는 차종 표시용 파일이 없습니다.")
      CARS_ON.touch()
      print("차종 표시를 켰습니다. 다음 주차 중 자동 설치 때 필요한 파일(20 MB)을 젯슨으로 보냅니다 (바로 하려면 install --now).")
    else:
      CARS_ON.unlink(missing_ok=True)
      print("차종 표시를 껐습니다. 몇 초 뒤에 멈춥니다.")
  elif action == "road" and given in ("on", "off"):
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    if given == "on":
      ROAD_OFF.unlink(missing_ok=True)
      print("도로 전체 표시를 켰습니다." + ("" if CARS_ON.exists() else " 차종 표시(cars on)도 켜야 보입니다."))
    else:
      ROAD_OFF.touch()
      print("도로 전체 표시를 껐습니다. 몇 초 뒤에 v43 처럼 주행 모델의 차선만 보입니다.")
  elif action == "web" and given in ("on", "off", "new"):
    if given == "new" or given == "on" and web_access() is None:
      web_set(True)
    elif given == "off":
      web_set(False)
    if given == "off":
      print("웹 3D 화면을 껐습니다. 몇 초 뒤에 닫힙니다.")
    else:
      try:
        address = find_address(None)
      except Problem:
        address = None
      print(web_text(address))
      print("같은 와이파이의 핸드폰·패드·노트북 브라우저에서 위 주소를 열고 PIN 을 입력하세요." +
            ("" if address else " 젯슨을 아직 못 찾았습니다. 주소는 젯슨이 켜진 뒤 status 로 볼 수 있습니다."))
  elif action == "cabin" and given in (*CABIN_SHOWS, "off", "turn"):
    value = cabin_change(turn=180 - cabin_set_up()["turn"]) if given == "turn" else cabin_change(mode=None if given == "off" else given)
    if given == "off":
      print("2열 카메라를 껐습니다. 몇 초 뒤에 멈춥니다.")
    elif given == "turn":
      print("2열 카메라 화면을 " + ("180도 돌렸습니다." if value["turn"] else "원래 방향으로 되돌렸습니다.") +
            ("" if value["mode"] else " 카메라는 아직 꺼져 있습니다 (켜려면 cabin on)."))
    else:
      print(f"2열 카메라를 켰습니다. HUD 의 지도 자리에 {CABIN_SHOWS[given]} 나오고, 영상은 저장하지 않습니다.")
      print("핸드폰에서는 웹 화면의 `2열 카메라` 버튼으로 봅니다." + ("" if web_access() else " 웹 화면이 꺼져 있습니다. 쓰려면 web on 을 실행하세요."))
  elif action == "forget":
    KNOWN.unlink(missing_ok=True)
    print("다음 연결 때 젯슨을 새로 기억합니다.")
  elif action == "auto":
    address = find_address(None)
    state, sent = bring_up_to_date(address)
    note({"sent": sent, "state": state})
    if start_anew(address, state, sent):
      note({"sent": sent, "state": state, "restarted": True})
    else:
      try:
        fetch_log(address, "latest.txt")       # v47: here it can be read without the Jetson
      except (Problem, OSError, ValueError):
        pass
  elif action == "install":
    if not parked_now():
      raise Problem("주차(P) 상태에서만 할 수 있습니다.")
    make_key()
    ON.touch()
    address = find_address(given)
    state, sent = bring_up_to_date(address)
    note({"sent": sent, "state": state})
    print("보낸 것: " + (", ".join(sent) or "없음 (이미 최신)"))
    if "--now" in options:
      if not parked_now():
        raise Problem("설치했지만 차가 움직여서 HUD 를 다시 시작하지 않았습니다.")
      remote(address, "restart", timeout=90.0)
      print("HUD 를 다시 시작했습니다. 10초쯤 뒤에 화면이 나옵니다.")
    else:
      print("젯슨 전원이 다음에 켜질 때부터 나옵니다 (바로 보려면 --now).")
    print(describe(state))
  elif action == "log":
    path, lines = fetch_log(find_address(given), time.strftime("ev6-log-%Y%m%d-%H%M%S.txt"))
    told = [line for line in lines if "health:" not in line and "'looks': 'yes'" not in line]
    print("\n".join(line[:160] for line in told[-12:]) or "아직 기록된 일이 없습니다.")
    print(f"\n전체 기록: {path} ({path.stat().st_size / 1000:.0f} kB)")
  elif action == "status":
    print("자동 설치: " + ("켜짐" if ON.exists() else "꺼짐"))
    if LAST.exists():
      last = json.loads(LAST.read_text())
      print(f"마지막 작업 {last.get('time')}: " + (last.get("error") or ", ".join(last.get("sent") or []) or "보낼 것 없음") +
            (" (HUD 다시 시작함)" if last.get("restarted") else ""))
    address = find_address(given)
    print(describe(state_of(address)))
    print(web_text(address))
  elif action == "remove":
    ON.unlink(missing_ok=True)
    remote(find_address(given), "remove")
    print("젯슨에서 지웠습니다. 젯슨 전원이 다음에 켜질 때부터 순정 HUD 가 나옵니다.")
  else:
    print(__doc__)
    return 2
  return 0


def main() -> int:
  sys.path[0] = str(Path(__file__).resolve().parents[3])       # openpilot; not this folder, whose names are not meant to be imported
  try:
    return run(sys.argv[1:])
  except Problem as problem:
    if sys.argv[1:2] == ["auto"]:
      note({"error": str(problem)})
    print(problem)
    return 1


if __name__ == "__main__":
  sys.exit(main())
