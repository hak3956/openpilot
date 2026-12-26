"""EV6 HUD sync v26: map-only NOO input for an external (Jetlink) navigation model. Off unless /data/ev6_noo_on exists.

What it does while that file exists AND an external navigation model is actually driving:
- the 47 turn-command values are sent as zeros, the model navigates by the route map alone (NavModelCommand 0)
- the map is headed along the car, and only the route from 30 m behind to 260 m ahead is drawn, its first 10 m
  turned onto the car's heading (MapCarHeading 2)
Both are carrot's own defaults for N16-type models in ajouatom/openpilot bin9208/carrot-rust-dev; the map part is a port
of rust/crates/mapsd/src/route.rs (MIT, Comma.ai / CarrotPilot contributors). The internal model never sees any of it.
"""
import math
import os
import time

import numpy as np

FLAG = '/data/ev6_noo_on'
ALIGN_WINDOW = (-30., 260.)  # m of route kept behind / ahead of the map centre
ALIGN_AHEAD = 10.  # m of route turned onto the map heading
CAR_HEADING_MIN_SPEED = 3.  # m/s; below this a GPS heading is unreliable
METERS_PER_DEGREE = 40075016.68557849 / 360.

_flag = [-10., False]


def enabled():
  now = time.monotonic()
  if now - _flag[0] >= 1.:
    _flag[:] = now, os.path.exists(FLAG)
  return _flag[1]


def map_only(model):
  """True when this frame's turn command goes to a joined external model that navigates by the map alone.

  Springbock NOO v8 (it alone sets `noo`) is trained on the turn commands and keeps them.
  """
  return enabled() and getattr(model, 'client', None) is not None and getattr(model, 'noo', None) is None


def car_pose(pose, bearing, speed):
  if not (math.isfinite(speed) and math.isfinite(bearing)) or speed < CAR_HEADING_MIN_SPEED:
    return pose
  return pose[0], pose[1], bearing % 360.


def aligned_window(route, distance, center, bearing):
  """The route around `center` (m along it), turned about the map centre so that it starts along `bearing`."""
  end = float(distance[-1])
  center = min(max(center, 0.), end)
  start, stop = max(center + ALIGN_WINDOW[0], 0.), min(center + ALIGN_WINDOW[1], end)

  def point_at(d):
    return np.array([np.interp(d, distance, route[:, 0]), np.interp(d, distance, route[:, 1])])
  inside = route[np.searchsorted(distance, start, side='right'):np.searchsorted(distance, stop, side='left')]
  points = np.vstack([point_at(start), inside, point_at(stop)])
  origin = point_at(center)
  scale = np.array([METERS_PER_DEGREE * math.cos(math.radians(origin[1])), METERS_PER_DEGREE])
  ahead = (point_at(min(center + ALIGN_AHEAD, end)) - origin) * scale
  turn = math.radians(bearing - math.degrees(math.atan2(ahead[0], ahead[1]))) if math.hypot(*ahead) >= 1. and math.isfinite(bearing) else 0.
  east, north = ((points - origin) * scale).T
  sin, cos = math.sin(turn), math.cos(turn)
  return origin + np.column_stack([east * cos + north * sin, -east * sin + north * cos]) / scale


def map_view(tracker, pose, gps, advance):
  """(pose, route) to draw; `pose` is RouteTracker.update_pose's result, None off the route."""
  if pose is None:
    return pose, tracker.route
  turned = car_pose(pose, gps.bearing, gps.speed)
  route = aligned_window(tracker.route, tracker.distance, tracker.progress + advance, turned[2])
  return (turned, route) if np.isfinite(route).all() else (pose, tracker.route)
