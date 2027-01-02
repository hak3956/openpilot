"""EV6 HUD patch v27, v29, v36: draws the "mode 3" driving layout (what and where: ev6_mode3.py; origin and license there).

Used while ClusterHudScreenMode is 8 (cluster_config.CLUSTER_SCREEN_MODE_EV6_MODE3); the P and R screens go first. The hooks in
cluster_renderer.py call prepare() before a frame's render target is bound - the whole screen is drawn there at twice the
panel's size, for smooth edges - and draw() inside it. Whatever goes wrong here gives the frame back to the normal driving
screen for RETRY_S. Every picture is drawn by this file, except the cars: ours and, since v39, the others
are the 3D models that are there already. Grey clay ones are the trucks, motorcycles and people, and all of them after
`touch /data/ev6_clay_on` (v29: ev6_clay_car.npz, made by tools/gen_clay_vehicles.py of leehyuk1108/carrotpilot, MIT License as in
ev6_mode3.py). The map at the right (v29): ev6_mode3_map.py.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pyray as rl

import ev6_mode3 as M
import ev6_mode3_map as MAP
import ev6_mode3_reverse as BACK

SCALE = 2
RETRY_S = 10.0
LOST_S, LOST_LONG_S = 20.0, 120.0     # v59: nothing comes from the comma
FONT_DIR = Path(__file__).resolve().parents[2] / "assets/fonts"
FONT_FILES = {"bold": "Pretendard-SemiBold.ttf", "regular": "Pretendard-Medium.ttf"}
LATIN = frozenset(range(32, 127)) | frozenset(map(ord, "°·…"))
KOREAN = frozenset(ord(c) for c in "".join(
    [*M.LIMIT_SIGNS.values(), *M.TURN_LABELS.values(), *(a + b for _, a, _, b in M.SIGNS.values()),
     "자동주행도착시간분다음구간평균단속중정지예정감속카메라커브방지턱신호출발"]) if ord(c) >= 128)
MAX_GLYPHS = 900
MAX_VERTICES = 24000
MAX_MAP_VERTICES = 60000
CLAY_FILE = Path(__file__).resolve().parent / "assets/ev6_clay_car.npz"
CLAY_ON = Path("/data/ev6_clay_on")
OTHERS_FILE = CLAY_FILE.with_name("ev6_clay_others.npz")      # v32, only on a Jetson: a truck, a motorcycle, a person
SIZES = {"car": (1.9, 4.6, 1.6), "truck": (2.4, 7.0, 2.9), "moto": (0.85, 2.0, 1.7), "ped": (0.65, 0.4, 1.75), "van": (1.92, 5.1, 1.95)}   # width, length, height
CLAY, CLAY_LEAD = (190, 179, 164), (232, 222, 208)
COOL, COOL_LEAD = (150, 156, 164), (182, 188, 196)      # the same beside the coloured cars


def color(rgb, alpha: float = 1.0) -> rl.Color:
    return rl.Color(int(rgb[0]), int(rgb[1]), int(rgb[2]), max(0, min(255, int(255 * alpha + 0.5))))


def vec(x: float, y: float) -> rl.Vector2:
    return rl.Vector2(x, y)


class Ground:
    """Hands all coloured surfaces to the GPU in one mesh; a call from Python for each corner would take too long."""

    def __init__(self, most: int = MAX_VERTICES) -> None:
        self.most = most
        mesh = rl.Mesh()
        mesh.vertexCount, mesh.triangleCount = most, most // 3
        mesh.vertices = rl.ffi.cast("float *", rl.mem_alloc(most * 12))
        mesh.colors = rl.ffi.cast("unsigned char *", rl.mem_alloc(most * 4))
        rl.ffi.buffer(mesh.vertices, most * 12)[:] = bytes(most * 12)
        rl.ffi.buffer(mesh.colors, most * 4)[:] = bytes(most * 4)
        self.held = rl.ffi.new("Mesh *", mesh)
        rl.upload_mesh(self.held, True)
        self.mesh, self.material = self.held[0], rl.load_material_default()

    def draw(self, grids) -> None:
        self.triangles([M.grid_triangles(grid) for grid in grids])

    def triangles(self, parts) -> None:
        """parts: (corners, their colours) each, the lowest first."""
        if not parts:
            return
        points = np.concatenate([p for p, _ in parts])[:self.most]
        paint = np.ascontiguousarray(np.concatenate([c for _, c in parts])[:self.most].astype(np.uint8))
        xyz = np.zeros((len(points), 3), np.float32)
        xyz[:, :2] = points
        rl.rl_draw_render_batch_active()          # what was drawn before stays below
        rl.update_mesh_buffer(self.mesh, 0, rl.ffi.cast("void *", xyz.ctypes.data), xyz.nbytes, 0)
        rl.update_mesh_buffer(self.mesh, 3, rl.ffi.cast("void *", paint.ctypes.data), paint.nbytes, 0)
        self.mesh.vertexCount, self.mesh.triangleCount = len(points), len(points) // 3
        rl.rl_disable_backface_culling()
        try:
            rl.draw_mesh(self.mesh, self.material, rl.matrix_identity())
        finally:
            rl.rl_enable_backface_culling()

    def close(self) -> None:
        rl.unload_mesh(self.mesh)
        rl.unload_material(self.material)


def clay_model(file=CLAY_FILE, name=""):
    """The grey car (or another road user) as a model of 1 x 1 x 1 m (x right, y ahead, z up) like the others, or None."""
    try:
        with np.load(file) as f:
            points = f[name + "points"].astype(np.float32) * (float(f[name + "scale"]) / 32767.0)
            light, faces = f[name + "light"], f[name + "quads"][:, [0, 1, 2, 0, 2, 3]].reshape(-1).astype(np.uint16)
    except (OSError, KeyError, ValueError) as exc:
        print(f"EV6 mode 3: no clay cars: {exc!r}", flush=True)
        return None
    low, high = points.min(axis=0), points.max(axis=0)
    size = high - low
    corners = np.stack([points[:, 0] / size[0], (points[:, 2] - (low[2] + high[2]) * 0.5) / size[2], points[:, 1] / high[1]], axis=1)
    paint = np.full((len(points), 4), 255, np.uint8)
    paint[:, :3] = light[:, None]
    mesh = rl.Mesh()
    mesh.vertexCount, mesh.triangleCount = len(points), len(faces) // 3
    for name, kind, values in (("vertices", "float *", corners.astype(np.float32)), ("colors", "unsigned char *", paint),
                               ("indices", "unsigned short *", faces)):
        data = np.ascontiguousarray(values).tobytes()
        memory = rl.mem_alloc(len(data))
        rl.ffi.buffer(memory, len(data))[:] = data
        setattr(mesh, name, rl.ffi.cast(kind, memory))
    held = rl.ffi.new("Mesh *", mesh)
    rl.upload_mesh(held, False)
    return rl.load_model_from_mesh(held[0])


# v54: wheels that turn. Put into the shader of Carrot's cars; what belongs to a wheel is told by the alpha of its corners, which nothing else uses
WHEEL_ALPHA = (255, 250, 245)
TURNS = """
uniform vec4 hubs;
uniform vec4 spin;
OUT vec4 fragWheel;
vec2 turned(vec2 v) { return vec2(spin.x * v.x + spin.y * v.y, spin.x * v.y - spin.y * v.x); }
"""
TURN = """
    vec3 corner = vertexPosition, way = vertexNormal;
    fragWheel = vec4(0.0);
    if (vertexColor.a < 0.99) {
        float hub = vertexColor.a > 0.97 ? hubs.x : hubs.y;
        vec2 size = max(hubs.zw, vec2(0.001));
        vec2 at = turned(vec2(corner.y - hub, corner.z - size.y) / size);
        fragWheel = vec4(at, 1.0, abs(vertexNormal.x));
        corner.yz = at * size + vec2(hub, size.y);
        way.yz = turned(way.yz * size) / size;
    }
"""
TREAD = """
    if (fragWheel.z > 0.5) {
        float far_ = length(fragWheel.xy);
        vec2 own = vec2(spin.x * fragWheel.x - spin.y * fragWheel.y, spin.x * fragWheel.y + spin.y * fragWheel.x);
        float around = atan(own.y, own.x);
        if (far_ > 0.86 && fragWheel.w < 0.7) {
            src.rgb = vec3(0.05) + vec3(0.40, 0.41, 0.43) * smoothstep(0.1, 0.7, sin(around * 8.0)) * spin.z;
        } else if (far_ < 0.72) {             // five bright spokes: the models' own are as dark as their tyres, and nobody would see them go round
            float spoke = max(smoothstep(-0.1, 0.5, cos(around * 5.0)), 1.0 - smoothstep(0.16, 0.24, far_));
            src.rgb = mix(vec3(0.04), vec3(0.78, 0.80, 0.84), mix(spoke, 0.5, spin.w));
        } else src.rgb = vec3(0.05);
    }
"""


def turning_sources(sources) -> tuple[str, str]:
    """Carrot's shader for cars, with wheels that turn"""
    vs, fs = sources
    for old, new in (("void main() {", TURNS + "void main() {" + TURN), ("vec4(vertexPosition, 1.0)", "vec4(corner, 1.0)"),
                     ("vec4(vertexNormal, 0.0)", "vec4(way, 0.0)"), ("fragColor = vertexColor;", "fragColor = vec4(vertexColor.rgb, 1.0);")):
        if old not in vs:
            raise ValueError(f"the cars' shader has changed: no {old}")
        vs = vs.replace(old, new)
    start, first = "void main() {", "vec4 src = fragColor;"
    if start not in fs or first not in fs:
        raise ValueError("the cars' shader has changed")
    fs = fs.replace("mediump", "highp")                  # what both parts of it know must be as exact in both
    return vs, fs.replace(start, "uniform vec4 spin;\nIN vec4 fragWheel;\n" + start).replace(first, first + TREAD)


class Turning:
    """v54: the coloured cars' wheels. Without them, when something has changed, the cars are as before."""
    def __init__(self, renderer) -> None:
        import cluster_renderer as cr

        self.where: dict[int, tuple] = {}              # number of the model: (shader, where its spin is)
        names = getattr(renderer, "_other_vehicle_names", [])
        if len(names) != len(renderer._other_vehicle_models):
            return
        for index, (name, model) in enumerate(zip(names, renderer._other_vehicle_models)):
            wheels = M.WHEELS.get(name)
            if wheels is None or renderer._other_vehicle_paint[index] is None:
                continue
            try:
                self.add(cr, renderer, index, model, wheels)
            except Exception as exc:
                if os.environ.get("EV6_MODE3_STRICT"):
                    raise
                print(f"EV6 mode 3: the wheels of {name} do not turn: {exc!r}", flush=True)

    def add(self, cr, renderer, index: int, model, wheels) -> None:
        mesh = model.meshes[0]
        count = int(mesh.vertexCount)
        if mesh.indices != rl.ffi.NULL or count % 3:
            raise ValueError("another kind of model")
        points = np.frombuffer(rl.ffi.buffer(mesh.vertices, count * 12), np.float32).reshape(-1, 3, 3)
        part = M.wheel_corners(points, wheels)
        if not (part == 1).any() or not (part == 2).any():
            raise ValueError("no wheels where they should be")
        sources = turning_sources(cr.vehicle_shader_sources(int(rl.rl_get_version())))
        shader = rl.load_shader_from_memory(*sources)
        places = [rl.get_shader_location(shader, name) for name in ("hubs", "spin", "paintKey", "paintOverride", "lightDir")]
        if not rl.is_shader_valid(shader) or min(places) < 0:
            raise ValueError("no shader")
        vec4 = rl.ShaderUniformDataType.SHADER_UNIFORM_VEC4
        rl.set_shader_value(shader, places[0], rl.ffi.new("float[]", list(wheels)), vec4)
        rl.set_shader_value(shader, places[1], rl.ffi.new("float[]", [1.0, 0.0, 0.0, 0.0]), vec4)
        rl.set_shader_value(shader, places[2], rl.ffi.new("float[]", [c / 255.0 for c in cr.OTHER_VEHICLE_PAINT_RGB] + [1.0]), vec4)
        rl.set_shader_value(shader, places[4], rl.ffi.new("float[]", list(cr.VEHICLE_LIGHT_DIR)), rl.ShaderUniformDataType.SHADER_UNIFORM_VEC3)
        colors = np.frombuffer(rl.ffi.buffer(mesh.colors, count * 4), np.uint8).reshape(-1, 4)
        colors[:, 3] = np.array(WHEEL_ALPHA, np.uint8)[np.repeat(part, 3)]
        rl.update_mesh_buffer(mesh, 3, mesh.colors, count * 4, 0)
        for number in range(int(model.materialCount)):
            model.materials[number].shader = shader
        renderer._vehicle_shaders.append((shader, rl.get_shader_location(shader, "viewPos")))
        renderer._other_vehicle_paint[index] = (shader, places[3])
        self.where[index] = shader, places[1]

    def tell(self, index: int, turned: float, kph: float, middle: float) -> None:
        if index not in self.where:
            return
        shader, where = self.where[index]
        near = float(np.interp(middle, [25.0, 45.0], [1.0, 0.0]))                                # far away it would only flicker
        tread = near * min(1.0, kph / 8.0)
        blur = 1.0 - near * (1.0 - float(np.interp(kph, [40.0, 110.0], [0.0, 0.5])))             # the faster, the more the spokes become a disc
        rl.set_shader_value(shader, where, rl.ffi.new("float[]", [math.cos(turned), math.sin(turned), tread, blur]),
                            rl.ShaderUniformDataType.SHADER_UNIFORM_VEC4)


class Wheel:
    """v55: a wheel to put on somebody whose own are one piece with him"""
    def __init__(self) -> None:
        points, colors = M.round_wheel()
        mesh = rl.Mesh()
        mesh.triangleCount, mesh.vertexCount = len(points), len(points) * 3
        paint = np.full((len(points) * 3, 4), 255, np.uint8)
        paint[:, :3] = np.repeat(colors, 3, axis=0)
        for name, kind, values in (("vertices", "float *", points.reshape(-1, 3)), ("colors", "unsigned char *", paint)):
            data = np.ascontiguousarray(values).tobytes()
            memory = rl.mem_alloc(len(data))
            rl.ffi.buffer(memory, len(data))[:] = data
            setattr(mesh, name, rl.ffi.cast(kind, memory))
        held = rl.ffi.new("Mesh *", mesh)
        rl.upload_mesh(held, False)
        self.model = rl.load_model_from_mesh(held[0])

    def draw(self, right, ahead, large, wide, turned, yaw, shade) -> None:
        self.model.transform = rl.matrix_multiply(rl.matrix_scale(wide, large, large), rl.matrix_rotate_x(-turned))
        grey = 255.0 * shade
        rl.draw_model_ex(self.model, rl.Vector3(right, ahead, large), rl.Vector3(0.0, 0.0, 1.0), yaw, rl.Vector3(1.0, 1.0, 1.0), color((grey, grey, grey)))


class Screen:
    def __init__(self, renderer) -> None:
        self.r = renderer
        self.anim = M.Animator()
        # v36: the live HUD's reader of the car's messages tells the lines' colours apart
        import cluster_route_replay
        plain = getattr(cluster_route_replay, "lane_color_from_code", None)
        if plain is not None and not hasattr(plain, "ev6"):
            told = lambda code: M.lane_color(plain, code)  # noqa: E731
            told.ev6 = True
            cluster_route_replay.lane_color_from_code = told
        self.fonts: dict = {}
        self.ground, self.map_ground = Ground(), Ground(MAX_MAP_VERTICES)
        self.map, self.map_view, self.map_a, self.map_t = MAP.Feed(), None, 0.0, None
        self.map_quiet = MAP.Quiet()                 # v64
        self.map_retry = -math.inf
        # not CLAY_ON.exists(): a Jetson has a /data that is closed to the HUD, and that raises (v33)
        self.clay = clay_model() if os.path.exists(CLAY_ON) or not renderer._other_vehicle_models else None
        self.kinds = M.Kinds()                        # v37
        self.looks = M.Looks()                        # v48
        self.places, self.roadside = M.Places(), M.Roadside()                 # v54
        self.turning, self.put_on, self.rolling = None, None, {}          # v54: id of a box: how far his wheels have turned, his speed
        self.vans, self.van = M.Vans(), None          # v53
        self.marks: list[dict] = []                   # v38: painted on the road; v41: posts
        self.junctions: list = []                     # v41
        self.road = None                              # v44: the road as its paint shows it
        self.slowly = M.Slowly()                      # v43
        self.calm = M.Light()                         # v51
        self.back = BACK.Anim()                       # v59: in R
        self.near = BACK.Near()                       # v60: in D, something close before us
        self.vehicles: list = []
        self.others: dict | None = None               # v32: their models, once somebody is found
        self.fine = self.fine_car()
        self.target = rl.load_render_texture(int(M.W) * SCALE, int(M.H) * SCALE)
        if not self.target.id:
            raise RuntimeError("no render texture for mode 3")
        rl.set_texture_filter(self.target.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)

    @staticmethod
    def fine_car():
        """v41: our car from a fine model, only on a Jetson; None: the one of the other screens."""
        if importlib.util.find_spec("ev6_mode3_car") is None:
            return None
        try:
            from ev6_mode3_car import Car
            return Car()
        except Exception as exc:
            if os.environ.get("EV6_MODE3_STRICT"):
                raise
            print(f"EV6 mode 3: our car as on the other screens, {exc!r}", flush=True)
            return None

    def close(self) -> None:
        if self.fine is not None:
            self.fine.close()
        for _, font in self.fonts.values():
            rl.unload_font(font)
        self.fonts = {}
        self.map.stop()
        self.ground.close()
        self.map_ground.close()
        for model in (self.clay, *(self.others or {}).values()):
            if model is not None:
                rl.unload_model(model)
        rl.unload_render_texture(self.target)

    # --- text ------------------------------------------------------------------------------------------------------------
    def font(self, text: str, weight: str, size: float):
        """The font with all of the text's letters: a road's name can bring new ones at any time."""
        big = size >= 100.0
        wanted = frozenset(map(ord, text)) - {10, 13}
        entry = self.fonts.get((weight, big))
        if entry is not None and wanted <= entry[0]:
            return entry[1]
        letters = wanted | (frozenset(map(ord, "0123456789-")) if big else LATIN | KOREAN)
        if entry is not None and len(entry[0] | letters) <= MAX_GLYPHS:
            letters |= entry[0]
        codes = sorted(letters)
        held = rl.ffi.new("int[]", codes)
        path = FONT_DIR / FONT_FILES[weight]
        if not path.is_file():
            return None
        for base in (290, 240, 200, 150) if big else (92, 72, 56):
            font = rl.load_font_ex(str(path), base, rl.ffi.cast("int *", held), len(codes))
            # raylib makes its picture of the letters too small at times and leaves some out: a 72 without its 7
            # (one that the font does not have at all has no width of its own either: no reason to try again)
            if font.texture.id and all(
                    font.recs[i].width > 0 or font.glyphs[i].advanceX <= 0 for i, code in enumerate(codes) if code != 32):
                break
            rl.unload_font(font)
        else:
            return None
        texture = rl.ffi.new("Texture2D *", font.texture)
        rl.gen_texture_mipmaps(texture)
        font.texture.mipmaps = texture[0].mipmaps
        rl.set_texture_filter(font.texture, rl.TextureFilter.TEXTURE_FILTER_TRILINEAR)
        if entry is not None:
            rl.rl_draw_render_batch_active()      # text of this frame that still needs the old letters
            rl.unload_font(entry[1])
        self.fonts[(weight, big)] = (letters, font)
        return font

    def face(self, text: str, weight: str, size: float):
        if any(0x2E80 <= ord(c) < 0xAC00 or ord(c) >= 0xF900 for c in text):   # Pretendard has no Chinese letters
            return self.r._korean_font or self.r._font
        return self.font(text, weight, size) or self.r._korean_font or self.r._font

    def width(self, text: str, size: float, weight: str = "bold") -> float:
        return rl.measure_text_ex(self.face(text, weight, size), text, size, 0.0).x if text else 0.0

    def text(self, text: str, x: float, cy: float, size: float, rgb=M.WHITE, alpha: float = 1.0, weight: str = "bold",
             align: float = 0.0) -> float:
        """Its width; align 0: starts at x, 0.5: centred on it, 1: ends there."""
        if not text or alpha <= 0.0:
            return 0.0
        face = self.face(text, weight, size)
        extent = rl.measure_text_ex(face, text, size, 0.0)
        rl.draw_text_ex(face, text, vec(x - extent.x * align, cy - extent.y * 0.5), size, 0.0, color(rgb, alpha))
        return extent.x

    def fit(self, text: str, size: float, room: float, smallest: float, weight: str = "bold") -> tuple[str, float]:
        wide = self.width(text, size, weight)
        if wide <= room:
            return text, size
        size = max(smallest, size * room / wide)
        if self.width(text, size, weight) <= room + 0.5:
            return text, size
        while text and self.width(text + "…", size, weight) > room:
            text = text[:-1]
        return text.rstrip() + "…", size

    # --- shapes ------------------------------------------------------------------------------------------------------------
    @staticmethod
    def box(x, y, w, h, r, rgb, alpha: float = 1.0) -> None:
        if w > 0.0 and h > 0.0 and alpha > 0.0:
            rl.draw_rectangle_rounded(rl.Rectangle(x, y, w, h), min(1.0, 2.0 * r / min(w, h)), 12, color(rgb, alpha))

    @staticmethod
    def disc(cx, cy, r, rgb, alpha: float = 1.0) -> None:
        rl.draw_circle_sector(vec(cx, cy), r, 0.0, 360.0, 48, color(rgb, alpha))

    @staticmethod
    def ring(cx, cy, r, width, rgb, alpha: float = 1.0, start: float = 0.0, sweep: float = 360.0) -> None:
        if sweep > 0.0:
            rl.draw_ring(vec(cx, cy), r - width, r, start, start + sweep, max(4, int(sweep / 5.0)), color(rgb, alpha))

    @staticmethod
    def polygon(points, rgb, alpha: float = 1.0) -> None:
        """A convex one, whichever way round."""
        paint = color(rgb, alpha)
        for (bx, by), (cx, cy) in zip(points[1:], points[2:]):
            (ax, ay) = points[0]
            if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) > 0.0:
                bx, by, cx, cy = cx, cy, bx, by
            rl.draw_triangle(vec(ax, ay), vec(bx, by), vec(cx, cy), paint)

    def stroke(self, points, width: float, rgb, alpha: float = 1.0) -> None:
        """Lines with round corners. Opaque ones only look right: the corners lie over the lines."""
        for a, b in zip(points, points[1:]):
            rl.draw_line_ex(vec(*a), vec(*b), width, color(rgb, alpha))
        for p in points:
            self.disc(*p, width * 0.5, rgb, alpha)

    def arrow(self, cx, cy, size, points, rgb) -> None:
        """A line through points (of a box from -0.5 to 0.5) that ends in a head."""
        placed = [(cx + x * size, cy + y * size) for x, y in points]
        (ax, ay), (bx, by) = placed[-2:]
        length = math.hypot(bx - ax, by - ay) or 1.0
        dx, dy, head = (bx - ax) / length, (by - ay) / length, size * 0.26
        neck = (bx - dx * head * 0.8, by - dy * head * 0.8)
        self.stroke([*placed[:-1], neck], size * 0.13, rgb)
        side = head * 0.78
        self.polygon([(bx, by), (neck[0] - dy * side, neck[1] + dx * side), (neck[0] + dy * side, neck[1] - dx * side)], rgb)

    # --- the frame ----------------------------------------------------------------------------------------------------------
    def look(self, state, now: float, low: bool = False):
        """What there is around, for the drawing and for the page in a browser (v41): (camera, road users), marks and junctions beside."""
        dt = 0.0 if self.anim.last is None else min(0.3, max(0.0, now - self.anim.last))
        self.anim.update(state, bool(self.r.is_metric), now, low)
        eye = self.anim.view.update(state, now, self.anim.low_a)
        self.slowly.update(M.ego_kph(state), dt)
        self.calm.update(state, now)
        self.vehicles = self.road_users(state)
        self.junctions = self.side_roads(state, now, dt)
        return eye, self.vehicles

    def side_roads(self, state, now: float, dt: float) -> list:
        import cluster_renderer as cr

        shown = getattr(cr, "EV6_JUNCTIONS", None)           # v41, only on a Jetson with a map
        if shown is None:
            return []
        try:
            view = self.map.view(now)
            _, left, right = M.road_lines(state)
            out = shown.view(self.map.junctions, view, self.marks, left, right, dt)
            roads = getattr(cr, "EV6_ROADS", None)           # v62: where the camera has them, as far as it knows
            if roads is None:
                return out
            roads.ask(self.map.junctions, view)
            own, share = roads.junctions()
            for one in out:
                one.shade *= 1.0 - share
            return [one for one in out if one.shade > 0.0] + own
        except Exception as exc:                              # the rest goes on without them
            if os.environ.get("EV6_MODE3_STRICT"):
                raise
            print(f"EV6 junctions: switched off, {exc!r}", flush=True)
            cr.EV6_JUNCTIONS = None
            return []

    @staticmethod
    def path_end(vehicles) -> float | None:
        """The path is drawn as far as to whoever is before us."""
        lead = min((v[1] - v[0].length_m * 0.5 for v in vehicles if abs(v[2]) < 1.4 and v[1] > 4.0), default=None)
        return None if lead is None else max(9.0, lead - 0.8)

    def compose(self, state, signal_lights, extras: M.Extras, now: float) -> None:
        import cluster_renderer as cr

        metric = bool(self.r.is_metric)
        low = calm_alert(state) is not None or getattr(getattr(state.navi_live, "route", None), "remaining_distance_m", 0) > 0
        eye, vehicles = self.look(state, now, low)      # may build meshes: before the target is bound
        back = self.back                                # v59: in R from above; on the way there and back a little of both
        told, reverse = BACK.told(), self.r._ev6_reverse_screen_active(state)
        back.update(reverse, told, state.steering_angle_deg, now)
        self.near.update(not reverse and M.ego_kph(state) < BACK.NEAR_KPH, told, now)
        eye = BACK.camera(eye, back, self.near)
        fine = self.fine if cr.ego_model_name(state.car_fingerprint) == "ev6" else None
        if fine is not None:
            fine.draw(eye, signal_lights, M.stop_lights(state), M.ego_kph(state) * back.leaves)
        rl.begin_texture_mode(self.target)
        try:
            rl.clear_background(color(M.BG))
            rl.rl_push_matrix()
            rl.rl_scalef(SCALE, SCALE, 1.0)
            try:
                grids = []
                if back.leaves > 0.0:
                    grids = M.road_grids(eye, state, self.anim.paints, self.anim.odometer_m, self.path_end(vehicles), self.marks, self.junctions, self.road)
                    for box, middle, right in vehicles:
                        place, (width, length, _) = M.drawn(box, middle)
                        grids.append(self.shadow(eye, right, place, width, length))
                    grids += BACK.before(eye, self.near)
                if back.k > 0.0:
                    grids = self.ground_back(eye, state, grids)
                self.ground.draw(grids)
            finally:
                rl.rl_pop_matrix()
            if back.leaves > 0.05 or fine is None:
                self.cars(eye, state, vehicles if back.leaves > 0.05 else [], ours=fine is None, there=back.leaves)
            rl.rl_push_matrix()
            rl.rl_scalef(SCALE, SCALE, 1.0)
            try:
                if fine is not None:
                    fine.show()
                if back.leaves > 0.0:
                    self.road_map(now)
                    second_row("show", self)            # v58: below the lights at the sides
                    self.washes(now)
                    self.speed(state, metric)
                    self.sign(state, metric)
                    self.signal(state)
                    self.turn(metric)
                if back.leaves > 0.5:
                    self.lanes()
                if back.k > 0.0:
                    self.aside(state, metric, eye)
                self.status(state, extras)
                self.arrows(signal_lights)
                if not self.alert(state) and not self.lost() and back.leaves > 0.5:
                    self.arrival(state, metric)
            finally:
                rl.rl_pop_matrix()
        finally:
            rl.end_texture_mode()

    # --- in R (v59) ---------------------------------------------------------------------------------------------------------------------
    def ground_back(self, eye, state, grids: list) -> list:
        """The road from above: what belongs to driving fades, below what parking needs"""
        back = self.back
        grids = [(points, np.concatenate([colors[..., :3], colors[..., 3:] * back.leaves], axis=-1)) for points, colors in grids]
        under = BACK.glow(eye, 0.0, M.REAR_M + 1.2, 7.5, 5.6, BACK.FLOOR, 0.85 * back.e, 1.3)
        points, colors = self.shadow(eye, 0.0, (M.REAR_M + M.NOSE_M) * 0.5, 1.9 * M.CAR_SCALE, 4.68 * M.CAR_SCALE)
        colors[..., 3] *= back.e
        found = BACK.ground(eye, back, bool(state.left_blindspot), bool(state.right_blindspot))
        return [grid for grid in (under, *grids, *found, (points, colors)) if len(grid[0]) >= 2]

    def aside(self, state, metric: bool, eye) -> None:
        """Left and right of it: what was there goes, the gear and the steering wheel come"""
        back, ko = self.back, self.r.language == "ko"
        gone, a = 1.0 - back.leaves, back.comes
        if back.leaves > 0.0:                            # both sides have nothing but the background below them
            solid, clear = color(M.BG, gone), color(M.BG, 0.0)
            rl.draw_rectangle_rec(rl.Rectangle(0, 0, 640, M.H), solid)
            rl.draw_rectangle_gradient_h(640, 0, 40, int(M.H), solid, clear)
            rl.draw_rectangle_gradient_h(1310, 0, 50, int(M.H), clear, solid)
            rl.draw_rectangle_rec(rl.Rectangle(1360, 0, M.W - 1360, M.H), solid)
        self.text(str(M.shown_speed(M.ego_kph(state), metric)), M.LEFT_CX, M.SPEED_CY, 166.0, M.WHITE, gone, weight="regular", align=0.5)
        if a <= 0.0:
            return
        gear = str(getattr(state, "gear_text", "") or "").strip().upper()
        for i, letter in enumerate("PRND"):
            cx, on = M.LEFT_CX + (i - 1.5) * BACK.GEARS_PX, letter == gear
            if on:
                self.box(cx - 29.0, BACK.GEARS_CY - 27.0, 58.0, 54.0, 16.0, M.WHITE, a)
            self.text(letter, cx, BACK.GEARS_CY, 36.0, M.INK if on else M.MUTED, a, align=0.5)
        (cx, cy, r), steer = BACK.WHEEL, back.steer
        rim = tuple(b + (w - b) * a for b, w in zip(M.BG, M.WHITE))       # its parts lie over each other
        self.ring(cx, cy, r, 13.0, rim)
        for spoke in (0.0, 180.0, 90.0):
            turn = math.radians(spoke - steer)           # the car's angle grows to the left
            rl.draw_line_ex(vec(cx + 14.0 * math.cos(turn), cy + 14.0 * math.sin(turn)),
                            vec(cx + (r - 10.0) * math.cos(turn), cy + (r - 10.0) * math.sin(turn)), 15.0, color(rim))
        self.disc(cx, cy, 21.0, rim)
        if abs(steer) < 5.0:
            self.text("핸들 가운데" if ko else "Wheel straight", cx, 352.0, 34.0, M.WHITE, a, align=0.5)
        else:
            side = ("왼쪽" if steer > 0 else "오른쪽") if ko else ("Left" if steer > 0 else "Right")
            value = f"{abs(steer):.0f}°"
            x = cx - (self.width(side, 30.0, "regular") + 10.0 + self.width(value, 44.0)) * 0.5
            x += self.text(side, x, 353.0, 30.0, M.MUTED, a, weight="regular") + 10.0
            self.text(value, x, 350.0, 44.0, M.WHITE, a)
        if back.marks > 0.0:
            way = BACK.way_back(steer)
            off = BACK.HALF_M * M.CAR_SCALE + 0.42
            for far, _ in BACK.MARKS:
                right, ahead, heading = BACK.on_way(way, far)
                x, y = eye.project(right + math.cos(heading) * off, ahead - math.sin(heading) * off)
                self.text(f"{far:.0f}m", float(x), float(y), 24.0, M.MUTED, back.marks, align=0.5)

    def lost(self) -> bool:
        """v59, on a Jetson: nothing comes from the comma. Without a word the screen looks as if it had stopped."""
        import cluster_renderer as cr
        seconds = getattr(cr, "EV6_LOST", None)
        seconds = seconds() if seconds is not None else None
        if seconds is None or seconds < LOST_S:
            return False
        ko = self.r.language == "ko"
        title = "콤마를 기다리고 있습니다" if ko else "Waiting for the comma"
        long = seconds >= LOST_LONG_S
        rl.draw_rectangle_gradient_v(int(M.CENTER_X) - 400, 372, 800, 108, color(M.BG, 0.35), color(M.BG, 0.95))
        self.text(title, M.CENTER_X, 416.0 if long else 432.0, 42.0, align=0.5)
        if long:
            self.text("계속 이러면 주차한 뒤 젯슨 전원을 껐다 켜 주세요" if ko else "If this stays, park and switch the Jetson off and on again",
                      M.CENTER_X, 454.0, 26.0, (196, 202, 210), weight="regular", align=0.5)
        return True

    def show(self) -> None:
        """The finished screen onto the frame, colours as they are and the frame opaque."""
        rl.clear_background(color((0, 0, 0)))
        rl.rl_set_blend_factors_separate(rl.RL_ONE, rl.RL_ZERO, rl.RL_ZERO, rl.RL_ONE, rl.RL_FUNC_ADD, rl.RL_FUNC_ADD)
        rl.begin_blend_mode(rl.BlendMode.BLEND_CUSTOM_SEPARATE)
        try:
            rl.draw_texture_pro(self.target.texture, rl.Rectangle(0, 0, M.W * SCALE, -M.H * SCALE), rl.Rectangle(0, 0, self.r.width, self.r.height),
                                vec(0, 0), 0.0, rl.WHITE)
        finally:
            rl.end_blend_mode()

    # --- cars -----------------------------------------------------------------------------------------------------------------
    def road_users(self, state) -> list:
        """(box, its middle ahead, to the right) of each, the farthest first. The normal screen's choice of them, so the same
        car does not show twice. Those that a Jetson finds in the picture (v32) join them, or tell what they are."""
        import cluster_renderer as cr

        scene = self.r._scene_for_state(state, True, self.r._current_theme())
        out = []
        for box in scene.vehicles:
            if not box.source or box.source == "radarPoint" or box.longitudinal_m is None:
                continue
            right = box.center.x + scene.scene_shift_x_m
            middle = M.rear_of(box.longitudinal_m, right) + box.length_m * 0.5
            if M.NEAR_M < middle < 110.0 and abs(right) < 9.0:
                out.append((box, middle, right))
        others, found = getattr(cr, "EV6_OTHERS", None), None
        self.marks = []
        if others is not None:
            try:
                found = others.view(state.speed_kph / 3.6)
                self.marks = self.slowly.marks(others.paint())
            except Exception as exc:                    # the rest of the screen goes on without them
                if os.environ.get("EV6_MODE3_STRICT"):
                    raise
                print(f"EV6 cars: switched off, {exc!r}", flush=True)
                others.stop()
                cr.EV6_OTHERS = None
        self.road, roads = None, getattr(cr, "EV6_ROADS", None)
        self.anim.paints.seen = {}
        if roads is not None:                           # v44
            try:
                self.road = roads.look(state.speed_kph / 3.6)
                self.marks = M.both(self.marks, roads.paint())
                self.anim.paints.seen = {} if self.road is None else {
                    one.place: M.COLOR_CODES[one.color] for one in self.road.lines if getattr(one, "certain", False) and one.color in M.COLOR_CODES}   # v53
            except Exception as exc:
                if os.environ.get("EV6_MODE3_STRICT"):
                    raise
                print(f"EV6 road: switched off, {exc!r}", flush=True)
                roads.stop()
                cr.EV6_ROADS, self.road = None, None
        if found or self.kinds.known:
            if self.others is None:
                self.others = {kind: clay_model(OTHERS_FILE, kind + "_") for kind in ("truck", "moto", "ped")}
            if found is not None:                       # v54
                kinds = {i: found[k]["kind"] for i, k in M.pair(out, found).items()}
                drawn = self.roadside.update(time.monotonic(), out, [kinds.get(i) for i in range(len(out))], M.road_lines(state)[1:])
                out = [one for one, there in zip(out, drawn) if there]
            out = M.joined(out, found or [], SIZES, self.kinds, time.monotonic(), self.vans)
        places = self.places.update(time.monotonic(), [
            (middle - box.length_m * 0.5, right, getattr(box, "told_by", box.source), box.absolute_speed_kph, box.primary) for box, middle, right in out],
            abs(state.speed_kph or 0.0) < 1.0, abs(state.speed_kph or 0.0))          # v54
        out = self.same_looks([(box, rear + box.length_m * 0.5, right) for (box, _, _), (rear, right) in zip(out, places)])
        self.rolling = {id(box): wheel for (box, _, _), wheel in zip(out, self.places.wheels)}
        for box, middle, right, wheel in self.places.missing(time.monotonic(), out):       # v55
            out.append((box, middle, right))
            self.rolling[id(box)] = wheel
        return sorted(out, key=lambda item: -item[1])

    def same_looks(self, vehicles: list) -> list:
        """v48: each stays the coloured car that he was"""
        if not self.r._other_vehicle_models:
            return vehicles
        cars = [i for i, v in enumerate(vehicles) if getattr(v[0], "kind", "car") == "car"]
        van, count = self.van_model(), len(self.r._other_vehicle_models)

        def number(box) -> int:
            if box.model_key == M.VAN:
                return M.VAN
            chosen = self.r._other_model_index(box)
            return (chosen + 1) % count if chosen == van and self.others is not None else chosen     # the camera would have told of a van
        numbers = self.looks.update(time.monotonic(), [(vehicles[i][1], vehicles[i][2], number(vehicles[i][0])) for i in cars], van,
                                    {n: self.places.back[i].model_key for n, i in enumerate(cars) if i in self.places.back
                                     and getattr(self.places.back[i], "kind", "car") == "car"})
        for i, number in zip(cars, numbers):
            box, middle, right = vehicles[i]
            if box.model_key != number:
                if isinstance(box, M.Other):
                    box.model_key = number
                else:
                    box = dataclasses.replace(box, model_key=number)
                vehicles[i] = box, middle, right
        return vehicles

    def van_model(self) -> int | None:
        """v53: which of the coloured cars is a van, in the order of Carrot's _load_other_vehicle_models"""
        if self.van is None:
            import cluster_renderer as cr
            names = sorted(path.name for path in cr.OTHER_VEHICLE_MODELS_DIR.glob("*.obj")) if cr.OTHER_VEHICLE_MODELS_DIR.is_dir() else []
            names = names if len(names) == len(self.r._other_vehicle_models) else []
            self.van = next((i for i, name in enumerate(names) if "staria" in name), -1)
        return self.van if self.van >= 0 else 0

    @staticmethod
    def shadow(eye: M.Eye, right, middle, width, length):
        ahead = middle + length * np.array([-0.56, -0.48, 0.48, 0.56])
        across = right + width * np.array([-0.62, -0.48, 0.48, 0.62])
        points = eye.project(across[None], ahead[:, None])
        alpha = 0.75 * np.outer([0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]) * M.far_fade(middle) * M.side_fade(points[..., 0])
        return points, M.rgba((0, 0, 0), alpha)

    def cars(self, view: M.Eye, state, vehicles, ours: bool = True, there: float = 1.0) -> None:
        import cluster_renderer as cr
        from cluster_scene import EV6_EGO_HEIGHT_M, EV6_EGO_LENGTH_M, EV6_EGO_WIDTH_M

        r = self.r
        eye = rl.Vector3(*view.place)
        camera = rl.Camera3D(eye, rl.Vector3(*(view.place + 10.0 * view.axis)), rl.Vector3(0.0, 0.0, 1.0), 45.0,
                             rl.CameraProjection.CAMERA_PERSPECTIVE)
        at = rl.ffi.new("float[]", [eye.x, eye.y, eye.z])
        for shader, loc in r._vehicle_shaders:
            if loc >= 0:
                rl.set_shader_value(shader, loc, at, rl.ShaderUniformDataType.SHADER_UNIFORM_VEC3)
        near, f = 1.0, M.FOCAL
        rl.begin_mode_3d(camera)
        try:
            # as M.Eye.project(): its axis is not in the middle of the panel
            rl.rl_set_matrix_projection(rl.matrix_frustum(-M.CENTER_X / f * near, (M.W - M.CENTER_X) / f * near,
                                                          (view.row - M.H) / f * near, view.row / f * near, near, 300.0))
            rl.rl_disable_backface_culling()
            up = rl.Vector3(0.0, 0.0, 1.0)
            for ahead, right, low, high, radius, rgb in M.post_parts(self.marks) if there > 0.5 else ():
                rl.draw_cylinder_ex(rl.Vector3(right, ahead, low), rl.Vector3(right, ahead, high), radius, radius, 10, color(rgb))
            others = [v for v in vehicles if (self.others or {}).get(getattr(v[0], "kind", "car")) is not None]
            for box, middle, right in others:
                plain, lead = (COOL, COOL_LEAD) if self.clay is None else (CLAY, CLAY_LEAD)
                paint = cr.VEHICLE_CUTIN_TINT if box.cut_in else lead if box.primary else plain
                shade = (0.45 + 0.55 * float(M.far_fade(middle))) * box.shade * there
                place, size = M.drawn(box, middle)
                yaw = math.degrees(math.atan2(-box.forward_x, box.forward_y))
                rl.draw_model_ex(self.others[box.kind], rl.Vector3(right, place, 0.0), up, yaw,
                                 rl.Vector3(*size), color([c * shade for c in paint[:3]]))
                for wheel in M.put_on(box.kind, size, (box.forward_x, box.forward_y), place, right) if middle < 45.0 else ():       # v55
                    self.put_on = self.put_on or Wheel()
                    self.put_on.draw(*wheel, self.rolling.get(id(box), (0.0, 0.0))[0], yaw, shade)
            vehicles = [v for v in vehicles if not any(v is other for other in others)]
            if self.clay is not None:
                for box, middle, right in vehicles:
                    paint = CLAY_LEAD if box.primary else CLAY
                    if box.cut_in:
                        paint = cr.VEHICLE_CUTIN_TINT
                    elif tuple(box.body_color[:3]) in (tuple(cr.RED), tuple(cr.AMBER)):
                        paint = box.body_color[:3]                 # comes towards us or crosses
                    shade = (0.45 + 0.55 * float(M.far_fade(middle))) * getattr(box, "shade", 1.0) * there
                    place, size = M.drawn(box, middle)
                    rl.draw_model_ex(self.clay, rl.Vector3(right, place, 0.0), up, math.degrees(math.atan2(-box.forward_x, box.forward_y)),
                                     rl.Vector3(*size), color([c * shade for c in paint[:3]]))
            elif r._other_vehicle_models:
                self.turning = self.turning or Turning(r)
                for box, middle, right in vehicles:
                    index = r._other_model_index(box)
                    self.turning.tell(index, *self.rolling.get(id(box), (0.0, 0.0)), middle)
                    warning = cr.VEHICLE_CUTIN_TINT if box.cut_in else None
                    if tuple(box.body_color[:3]) in (tuple(cr.RED), tuple(cr.AMBER)):
                        warning = tuple(box.body_color[:3])        # comes towards us or crosses
                    painted = r._set_other_paint(index, warning) or warning is None
                    yaw = math.degrees(math.atan2(-box.forward_x, box.forward_y))
                    shade = (0.45 + 0.55 * float(M.far_fade(middle))) * getattr(box, "shade", 1.0) * there  # into the dark far away; a car seen through looks broken
                    tint = [c * shade for c in (M.WHITE if painted else warning)]
                    place, size = M.drawn(box, middle)
                    rl.draw_model_ex(r._other_vehicle_models[index], rl.Vector3(right, place, 0.0), up, yaw,
                                     rl.Vector3(*size), color(tint))
            model, name = r._ego_model(cr.ego_model_name(state.car_fingerprint))
            size = (EV6_EGO_WIDTH_M, EV6_EGO_LENGTH_M, EV6_EGO_HEIGHT_M) if name == "ev6" else (1.95, 4.68, 1.5)
            model = model or r._vehicle_model
            if model is not None and ours:
                rl.draw_model_ex(model, rl.Vector3(0.0, (M.REAR_M + M.NOSE_M) * 0.5, 0.0), up, 0.0,
                                 rl.Vector3(*(M.CAR_SCALE * v for v in size)), rl.WHITE)
        finally:
            rl.rl_draw_render_batch_active()
            rl.rl_enable_backface_culling()
            rl.end_mode_3d()

    # --- map ---------------------------------------------------------------------------------------------------------------------
    def road_map(self, now: float, low: float | None = None) -> None:
        """At the right, below the next turn; fades out where it was when nobody knows any more where the car is."""
        if now < self.map_retry:
            return
        try:
            self.draw_map(now, float(M.smooth(self.anim.turn_a)) if low is None else low)
        except Exception:                               # the rest of the screen does without it
            if os.environ.get("EV6_MODE3_STRICT"):
                raise
            self.map_retry = now + 60.0
            print("EV6 mode 3: the map failed, none for a while:", flush=True)
            traceback.print_exc()

    def draw_map(self, now: float, low: float) -> None:
        """low: 1 below the next turn, 0 as high as the screen"""
        view = self.map.view(now)
        dt, self.map_t = 0.0 if self.map_t is None else min(0.3, max(0.0, now - self.map_t)), now
        self.map_a = M.approach(self.map_a, float(view is not None), dt, 0.5)
        self.map_view = view or self.map_view
        if self.map_view is None or self.map_a <= 0.0:
            return
        import cluster_renderer as cr
        alpha = float(M.smooth(self.map_a)) * (1.0 - getattr(getattr(cr, "EV6_CABIN", None), "covers", 0.0))        # v58
        if alpha <= 0.0:
            return
        route = MAP.route_grids(self.map_view, self.map.route, alpha, low)
        quiet = self.map_quiet.update(dt, bool(route))
        roads = MAP.road_triangles(self.map_view, self.map.roads, alpha, low, float(M.smooth(quiet)))
        parts = [] if roads is None else [roads]
        parts += [M.grid_triangles(grid) for grid in route]
        self.map_ground.triangles(parts)
        cx, cy = MAP.CX, MAP.CY
        self.polygon([(cx, cy - 20.0), (cx + 20.0, cy + 16.0), (cx, cy + 8.0)], M.WHITE, alpha)
        self.polygon([(cx, cy - 20.0), (cx, cy + 8.0), (cx - 20.0, cy + 16.0)], M.WHITE, alpha)

    # --- lights at the sides ----------------------------------------------------------------------------------------------------
    def washes(self, now: float) -> None:
        beat = 0.55 + 0.45 * math.cos(now * 2.0 * math.pi / 1.3)
        for i, (side, curtain) in enumerate(zip(self.anim.side, self.anim.curtain)):
            danger = side > 0.9 and curtain > 0.0
            if side > 0.0:
                rgb, alpha = (M.DANGER, 0.85 * beat) if danger else ((255, 138, 0), 0.55 * side)
                lit, clear = color(rgb, alpha), color(rgb, 0.0)
                rl.draw_rectangle_gradient_h(1600 if i else 0, 0, 320, int(M.H), clear if i else lit, lit if i else clear)
            if curtain > 0.0:
                rgb = M.DANGER if danger else M.WHITE
                wide = int(960 * float(M.smooth(curtain)))
                x = 960 if i else 960 - wide
                strength = beat if danger else 0.5
                tail, clear = min(wide, 320), color(rgb, 0.0)        # it ends softly in the middle
                for high, a in ((80, 0.42), (4, 0.9)):
                    lit = color(rgb, a * strength)
                    low = clear if high > 4 else lit
                    rl.draw_rectangle_gradient_v(x + (tail if i else 0), 0, wide - tail, high, lit, low)
                    end = rl.Rectangle(x if i else x + wide - tail, 0, tail, high)
                    corners = (clear, clear, low, lit) if i else (lit, low, clear, clear)
                    rl.draw_rectangle_gradient_ex(end, *corners)      # top left, bottom left, bottom right, top right

    def arrows(self, lights) -> None:
        for lit, way in zip(lights, (-1.0, 1.0)):
            if lit:
                cx, cy = M.CENTER_X + way * 270.0, 57.0
                self.polygon([(cx + way * 34.0, cy), (cx, cy - 29.0), (cx, cy + 29.0)], M.GREEN)
                self.box(cx - 30.0 if way > 0 else cx - 2.0, cy - 13.0, 32.0, 26.0, 4.0, M.GREEN)

    # --- left -------------------------------------------------------------------------------------------------------------------
    def speed(self, state, metric: bool) -> None:
        a = self.anim
        now = M.shown_speed(M.ego_kph(state), metric)
        sign = a.sign if a.sign_a > 0.5 else None
        over = M.overspeed(state, sign, metric)
        self.text(str(now), M.LEFT_CX, M.SPEED_CY, 166.0, M.OVERSPEED if over else M.WHITE, weight="regular", align=0.5)
        engaged = state.cruise_display_state == "engaged"
        cruise = M.shown_speed(state.cruise_kph, metric) if state.cruise_display_state != "off" else None
        self.text("--" if cruise is None else str(cruise), M.LEFT_CX, M.SET_CY, 62.0, M.GREEN if engaged else M.OFF, align=0.5)
        self.wheel(395.0, M.SET_CY, 24.0, state.steering_angle_deg or 0.0, M.GREEN if state.lfa_active else M.OFF)
        if engaged:
            self.push(state)
        if a.target is not None and a.target_a > 0.0:
            self.lowered(*a.target, a.target_a)
        elif state.longitudinal_plan_should_stop and now > 3:
            self.lowered(None, "정지 예정" if self.r.language == "ko" else "STOP", 1.0)

        full = M.GAUGE_MAX_KPH if metric else 120.0

        def at(value) -> float:
            return M.LEFT_X + M.LEFT_W * max(0.0, min(1.0, value / full))

        y, h = M.BAR_Y, 6.0
        self.box(M.LEFT_X, y, M.LEFT_W, h, 3.0, M.TRACK)
        if engaged and cruise is not None and cruise > now:
            self.box(M.LEFT_X, y, at(cruise) - M.LEFT_X, h, 3.0, (24, 60, 88))
        if now > 0:
            self.box(M.LEFT_X, y, max(h, at(now) - M.LEFT_X), h, 3.0, M.OVERSPEED if over else M.ACCENT)
        if sign is not None and sign.limit is not None:
            self.box(at(sign.limit) - 2.0, y - 4.0, 4.0, 14.0, 1.0, M.DANGER)
        if cruise is not None:
            self.box(at(cruise) - 2.0, y - 4.0, 4.0, 14.0, 1.0, M.WHITE if engaged else (72, 76, 84))
        for i in range(5):
            self.text(str(int(full * i / 4)), M.LEFT_X + M.LEFT_W * i / 4, M.TICK_CY, 15.0, M.MUTED, 0.8, align=i / 4)
        for i in range(4):
            on = (state.cruise_gap or 0) > i
            self.box(M.LEFT_X + i * 92.0, M.GAP_Y, 84.0, 13.0, 6.5, (M.ACCENT if engaged else M.OFF) if on else M.TRACK)
        # v31: the share of this trip's distance that was driven with the cruise on, as on the parked screen
        trip = getattr(state, "trip_report", None)
        if trip is not None and trip.distance_m >= 100.0:
            cy = M.GAP_Y + 48.0
            self.text("자동주행" if self.r.language == "ko" else "Automatic", M.LEFT_X, cy, 24.0, M.MUTED, weight="regular")
            self.text(f"{max(0.0, min(100.0, trip.auto_ratio_percent)):.0f}%", M.LEFT_X + M.LEFT_W, cy, 30.0, weight="regular", align=1.0)

    def wheel(self, cx, cy, r, degrees: float, rgb) -> None:
        self.ring(cx, cy, r, 4.5, rgb)
        self.disc(cx, cy, 7.0, rgb)
        for spoke in (0.0, 180.0, 90.0):
            a = math.radians(spoke - (degrees if math.isfinite(degrees) else 0.0))    # the car's angle grows to the left
            rl.draw_line_ex(vec(cx, cy), vec(cx + (r - 2.0) * math.cos(a), cy + (r - 2.0) * math.sin(a)), 5.0, color(rgb))

    def push(self, state) -> None:
        """Left of the set speed: whether the car is driven on or slowed down."""
        plan = state.longitudinal_plan_accels_mps2
        accel = state.planned_accel_mps2 if state.planned_accel_mps2 is not None else plan[0] if plan else state.accel_mps2
        for cx, way, on, rgb in ((118.0, 1.0, accel < -0.25, M.DANGER), (170.0, -1.0, accel > 0.15, M.GREEN)):
            self.disc(cx, M.SET_CY, 20.0, rgb if on else M.TRACK)
            ink = M.WHITE if on else M.OFF
            self.stroke([(cx - 8.0, M.SET_CY - 4.0 * way), (cx, M.SET_CY + 4.0 * way), (cx + 8.0, M.SET_CY - 4.0 * way)], 4.0, ink)

    def lowered(self, speed: int | None, reason: str, alpha: float) -> None:
        import cluster_renderer as cr
        if self.r.language == "ko":
            reason = cr.CLEAN_SLOWDOWN_LABELS_KO.get(reason.lower(), reason)
        cy, value = 88.0, "" if speed is None else str(speed)
        wide = self.width(value, 42.0)
        tag = self.width(reason, 21.0) + 20.0 if reason else 0.0
        x = M.LEFT_CX - (wide + (8.0 if wide and tag else 0.0) + tag) * 0.5
        self.text(value, x, cy, 42.0, M.WHITE, alpha)
        if tag:
            x += wide + (8.0 if wide else 0.0)
            self.box(x, cy - 15.0, tag, 30.0, 8.0, M.AMBER, alpha)
            self.text(reason, x + tag * 0.5, cy, 21.0, M.INK, alpha, align=0.5)

    def light(self, state) -> tuple:
        """The traffic light ahead: the model's, with the navigation's seconds; else what the signal assist sees. (1 red, 2 green, 3 both or
        0; whether that is only remembered; seconds left or None)"""
        if not self.slowly.on:                        # v43
            return 0, False, None
        told = getattr(state.navi_live, "traffic_light", None)
        lit, held, left = self.calm.shown, False, None
        if told is not None:
            if told.red_on:
                lit, left = 1, told.red_s
            elif told.straight_on:
                lit, left = 2, told.straight_s
        if not lit:
            try:
                from openpilot.selfdrive.carrot.signal_display import display_requested, signal_display_status
                if display_requested():
                    lit, held, _ = signal_display_status()
            except Exception:
                pass
        return (lit if lit in (1, 2, 3) else 0), held, int(left) if left and 0 < left < 1000 else None

    def signal(self, state) -> None:
        """The traffic light, top left."""
        lit, held, left = self.light(state)
        if not lit:
            return
        value = "" if left is None else str(left)
        x, cy = M.LEFT_X, 44.0
        self.box(x, cy - 21.0, 78.0 + (self.width(value, 34.0) + 14.0 if value else 0.0), 42.0, 21.0, (24, 28, 36))
        for i, rgb in enumerate((M.DANGER, M.GREEN)):
            on = bool(lit & (i + 1))
            self.disc(x + 23.0 + i * 33.0, cy, 13.0, rgb if on else (52, 57, 66), 0.45 if on and held else 1.0)
        self.text(value, x + 78.0, cy, 34.0)

    # --- sign ----------------------------------------------------------------------------------------------------------------------
    def sign(self, state, metric: bool) -> None:
        a, cx, cy = self.anim, M.SIGN_CX, M.SPEED_CY
        if a.sign is None or a.sign_a <= 0.0:
            limit = M.shown_speed(state.speed_limit_kph, metric)       # the road's own limit, smaller
            if limit:
                self.round_sign(M.Sign("limit", None, limit), cx, cy, 0.72)
            return
        sign, k = a.sign, 0.8 + 0.2 * float(M.smooth(a.sign_a))
        if sign.style == "caution":
            self.caution(sign, cx, cy, k)
        else:
            self.round_sign(sign, cx, cy, k)
        if sign.distance_m is not None:
            value, unit = M.distance_text(sign.distance_m, metric)
            wide, more = self.width(value, 50.0), self.width(unit, 32.0, "regular")
            x = cx - (wide + 3.0 + more) * 0.5
            self.text(value, x, M.SET_CY - 12.0, 50.0, alpha=a.sign_a)
            self.text(unit, x + wide + 3.0, M.SET_CY - 6.0, 32.0, alpha=a.sign_a, weight="regular")
        self.text(sign.caption, cx, M.SET_CY + 30.0, 23.0, M.MUTED, a.sign_a, align=0.5)

    def round_sign(self, sign: M.Sign, cx, cy, k: float) -> None:
        r = M.SIGN_R * k
        self.disc(cx, cy, r, M.INFO_RING if sign.style == "info" else M.SIGN_RING)
        self.disc(cx, cy, r - 11.0 * k, M.WHITE)
        if sign.limit is not None:
            text = str(sign.limit)
            self.text(text, cx, cy, (58.0 if len(text) > 2 else 70.0) * k, M.INK, align=0.5)
            return
        size, y = 1.0 if sign.label else 1.9, cy - 20.0 * k if sign.label else cy
        if sign.icon == "camera":
            self.camera(cx, y, size * k)
        elif sign.icon == "signal":
            self.box(cx - 39.0 * k, cy - 16.0 * k, 78.0 * k, 32.0 * k, 16.0 * k, M.INK)
            for i, rgb in enumerate((M.DANGER, M.AMBER, M.GREEN)):
                self.disc(cx + (i - 1) * 24.0 * k, cy, 9.5 * k, rgb)
        if sign.label:
            text, size = self.fit(sign.label, (66.0 if len(sign.label) == 1 else 34.0) * k, (84.0 if sign.icon else 92.0) * k, 12.0)
            self.text(text, cx, cy + (13.0 * k if sign.icon else 0.0), size, M.INK, align=0.5)

    def camera(self, cx, cy, k: float) -> None:
        self.box(cx - 18.0 * k, cy - 9.0 * k, 25.0 * k, 18.0 * k, 4.0 * k, M.INK)
        self.polygon([(cx + 9.0 * k, cy - 3.0 * k), (cx + 18.0 * k, cy - 9.0 * k), (cx + 18.0 * k, cy + 9.0 * k),
                      (cx + 9.0 * k, cy + 3.0 * k)], M.INK)
        self.disc(cx - 5.5 * k, cy, 4.5 * k, M.WHITE)

    def caution(self, sign: M.Sign, cx, cy, k: float) -> None:
        def triangle(size: float, corner: float, rgb) -> None:
            points = [(cx, cy + 14.0 * k - size), (cx - size * 0.88, cy + 14.0 * k + size * 0.52), (cx + size * 0.88, cy + 14.0 * k + size * 0.52)]
            self.polygon(points, rgb)
            self.stroke([*points, points[0]], corner * 2.0, rgb)

        triangle(72.0 * k, 9.0 * k, M.SIGN_RING)
        triangle(56.0 * k, 4.0 * k, M.CAUTION_FILL)
        if sign.icon == "bump":
            base = cy + 34.0 * k
            arc = [(cx + 26.0 * k * math.cos(math.pi * i / 16), base - 21.0 * k * math.sin(math.pi * i / 16)) for i in range(17)]
            self.polygon(arc, M.INK)
            self.box(cx - 40.0 * k, base, 80.0 * k, 5.0 * k, 2.0 * k, M.INK)
            return
        self.box(cx - 4.0 * k, cy - 24.0 * k, 8.0 * k, 27.0 * k, 4.0 * k, M.INK)
        self.disc(cx, cy + 11.0 * k, 4.6 * k, M.INK)
        text, size = self.fit(sign.label, 23.0 * k, 78.0 * k, 12.0)
        self.text(text, cx, cy + 30.0 * k, size, M.INK, align=0.5)

    # --- right ------------------------------------------------------------------------------------------------------------------------
    def status(self, state, extras: M.Extras, weather: dict | None = None) -> None:
        """From the right: the clock (v36: whatever "ShowDateTime" says), the temperature outside, the battery. weather: in P, with all of it"""
        x, cy = M.TURN_RIGHT, 47.0
        parts = 0

        def divide(x: float) -> float:
            if parts:
                self.box(x - 19.0, cy - 13.0, 2.0, 26.0, 1.0, (60, 66, 76))
                return x - 38.0
            return x

        clock = M.clock_text()
        if clock:
            x -= self.text(clock, x, cy, 38.0, weight="regular", align=1.0)
            parts += 1
        if weather:
            x = self.weather(weather, divide(x), cy, divide)
            parts += 1
        elif extras.outside_c is not None:
            x = divide(x)
            x -= self.text(f"{extras.outside_c:.0f}°", x, cy, 38.0, weight="regular", align=1.0) + 14.0
            self.box(x - 4.0, cy - 14.0, 8.0, 21.0, 4.0, M.MUTED)
            self.disc(x, cy + 9.0, 7.0, M.MUTED)
            x -= 7.0
            parts += 1
        if extras.battery_percent is not None:
            x = divide(x)
            level = max(0.0, min(100.0, extras.battery_percent))
            rgb = M.DANGER if level < 10.0 else M.AMBER if level < 20.0 else M.GREEN
            x -= self.text(f"{level:.0f}%", x, cy, 38.0, weight="regular", align=1.0) + 26.0
            self.ring(x, cy, 17.0, 4.0, M.TRACK)
            self.ring(x, cy, 17.0, 4.0, rgb, start=-90.0, sweep=3.6 * level)
            self.polygon([(x + 2.5, cy - 9.0), (x - 5.5, cy + 1.5), (x, cy + 1.5)], M.WHITE)
            self.polygon([(x - 2.5, cy + 9.0), (x + 5.5, cy - 1.5), (x, cy - 1.5)], M.WHITE)
            x -= 17.0
            parts += 1
        if extras.host is not None:
            x = divide(x)
            label, rgb = extras.host
            row = cy - 12.0 if extras.load else cy
            end = x
            x -= self.text(label, x, row, 30.0, rgb, weight="regular", align=1.0) + 10.0
            self.text("jetSON", x, row + 1.0, 22.0, M.MUTED, weight="regular", align=1.0)
            for name, percent in reversed(extras.load):               # v38: below it, how busy it is
                rgb = M.DANGER if percent >= 97.0 else M.AMBER if percent >= 90.0 else M.WHITE
                end -= self.text(f"{percent:.0f}%", end, cy + 16.0, 20.0, rgb, weight="regular", align=1.0) + 5.0
                end -= self.text(name, end, cy + 16.0, 18.0, M.MUTED, weight="regular", align=1.0) + 14.0

    def weather(self, told: dict, x, cy, divide) -> float:
        """v58, in P: what it is like, how cold it gets and how warm, the dust in the air; ends at x, and where it starts"""
        import cluster_renderer as cr
        pale, ko = (200, 206, 214), self.r.language == "ko"
        if told.get("dust") is not None and ko:
            label, rgb = cr.EV6_DUST_GRADES[told["dust"]]
            x -= self.text(f"미세먼지 {label}", x, cy + 1.0, 24.0, pale, weight="regular", align=1.0) + 14.0
            self.disc(x, cy + 1.0, 6.0, rgb)
            x = divide(x - 6.0)
        if told.get("max") is not None and told.get("min") is not None:
            x -= self.text(f"{told['min']:.0f}~{told['max']:.0f}°", x, cy + 1.0, 24.0, M.MUTED, weight="regular", align=1.0) + 12.0
        if ko:
            x -= self.text(told["label"], x, cy + 1.0, 24.0, pale, weight="regular", align=1.0) + 12.0
        x -= self.text(f"{told['temp']:.0f}°", x, cy, 38.0, weight="regular", align=1.0) + 32.0
        self.r._ev6_draw_weather_icon(told["kind"], x, cy, 42.0, True)
        return x - 24.0

    def turn_icon(self, name: str, cx, cy, size, rgb=M.WHITE) -> None:
        lines = {"left": ((0.24, 0.46), (0.24, -0.12), (-0.46, -0.12)), "slight_left": ((0.14, 0.48), (0.14, 0.04), (-0.32, -0.42)),
                 "straight": ((0.0, 0.48), (0.0, -0.48))}
        if name in ("right", "slight_right"):
            self.arrow(cx, cy, size, [(-x, y) for x, y in lines["left" if name == "right" else "slight_left"]], rgb)
        elif name in lines:
            self.arrow(cx, cy, size, lines[name], rgb)
        elif name == "uturn":
            bow = [(0.05 + 0.25 * math.cos(a), -0.18 - 0.25 * math.sin(a)) for a in np.linspace(0.0, math.pi, 13)]
            self.arrow(cx, cy, size, [(0.30, 0.46), *bow, (-0.20, 0.38)], rgb)
        elif name == "rotary":
            self.ring(cx, cy - size * 0.1, size * 0.27, size * 0.11, rgb, start=130.0, sweep=280.0)
            self.stroke([(cx, cy + size * 0.2), (cx, cy + size * 0.46)], size * 0.12, rgb)
            self.polygon([(cx + size * 0.40, cy + size * 0.02), (cx + size * 0.06, cy + size * 0.06), (cx + size * 0.20, cy + size * 0.30)], rgb)
        elif name == "toll":
            self.box(cx - size * 0.46, cy - size * 0.30, size * 0.92, size * 0.60, size * 0.10, M.INFO_RING)
            self.text("TG", cx, cy, size * 0.5, M.WHITE, align=0.5)
        elif name == "goal":
            self.disc(cx, cy - size * 0.12, size * 0.28, rgb)
            self.polygon([(cx - size * 0.24, cy + size * 0.02), (cx + size * 0.24, cy + size * 0.02), (cx, cy + size * 0.46)], rgb)
            self.disc(cx, cy - size * 0.12, size * 0.11, M.BG)

    def turn(self, metric: bool) -> None:
        turn, a = self.anim.turn, self.anim.turn_a
        if turn is None or a < 0.5:                    # its lines lie over each other: it cannot fade
            return
        self.turn_icon(turn.icon, M.TURN_X + 35.0, 124.0, 70.0)
        x = M.TURN_X + 92.0
        value, unit = M.distance_text(turn.distance_m, metric)
        end = x + self.text(value, x, 112.0, 60.0) + 4.0
        end += self.text(unit, end, 120.0, 34.0, M.MUTED, weight="regular")
        if turn.next_icon:
            value, unit = M.distance_text(turn.next_m, metric)
            text = value + unit
            wide = self.width(text, 28.0) + 40.0
            label = "다음" if self.r.language == "ko" else "then"
            if end + 20.0 + wide <= M.TURN_RIGHT:
                left = M.TURN_RIGHT - wide
                if end + 28.0 + self.width(label, 22.0, "regular") + wide <= M.TURN_RIGHT:
                    self.text(label, left - 8.0, 117.0, 22.0, M.MUTED, weight="regular", align=1.0)
                self.turn_icon(turn.next_icon, left + 15.0, 117.0, 28.0)
                self.text(text, M.TURN_RIGHT, 117.0, 28.0, align=1.0)
        road, size = self.fit(turn.road, 30.0, M.TURN_RIGHT - x, 22.0, "regular")
        self.text(road, x, 157.0, size, (200, 206, 214), weight="regular")

    def lanes(self) -> None:
        lanes, a = self.anim.lanes, self.anim.lanes_a
        if not lanes or a < 0.5 or self.anim.turn_a < 0.5:
            return
        pitch = min(54.0, 440.0 / len(lanes))
        size, cy = pitch * 0.78, 48.0
        wide = pitch * len(lanes) + 16.0               # at a stop the road goes on behind them
        self.box(M.CENTER_X - wide * 0.5, cy - size * 0.68 - 8.0, wide, size * 1.36 + 16.0, 14.0, M.BG, 0.88)
        for i, lane in enumerate(lanes):
            cx = M.CENTER_X + (i - (len(lanes) - 1) * 0.5) * pitch
            if lane.take:
                self.box(cx - pitch * 0.46, cy - size * 0.68, pitch * 0.92, size * 1.36, 8.0, (20, 112, 255))
            rgb = M.WHITE if lane.take else (104, 110, 120)
            for bit, degrees in M.LANE_ARROWS.items():
                if lane.arrows & bit:
                    s, c = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
                    self.arrow(cx, cy, size, ((0.0, 0.5), (0.0, 0.05), (0.42 * s, 0.05 - 0.52 * c)) if degrees else ((0.0, 0.5), (0.0, -0.5)), rgb)

    def arrival(self, state, metric: bool) -> None:
        route = getattr(state.navi_live, "route", None)
        if route is None or route.remaining_distance_m <= 0:
            return
        x, y, w, h = M.CENTER_X - 200.0, 399.0, 400.0, 64.0
        self.box(x, y, w, h, 18.0, (52, 58, 68))
        self.box(x + 1.5, y + 1.5, w - 3.0, h - 3.0, 16.5, (18, 22, 29))
        value, unit = M.distance_text(route.remaining_distance_m, metric)
        ko = self.r.language == "ko"
        runs = [("도착" if ko else "ETA", 24.0, M.MUTED, 8.0), (M.clock_text(route.remaining_time_s), 34.0, M.WHITE, 7.0),
                (f"({M.minutes_text(route.remaining_time_s)})" if ko else f"({int(route.remaining_time_s / 60 + 0.5)} min)", 24.0, M.MUTED, 34.0),
                (value, 34.0, M.WHITE, 4.0), (unit, 24.0, M.MUTED, 0.0)]
        at = M.CENTER_X - sum(self.width(t, size) + gap for t, size, _, gap in runs) * 0.5
        for t, size, rgb, gap in runs:
            at += self.text(t, at, y + h * 0.5, size, rgb) + gap

    # --- in P (v58) ---------------------------------------------------------------------------------------------------------------------
    def compose_parked(self, state, extras: M.Extras, now: float) -> None:
        """As in D: the trip where the speed is, the car's photo in the middle, the map or the camera at the right."""
        import cluster_renderer as cr
        rl.begin_texture_mode(self.target)
        try:
            rl.clear_background(color(M.BG))
            rl.rl_push_matrix()
            rl.rl_scalef(SCALE, SCALE, 1.0)
            try:
                self.road_map(now, 0.0)
                second_row("show", self)
                self.gear()
                self.drive(getattr(state, "trip_report", None), bool(self.r.is_metric))
                self.photo(state)
                self.tyres(getattr(state, "tpms", None))
                self.status(state, extras, cr.EV6_WEATHER.snapshot())
            finally:
                rl.rl_pop_matrix()
        finally:
            rl.end_texture_mode()

    def gear(self) -> None:
        import cluster_renderer as cr
        now, ko = time.localtime(), self.r.language == "ko"
        x = M.LEFT_X + self.text("P", M.LEFT_X, 47.0, 50.0, M.ACCENT) + 14.0
        self.text("주차" if ko else "Park", x, 49.0, 26.0, M.MUTED, weight="regular")
        day = f"{now.tm_mon}월 {now.tm_mday}일 {cr.EV6_PARK_WEEKDAYS_KO[now.tm_wday]}요일" if ko else time.strftime("%a, %b %d", now)
        self.text(day, M.LEFT_X + M.LEFT_W, 49.0, 26.0, M.MUTED, weight="regular", align=1.0)

    def drive(self, trip, metric: bool) -> None:
        """This drive: how far, as large as the speed is in D"""
        import cluster_renderer as cr
        ko, left, right = self.r.language == "ko", M.LEFT_X, M.LEFT_X + M.LEFT_W
        label = lambda text, x, cy, align=0.0: self.text(text, x, cy, 22.0, M.MUTED, weight="regular", align=align)  # noqa: E731
        self.text("이번 주행" if ko else "This trip", M.LEFT_CX, 104.0, 24.0, M.MUTED, weight="regular", align=0.5)
        far, _, unit = cr.format_trip_distance(trip.distance_m, metric).partition(" ") if trip else ("--", "", "")
        gap = self.width(unit, 36.0, "regular") + 8.0 if unit else 0.0
        size = min(124.0, 124.0 * (M.LEFT_W - gap) / self.width(far, 124.0, "regular"))
        x = M.LEFT_CX - (self.width(far, size, "regular") + gap) * 0.5
        self.text(unit, x + self.text(far, x, 178.0, size, weight="regular") + 8.0, 178.0 + size * 0.24, 36.0, M.MUTED, weight="regular")
        self.text(self.r._ev6_park_duration_text(trip.duration_s, ko) if trip else "--", left, 274.0, 40.0)
        end = right - (self.text(cr.speed_unit(metric), right, 278.0, 24.0, M.MUTED, weight="regular", align=1.0) + 6.0 if trip else 0.0)
        self.text(f"{cr.display_speed(trip.average_speed_kph, metric):.1f}" if trip else "--", end, 274.0, 40.0, align=1.0)
        label("시간" if ko else "Time", left, 309.0)
        label("평균" if ko else "Average", right, 309.0, 1.0)
        share = max(0.0, min(100.0, trip.auto_ratio_percent)) if trip else 0.0
        self.box(left, 338.0, M.LEFT_W, 8.0, 4.0, M.TRACK)
        if share > 0.0:
            self.box(left, 338.0, max(8.0, M.LEFT_W * share / 100.0), 8.0, 4.0, M.ACCENT)
        self.text("자동주행" if ko else "Automatic", left, 372.0, 24.0, M.MUTED, weight="regular")
        self.text(f"{share:.0f}%" if trip else "--", right, 372.0, 30.0, weight="regular", align=1.0)
        if trip:
            told = getattr(self.r, "_ev6_trip", None)
            label(told.text(metric) if ko and told is not None else "", left, 408.0)
            label((f"급가속 {trip.hard_accel_count} · 급감속 {trip.hard_brake_count} · 급코너 {trip.hard_corner_count}" if ko else
                   f"Hard accel {trip.hard_accel_count} · brake {trip.hard_brake_count} · corner {trip.hard_corner_count}"), left, 438.0)

    def photo(self, state) -> None:
        import cluster_renderer as cr
        bottom = 418.0
        for i in range(14):                                # the floor's light below it
            k = 1.0 - i * 0.055
            rl.draw_ellipse(int(M.CENTER_X), int(bottom - 26.0), int(350 * k), int(34 * k), color((120, 140, 170), 0.016))
        picture = self.r._park_model_texture
        if cr.ego_model_name(state.car_fingerprint) == "ev6":
            picture = self.r._ev6_park_car_texture(True) or picture
        if picture is not None:
            k = min(610.0 / max(1, picture.width), 310.0 / max(1, picture.height))
            w, h = picture.width * k, picture.height * k
            rl.draw_texture_pro(picture, rl.Rectangle(0, 0, picture.width, picture.height), rl.Rectangle(M.CENTER_X - w * 0.5, bottom - h, w, h),
                                vec(0, 0), 0.0, rl.WHITE)

    def tyres(self, told) -> None:
        import cluster_renderer as cr
        cx, cy = 548.0, 236.0
        self.r._ev6_draw_top_view_car(cx, cy, True, {**cr.EV6_PARK_COLORS_DARK, "card": (30, 35, 44), "line": (62, 69, 80)})
        for name, dx, dy in (("fl", -60.0, -34.0), ("fr", 60.0, -34.0), ("rl", -60.0, 34.0), ("rr", 60.0, 34.0)):
            value = getattr(told, name, None)
            self.text("--" if value is None or value <= 0 else f"{value:.0f}", cx + dx, cy + dy, 30.0, weight="regular", align=0.5)
        self.text("공기압 psi" if self.r.language == "ko" else "Tyres psi", cx, cy + 84.0, 20.0, M.MUTED, weight="regular", align=0.5)

    # --- alert --------------------------------------------------------------------------------------------------------------------------
    def alert(self, state) -> bool:
        """The calm ones, below our car. Critical and full-screen ones keep the normal screen's (see draw())."""
        alert = calm_alert(state)
        if alert is None:
            return False
        title, detail = self.r._cluster_alert_text(alert)
        if not title:
            title, detail = detail, ""
        if not title:
            return False
        title, size = self.fit(title, 42.0, 760.0, 30.0)
        detail = self.fit(detail, 26.0, 760.0, 20.0, "regular")[0]
        wide = max(self.width(title, size) + 54.0, self.width(detail, 26.0, "regular"))
        rl.draw_rectangle_gradient_v(int(M.CENTER_X - wide * 0.5 - 40.0), 372, int(wide + 80.0), 108, color(M.BG, 0.35), color(M.BG, 0.95))
        cy = 416.0 if detail else 432.0
        x = M.CENTER_X - (self.width(title, size) + 54.0) * 0.5
        self.disc(x + 20.0, cy, 20.0, M.AMBER if alert.status else M.ACCENT)
        self.text("!" if alert.status else "i", x + 20.0, cy, 30.0, M.INK, align=0.5)
        self.text(title, x + 54.0, cy, size)
        self.text(detail, M.CENTER_X, cy + 38.0, 26.0, (196, 202, 210), weight="regular", align=0.5)
        return True


def calm_alert(state):
    alert = getattr(state, "alert", None)
    return alert if alert is not None and 0 < alert.size < 3 and alert.status < 2 else None


def wanted(renderer, state) -> bool:
    from cluster_config import CLUSTER_SCREEN_MODE_EV6_MODE3
    return getattr(renderer, "screen_mode", 0) == CLUSTER_SCREEN_MODE_EV6_MODE3 and not renderer._ev6_park_screen_active(state)


def cabin_there(renderer, state) -> bool:
    """v59: the camera of the second row is not shown in R; it goes with the rest of the driving screen."""
    screen = getattr(renderer, "_ev6_mode3", None)
    return wanted(renderer, state) and (screen.back.leaves > 0.0 if screen is not None else not renderer._ev6_reverse_screen_active(state))


def parked_here(renderer, state) -> bool:
    """v58: P looks like mode 3 as well, when that is the one that is wanted."""
    from cluster_config import CLUSTER_SCREEN_MODE_EV6_MODE3
    return getattr(renderer, "screen_mode", 0) == CLUSTER_SCREEN_MODE_EV6_MODE3 and renderer._ev6_park_screen_active(state)


def extras_here(renderer=None) -> M.Extras:
    """Read where the car's bus and the internet are; on a Jetson, sent there by the comma (v30, jetson/ev6_jetson_hud.py)."""
    import cluster_renderer as cr
    battery = cr.EV6_BATTERY.snapshot()
    weather = cr.EV6_WEATHER.snapshot() or {}
    host, load = None, ()
    if hasattr(renderer, "host_health"):               # v30, on a Jetson: Carrot's HealthRenderer
        from hud_health import temperature_label
        host = temperature_label(renderer.host_health)
        renderer.ev6_load = getattr(renderer, "ev6_load", None) or M.Load()
        load = renderer.ev6_load(renderer.host_health, time.monotonic())
    return M.Extras(battery, weather.get("temp"), host, load)


def prepare(renderer, state) -> bool:
    """Draws the screen aside, before the frame's own render target is bound. False: the normal screen is to be shown."""
    import cluster_renderer as cr

    trip(renderer, state)
    second_row("look", renderer, state, parked_here(renderer, state), cabin_there(renderer, state))
    ready = compose(renderer, state)
    if getattr(cr, "EV6_WEB", None) is not None:          # v41, only on a Jetson: the page in a browser
        import ev6_web

        def look() -> Screen:
            if not ready:                                 # P, or another screen mode
                if getattr(renderer, "_ev6_mode3", None) is None:
                    renderer._ev6_mode3 = Screen(renderer)
                renderer._ev6_mode3.look(state, time.monotonic())
            return renderer._ev6_mode3
        ev6_web.show(renderer, state, look, lambda: extras_here(renderer))
    return ready


def second_row(what: str, *about) -> None:
    """v58, only on a Jetson: its camera there (ev6_cabin.py). What goes wrong with it costs nothing else."""
    import cluster_renderer as cr
    cabin = getattr(cr, "EV6_CABIN", None)
    if cabin is None:
        return
    try:
        getattr(cabin, what)(*about)
    except Exception as exc:
        if os.environ.get("EV6_MODE3_STRICT"):
            raise
        print(f"EV6 cabin: switched off, {exc!r}", flush=True)
        cabin.on, cr.EV6_CABIN = False, None


def trip(renderer, state) -> None:
    """v53: counts for the screen in P, and has it drawn there below "자동주행", in Korean. v58: with mode 3 that screen is ours"""
    if getattr(renderer, "_ev6_trip", None) is None:
        renderer._ev6_trip = M.Trip()
        plain = getattr(renderer, "_ev6_draw_park_screen", None)
        if plain is not None:
            def parked(state) -> None:
                if getattr(renderer, "_ev6_park_ready", False):
                    renderer._ev6_mode3.show()
                    renderer.host_badge_drawn = True       # the Jetson's temperature is in our line
                    return
                plain(state)
                words = renderer._ev6_trip.text(renderer.is_metric) if renderer.language == "ko" else ""
                if words:
                    import cluster_renderer as cr
                    rl.rl_push_matrix()
                    rl.rl_scalef(renderer.width / cr.DESIGN_WIDTH, renderer.height / cr.DESIGN_HEIGHT, 1.0)
                    colors = cr.EV6_PARK_COLORS_DARK if renderer._current_theme().is_dark else cr.EV6_PARK_COLORS_LIGHT
                    renderer._draw_text(words, 1420, 408, 24, colors["muted"], "left")
                    rl.rl_pop_matrix()
            renderer._ev6_draw_park_screen = parked
    try:
        renderer._ev6_trip.see(state, time.monotonic())
    except (AttributeError, TypeError, ValueError):       # Carrot's report is another one: then without
        if os.environ.get("EV6_MODE3_STRICT"):
            raise


def compose(renderer, state) -> bool:
    renderer._ev6_mode3_ready = renderer._ev6_park_ready = False
    now, parked = time.monotonic(), parked_here(renderer, state)
    if not wanted(renderer, state):
        import cluster_renderer as cr
        web = getattr(cr, "EV6_WEB", None)
        if getattr(renderer, "_ev6_mode3", None) is not None and not (web is not None and web.watched):
            if not parked:
                renderer._ev6_mode3.map.rest(now)
            if getattr(cr, "EV6_OTHERS", None) is not None:      # v32
                cr.EV6_OTHERS.rest()
            if getattr(cr, "EV6_ROADS", None) is not None:       # v44
                cr.EV6_ROADS.rest()
        if not parked:
            return False
    if now < getattr(renderer, "_ev6_mode3_retry", -math.inf):
        return False
    try:
        renderer._load_park_vehicle_models()
        screen = getattr(renderer, "_ev6_mode3", None)
        if screen is None:
            screen = renderer._ev6_mode3 = Screen(renderer)
        if parked:
            screen.back, screen.near = BACK.Anim(), BACK.Near()
            screen.compose_parked(state, extras_here(renderer), now)
            renderer._ev6_park_ready = True
        else:
            screen.compose(state, renderer._turn_signal_lights(state), extras_here(renderer), now)
            renderer._ev6_mode3_ready = True
    except Exception:
        if os.environ.get("EV6_MODE3_STRICT"):         # the smoke test wants to know
            raise
        renderer._ev6_mode3_retry = now + RETRY_S
        print("EV6 mode 3 failed, back to the normal screen for a while:", flush=True)
        traceback.print_exc()
    return renderer._ev6_mode3_ready


def draw(renderer, state) -> bool:
    if not getattr(renderer, "_ev6_mode3_ready", False) or not wanted(renderer, state):
        return False
    renderer._ev6_mode3.show()
    from openpilot.common.indicator_display import draw as draw_indicator
    draw_indicator(730, 84, 460, renderer._korean_font or renderer._font, 24)
    if hasattr(renderer, "host_health"):
        # v30, on a Jetson (tools/jetlink/hud_health.py): a strip at the top when it is too hot or unwell, as there not beside an
        # urgent alert of the car. Its temperature is in our own line (status), the badge would cover the clock
        renderer.host_badge_drawn = True
        if getattr(state, "alert", None) is None or calm_alert(state) is not None or not state.alert.size:
            renderer._draw_alert_overlay(None)
    alert = getattr(state, "alert", None)
    if alert is not None and calm_alert(state) is None:
        # critical and full-screen ones look as on the normal screen, but in the middle of this one
        import cluster_renderer as cr
        panel_middle = renderer._driving_panel_offset_design_x() + cr.CAMERA_BACKGROUND_W * 0.5
        rl.rl_push_matrix()
        rl.rl_translatef((M.CENTER_X - panel_middle) * renderer.width / M.W, 0.0, 0.0)
        try:
            renderer._draw_alert_overlay(alert)
        finally:
            rl.rl_pop_matrix()
    return True


def close(renderer) -> None:
    second_row("close")
    screen, renderer._ev6_mode3, renderer._ev6_mode3_ready = getattr(renderer, "_ev6_mode3", None), None, False
    if screen is not None:
        screen.close()
