"""Draws the snow that :mod:`geosky.ground.snow` lays out: a surface fitted to the first camera, caps on the rocks, and white on what is far off."""

from __future__ import annotations

import time as clock

import numpy as np

from . import sheet as sheets
from . import snow
from .terrain_nodes import Graph
from .terrain_shape import smoothstep

NEAREST_ROCKS = 90            # rocks that get a drift of their own
NEAREST_CAPS = 40             # rocks that get a real cap


def _points(obj) -> np.ndarray:
    """Corners of a mesh object in the scene."""
    n = len(obj.data.vertices)
    flat = np.empty(3 * n, np.float32)
    obj.data.vertices.foreach_get("co", flat)
    m = np.array(obj.matrix_world)
    return flat.reshape(n, 3) @ m[:3, :3].T + m[:3, 3]


# --------------------------------------------------------------------------------------------- shading
def _glitter(g: Graph, amount, pixel: float):
    """Single crystals that mirror the sun: each cell is a small mirror with a direction of its own, about as large as a pixel.

    Real crystals are smaller, but the eye sees the one in a thousand that faces right as a whole point of light, near and far."""
    away = g.node("ShaderNodeCameraData").outputs["View Distance"]
    size = g.math("MAXIMUM", g.mul(away, 1.5 * pixel), 0.0009)
    octave = g.math("POWER", 2.0, g.math("CEIL", g.math("LOGARITHM", size, 2.0)))
    cells = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    g.plug(cells.inputs["Vector"], g.vector("SCALE", g.geometry("Position"), scale=g.math("DIVIDE", 1.0, octave)))
    cells.inputs["Scale"].default_value = 1.0
    way = g.vector("SUBTRACT", g.vector("SCALE", cells.outputs["Color"], scale=2.0), (1.0, 1.0, 1.0))
    way = g.vector("NORMALIZE", g.vector("ADD", way, g.vector("SCALE", g.geometry("Normal"), scale=0.55)))
    shine = g.node("ShaderNodeBsdfAnisotropic")
    shine.inputs["Roughness"].default_value = 0.24
    g.plug(shine.inputs["Normal"], way)
    g.plug(shine.inputs["Color"], g.combine(amount, amount, amount))
    return shine.outputs[0]


def snow_surface(g: Graph, p, pixel: float, deep: bool = True):
    """The shader of snow. ``deep`` lets light run a little way through it, which softens small shadows; painted snow does without."""
    pos = g.geometry("Position")
    fine, clump = g.noise(pos, 210.0, 3.0, 0.75), g.noise(pos, 34.0, 4.0, 0.62)
    broad = g.noise(pos, 0.7, 4.0, 0.6)
    fresh, old = (0.925, 0.945, 0.965), (0.700, 0.705, 0.705)
    color = tuple(a + (b - a) * p.age ** 1.2 for a, b in zip(fresh, old))
    color = g.scale_color(color, g.step(broad, 0.25, 0.75, 1.0 - 0.10 * p.age - 0.01, 1.0))
    if p.age > 0.05:
        # Bits of leaf, needles and dust gather as the snow sinks.
        bits = g.voronoi(g.vector("MULTIPLY", pos, (1.0, 1.0, 0.3)), 24.0)
        some = g.step(g.noise(pos, 1.7, 3.0, 0.6), 0.45, 0.75)
        color = g.mix(g.mul(g.step(bits, 0.075, 0.045), some, min(1.0, 1.2 * p.age)), color, (0.13, 0.095, 0.060))
        color = g.mix(g.mul(g.step(clump, 0.45, 0.8), 0.25 * p.age ** 2), color, (0.42, 0.39, 0.34))
    # Wind packs some of it smooth and leaves the rest crumbly.
    crumbly = g.step(g.noise(pos, 0.9, 3.0, 0.6), 0.35, 0.65, 0.3, 1.0)
    normal = g.bump(g.add(g.mul(fine, 0.22), g.mul(clump, crumbly)), 0.008 + 0.004 * p.age, 0.9)
    more = {"Subsurface_Weight": 1.0, "Subsurface_Radius": (0.7, 0.9, 1.1), "Subsurface_Scale": 0.006} if deep else {}
    body = g.node("ShaderNodeBsdfPrincipled")
    if deep:
        body.subsurface_method = "BURLEY"
    for key, value in {"Base Color": color, "Roughness": 0.7, "Specular IOR Level": 0.25, "Normal": normal}.items():
        g.plug(body.inputs[key], value)
    for key, value in more.items():
        g.plug(body.inputs[key.replace("_", " ")], value)
    surface = body.outputs[0]
    if p.sparkle > 0.0 and deep:
        both = g.node("ShaderNodeAddShader")
        g.tree.links.new(surface, both.inputs[0])
        g.tree.links.new(_glitter(g, 0.05 * p.sparkle * (1.0 - 0.7 * p.age), pixel), both.inputs[1])
        surface = both.outputs[0]
    return surface


def snow_material(p, pixel: float, name: str = "geosky_snow"):
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    g.output(snow_surface(g, p, pixel))
    return mat


def _under_haze(mat):
    """The socket that the surface of a finished material goes into: of the haze if it has any, otherwise of the output."""
    glow = mat.node_tree.nodes.get("geosky_haze_glow")
    if glow is not None and glow.outputs[0].links:
        return glow.outputs[0].links[0].to_node.inputs[1]
    out = mat.node_tree.get_output_node("CYCLES")
    return out.inputs["Surface"] if out is not None else None


def whiten(mat, p, pixel: float, share) -> bool:
    """Lay snow over a finished material. ``share(g)`` gives how much of it shows, from 0 to 1, as a socket."""
    if mat is None or mat.node_tree is None or "geosky_whitened" in mat.node_tree.nodes:
        return False
    socket = _under_haze(mat)
    if socket is None or not socket.links:
        return False
    g = Graph(mat, keep=True)
    under = socket.links[0].from_socket
    mixed = g.mix_shader(share(g), under, snow_surface(g, p, pixel, deep=False))
    mixed.node.name = "geosky_whitened"
    g.tree.links.new(mixed, socket)
    return True


def _lodged(p, amount: float, lowest: float):
    """Snow that stays on whatever faces up, in flecks: on ledges of rock, on blades of grass."""
    def share(g: Graph):
        up = g.split(g.geometry("Normal"))[2]
        flecks = g.add(g.mul(g.noise(g.geometry("Position"), 9.0, 4.0, 0.7), 0.7), g.mul(g.noise(g.geometry("Position"), 90.0, 2.0, 0.6), 0.3))
        return g.mul(g.step(g.add(up, g.mul(g.sub(flecks, 0.5), 1.1)), lowest, lowest + 0.16), amount)
    return share


# ------------------------------------------------------------------------------------------------ parts
def _cap(obj, cover, seed: int, cell: float, material, collection, turn: float = 0.0):
    """The cap of snow on one rock or wall, or None if none holds there. ``turn`` (radians) lays the grid along a wall."""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    matrix, back = obj.matrix_world, obj.matrix_world.inverted()
    c, s = float(np.cos(turn)), float(np.sin(turn))
    corners = _points(obj) if turn else np.array([matrix @ Vector(c) for c in obj.bound_box])
    corners = np.column_stack([c * corners[:, 0] + s * corners[:, 1], c * corners[:, 1] - s * corners[:, 0], corners[:, 2]])
    low, high = corners.min(axis=0), corners.max(axis=0)
    nx, ny = (int(np.ceil((high[k] - low[k]) / cell)) + 3 for k in (0, 1))
    top = np.full((ny, nx), np.nan)
    down = (back.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    for j in range(ny):
        for i in range(nx):
            a, b = low[0] + (i - 1) * cell, low[1] + (j - 1) * cell
            hit = tree.ray_cast(back @ Vector((c * a - s * b, s * a + c * b, high[2] + 1.0)), down)
            if hit[0] is not None:
                top[j, i] = (matrix @ hit[0]).z
    p = cover.params
    deep = min(0.85 * p.depth * p.caps * (1.0 - 0.6 * p.melt), 0.30 * float(min(high[0] - low[0], high[1] - low[1])))
    thick = snow.cap(top, cell, deep, cover.bearing + np.degrees(turn), 0.8 * p.wind, seed)
    x, y = low[0] + (np.arange(nx) - 1) * cell, low[1] + (np.arange(ny) - 1) * cell
    gx, gy = np.meshgrid(x, y)
    gx, gy = c * gx - s * gy, s * gx + c * gy
    # Only what stands up from the snow around it.
    ground = cover.height(gx.ravel(), gy.ravel()).reshape(gx.shape)
    thick = np.where(np.nan_to_num(top, nan=-1e9) > ground + 0.3 * p.depth, thick, 0.0)
    there = np.isfinite(top)
    whole = there[:-1, :-1] & there[1:, :-1] & there[:-1, 1:] & there[1:, 1:]
    some = (thick[:-1, :-1] > 0) | (thick[1:, :-1] > 0) | (thick[:-1, 1:] > 0) | (thick[1:, 1:] > 0)
    jj, ii = np.nonzero(whole & some)
    if not jj.size:
        return None
    a = jj * nx + ii
    quads = np.stack([a, a + 1, a + nx + 1, a + nx], axis=1)
    used, places = np.unique(quads.ravel(), return_inverse=True)
    z = (np.nan_to_num(top) + np.where(thick > 0.0, thick, -0.012)).ravel()
    points = np.column_stack([gx.ravel()[used], gy.ravel()[used], z[used]])
    mesh = sheets.to_mesh(f"{obj.name} snow", points, np.full(len(quads), 4), places.reshape(-1))
    mesh.materials.append(material)
    made = bpy.data.objects.new(f"{obj.name} snow", mesh)
    collection.objects.link(made)
    return made


def posts_of(rocks: list, trunks: list, cover_height, bearing: float, eye) -> list:
    """What stands in the wind: the nearest rocks, and every trunk."""
    spans = []
    for obj in rocks:
        at = obj.matrix_world.translation
        spans.append((np.hypot(at.x - eye.x, at.y - eye.y) / max(max(obj.dimensions), 0.05), obj))
    spans.sort(key=lambda s: s[0])
    made = [snow.stone(_points(obj), cover_height, bearing) for _, obj in spans[:NEAREST_ROCKS]]
    return [m for m in made if m is not None] + [snow.trunk(*t) for t in trunks]


def build(spec, seed: int, sampler, ground_obj, rocks: list, trunks: list, eye, sun: float, time: float, bearing: float, collection, grass: dict | None = None,
          walls: list = ()) -> dict:
    """Snow for a finished scene. ``eye`` is the first camera (:class:`geosky.water.sheet.Eye`), ``sun`` its bearing, ``trunks`` the feet of
    the trees (x, y, radius, crown radius, share of snow the crown keeps). ``grass`` has the ``tall``ness of leaves and ``stalks``, and
    the name of the density ``map`` they are sown by; ``walls`` are pairs of an object and its :class:`geosky.ground.walls.WallParams`. Returns the report; ``report["map"]`` names the density map to sow by now."""
    import bpy

    start = clock.perf_counter()
    p = snow.resolve(spec)
    bare = snow.Cover(p, sampler, seed, (), sun, time, bearing)
    posts = posts_of(rocks, trunks, bare.height, bare.bearing, eye)
    screens = [snow.Screen(float(w.position[0]), float(w.position[1]), w.bearing, float(w.size[0]), float(w.size[1]), w.thickness) for _, w in walls]
    cover = snow.Cover(p, sampler, seed, posts, sun, time, bearing, screens)
    pixel = float(np.radians(eye.pixel))
    material = snow_material(p, pixel)
    report = {"amount": p.amount, "depth_m": p.depth, "wind_toward_deg": round(cover.bearing), "posts": len(posts), "notes": list(getattr(p, "notes", []))}
    if np.isfinite(cover.line):
        report["snow_line_m"] = round(cover.line)

    # The surface near the camera.
    reach = min(p.reach, 45.0 + 700.0 * p.depth)
    level = float(cover.height(np.array([eye.x]), np.array([eye.y]))[0])
    sheet = sheets.lay_out(eye, level, reach, p.fineness)
    z, depth = cover.surface(sheet.x, sheet.y, sheet.spacing)
    away = np.hypot(sheet.x - eye.x, sheet.y - eye.y)
    rim = smoothstep(1.0, 0.88, away / reach)
    z = z - (1.0 - rim) * np.maximum(depth, 0.0) * 0.9
    used, sizes, corners = sheets.keep(sheet, depth > 0.0)
    if used.size:
        mesh = sheets.to_mesh("snow", np.column_stack([sheet.x, sheet.y, z])[used], sizes, corners)
        mesh.materials.append(material)
        collection.objects.link(bpy.data.objects.new("snow", mesh))
    near = away < 0.5 * reach
    report["points"] = int(used.size)
    report["covered"] = round(float(np.average(depth[near] > 0.0, weights=sheet.spacing[near] ** 2)), 3)
    report["deepest_m"] = round(float(depth.max()), 2)

    # On the land: what lies beyond the surface, and what of the grass stands through.
    if ground_obj is not None and ground_obj.type == "MESH":
        land = _points(ground_obj)
        out = np.hypot(land[:, 0] - eye.x, land[:, 1] - eye.y)
        wide = np.maximum(0.15, 0.03 * out)
        lies = cover.depth_at(land[:, 0], land[:, 1], wide)
        shown = smoothstep(0.0, 0.05, lies) * smoothstep(0.86, 0.97, out / reach)
        if grass is not None:                              # far off, grass over thin snow still colors the land
            shown = shown * (1.0 - 0.65 * snow.standing(lies, grass["tall"], grass["stalks"]))
        ground_obj.data.attributes.new(snow.SNOW, "FLOAT", "POINT").data.foreach_set("value", shown.astype(np.float32))
        report["painted"] = sum(whiten(m, p, pixel, lambda g: _painted(g)) for m in ground_obj.data.materials)
        if grass is not None:
            share = snow.standing(lies, grass["tall"], grass["stalks"])
            # From far off grass is sown in whole patches, and a few of them in deep snow would look like so many coins.
            share = share * (1.0 - smoothstep(18.0, 40.0, out) * smoothstep(0.75, 0.40, share))
            other = ground_obj.data.attributes.get(grass.get("map") or "")
            if other is not None and other.data_type == "FLOAT" and len(other.data) == len(share):
                values = np.empty(len(share), np.float32)
                other.data.foreach_get("value", values)
                share = share * values
            ground_obj.data.attributes.new(snow.STAND, "FLOAT", "POINT").data.foreach_set("value", share.astype(np.float32))
            report["map"] = snow.STAND

    # On the rocks.
    caps = 0
    if p.caps > 0.0:
        sized = sorted(((np.hypot(o.matrix_world.translation.x - eye.x, o.matrix_world.translation.y - eye.y) / max(max(o.dimensions), 0.05), o) for o in rocks),
                       key=lambda s: s[0])
        bpy.context.view_layer.update()
        for n, (far, obj) in enumerate(sized[:NEAREST_CAPS]):
            size = max(obj.dimensions)
            away = far * size
            if size < 0.12 or size / max(away * pixel, 1e-6) < 12.0:
                continue
            cell = max(size / 170.0, 1.8 * pixel * away, 0.004)
            caps += _cap(obj, cover, seed + 7 * n, cell, material, collection) is not None
        for n, (obj, wall) in enumerate(walls):
            long = max(obj.dimensions.x, obj.dimensions.y)
            near = float(np.hypot(*(_points(obj)[:, :2] - np.array([eye.x, eye.y])).T).min())
            cell = max(long / 1400.0, 1.8 * pixel * near, 0.008)
            caps += _cap(obj, cover, seed + 500 + n, cell, material, collection, float(np.radians(-wall.bearing)) or 1e-9) is not None
        for mat in {m.name: m for o in [*rocks, *(w[0] for w in walls)] for m in o.data.materials if m is not None}.values():
            whiten(mat, p, pixel, _lodged(p, 0.9 * (1.0 - p.melt), 0.80))
    report["caps"], report["pixel"] = caps, pixel
    report["seconds"] = round(clock.perf_counter() - start, 2)
    return report


def _painted(g: Graph):
    """How white the land is where it has no real depth of snow: by the stored share, broken up at its edges; the woods stay dark."""
    share = g.attribute(snow.SNOW)
    return g.step(g.add(share, g.mul(g.sub(g.noise(g.geometry("Position"), 0.35, 4.0, 0.65), 0.5), 0.5)), 0.3, 0.7)


def on_grass(materials, p_spec, pixel: float) -> int:
    """Snow caught on blades that lean over. Call it once the grass is made."""
    p = snow.resolve(p_spec)
    amount = 0.75 * (1.0 - p.melt) * (1.0 - 0.6 * p.wind)
    return sum(whiten(m, p, pixel, _lodged(p, amount, 0.58)) for m in materials) if amount > 0.05 else 0
