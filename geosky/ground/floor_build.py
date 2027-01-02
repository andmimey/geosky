"""Draws the floor of a wood that :mod:`geosky.ground.forest_floor` lays out: a surface fitted to the first camera, and on it every leaf,
twig, branch and moss shoot that a camera can make out."""

from __future__ import annotations

import time as clock
from types import SimpleNamespace

import numpy as np

from . import forest_floor as floors
from . import sheet as sheets
from .terrain_nodes import Graph
from .terrain_noise import fbm2
from .terrain_shape import smoothstep

LITTER, MOSS, EARTH, ROOT, NEEDLES, ALONG = "geosky_litter", "geosky_mossy", "geosky_earth", "geosky_root", "geosky_needles", "geosky_root_along"
LEAF, HUE, DULL = "geosky_leaf", "geosky_hue", "geosky_dull"
MODELS = 10                    # leaves of each species
EARTH_COLOR = (0.070, 0.047, 0.030)


# ---------------------------------------------------------------------------------------- materials
def _moss(g: Graph, pos):
    """Color and relief (millimeters) of moss seen from so far that its shoots run together."""
    fur, tuft = g.noise(pos, 520.0, 2.0, 0.7), g.noise(pos, 95.0, 4.0, 0.65)
    hue = g.mix(g.step(g.noise(pos, 2.1, 4.0, 0.6), 0.35, 0.68), (0.034, 0.058, 0.011), (0.105, 0.125, 0.020))
    hue = g.mix(g.step(g.noise(pos, 9.0, 3.0, 0.6), 0.60, 0.78), hue, (0.150, 0.120, 0.034))
    return g.scale_color(hue, g.step(g.add(g.mul(fur, 0.6), g.mul(tuft, 0.4)), 0.3, 0.72, 0.35, 1.75)), g.add(g.mul(fur, 4.0), g.mul(tuft, 6.0))


def surface_material(p, fresh, old, share: float, leaf_size: float, bark_color, name: str = "forest_floor"):
    """The ground between and under the leaves, and the leaves themselves where they are too far off to be laid one by one."""
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    pos = g.geometry("Position")
    litter, moss, earth, root, needles = (g.attribute(k) for k in (LITTER, MOSS, EARTH, ROOT, NEEDLES))

    # What leaves turn into: black crumbs with pale shreds of veins and stalks between them.
    shreds = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    g.plug(shreds.inputs["Vector"], g.vector("ADD", pos, g.vector("SCALE", g.noise(pos, 60.0, 2.0, 0.6, color=True), scale=0.012)))
    shreds.inputs["Scale"].default_value = 130.0
    pick, other, _ = g.split(shreds.outputs["Color"])
    crumbs = g.noise(pos, 85.0, 5.0, 0.72)
    humus = g.mix(g.step(pick, 0.35, 1.0), (0.020, 0.013, 0.009), (0.088, 0.056, 0.033))
    humus = g.mix(g.step(other, 0.86, 0.95, 0.0, 0.6), humus, (0.20, 0.14, 0.085))
    humus = g.scale_color(humus, g.step(crumbs, 0.25, 0.75, 0.45, 1.4))
    relief = g.add(g.mul(crumbs, 7.0), g.mul(pick, 2.5))

    # Painted leaves: cells of the size of a leaf, each with a color and a slant of its own.
    cells = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="F1")
    g.plug(cells.inputs["Vector"], g.vector("ADD", pos, g.vector("SCALE", g.noise(pos, 14.0, 2.0, 0.6, color=True), scale=0.05)))
    cells.inputs["Scale"].default_value = 1.0 / (0.62 * leaf_size)
    one, two, three = g.split(cells.outputs["Color"])
    brown = g.mix(two, tuple(old.min(axis=0)), tuple(old.max(axis=0)))
    bright = g.mix(two, tuple(fresh.min(axis=0)), tuple(fresh.max(axis=0)))
    leaf = g.mix(g.math("LESS_THAN", one, 0.85 * share), brown, bright)
    leaf = g.scale_color(leaf, g.step(three, 0.0, 1.0, 0.68, 1.30, smooth=False))
    leaf = g.scale_color(leaf, g.step(cells.outputs["Distance"], 0.30, 0.66, 1.0, 0.40))
    needle = g.noise(g.vector("MULTIPLY", pos, (1.0, 0.10, 1.0)), 420.0, 2.0, 0.6)
    across = g.noise(g.vector("MULTIPLY", pos, (0.12, 1.0, 1.0)), 420.0, 2.0, 0.6)
    straw = g.step(g.math("MAXIMUM", needle, across), 0.46, 0.64)
    thatch = g.mix(straw, tuple(0.62 * old.min(axis=0)), tuple(fresh.mean(axis=0) * 0.5 + old.max(axis=0) * 0.5))
    thatch = g.scale_color(thatch, g.step(g.noise(pos, 3.3, 4.0, 0.62), 0.3, 0.7, 0.72, 1.28))
    leaf = g.mix(needles, leaf, thatch)
    covered = g.step(g.sub(litter, g.mul(g.noise(pos, 24.0, 3.0, 0.6), 0.9)), -0.16, 0.16)
    # Real leaves stand on edge and shade each other. Where paint takes their place it has to be darker for that, and lie in drifts and heaps.
    off = g.step(g.node("ShaderNodeCameraData").outputs["View Distance"], 0.7 * p.reach, 2.0 * p.reach)
    heaps = g.add(g.mul(g.noise(pos, 1.7, 4.0, 0.65), 0.6), g.mul(g.noise(pos, 0.28, 3.0, 0.6), 0.4))
    shaded = g.vector("MULTIPLY", g.scale_color(leaf, g.step(heaps, 0.34, 0.66, 0.36, 0.86)), (1.0, 0.90, 0.76))
    leaf = g.mix(g.mul(off, g.sub(1.0, g.mul(needles, 0.5))), leaf, shaded)
    color = g.mix(covered, humus, leaf)
    relief = g.mix_value(covered, relief, g.add(g.mul(three, 6.0), g.mul(crumbs, 4.0), g.mul(needles, straw, 3.0), g.mul(off, heaps, 70.0)))

    # Bare earth, trodden or washed.
    grit = g.noise(pos, 240.0, 3.0, 0.7)
    soil = g.scale_color(EARTH_COLOR, g.add(g.step(g.noise(pos, 5.0, 5.0, 0.65), 0.3, 0.7, 0.55, 1.15), g.step(grit, 0.3, 0.7, -0.2, 0.35)))
    stones = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    g.plug(stones.inputs["Vector"], pos)
    stones.inputs["Scale"].default_value = 75.0
    chance, tone, _ = g.split(stones.outputs["Color"])
    pebble = g.mul(g.step(stones.outputs["Distance"], 0.34, 0.26), g.math("LESS_THAN", chance, 0.10))
    soil = g.mix(pebble, soil, g.mix(tone, (0.10, 0.085, 0.07), (0.27, 0.24, 0.20)))
    bare = g.step(g.add(earth, g.mul(g.sub(g.noise(pos, 31.0, 4.0, 0.65), 0.5), 0.8)), 0.35, 0.65)
    bare = g.mul(bare, g.sub(1.0, g.mul(covered, 0.75)))
    color = g.mix(bare, color, soil)
    relief = g.mix_value(bare, relief, g.add(g.mul(grit, 1.6), g.mul(g.noise(pos, 48.0, 4.0, 0.6), 5.0), g.mul(pebble, 3.0)))

    # Roots with the bark of the tree, rubbed and dirty.
    along = g.attribute(ALONG)
    ring = g.noise(g.combine(g.mul(along, 90.0), g.mul(litter, 3.0), 0.0), 1.0, 4.0, 0.7)
    rough = g.noise(pos, 65.0, 5.0, 0.7)
    bark = g.scale_color(tuple(bark_color), g.add(g.step(rough, 0.3, 0.7, 0.45, 1.2), g.step(ring, 0.4, 0.6, -0.15, 0.1)))
    shown = g.step(g.add(root, g.mul(g.sub(rough, 0.5), 0.5)), 0.4, 0.6)
    color = g.mix(shown, color, bark)
    relief = g.mix_value(shown, relief, g.add(g.mul(rough, 4.0), g.mul(ring, 1.5)))

    color = g.scale_color(color, 1.0 - 0.45 * p.wet)
    green, fur = _moss(g, pos)
    covers = g.step(g.add(moss, g.mul(g.sub(g.add(g.mul(g.noise(pos, 300.0, 2.0, 0.7), 0.4), g.mul(g.noise(pos, 45.0, 4.0, 0.65), 0.6)), 0.5), 0.9)), 0.35, 0.60)
    color = g.mix(covers, color, green)
    relief = g.mix_value(covers, relief, fur)
    g.output(g.principled(Base_Color=color, Roughness=g.mix_value(covers, 0.88 - 0.45 * p.wet, 0.92), Specular_IOR_Level=0.10 + 0.25 * p.wet, Normal=g.bump(relief, 0.001)))
    return mat


def leaf_material(p, species: str, name: str):
    """A dry leaf: brown right through, with veins, blotches of rot, and a dull shine on those that lie fresh."""
    import bpy

    blade = floors.foliage_of(species)
    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    of_all = lambda key, out: g.node("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=key).outputs[out]  # noqa: E731
    color, dull, rand = of_all(HUE, "Color"), of_all(DULL, "Fac"), of_all("gs_rand", "Fac")
    if blade.leaf_type in floors.NEEDLE_TYPES:
        where = g.coords("Object")
        color = g.scale_color(color, g.step(g.noise(where, 55.0, 2.0, 0.6), 0.3, 0.7, 0.5, 1.5))
        g.output(g.principled(Base_Color=color, Roughness=0.62, Specular_IOR_Level=0.4))
        return mat
    at = g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=LEAF).outputs["Vector"]
    u, v, edge = g.split(at)
    back = g.geometry("Backfacing")
    away = g.math("ABSOLUTE", u)
    spot = g.combine(g.add(u, g.mul(rand, 37.0)), v, g.mul(rand, 11.0))
    mid = g.step(away, 0.022, 0.006)
    s = g.add(g.mul(g.sub(v, g.mul(away, blade.vein_slope)), blade.veins), g.mul(g.math("SIGN", u), 0.17))
    gap = g.math("ABSOLUTE", g.sub(g.math("FRACT", s), 0.5))
    vein = g.math("MAXIMUM", mid, g.mul(g.step(gap, 0.085, 0.025), 0.6))
    cloud, fine = g.noise(spot, 3.2, 4.0, 0.62), g.noise(spot, 22.0, 3.0, 0.65)
    color = g.scale_color(color, g.add(g.step(cloud, 0.28, 0.72, 0.52, 1.28), g.step(fine, 0.3, 0.7, -0.17, 0.17)))
    # Rot starts at the margins and in spots; old leaves are bleached or blackened in patches.
    rot = g.step(g.add(cloud, g.mul(edge, 0.12), g.mul(dull, 0.10)), 0.60, 0.72)
    color = g.mix(g.mul(rot, 0.70), color, (0.050, 0.031, 0.020))
    pale = g.mul(g.step(g.noise(spot, 4.7, 3.0, 0.6), 0.60, 0.70), dull)
    color = g.mix(g.mul(pale, 0.45), color, (0.27, 0.205, 0.135))
    under = g.vector("ADD", g.scale_color(color, 0.82), (0.045, 0.034, 0.024))
    color = g.mix(back, color, under)
    color = g.mix(g.mul(vein, 0.72), color, g.mix(back, g.scale_color(color, 0.62), g.vector("ADD", g.scale_color(color, 1.05), (0.05, 0.036, 0.022))))
    color = g.scale_color(color, 1.0 - 0.45 * p.wet)
    height = g.add(g.mul(gap, -0.9), g.mul(vein, g.mix_value(back, -0.7, 0.7)), g.mul(fine, 0.5))
    normal = g.bump(height, 0.0006, 0.8)
    rough = g.add(0.56, g.mul(dull, 0.22), g.mul(back, 0.10), -0.22 * p.wet)
    face = g.principled(Base_Color=color, Roughness=rough, Specular_IOR_Level=0.42, Normal=normal, Coat_Weight=0.5 * p.wet, Coat_Roughness=0.1)
    through = g.node("ShaderNodeBsdfTranslucent")
    g.plug(through.inputs["Color"], g.vector("MULTIPLY", color, (1.5, 1.1, 0.7)))
    g.output(g.mix_shader(g.mix_value(dull, 0.22, 0.08), face, through.outputs[0]))
    return mat


def wood_material(p, name: str = "deadwood"):
    """Dead twigs and branches: gray bark that comes off in places, moss and lichen on those that have lain long."""
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    at = g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="geosky_rest").outputs["Vector"]
    rand = g.node("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="gs_rand").outputs["Fac"]
    wide = g.attribute("geosky_wide")
    at = g.vector("ADD", at, g.combine(0.0, 0.0, g.mul(rand, 50.0)))
    grain = g.noise(g.vector("MULTIPLY", at, (1.0, 1.0, 0.16)), 330.0, 4.0, 0.66)
    cloud = g.noise(at, 21.0, 4.0, 0.6)
    bark = g.mix(rand, (0.095, 0.070, 0.050), (0.165, 0.145, 0.120))
    bark = g.scale_color(bark, g.add(g.step(grain, 0.28, 0.72, 0.5, 1.3), g.step(cloud, 0.3, 0.7, -0.2, 0.2)))
    naked = g.step(g.add(cloud, g.mul(rand, 0.10)), 0.60, 0.63)
    wood = g.scale_color(g.mix(rand, (0.25, 0.19, 0.13), (0.20, 0.18, 0.15)), g.step(grain, 0.3, 0.7, 0.7, 1.2))
    color = g.mix(naked, bark, wood)
    pos = g.geometry("Position")
    _, _, up = g.split(g.geometry("Normal"))
    green, fur = _moss(g, pos)
    furry = g.mul(g.step(g.add(g.mul(up, 0.35), g.mul(g.noise(pos, 16.0, 4.0, 0.65), 1.0)), 0.92 - 0.45 * p.moss, 1.02 - 0.42 * p.moss), g.step(wide, 0.004, 0.010))
    color = g.mix(furry, g.scale_color(color, 1.0 - 0.4 * p.wet), green)
    relief = g.mix_value(furry, g.add(g.mul(grain, 1.4), g.mul(naked, -0.9)), fur)
    g.output(g.principled(Base_Color=color, Roughness=0.84 - 0.3 * p.wet, Specular_IOR_Level=0.35, Normal=g.bump(relief, 0.001)))
    return mat


# ------------------------------------------------------------------------------------------ meshes
def _library(name: str, parts: list[dict], material):
    """A hidden collection with one object for each model."""
    import bpy

    group = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(group)
    group.hide_render = group.hide_viewport = True
    for n, part in enumerate(parts):
        faces = part["triangles"] if "triangles" in part else part["quads"]
        size = faces.shape[1]
        mesh = sheets.to_mesh(f"{name}_{n:02d}", part["points"], np.full(len(faces), size, np.int32), faces.ravel(),
                              {"geosky_rest": part["rest"], "geosky_wide": part["radius"]} if "rest" in part else None)
        if "uv" in part:
            corner = np.concatenate([part["uv"].reshape(-1, 2), part["edge"][faces.ravel()][:, None]], axis=1)
            mesh.attributes.new(LEAF, "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", corner.astype(np.float32).ravel())
        mesh.materials.append(material)
        group.objects.link(bpy.data.objects.new(f"{name}_{n:02d}", mesh))
    return group


def _strewn(name: str, points, frames, scale, variant, rand, library, collection, more: dict | None = None):
    """One object that carries an instance of a model on every point."""
    import bpy

    from ..trees.build import _euler_xyz, _instancer_nodes

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.asarray(points, np.float32).ravel())
    scale = np.asarray(scale, float)
    scale = np.repeat(scale[:, None], 3, axis=1) if scale.ndim == 1 else scale
    values = {"gs_rot": ("FLOAT_VECTOR", "vector", _euler_xyz(frames)), "gs_scale": ("FLOAT_VECTOR", "vector", scale),
              "gs_variant": ("INT", "value", variant), "gs_rand": ("FLOAT", "value", rand)}
    for key, v in (more or {}).items():
        values[key] = ("FLOAT", "value", v) if np.ndim(v) == 1 else ("FLOAT_COLOR", "color", np.column_stack([v, np.ones(len(v))]))
    for key, (sort, place, v) in values.items():
        mesh.attributes.new(key, sort, "POINT").data.foreach_set(place, np.ascontiguousarray(v, np.int32 if sort == "INT" else np.float32).ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.modifiers.new("geosky_scatter", "NODES").node_group = _instancer_nodes(name + "_nodes", library)
    return obj


def _frames(up: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Rotations that lay a model on a slope whose upright is ``up``, turned by ``turn`` about it."""
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    along = np.stack([np.cos(turn), np.sin(turn), np.zeros(len(turn))], axis=1)
    along -= up * np.einsum("ij,ij->i", along, up)[:, None]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    return np.stack([along, np.cross(up, along), up], axis=2)


class _Top:
    """Height and slope of the finished floor at any place."""

    def __init__(self, floor):
        self.floor = floor

    def land(self, x, y):
        return self.floor.ground.height_at(x, y) if self.floor.ground is not None else np.zeros(np.shape(x))

    def height(self, x, y, spacing=0.02):
        return self.land(x, y) + self.floor.at(x, y, spacing).z

    def up(self, x, y, reach=0.05):
        dx = (self.height(x + reach, y) - self.height(x - reach, y)) / (2 * reach)
        dy = (self.height(x, y + reach) - self.height(x, y - reach)) / (2 * reach)
        return np.stack([-dx, -dy, np.ones(len(x))], axis=1)


def _free(floor, x, y, spare: float = 0.0) -> np.ndarray:
    """False inside a trunk, a stone or water."""
    out = np.ones(len(x), bool)
    for t in floor.trunks:
        out &= np.hypot(x - t.x, y - t.y) > 0.92 * t.radius + spare
    if floor.ground is not None:
        out &= ~np.asarray(floor.ground.under_water(x, y), bool)
    return out


def _leaves(floor, views, top, share: float, seed: int, collection) -> dict:
    p = floor.params
    names = floor.kinds()
    blades = [floors.foliage_of(n) for n in names]
    size = [b.leaf_length * (b.leaflet_length if b.leaf_type == "pinnate" else 1.0) if b.leaf_type not in floors.NEEDLE_TYPES else 0.11 for b in blades]
    # So many leaves cover the ground about twice where the litter is whole.
    area = [0.42 * s * s * min(max(b.leaf_width, 0.3), 1.0) / 0.64 if b.leaf_type not in floors.NEEDLE_TYPES else 0.0035 for s, b in zip(size, blades)]
    each = 1.75 / float(np.mean(area))
    got = floor.scatter(views, each, p.reach, 300, lambda x, y: np.clip(floor.at(x, y, 0.2).litter * 0.85, 0.0, 1.0), p.most)
    x, y, n = got["x"], got["y"], got["number"]
    keep = _free(floor, x, y)
    x, y = x[keep], y[keep]
    draw = lambda k: n(k)[keep]  # noqa: E731
    if not x.size:
        return {"leaves": 0}
    which = floor.whose(x, y, draw(1))
    # Needles fall all year, so some of them are always bright.
    bright = np.array([max(share, 0.45) if b.leaf_type in floors.NEEDLE_TYPES else share for b in blades])
    new = draw(2) < bright[which]
    lying = floor.at(x, y, 0.02)
    up = top.up(x, y)
    tip = np.where(new, 0.34, 0.16) * (0.4 + 0.6 * min(p.curl, 1.5))
    angle = 2.0 * np.pi * draw(3)
    lean = tip * np.sqrt(-2.0 * np.log(np.maximum(draw(4), 1e-6))) * (1.0 - 0.6 * p.wet)
    up = up + np.stack([lean * np.cos(angle), lean * np.sin(angle), np.zeros(len(x))], axis=1)
    deep = 0.016 * np.minimum(lying.litter, 1.3)
    z = top.land(x, y) + lying.z + np.where(new, 0.003 + deep * (0.3 + 0.7 * draw(5)), deep * 0.55 * draw(5) - 0.002)
    points = np.column_stack([x, y, z])
    frames = _frames(up, 2.0 * np.pi * draw(6))
    scale = np.clip(0.98 + 0.17 * np.sqrt(-2.0 * np.log(np.maximum(draw(7), 1e-6))) * np.cos(2.0 * np.pi * draw(8)), 0.55, 1.35)
    hue = np.zeros((len(x), 3))
    report = {"leaves": int(x.size), "species": names}
    for k, name in enumerate(names):
        mine = np.flatnonzero(which == k)
        if not mine.size:
            continue
        fresh, old = floors.colors_of(name)
        for group, palette in ((new[mine], fresh), (~new[mine], old)):
            at = draw(9)[mine][group] * (len(palette) - 1.001)
            i, t = at.astype(int), (at % 1.0)[:, None]
            hue[mine[group]] = palette[i] * (1.0 - t) + palette[np.minimum(i + 1, len(palette) - 1)] * t
        # One in five has bleached to the color of straw, and no two are as dark.
        straw = (draw(14)[mine] < 0.2) * (0.25 + 0.5 * draw(15)[mine])
        hue[mine] = hue[mine] * (1.0 - straw)[:, None] + straw[:, None] * np.array([0.300, 0.222, 0.138])
        hue[mine] *= (0.62 + 0.70 * draw(10)[mine])[:, None]
        needles = blades[k].leaf_type in floors.NEEDLE_TYPES
        if needles:
            parts = [floors.needle_mat(name, seed + 7 * m) for m in range(MODELS)]
            variant = (MODELS * draw(11)[mine]).astype(int)
        else:
            # The first half lies flat, as leaves do that have spent a winter under others, the second half is curled.
            parts = [floors.leaf(name, seed + 7 * m, p.curl * (0.28 if m < MODELS // 2 else 1.0)) for m in range(MODELS)]
            half = MODELS // 2
            variant = (half * draw(11)[mine]).astype(int) + half * (new[mine] & (draw(12)[mine] < 0.8))
        library = _library(f"floor_leaves_{name}", parts, leaf_material(p, name, f"fallen_{name}"))
        _strewn(f"litter_{name}", points[mine], frames[mine], scale[mine], variant, draw(13)[mine], library, collection, {HUE: hue[mine], DULL: (~new[mine]).astype(float)})
    return report


def _sticks(floor, views, top, seed: int, collection) -> dict:
    p = floor.params
    material = None
    out = {}
    for name, each, reach, salt, shapes in (("twigs", p.twigs, 1.1 * p.reach, 340, [(0.10 + 0.055 * k, 0.0013 + 0.00045 * k, 1.6) for k in range(9)]),
                                            ("branches", p.branches, 2.6 * p.reach, 370, [(0.7 + 0.33 * k, 0.007 + 0.0028 * k, 2.6) for k in range(6)])):
        out[name] = 0
        if each <= 0.0:
            continue
        got = floor.scatter(views, each, reach, salt, lambda x, y: np.clip(1.0 - 0.7 * floor.at(x, y, 0.2).earth, 0.0, 1.0) * (floor.within(x, y) > 0.5))
        keep = _free(floor, got["x"], got["y"], 0.03)
        x, y = got["x"][keep], got["y"][keep]
        if not x.size:
            continue
        draw = lambda k: got["number"](k)[keep]  # noqa: B023, E731
        pick = (len(shapes) * draw(1)).astype(int)
        turn = 2.0 * np.pi * draw(2)
        long = np.array([s[0] for s in shapes])[pick] * 0.35
        ends = [top.height(x + sign * long * np.cos(turn), y + sign * long * np.sin(turn)) for sign in (-1, 1)]
        slope = (ends[1] - ends[0]) / (2.0 * long)
        up = np.column_stack([-slope * np.cos(turn), -slope * np.sin(turn), np.ones(len(x))])
        z = np.maximum(0.5 * (ends[0] + ends[1]), top.height(x, y) - 0.01) + (0.008 if name == "twigs" else 0.004) + 0.024 * np.minimum(floor.at(x, y, 0.2).litter, 1.2) * draw(3)
        material = material or wood_material(p)
        library = _library(f"floor_{name}", [floors.stick(seed + 13 * k, *s) for k, s in enumerate(shapes)], material)
        _strewn(f"litter_{name}", np.column_stack([x, y, z]), _frames(up, turn), 0.8 + 0.4 * draw(4), pick, draw(5), library, collection)
        out[name] = int(x.size)
    return out


def _shoots(floor, views, top, collection) -> int:
    """Real moss plants on the cushions near a camera."""
    p = floor.params
    if p.moss <= 0.0:
        return 0
    return moss_plants("floor_moss", views, lambda x, y: smoothstep(0.42, 0.68, floor.at(x, y, 0.005).moss) * _free(floor, x, y), lambda x, y: top.height(x, y, 0.005),
                       floor.seed, collection, high=0.014, reach=min(1.9, 0.2 * p.reach), wet=p.wet)


def moss_plants(name: str, views, share, height, seed: int, collection, high: float = 0.014, each: float = 15000.0, reach: float = 1.9, wet: float = 0.2) -> int:
    """Single moss plants, ``high`` meters tall, where ``share(x, y)`` of the ground is moss, on a surface of the given ``height(x, y)``. Full density within
    ``reach`` meters of a camera, fading out at twice that. Returns how many were set."""
    from . import greenery

    got = floors.scatter(seed, views, each, reach, 400, share)
    x, y, draw = got["x"], got["y"], got["number"]
    if not x.size:
        return 0
    patch = fbm2(x / 0.22, y / 0.22, seed + 31, 3)
    d = 0.8 * high
    slope = [(height(x + a * d, y + b * d) - height(x - a * d, y - b * d)) / (2.0 * d) for a, b in ((1, 0), (0, 1))]
    up = np.column_stack([-0.7 * slope[0] + 0.5 * (draw(1) - 0.5), -0.7 * slope[1] + 0.5 * (draw(2) - 0.5), np.ones(len(x))])
    tufts, trees = greenery.TUFTS, greenery.TREES
    branched = patch > 0.12
    kind = np.where(branched, tufts + (trees * draw(3)).astype(int), (tufts * draw(3)).astype(int))
    size = high * (0.65 + 0.7 * draw(4)) * np.where(branched, 1.35, 1.0)
    library = _moss_library(greenery._leaf_material(SimpleNamespace(wet=wet), name))
    _strewn(name, np.column_stack([x, y, height(x, y) - 0.15 * high]), _frames(up, 2.0 * np.pi * draw(5)), size, kind, draw(6), library, collection,
            {greenery.TINT: np.clip(0.45 + 0.9 * patch + 0.4 * (draw(7) - 0.5), 0.0, 1.0), greenery.DRY: np.clip(0.8 * draw(8) ** 4 - 0.5 * wet, 0.0, 1.0)})
    return int(x.size)


def _moss_library(material):
    import bpy

    from . import greenery

    group = bpy.data.collections.new("moss_models")
    bpy.context.scene.collection.children.link(group)
    group.hide_render = group.hide_viewport = True
    for i, part in enumerate(greenery.models()):
        mesh = bpy.data.meshes.new(f"moss_plant_{i:02d}")
        mesh.from_pydata(part["points"].tolist(), [], part["faces"].tolist())
        mesh.attributes.new(greenery.ALONG, "FLOAT", "POINT").data.foreach_set("value", part["along"])
        mesh.materials.append(material)
        group.objects.link(bpy.data.objects.new(f"moss_plant_{i:02d}", mesh))
    return group


def plan(entry, trees: list, species: list, stones: list, ground, seed: int, wind: float, paved=()) -> floors.Floor:
    """The floor for what stands in a scene: ``trees`` as (x, y, 1.6 times the radius of the foot, radius of the crown), ``stones`` as arrays of points."""
    p = floors.resolve(entry)
    trunks = []
    for (x, y, wide, crown), name in zip(trees, species):
        name = name if isinstance(name, str) else "generic"
        trunks.append(floors.Trunk(x, y, wide / 1.6, crown, name, floors.is_conifer(name)))
    center = (float(np.mean([t.x for t in trunks])), float(np.mean([t.y for t in trunks]))) if trunks else (0.0, 0.0)
    for points in stones:
        lo, hi = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
        trunks.append(floors.Trunk(*(0.5 * (lo + hi)).tolist(), 0.42 * float(np.mean(hi - lo)), 0.0))
    made = floors.Floor(p, trunks, seed, center, ground, wind)
    made.off = list(paved)
    return made


def build(floor, eye, views, time: float, seed: int, collection) -> tuple:
    """Draw the floor of a wood. Returns its object and a report."""
    import bpy

    from ..trees import bark
    from ..trees.species import SPECIES
    from . import fallen

    start = clock.perf_counter()
    p = floor.params
    share = floors.fresh_share(time) if p.fresh is None else p.fresh
    top = _Top(floor)
    level = float(top.land(np.array([eye.x]), np.array([eye.y]))[0])
    away = float(np.hypot(eye.x - floor.center[0], eye.y - floor.center[1]))
    sheet = sheets.lay_out(eye, level, away + 1.15 * p.radius, 0.8, finest=0.003, flat=3.0)
    used, sizes, corners = sheets.keep(sheet, floor.within(sheet.x, sheet.y) > 0.0)
    x, y, spacing = sheet.x[used], sheet.y[used], sheet.spacing[used]
    made = floor.at(x, y, spacing)
    patchy = smoothstep(-0.05, 0.35, fbm2(x / 1.9, y / 1.9, floor.seed + 12, 3))
    glade = np.clip(patchy * (1.0 - 0.65 * made.needles) * (1.15 - 0.75 * made.litter - 1.2 * made.earth - made.root - 0.3 * made.moss), 0.0, 1.0) * smoothstep(0.0, 1.0, floor.within(x, y))
    layers = {LITTER: made.litter, MOSS: made.moss, EARTH: made.earth, ROOT: made.root, NEEDLES: made.needles, ALONG: made.along, floors.CLEAR: glade}
    mesh = sheets.to_mesh("forest_floor", np.column_stack([x, y, top.land(x, y) + made.z]), sizes, corners, layers)
    names = floor.kinds()
    palettes = [floors.colors_of(n) for n in names]
    fresh, old = (np.concatenate([c[k] for c in palettes]) for k in (0, 1))
    blade = [floors.foliage_of(n).leaf_length for n in names if not floors.is_conifer(n)] or [0.05]
    skin = bark.resolve(SPECIES[names[0]].get("bark", "generic") if names[0] in SPECIES else "generic")
    mesh.materials.append(surface_material(p, fresh, old, share, float(np.mean(blade)), np.array(skin.skin_color[:3]) * 0.75))
    obj = bpy.data.objects.new("forest_floor", mesh)
    collection.objects.link(obj)
    report = {"fresh": round(share, 2), "points": int(used.size), "roots": len(floor.roots)}
    near = spacing < 0.2
    for key, layer in (("litter", made.litter), ("moss", made.moss), ("earth", made.earth)):
        report[key] = round(float(np.average(np.clip(layer[near], 0.0, 1.0), weights=spacing[near] ** 2)), 2) if near.any() else 0.0
    report.update(_leaves(floor, views, top, share, seed, collection))
    report.update(_sticks(floor, views, top, seed + 3, collection))
    report.update(fallen.add(floor, views, top, time, seed + 5, collection))
    report["moss_plants"] = _shoots(floor, views, top, collection)
    report["notes"] = list(getattr(p, "notes", []))
    report["seconds"] = round(clock.perf_counter() - start, 2)
    return obj, report
