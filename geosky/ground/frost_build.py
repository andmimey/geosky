"""Puts the frost of :mod:`geosky.ground.frost` on a finished scene: the map of where it is left, a white layer on materials, needles on plants."""

from __future__ import annotations

import time as clock

import numpy as np

from . import frost
from .snow_build import _under_haze
from .terrain_nodes import Graph

MAP = "geosky_frost"
ICE = (0.80, 0.86, 0.92)
CELLS = 420                  # the map is this many cells wide


def sun_map(p, eye, height_at, elevation: float, azimuth: float, crowns=()):
    """An image of how much frost is left on the ground in front of ``eye``. Returns it with its corner and its width.

    Rays are sent from the ground toward where the sun stood in the last ``p.minutes``, through everything that is in the scene now."""
    import bpy
    from mathutils import Vector

    wide = p.reach
    ahead = np.radians(eye.bearing)
    x0, y0 = eye.x + 0.40 * wide * np.sin(ahead) - 0.5 * wide, eye.y + 0.40 * wide * np.cos(ahead) - 0.5 * wide
    axis = (np.arange(CELLS) + 0.5) * wide / CELLS
    x, y = np.meshgrid(x0 + axis, y0 + axis)
    z = np.asarray(height_at(x.ravel(), y.ravel())).reshape(x.shape) + 0.06
    off = (np.degrees(np.arctan2(x - eye.x, y - eye.y)) - eye.bearing + 180.0) % 360.0 - 180.0
    away = np.hypot(x - eye.x, y - eye.y)
    seen = (np.abs(off) < 0.5 * eye.width + 4.0) | (away < 2.5)
    minutes = np.zeros(x.shape)
    steps = 7
    times = (np.arange(steps) + 0.5) * p.minutes / steps
    graph, scene = bpy.context.evaluated_depsgraph_get(), bpy.context.scene
    if p.melted > 0.0:
        rows, cols = np.nonzero(seen)
        for way in frost.sun_path(elevation, azimuth, p.latitude, times):
            if way[2] <= 0.0:
                continue
            toward = Vector(way)
            lit = [not scene.ray_cast(graph, (x[j, i], y[j, i], z[j, i]), toward)[0] for j, i in zip(rows, cols)]
            minutes[rows, cols] += np.array(lit, float) * p.minutes / steps
        minutes[~seen] = float(np.median(minutes[seen])) if seen.any() else p.minutes
    left = frost.left(minutes, p)
    for cx, cy, _, crown in crowns:
        left = left * (1.0 - p.sheltered * np.clip(1.2 - np.hypot(x - cx, y - cy) / max(crown, 0.1), 0.0, 1.0) ** 0.5)
    image = bpy.data.images.new(MAP, CELLS, CELLS, alpha=False, float_buffer=True, is_data=True)
    flat = np.ones((CELLS, CELLS, 4), np.float32)
    flat[..., :3] = left[..., None]
    image.pixels.foreach_set(flat.ravel())
    image.pack()
    share = {"lit_now": round(float((minutes[seen] > 0.0).mean()), 3), "frost_left": round(float(left[seen].mean()), 3)}
    return image, (x0, y0), wide, share


def _left(g: Graph, place):
    """The share of frost left where the surface is."""
    image, (x0, y0), wide = place
    x, y, _ = g.split(g.geometry("Position"))
    tex = g.node("ShaderNodeTexImage", interpolation="Cubic", extension="EXTEND")
    tex.image = image
    g.plug(tex.inputs["Vector"], g.combine(g.mul(g.sub(x, x0), 1.0 / wide), g.mul(g.sub(y, y0), 1.0 / wide), 0.0))
    return g.split(tex.outputs["Color"])[0]


def _ice(g: Graph, normal=None):
    """White ice of fine needles: light passes through a thin coat of it and is scattered all ways."""
    front = g.node("ShaderNodeBsdfPrincipled")
    for key, value in {"Base Color": ICE, "Roughness": 0.45, "Specular IOR Level": 0.5, **({"Normal": normal} if normal is not None else {})}.items():
        g.plug(front.inputs[key], value)
    return front.outputs[0]


def _coat(mat, share, rough: bool = False) -> bool:
    """Mix ice over a finished material, by the socket that ``share(g)`` returns."""
    if mat is None or mat.node_tree is None or "geosky_frosted" in mat.node_tree.nodes:
        return False
    socket = _under_haze(mat)
    if socket is None or not socket.links:
        return False
    g = Graph(mat, keep=True)
    under = socket.links[0].from_socket
    relief = None
    if rough:
        pos = g.geometry("Position")
        relief = g.bump(g.add(g.noise(pos, 420.0, 3.0, 0.75), g.mul(g.noise(pos, 85.0, 4.0, 0.7), 1.6)), 0.006, 1.0)
    mixed = g.mix_shader(share(g), under, _ice(g, relief))
    mixed.node.name = "geosky_frosted"
    g.tree.links.new(mixed, socket)
    return True


def _on_blades(p, place):
    """Blades are whitest along their margins and toward their tips; the sun takes the tips first, since it reaches them first."""
    def share(g: Graph):
        along, across, rand = g.split(g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="blade").outputs["Vector"])
        left = _left(g, place)
        left = g.step(g.add(g.mul(left, 1.15), g.mul(g.sub(0.55, along), 0.35), g.mul(g.sub(rand, 0.5), 0.3)), 0.25, 0.85)
        speck = g.noise(g.geometry("Position"), 900.0, 2.0, 0.7)
        margin = g.step(g.math("ABSOLUTE", across), 0.45, 0.95)
        cover = g.add(g.mul(margin, 0.55), g.mul(g.step(along, 0.1, 0.9), 0.25), g.mul(speck, 0.6), g.mul(rand, 0.45), 1.15 * p.amount - 1.42)
        return g.mul(g.step(cover, 0.0, 0.55), left, min(1.0, 0.55 + 0.45 * p.amount))
    return share


def _on_others(p, place, upright: float = 0.0):
    """Ground, stones, litter and the stems of herbs: whitest on what faces the sky and on every small point that sticks out."""
    def share(g: Graph):
        up = g.split(g.geometry("Normal"))[2]
        pos = g.geometry("Position")
        # Crumbs and straws stand up into the cold air and turn white; the hollows between them keep their color.
        speck = g.add(g.mul(g.noise(pos, 420.0, 3.0, 0.75), 0.30), g.mul(g.noise(pos, 85.0, 4.0, 0.7), 0.45), g.mul(g.noise(pos, 17.0, 3.0, 0.6), 0.25))
        cover = g.add(g.mul(speck, 3.0), g.mul(g.math("MAXIMUM", up, upright), 0.35), 0.85 * p.amount - 2.35)
        return g.mul(g.step(cover, 0.0, 0.75), _left(g, place), min(1.0, 0.35 + 0.55 * p.amount))
    return share


def _needle_material(p, place):
    """Ice needles: bright from both sides, and not there at all where the sun has been."""
    import bpy

    mat = bpy.data.materials.new("geosky_hoar")
    g = Graph(mat)
    front, back, gloss = g.node("ShaderNodeBsdfDiffuse"), g.node("ShaderNodeBsdfTranslucent"), g.node("ShaderNodeBsdfAnisotropic")
    g.plug(front.inputs["Color"], (0.86, 0.91, 0.96))
    g.plug(back.inputs["Color"], (0.86, 0.91, 0.96))
    gloss.inputs["Roughness"].default_value = 0.25
    body = g.mix_shader(0.10, g.mix_shader(0.5, front.outputs[0], back.outputs[0]), gloss.outputs[0])
    own = g.noise(g.geometry("Position"), 160.0, 1.0, 0.5)
    there = g.math("GREATER_THAN", g.add(_left(g, place), g.mul(g.sub(own, 0.5), 0.9)), 0.5)
    g.output(g.mix_shader(there, g.node("ShaderNodeBsdfTransparent").outputs[0], body))
    return mat


def add_needles(mesh, p, material, seed: int) -> int:
    """Grow ice on a plant model, in place. Returns how many needles."""
    n = len(mesh.vertices)
    points = np.empty(3 * n, np.float32)
    mesh.vertices.foreach_get("co", points)
    mesh.calc_loop_triangles()
    tris = np.empty(3 * len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    corners, faces, _ = frost.needles(points.reshape(-1, 3), tris.reshape(-1, 3), p.crystals / 1000.0, 2600.0 * p.amount ** 0.7 / max(p.crystals / 1.6, 0.6) ** 0.5, seed)
    if not len(faces):
        return 0
    loops, polygons = len(mesh.loops), len(mesh.polygons)
    mesh.vertices.add(len(corners))
    every = np.concatenate([points, corners.astype(np.float32).ravel()])
    mesh.vertices.foreach_set("co", every)
    mesh.loops.add(faces.size)
    index = np.empty(loops + faces.size, np.int32)
    mesh.loops.foreach_get("vertex_index", index)
    index[loops:] = n + faces.ravel()
    mesh.loops.foreach_set("vertex_index", index)
    mesh.polygons.add(len(faces))
    start = np.empty(polygons + len(faces), np.int32)
    mesh.polygons.foreach_get("loop_start", start)
    start[polygons:] = loops + 3 * np.arange(len(faces))
    mesh.polygons.foreach_set("loop_start", start)
    slot = len(mesh.materials)
    mesh.materials.append(material)
    which = np.empty(len(start), np.int32)
    mesh.polygons.foreach_get("material_index", which)
    which[polygons:] = slot
    mesh.polygons.foreach_set("material_index", which)
    mesh.update(calc_edges=True)
    return len(faces)


def _reached(grass_name: str | None) -> list:
    """Materials of everything low: the land, rocks, grass, plants and what fell from the trees. People and trees keep theirs."""
    import bpy

    found = {}
    for name in ("terrain", "rocks", "plants", "litter", "paving", "walls", "floor"):
        coll = bpy.data.collections.get(name)
        for obj in coll.all_objects if coll is not None else ():
            found.update({m.name: m for m in getattr(obj.data, "materials", ()) or () if m is not None})
    for obj in bpy.data.objects:
        if grass_name and obj.type == "MESH" and obj.name.startswith(grass_name):
            found.update({m.name: m for m in obj.data.materials if m is not None})
    return [found[k] for k in sorted(found)]


def look_up(p_spec, eye, height_at, elevation: float, azimuth: float, crowns=()):
    """First half, before the grass is sown: where frost is left. Returns what :func:`build` needs."""
    p = frost.resolve(p_spec)
    image, corner, wide, share = sun_map(p, eye, height_at, elevation, azimuth, crowns)
    return p, (image, corner, wide), share


def build(made, grass_name: str | None, seed: int) -> dict:
    """Second half, when everything stands: the white on materials and the needles on the plants near the camera."""
    import bpy

    start = clock.perf_counter()
    p, place, share = made
    report = {"amount": p.amount, **share, "needles": 0, "notes": list(getattr(p, "notes", []))}
    count = 0
    for mat in _reached(grass_name):
        if mat.name.startswith(("geosky_snow", "geosky_hoar")):
            continue
        if mat.name.endswith("_blade"):
            count += _coat(mat, _on_blades(p, place))
        else:
            plants = mat.name.endswith("_plants")
            count += _coat(mat, _on_others(p, place, 0.55 if plants else 0.0), not plants)
    report["materials"] = count
    if grass_name and p.crystals > 0.0:
        material = _needle_material(p, place)
        near = ("fine_tufts", "broad_tufts", "turf", "coarse_turf", "stalks", "tussocks", "herbs", "flower", "thatch")
        for n, obj in enumerate(sorted((o for o in bpy.data.objects if o.type == "MESH" and any(o.name.startswith(f"{grass_name}_{k}") for k in near)), key=lambda o: o.name)):
            report["needles"] += add_needles(obj.data, p, material, seed + n)
    report["seconds"] = round(clock.perf_counter() - start, 2)
    return report
