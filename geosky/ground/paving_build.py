"""Draws the pavements that :mod:`geosky.ground.paving` lays out: a surface fitted to the first camera, and the land lowered out of its way."""

from __future__ import annotations

import time as clock

import numpy as np

from . import masonry_look as look
from . import paving as pavings
from . import sheet as sheets
from .terrain_shape import smoothstep

SINK = 0.35                    # the land under a pavement is drawn this far lower


def plan(entries: list, ground, seed: int, trunks=(), walls=()) -> list:
    """One :class:`geosky.ground.paving.Paving` for each entry of ``paving``."""
    return [pavings.Paving(pavings.resolve(e), ground, seed + 41 * n, trunks, walls) for n, e in enumerate(entries)]


def lower(obj, laid: list) -> None:
    """Take the land's surface down where a pavement covers it, and keep its grass out."""
    n = len(obj.data.vertices)
    flat = np.empty(3 * n, np.float32)
    obj.data.vertices.foreach_get("co", flat)
    points = flat.reshape(n, 3)
    m = np.array(obj.matrix_world)
    at = points @ m[:3, :3].T + m[:3, 3]
    free = np.ones(n)
    for paving in laid:
        inside = paving.within(at[:, 0], at[:, 1])
        # The land's cells may be wider than the pavement is far from its edge, so the land goes down a little before it.
        points[:, 2] -= (SINK * smoothstep(-0.05, 0.25, inside)).astype(np.float32)
        free = np.minimum(free, smoothstep(0.05, -0.10, inside))
    obj.data.vertices.foreach_set("co", points.ravel())
    obj.data.update()
    # What lies under a pond, or under a pavement laid earlier, stays without grass as well.
    for name in ("geosky_dry", "geosky_unpaved"):
        before = obj.data.attributes.get(name)
        if before is not None and len(before.data) == n:
            held = np.empty(n, np.float32)
            before.data.foreach_get("value", held)
            free = np.minimum(free, held)
    attribute = obj.data.attributes.get("geosky_unpaved") or obj.data.attributes.new("geosky_unpaved", "FLOAT", "POINT")
    attribute.data.foreach_set("value", free.astype(np.float32))


def moss(paving, number: int, views, collection) -> int:
    """Real moss plants in the joints, as far as a camera can tell one from the next."""
    from .floor_build import moss_plants

    if paving.params.green <= 0.0:
        return 0

    def share(x, y):
        made = paving.at(x, y, np.full(len(x), 0.004))
        return smoothstep(0.45, 0.8, made.green) * (made.wet <= 1.0) * (made.inside > 0.0)

    return moss_plants(f"paving_moss_{number}", views, share, lambda x, y: paving.at(x, y, np.full(len(x), 0.004)).z, paving.seed + 7, collection,
                       high=0.007, each=36000.0, reach=1.2, wet=max(paving.params.wet, 0.15))


def build(paving, number: int, eye, collection) -> tuple:
    """Draw one pavement. Returns its object and a report."""
    import bpy

    start = clock.perf_counter()
    p = paving.params
    at = (np.array([eye.x]), np.array([eye.y]))
    level = float(paving.height(*at)[0]) if paving.within(*at)[0] > 0.0 else float(paving.height(np.array([float(p.position[0])]), np.array([float(p.position[1])]))[0])
    sheet = sheets.lay_out(eye, level, p.reach, p.fineness, finest=0.0015, flat=2.5)
    near = paving.within(sheet.x, sheet.y) > -np.maximum(2.0 * sheet.spacing, 0.02)
    used, sizes, corners = sheets.keep(sheet, near)
    x, y, spacing = sheet.x[used], sheet.y[used], sheet.spacing[used]
    made = paving.at(x, y, spacing)
    layers = {look.UNIT: made.color, look.GREEN: made.green, look.WET: made.wet, look.WORN: made.worn, look.DIRT: made.dirt, pavings.WEEDS: made.weeds}
    mesh = sheets.to_mesh("paving", np.column_stack([x, y, made.z]), sizes, corners, layers)
    kinds = paving.kinds()
    for n, kind in enumerate(kinds):
        mesh.materials.append(look.masonry_material(f"paving_{number}_{n}_{kind}", kind))
    first = corners[np.concatenate([[0], np.cumsum(sizes)[:-1]])]
    mesh.polygons.foreach_set("material_index", made.kind[first].astype(np.int32))
    obj = bpy.data.objects.new(f"paving_{number}", mesh)
    collection.objects.link(obj)
    inside = made.inside > 0.0
    weight = spacing[inside] ** 2
    report = {"surface": p.surface, "stone": p.stone, "size_m": [float(v) for v in p.size], "points": int(used.size), "tree_pits": len(paving.trunks) if p.pit > 0.0 else 0,
              "moss": round(float(np.average(made.green[inside], weights=weight)), 3) if inside.any() else 0.0,
              "puddles": round(float(np.average(made.wet[inside] > 1.0, weights=weight)), 3) if inside.any() else 0.0,
              "notes": list(getattr(p, "notes", [])), "seconds": round(clock.perf_counter() - start, 2)}
    return obj, report
