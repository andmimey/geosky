"""The part ``climbers`` of a scene spec: what an entry may say, and how each one finds its support.

    "climbers": [
      {"species": "ivy", "on": "trees.0", "age": 25, "bearing": 200, "plants": 3},
      {"species": "virginia_creeper", "age": 8, "on": {"type": "wall", "size": [6, 3.5], "position": [8, 0], "bearing": 180,
                                                       "window": {"x": 1, "sill": 1, "width": 0.9, "height": 1.3}}},
      {"species": "ivy", "on": "ground", "position": [3, -2], "age": 5}
    ]

``on`` is ``trees.N`` or ``rocks.N`` (counted from 0, as the scene places them), ``climbers.N`` for the same support as an
earlier climber, ``ground``, or a wall written out. Only this module and objects.py know about Blender objects.
"""

from __future__ import annotations

import numpy as np

from .species import get

KEYS = ("species", "on", "age", "season", "seed", "plants", "bearing", "start", "position", "params", "foliage", "bark", "name", "subject")
WALL = ("type", "size", "position", "bearing", "thickness", "window", "face")


def normalize(entries: list, seed: int, season, notes: list) -> list[dict]:
    """One full dict for every entry of the spec. ``season`` is that of the scene: a word or a time of year."""
    from ..spec import SEASON_TIMES, _season, is_time

    out = []
    for n, entry in enumerate(entries):
        entry = {"species": entry} if isinstance(entry, str) else dict(entry)
        for key in set(entry) - set(KEYS):
            notes.append(f"climbers[{n}].{key} ignored (known: {', '.join(KEYS)})")
            entry.pop(key)
        entry.setdefault("species", "ivy")
        species = get(entry["species"])
        when = _season(entry.get("season", season), f"climbers[{n}].season", notes, season)
        entry["season"] = float(when) if is_time(when) else SEASON_TIMES[when]
        entry["age"] = max(float(entry.get("age", species["age"])), 0.0)
        entry["seed"] = int(entry.get("seed", seed * 1000 + 500 + n))
        entry["plants"] = max(int(entry.get("plants", 1)), 1)
        entry.setdefault("name", f"{entry['species']}_{n + 1}")
        on = entry.setdefault("on", "ground")
        if isinstance(on, dict):
            if on.get("type", "wall") != "wall":
                raise ValueError(f"climbers[{n}].on: a support written out has to be a wall, not {on.get('type')!r}")
            for key in set(on) - set(WALL):
                raise ValueError(f"climbers[{n}].on: unknown key {key!r} in a wall (known: {', '.join(WALL)})")
        elif on not in ("ground", "terrain"):
            part, _, index = str(on).partition(".")
            if part not in ("trees", "rocks", "climbers") or not index.isdigit() or (part == "climbers" and int(index) >= n):
                raise ValueError(f"climbers[{n}].on: {on!r} is not a support; use trees.N, rocks.N, ground, a wall, or climbers.N for one that comes earlier")
        out.append(entry)
    return out


def _shade(trees: list):
    """The light under the crowns of the scene's trees, down to the ground."""
    from ..trees.light import LightField

    points, area = [], []
    for t, _ in trees:
        p, a = t.leaf_points(t.planted + t.age)
        points.append(p)
        area.append(a)
    if not points or not sum(len(p) for p in points):
        return None
    points, area = np.concatenate(points), np.concatenate(area)
    low, high = points.min(axis=0), points.max(axis=0)
    foot = min(float(t.origin[2]) for t, _ in trees)
    field = LightField(max(0.3, float((high - low).max()) / 60.0))
    # what lies outside the field counts as open sky, so it has to reach the ground and out to where the shade ends
    field.build(points, area, extents=[(np.array([low[0], low[1], foot - 0.5]), high)])
    return field


def _triangles(obj):
    """The surface of a Blender object in the world."""
    import bpy

    bpy.context.view_layer.update()
    data = obj.data
    points = np.empty(3 * len(data.vertices), np.float32)
    data.vertices.foreach_get("co", points)
    corners = np.empty(len(data.loops), np.int32)
    data.loops.foreach_get("vertex_index", corners)
    start, total = np.empty(len(data.polygons), np.int32), np.empty(len(data.polygons), np.int32)
    data.polygons.foreach_get("loop_start", start)
    data.polygons.foreach_get("loop_total", total)
    matrix = np.array(obj.matrix_world)
    from .support import fan
    return points.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3], fan(corners, start, total)


def build_all(entries: list, trees: list, wood: list, stones: list, height_at=None, planted=(), collection=None) -> dict:
    """Grow and build every climber of a scene.

    ``trees`` are the scene's grown trees as (tree, resolved spec), ``wood`` their skeletons as they are shown, ``planted`` their
    entries in the spec, ``stones`` the rock objects. Returns ``reports`` and ``subjects``, the objects that cameras frame.
    """
    from . import objects, support
    from .grow import Light, grow

    reports, subjects, supports, made = [], [], [], {}
    shade = _shade(trees)
    for entry in entries:
        params = {**get(entry["species"])["params"], **(entry.get("params") or {})}
        on, thin = entry["on"], 0.8 * float(params.get("thinnest", 0.05))
        spec = {k: entry[k] for k in ("species", "age", "seed", "plants", "params", "foliage") if entry.get(k) is not None}
        where = entry.get("start", entry.get("bearing"))
        if isinstance(on, dict):
            held = support.wall_from(on, height_at)
            wall = objects.wall_object(held, on.get("face", "brick"), entry["seed"], collection, f"{entry['name']}_wall")
            subjects.append(wall)
        elif on in ("ground", "terrain"):
            held = support.Land(height_at)
            where = entry.get("position", (0.0, 0.0))
        else:
            part, index = on.split(".")
            pool = {"trees": trees, "rocks": stones, "climbers": supports}[part]
            if int(index) >= len(pool):
                raise ValueError(f"{entry['name']}: there is no {on} in the scene, only {len(pool)} of them")
            if part == "climbers":
                held = supports[int(index)]
            elif (on, thin) in made:
                held = made[on, thin]
            elif part == "rocks":
                held = support.Triangles(*_triangles(stones[int(index)]), height_at)
            else:
                from ..trees.bark import resolve
                (t, res), own = trees[int(index)], planted[int(index)]
                held = support.Wood(t.skeleton(), res["mesh"], int(own["seed"]), height_at, thinnest=thin, now=wood[int(index)],
                                    bark=resolve(res["bark"]), relief=float(own.get("trunk_relief") or 0.0))
            made[on, thin] = held
        supports.append(held)
        spec["start"] = where
        plant = grow(spec, held, Light(shade))
        built = objects.build(plant, entry["age"], entry["season"], foliage=entry.get("foliage"), bark_spec=entry.get("bark"), collection=collection, name=entry["name"])
        report = {"name": entry["name"], "on": on if isinstance(on, str) else "wall", **built["stats"]}
        if plant.notes:
            report["notes"] = list(plant.notes)
        reports.append(report)
        if entry.get("subject", held.kind in ("wall", "land")):
            subjects.extend(built["objects"][:1])
    return {"reports": reports, "subjects": subjects}
