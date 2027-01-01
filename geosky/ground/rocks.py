"""Rocks, boulders and outcrops, alone or scattered over terrain.

``build`` makes either one rock at a given place or, with ``count`` above 1, a scatter of many
rocks that share a handful of generated shapes, so that hundreds of them stay cheap. Rocks stand
on the ground described by a terrain ``sampler`` (see geosky.ground.terrain), or on the plane
z = 0 without one.

``age`` carries one rock from fresh fracture to old boulder. The preset and the other parameters
describe the rock at age 1; a younger rock has the same faces, breaks and cracks for the same seed,
only sharper, cleaner and a little larger, since weather takes stone away and never adds any.

``wear`` goes on where ``age`` ends and turns the rock into a ball. ``greenery`` covers it with moss that
stands on the stone as real plants (geosky.ground.greenery). With both at 1, ``lift`` to float it and clouds of
kind ``shell`` around it (geosky.sky.clouds) the boulder is a small green world.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from .. import environments
from ..paramset import P, ParamSet
from . import greenery
from .rock_shape import RockMesh, make_rock

STONE_TYPES = ("granite", "limestone", "sandstone", "slate", "basalt")


@dataclass
class RockParams(ParamSet):
    # ------------------------------------------------------------------- age
    age: float | None = P(None, 0.0, 1.0, "Weathering of one rock through time, for a sequence or to make a rock fresher. 0 is broken today: sharp edges, clean stone. By 0.2 edges are blunt and stained, from there on lichen spreads, from 0.4 moss, and 1 is the rock exactly as the other parameters describe it. Same seed, same rock. Leave it empty for no change.", "age")

    wear: float = P(0.0, 0.0, 1.0, "Weathering beyond age 1, until the rock is a ball. Corners go first, then edges, and the faces swell into a sphere, as granite boulders rot. 0 leaves the rock as it is, 0.4 is a rounded boulder, 1 a ball with the last of its ledges and cracks, about as wide as the rock was high. Only stone is lost, so it can be filmed; set age too, to keep the rock in its place.", "age")

    # ------------------------------------------------------------------ form
    size: float = P(1.5, 0.01, 40.0, "Longest side in meters. In a scatter this is the size of the largest rock.", "form")
    width: float = P(0.80, 0.15, 1.0, "Second side as a fraction of the longest. Low values give slabs on edge and splinters.", "form")
    height: float = P(0.65, 0.1, 1.5, "Height as a fraction of the longest side, before sinking. 0.3 is a slab, 0.65 a normal boulder, above 1 a standing stone.", "form")
    roundness: float = P(0.35, 0.0, 1.0, "How far edges are worn. 0 is freshly broken, 0.3 weathered, 0.7 river-worn, 1 an egg.", "form")
    facets: int = P(12, 5, 30, "Number of broken faces that bound the rock. 6 to 10 gives bold blocks, 20 a many-sided lump.", "form")
    jointing: float = P(0.4, 0.0, 1.0, "How strongly the faces follow three square joint directions. 0 is irregular, 1 is a box-like block.", "form")
    breaks: int = P(3, 0, 14, "Corners broken out along the joints, which leaves steps and ledges. The main source of a fractured look.", "form")
    cracks: int = P(1, 0, 8, "Open cracks across the rock.", "form")
    irregularity: float = P(0.5, 0.0, 1.5, "How far faces bend and edges wander. Low is crisp and geometric, high is lumpy.", "form")
    blocks: int = P(1, 1, 16, "Number of blocks standing together. 1 is a single rock; 5 to 9 make an outcrop.", "form")

    # --------------------------------------------------------------- surface
    chipping: float = P(0.4, 0.0, 1.5, "Scars of flakes broken off: shallow hollows with crisp ridges between them. 0 for water-worn stone, 0.5 for weathered rock, 1 for freshly shattered. The main cure for a soft, melted look.", "surface")
    roughness: float = P(0.5, 0.0, 1.5, "Depth of the weathered relief on the faces, from hand-sized dents down to grit.", "surface")
    strata: float = P(0.0, 0.0, 1.0, "Relief of the layers: 0 none, 0.5 clear ledges, 1 deeply worn beds.", "surface")
    bed_thickness: float = P(0.22, 0.03, 1.0, "Thickness of one layer as a fraction of half the rock's length.", "surface")
    bed_tilt: float = P(6.0, 0.0, 90.0, "Tilt of the layers and joints from level, in degrees. 0 to 10 for flat beds, 60 to 85 for upended slate.", "surface")

    # -------------------------------------------------------------- material
    stone: str = P("granite", doc="Kind of stone, which sets color and grain: granite (gray, speckled), limestone (pale, warm gray), sandstone (tan to rust, banded), slate (dark blue-gray), basalt (near black).", group="material", choices=STONE_TYPES)
    grain_size: float = P(0.006, 0.0005, 0.05, "Size in meters of the mineral grains. 0.002 fine, 0.006 coarse granite.", "material")
    speckle: float = P(0.6, 0.0, 1.0, "Contrast of the mineral grains.", "material")
    veins: float = P(0.0, 0.0, 1.0, "Strength of pale quartz veins.", "material")
    weathering: float = P(0.5, 0.0, 1.0, "Stains, rain streaks and lighter worn edges. 0 is freshly quarried.", "material")
    lichen: float = P(0.35, 0.0, 1.0, "Cover of pale and ochre lichen spots on exposed sides.", "material")
    moss: float = P(0.25, 0.0, 1.0, "Cover of moss on surfaces that face up, in cracks and near the ground. 0 for dry places, 0.6 for damp woodland.", "material")
    wet: float = P(0.0, 0.0, 1.0, "Wetness, as after rain or in mist. Stone darkens and shines a little, more in its hollows, and greenery glistens. 0 is dry, 0.4 damp, 1 dripping.", "material")
    surface_grain: float = P(1.0, 0.0, 2.0, "Strength of the finest surface texture in the shader.", "material")

    # ------------------------------------------------------------- greenery
    greenery: float = P(0.0, 0.0, 1.0, "Share of the stone under living moss that stands on it as real plants: cushions, tufts of leafy shoots, and taller growth in the hollows. It starts in the hollows and on ledges, spreads from there and thickens behind its edge; the steepest and most exposed stone stays bare longest. 0.15 is a first few patches, 0.5 half covered, 0.9 all but the crags. On a rock worn to a ball it grows all round, away from the middle. This is geometry on top of the moss setting, which only paints: use it where the camera is within some meters.", "greenery")
    greenery_height: float = P(0.03, 0.002, 1.0, "Height in meters of the tallest greenery, in the hollows. On open stone it stays at a third of this. 0.01 is a tight carpet, 0.03 a deep wood moss.", "greenery")
    greenery_density: float = P(1.0, 0.1, 4.0, "How close the plants stand. 1 closes the cover; 0.4 lets the stone show between them and renders with less memory.", "greenery")

    # ------------------------------------------------------------- placement
    x: float = P(0.0, -4000.0, 4000.0, "East position in meters of the rock, or of the center of the scatter.", "placement")
    y: float = P(0.0, -4000.0, 4000.0, "North position in meters.", "placement")
    turn: float = P(0.0, -360.0, 360.0, "Rotation of a single rock about the vertical, in degrees clockwise seen from above.", "placement")
    sink: float = P(0.18, 0.0, 0.8, "Share of the height that sits below the ground. 0.1 for a rock that fell, 0.3 and more for one the soil has grown around. At 0 rocks look placed by hand.", "placement")

    lift: float = P(0.0, -100.0, 1000.0, "Raises a single rock by this many meters above the place where it lies, to let it float.", "placement")

    debris: int = P(0, 0, 400, "Broken pieces and pebbles lying around the foot of a single rock. 30 to 80 ties a boulder to the ground.", "placement")

    # --------------------------------------------------------------- scatter
    count: int = P(1, 1, 20000, "Number of rocks. Above 1 they are scattered over the ground within radius.", "scatter")
    radius: float = P(15.0, 0.1, 2000.0, "Radius in meters of the scatter.", "scatter")
    size_min: float = P(0.08, 0.005, 20.0, "Longest side in meters of the smallest rock in a scatter.", "scatter")
    size_falloff: float = P(2.2, 0.5, 5.0, "How much small rocks outnumber large ones (exponent of the power law of sizes). 1.5 gives many large rocks, 3 a few large ones among gravel.", "scatter")
    clustering: float = P(0.5, 0.0, 1.0, "0 spreads rocks evenly, 1 gathers them into groups with clear ground between.", "scatter")
    max_slope: float = P(45.0, 1.0, 90.0, "Steepest ground, in degrees, on which rocks come to rest.", "scatter")
    clearing: float = P(0.0, 0.0, 200.0, "Radius in meters around the center that is kept free of rocks, for example around a tree trunk.", "scatter")
    variants: int = P(6, 1, 24, "Different shapes generated for a scatter; every rock is a turned and scaled copy of one of them.", "scatter")

    # ------------------------------------------------------------------ mesh
    detail: int = P(110, 24, 320, "Mesh cells along the longest side. 60 for background rocks, 110 for normal views, 200 for close-ups (about 100,000 points).", "mesh")


PRESETS: dict[str, dict] = {
    "boulder": {
        "description": "Rounded, weathered boulder left by ice or water, with a few old broken faces.",
        "environments": ["mountain", "forest", "meadow", "tundra", "coast"],
        "size": 1.5, "width": 0.82, "height": 0.68, "roundness": 0.40, "facets": 20, "jointing": 0.1, "breaks": 2,
        "cracks": 0, "irregularity": 0.5, "chipping": 0.45, "roughness": 0.5, "stone": "granite", "lichen": 0.45,
        "moss": 0.3, "sink": 0.24, "debris": 25,
    },
    "granite": {
        "description": "Blocky granite split along square joints, with stepped faces and open cracks.",
        "environments": ["mountain", "desert", "forest", "coast"],
        "size": 1.8, "width": 0.78, "height": 0.72, "roundness": 0.06, "facets": 11, "jointing": 1.0, "breaks": 7,
        "cracks": 3, "irregularity": 0.2, "chipping": 0.7, "roughness": 0.4, "stone": "granite", "lichen": 0.4,
        "moss": 0.2, "sink": 0.22, "debris": 40,
    },
    "sandstone": {
        "description": "Layered sandstone block with level beds worn into ledges.",
        "environments": ["desert", "mountain", "coast"],
        "size": 2.0, "width": 0.80, "height": 0.55, "roundness": 0.18, "facets": 9, "jointing": 1.0, "breaks": 6,
        "cracks": 1, "irregularity": 0.45, "chipping": 0.45, "roughness": 0.35, "strata": 0.6,
        "bed_thickness": 0.26, "bed_tilt": 5.0, "stone": "sandstone", "grain_size": 0.002,
        "lichen": 0.15, "moss": 0.05, "debris": 40,
    },
    "slate": {
        "description": "Sharp dark slab standing on edge, split into thin upright leaves.",
        "environments": ["mountain"],
        "size": 1.4, "width": 0.42, "height": 0.95, "roundness": 0.03, "facets": 9, "jointing": 0.85, "breaks": 9,
        "cracks": 2, "irregularity": 0.25, "chipping": 0.6, "roughness": 0.3, "strata": 0.35,
        "bed_thickness": 0.12, "bed_tilt": 78.0, "stone": "slate", "grain_size": 0.0015, "speckle": 0.3,
        "veins": 0.4, "lichen": 0.35, "moss": 0.15, "sink": 0.25, "debris": 40,
    },
    "pebble": {
        "description": "Small smooth stone rounded by water. Use it in scatters.",
        "environments": ["coast", "mountain"],
        "size": 0.08, "width": 0.75, "height": 0.45, "roundness": 0.85, "facets": 15, "jointing": 0.0, "breaks": 0,
        "cracks": 0, "irregularity": 0.05, "chipping": 0.0, "roughness": 0.0, "surface_grain": 0.35,
        "stone": "limestone", "grain_size": 0.001, "weathering": 0.3, "lichen": 0.0, "moss": 0.0,
        "size_min": 0.015, "radius": 2.0, "detail": 40, "sink": 0.2,
    },
    "outcrop": {
        "description": "Bedrock that emerges from the ground as a group of jointed blocks. Its underside lies below the ground.",
        "environments": ["mountain", "meadow", "desert", "tundra"],
        "size": 9.0, "width": 0.60, "height": 0.42, "roundness": 0.10, "facets": 9, "jointing": 1.0, "breaks": 8,
        "cracks": 5, "irregularity": 0.25, "blocks": 7, "chipping": 0.9, "roughness": 0.55, "strata": 0.25,
        "bed_thickness": 0.14, "bed_tilt": 11.0, "stone": "granite", "lichen": 0.5, "moss": 0.35,
        "sink": 0.35, "detail": 180,
    },
}


def resolve(spec: dict) -> RockParams:
    """Parameters from a spec: a preset name plus overrides."""
    values = {k: v for k, v in spec.items() if k not in ("preset", "sampler")}
    name = spec.get("preset", "boulder")
    if name not in PRESETS:
        raise ValueError(f"Unknown rock preset {name!r}. Known: {sorted(PRESETS)}")
    merged = environments.values(PRESETS[name])
    merged.update(values)
    return RockParams.from_dict(merged)


# --------------------------------------------------------------------------------------- age

# What a rock looks like on the day it breaks, and the part of its age over which each trait moves from
# there to its final value. Edges go first and fast; growth needs a roughened, stained face to hold on to.
FRESH = {
    "roundness": (0.0, 0.0, 1.0, 0.8),
    "roughness": (0.12, 0.0, 0.9, 1.0),
    "weathering": (0.0, 0.05, 0.75, 1.0),
    "lichen": (0.0, 0.20, 1.0, 1.0),
    "moss": (0.0, 0.35, 1.0, 0.85),
}


def aged(p: RockParams) -> RockParams:
    """The parameters of a rock at its ``age``: between freshly broken and the values asked for."""
    if p.age is None:
        return p
    values = {}
    for name, (fresh, start, stop, power) in FRESH.items():
        t = min(max((p.age - start) / (stop - start), 0.0), 1.0) ** power
        final = getattr(p, name)
        values[name] = min(fresh, final) + (final - min(fresh, final)) * t
    return replace(p, **values)


# ----------------------------------------------------------------------------------- scatter

def scatter_points(p: RockParams, seed: int, sampler=None) -> dict[str, np.ndarray]:
    """Places, sizes and turns for a scatter, in numpy.

    Sizes follow a power law between ``size_min`` and ``size``, as broken rock does. Large rocks
    are placed first and keep a distance from each other; small ones fill in around them.
    """
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 8801])
    n = p.count
    lo, hi = min(p.size_min, p.size), p.size
    k = p.size_falloff
    u = (np.arange(n) + rng.random(n)) / n
    sizes = np.sort((lo ** -k + u * (hi ** -k - lo ** -k)) ** (-1.0 / k))[::-1]
    sizes[0] = hi
    # Small rocks gather around the large ones they broke from.
    leaders = max(1, int(round(3 + 0.02 * n)))

    places = np.zeros((0, 2))
    kept_sizes = np.zeros(0)
    rest = np.array_split(sizes[leaders:], max(1, int(np.ceil(n / 400))))
    for size_block in [sizes[:leaders], *rest]:
        todo = size_block
        for _ in range(12):
            m = len(todo)
            if m == 0:
                break
            r = p.radius * np.sqrt(rng.random(m))
            a = rng.uniform(0.0, 2.0 * np.pi, m)
            xy = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
            if len(places):
                grouped = rng.random(m) < p.clustering
                g = rng.integers(0, min(leaders, len(places)), m)
                away = 0.5 * kept_sizes[g] + rng.exponential(0.9, m) * kept_sizes[g]
                b = rng.uniform(0.0, 2.0 * np.pi, m)
                near_leader = places[g] + np.stack([away * np.cos(b), away * np.sin(b)], axis=1)
                xy[grouped] = near_leader[grouped]
            dist = np.hypot(xy[:, 0], xy[:, 1])
            ok = (dist < p.radius * 1.15) & (dist > p.clearing + 0.5 * todo)
            if sampler is not None:
                gx, gy = xy[:, 0] + p.x, xy[:, 1] + p.y
                ok &= sampler.slope_at(gx, gy) < p.max_slope
            ok &= _clear_of(xy, todo, places, kept_sizes)
            places = np.concatenate([places, xy[ok]])
            kept_sizes = np.concatenate([kept_sizes, todo[ok]])
            todo = todo[~ok]
    m = len(places)
    return {"x": places[:, 0] + p.x, "y": places[:, 1] + p.y, "size": kept_sizes,
            "turn": rng.uniform(0.0, 2.0 * np.pi, m), "lean": rng.normal(0.0, np.radians(9.0), (m, 2)),
            "variant": rng.integers(0, p.variants, m), "sink": np.clip(rng.normal(1.0, 0.35, m), 0.3, 1.9)}


def _clear_of(xy: np.ndarray, sizes: np.ndarray, places: np.ndarray, placed_sizes: np.ndarray) -> np.ndarray:
    """True for new rocks that do not overlap placed ones, nor earlier new ones."""
    ok = np.ones(len(xy), bool)
    if len(places):
        gap = np.linalg.norm(xy[:, None] - places[None], axis=2)
        ok &= (gap > 0.42 * (sizes[:, None] + placed_sizes[None])).all(axis=1)
    gap = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    clash = gap < 0.42 * (sizes[:, None] + sizes[None])
    ok &= ~np.tril(clash, -1).any(axis=1)
    return ok


# ----------------------------------------------------------------------------------- Blender

def _mesh_object(rock: RockMesh, name: str, material, growth: np.ndarray | None = None):
    import bpy
    from .rock_material import BED, CAVITY, EDGE, GROWTH

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(rock.points))
    mesh.vertices.foreach_set("co", rock.points.ravel())
    mesh.loops.add(rock.quads.size)
    mesh.loops.foreach_set("vertex_index", rock.quads.ravel())
    mesh.polygons.add(len(rock.quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, rock.quads.size, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    layers = [(CAVITY, rock.cavity), (EDGE, rock.edge), (BED, rock.bed)] + ([(GROWTH, growth)] if growth is not None else [])
    for attribute, values in layers:
        mesh.attributes.new(attribute, "FLOAT", "POINT").data.foreach_set("value", values)
    mesh.materials.append(material)
    return bpy.data.objects.new(name, mesh)


def _ground(sampler, x, y) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    if sampler is None:
        return np.zeros(len(x)), np.tile([0.0, 0.0, 1.0], (len(x), 1))
    return sampler.height_at(x, y), sampler.normal_at(x, y)


def _place(obj, x: float, y: float, z: float, normal: np.ndarray, turn: float, lean=(0.0, 0.0), scale: float = 1.0,
           follow: float = 0.6) -> None:
    """Stand a rock on the ground, tipped partly toward the ground's own slope."""
    from mathutils import Euler, Matrix, Vector

    up = Vector((0.0, 0.0, 1.0)).lerp(Vector(normal), follow).normalized()
    tip = Vector((0.0, 0.0, 1.0)).rotation_difference(up).to_matrix()
    rotation = tip @ Euler((lean[0], lean[1], 0.0)).to_matrix() @ Matrix.Rotation(turn, 3, "Z")
    obj.matrix_world = Matrix.LocRotScale(Vector((x, y, z)), rotation, Vector((scale,) * 3))


def build(spec: dict, seed: int = 0, collection=None) -> dict:
    """Make one rock or a scatter in the current scene.

    ``spec`` is ``{"preset": name, ...overrides}``, and may hold ``"sampler"``, the sampler that
    terrain.build returned, so that rocks stand on that ground.
    """
    import bpy
    from .rock_material import rock_material

    start = time.perf_counter()
    p = resolve(spec)
    notes = list(p.notes)
    p = aged(p)
    sampler = spec.get("sampler")
    target = collection or bpy.context.scene.collection
    if p.count > 1 and p.greenery > 0.0:
        notes.append("greenery grows on a single rock; it is left out of a scatter")
        p = replace(p, greenery=0.0)
    material = rock_material(p, f"rock_{p.stone}")
    if p.count <= 1:
        objects, report = _build_single(p, seed, sampler, target, material)
    else:
        objects, report = _build_scatter(p, seed, sampler, target, material)
    report["seconds"] = round(time.perf_counter() - start, 2)
    report["seed"] = seed
    report["notes"] = notes + report.get("notes", [])
    return {"objects": objects, "report": report}


def _build_single(p: RockParams, seed: int, sampler, target, material) -> tuple[list, dict]:
    from mathutils import Vector

    rock = make_rock(p, seed)
    cover = greenery.grow(rock, p, seed) if p.greenery > 0.0 else None
    obj = _mesh_object(rock, "rock", material, cover.growth if cover else None)
    target.objects.link(obj)
    z, normal = _ground(sampler, p.x, p.y)
    _place(obj, p.x, p.y, float(z[0]) + p.lift, normal[0], -np.radians(p.turn))
    span = np.ptp(rock.points, axis=0)
    report = {"rocks": 1, "size_m": [round(float(s), 3) for s in span],
              "height_above_ground_m": round(float(rock.points[:, 2].max()), 3),
              "vertices": len(rock.points), "triangles": 2 * len(rock.quads)}
    objects = [obj]
    if rock.middle is not None:
        # for what is to go around the rock: clouds, a camera
        report["ball"] = {"middle": [round(float(v), 4) for v in obj.matrix_world @ Vector(rock.middle)], "radius_m": round(rock.ball, 4)}
    if cover:
        plants, facts = greenery.build(rock, cover, p, seed, obj, target)
        objects += plants
        report["greenery"] = facts
    if p.debris > 0:
        pieces = replace(p, count=p.debris, size=0.16 * p.size, size_min=0.012 * p.size, size_falloff=1.6, sink=0.3,
                         blocks=1, clearing=0.0, debris=0, detail=max(50, p.detail // 2), roundness=0.6 * p.roundness, wear=0.0, greenery=0.0)
        points = _debris_points(pieces, rock, p, seed)
        more, facts = _place_instances(pieces, points, seed + 1, sampler, target, material)
        objects += more
        report["debris"] = facts["rocks"]
        report["triangles"] += facts["triangles_drawn"]
    return objects, report


def _debris_points(pieces: RockParams, rock: RockMesh, p: RockParams, seed: int) -> dict[str, np.ndarray]:
    """Places for loose pieces around the outline a rock makes at ground level."""
    points = scatter_points(replace(pieces, radius=100.0 * p.size, clustering=0.0), seed)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 9907])
    near = rock.points[np.abs(rock.points[:, 2]) < 0.06 * np.ptp(rock.points[:, 2])]
    bearing = np.arctan2(near[:, 1], near[:, 0])
    n = len(points["size"])
    # Pieces lie mostly on two or three sides, where the rock sheds them.
    sides = rng.uniform(-np.pi, np.pi, 3)
    beside = sides[rng.integers(0, 3, n)] + rng.normal(0.0, 0.45, n)
    angle = np.where(rng.random(n) < 0.7, beside, rng.uniform(-np.pi, np.pi, n))
    bins = np.linspace(-np.pi, np.pi, 37)
    outline = np.array([np.hypot(*near[(bearing >= a) & (bearing < b), :2].T).max(initial=0.3 * p.size)
                        for a, b in zip(bins, bins[1:])])
    wrapped = (angle + np.pi) % (2.0 * np.pi) - np.pi
    distance = outline[np.clip(np.digitize(wrapped, bins) - 1, 0, 35)] + 0.35 * points["size"]
    distance = distance + rng.exponential(0.16 * p.size, n)
    turned = angle - np.radians(p.turn)
    points["x"], points["y"] = p.x + distance * np.cos(turned), p.y + distance * np.sin(turned)
    return points


def _build_scatter(p: RockParams, seed: int, sampler, target, material) -> tuple[list, dict]:
    return _place_instances(p, scatter_points(p, seed, sampler), seed, sampler, target, material)


def _place_instances(p: RockParams, points: dict[str, np.ndarray], seed: int, sampler, target,
                     material) -> tuple[list, dict]:
    """One object per rock, all sharing the meshes of a few generated shapes."""
    import bpy

    # Shapes for the few large rocks carry full detail; the many small ones use light copies.
    shapes: dict[tuple[int, bool], object] = {}
    vertices = 0
    triangles = 0
    z, normals = _ground(sampler, points["x"], points["y"])
    objects = []
    large = points["size"] > 0.35 * p.size
    for i in range(len(points["x"])):
        key = (int(points["variant"][i]), bool(large[i]))
        if key not in shapes:
            detail = p.detail if key[1] else max(28, int(p.detail * 0.4))
            rock = make_rock(p, seed * 131 + key[0], detail=detail)
            shapes[key] = _mesh_object(rock, f"rock_shape_{key[0]}_{'full' if key[1] else 'light'}", material).data
            vertices += len(rock.points)
        mesh = shapes[key]
        obj = bpy.data.objects.new("rock", mesh)
        target.objects.link(obj)
        scale = float(points["size"][i] / p.size)
        depth = (points["sink"][i] - 1.0) * p.sink * p.height * points["size"][i]
        _place(obj, float(points["x"][i]), float(points["y"][i]), float(z[i] - depth), normals[i],
               float(points["turn"][i]), points["lean"][i], scale)
        objects.append(obj)
        triangles += 2 * len(mesh.polygons)
    sizes = points["size"]
    notes = []
    if len(sizes) < p.count:
        notes.append(f"Only {len(sizes)} of {p.count} rocks found room. Raise radius, or lower size or clearing.")
    report = {"rocks": len(sizes), "shapes": len(shapes), "size_min_m": round(float(sizes.min()), 3),
              "size_median_m": round(float(np.median(sizes)), 3), "size_max_m": round(float(sizes.max()), 3),
              "vertices": vertices, "triangles_drawn": triangles, "notes": notes}
    return objects, report
