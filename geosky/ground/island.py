"""A floating island: a piece of meadow with the ground it stands on, torn out of the earth and hung in the air.

``build(spec, seed)`` makes the top, a round of turf that carries grass and trees, and the keel under
it: dark topsoil, paler subsoil with stones and torn roots in it, and broken bedrock that runs out in
one deep point and several lesser ones. The middle of the top is at z = 0::

    land = island.build({"radius": 6.5, "depth": 8.5}, seed=3)
    grass.build({"preset": "meadow", "on": land["top"], "ground_material": "replace"})
    z = land["sampler"].height_at(x, y)          # where a tree or a rock stands

The top is an ordinary mesh object, so grass is sown on it by name and thins out where the turf rolls
over the edge. The sampler answers like the one of the terrain module, and ``land["plan"]`` knows the
outline: ``plan.across(x, y)`` is below 1 on the turf and above 1 beyond its edge.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from ..paramset import P, ParamSet
from . import island_shape as shape
from .rocks import STONE_TYPES, RockParams


@dataclass
class IslandParams(ParamSet):
    # ------------------------------------------------------------------- form
    radius: float = P(6.5, 1.0, 40.0, "Mean radius of the turf in meters. Make it a little wider than the crown of the tree that stands on it, or the tree looks potted.", "form")
    depth: float = P(8.5, 0.5, 60.0, "Meters from the turf down to the deepest point of the keel. About the radius looks settled; twice the radius a floating splinter; half of it a slab.", "form")
    outline: float = P(0.12, 0.0, 0.5, "How far the edge of the turf leaves a circle, as a share of the radius. 0 is round as a plate, 0.12 natural, 0.3 has bays and headlands.", "form")
    mound: float = P(0.35, -1.0, 6.0, "Meters the middle stands above the edge. A little lets the eye see the ground from a low camera.", "form")
    relief: float = P(0.22, 0.0, 3.0, "Height in meters of the bumps in the turf.", "form")
    taper: float = P(0.5, 0.0, 1.0, "Form of the keel from the side. 0 keeps broad shoulders and ends blunt; 1 draws in at once and runs out in a thin spike.", "form")
    spurs: int = P(4, 0, 12, "Lesser points that hang beside the main one. 0 gives a single cone, which looks made; 3 to 6 looks broken off.", "form")
    raggedness: float = P(0.6, 0.0, 1.0, "How unevenly the ground came away: wandering edges, blocks missing from corners, gullies in the soil. 0.2 is calm, 1 is shattered.", "form")

    # ------------------------------------------------------------------- soil
    soil_depth: float = P(1.6, 0.1, 10.0, "Mean thickness in meters of the soil over the rock.", "soil")
    topsoil: float = P(0.8, 0.0, 3.0, "Thickness in meters of the dark band under the turf.", "soil")
    overhang: float = P(0.35, 0.0, 1.5, "Meters by which the turf reaches out over the soil that crumbled away below it.", "soil")
    topsoil_color: list = P([0.034, 0.022, 0.014], doc="Dark upper soil as linear RGB.", group="soil")
    subsoil_color: list = P([0.172, 0.114, 0.066], doc="Paler soil below it as linear RGB. Loam [0.17, 0.11, 0.065], chalky [0.36, 0.30, 0.21], red clay [0.25, 0.10, 0.05].", group="soil")
    stones: int = P(300, 0, 3000, "Loose stones that stick out of the soil.", "soil")
    stone_size: float = P(0.55, 0.02, 4.0, "Longest side in meters of the largest of them; most are far smaller.", "soil")
    roots: int = P(80, 0, 1000, "Thick torn roots that hang out of the soil, each with its own side roots. 0 for bare ground, 40 under one tree, 120 under a thicket.", "soil")
    root_length: float = P(1.5, 0.05, 10.0, "Length in meters of the longer ones.", "soil")
    fringe: float = P(45.0, 0.0, 400.0, "Hair roots per meter of edge, hanging from the underside of the turf.", "soil")

    # ------------------------------------------------------------------- rock
    rock_show: float = P(0.5, 0.0, 1.0, "How high the bedrock stands up into the soil. 0 keeps it below, 1 lets it come through almost to the turf.", "rock")
    block_size: float = P(1.1, 0.1, 10.0, "Size in meters of the blocks the rock breaks into. About a sixth of the radius reads well; smaller looks like rubble, larger like one boulder.", "rock")
    bed_tilt: float = P(14.0, 0.0, 90.0, "Tilt of the beds and joints in degrees. All blocks share it, which is what makes the keel look like bedrock and not like a heap.", "rock")
    roughness: float = P(1.0, 0.0, 3.0, "Depth of the scars and ledges on the faces of the blocks.", "rock")
    stone: str = P("limestone", doc="Kind of stone (see the rocks module).", group="rock", choices=STONE_TYPES)
    weathering: float = P(0.45, 0.0, 1.0, "Stains and streaks on the rock.", "rock")
    lichen: float = P(0.0, 0.0, 1.0, "Lichen on the rock. A fresh break has none.", "rock")

    # ------------------------------------------------------------------- mesh
    detail: float = P(0.045, 0.01, 0.5, "Size in meters of the mesh cells of the keel. Two pixels in the finished picture is enough. Halving it takes about four times as long.", "mesh")


PRESETS: dict[str, dict] = {
    "meadow": {"description": "A round of meadow on brown loam over pale limestone, thirteen meters across."},
    "crag": {"description": "Thin turf on a deep, dark, jagged crag.", "soil_depth": 0.6, "topsoil": 0.25, "rock_show": 0.85, "taper": 0.65,
             "raggedness": 0.9, "depth": 10.0, "stone": "granite", "roots": 20},
    "clod": {"description": "Mostly earth: a round, soft clod with a few stones in it.", "soil_depth": 3.0, "topsoil": 0.7, "rock_show": 0.1, "depth": 5.0,
             "spurs": 2, "raggedness": 0.35, "block_size": 0.8, "stones": 260, "roots": 90},
}


def resolve(spec: dict) -> IslandParams:
    """Parameters from a spec: a preset name plus overrides."""
    values = {k: v for k, v in spec.items() if k != "preset"}
    name = spec.get("preset", "meadow")
    if name not in PRESETS:
        raise ValueError(f"Unknown island preset {name!r}. Known: {sorted(PRESETS)}")
    return IslandParams.from_dict({**{k: v for k, v in PRESETS[name].items() if k != "description"}, **values})


class Sampler:
    """Height and slope of the turf at any point, for things that stand on it."""

    def __init__(self, plan: shape.Plan):
        self.plan, self.water_level, self.layers = plan, None, []

    def height_at(self, x, y) -> np.ndarray:
        """Ground height in meters."""
        return self.plan.height(np.asarray(x, np.float64), np.asarray(y, np.float64))

    def normal_at(self, x, y) -> np.ndarray:
        """Unit normal of the ground, last axis x, y, z."""
        x, y, d = np.asarray(x, np.float64), np.asarray(y, np.float64), 0.05
        gx = (self.height_at(x + d, y) - self.height_at(x - d, y)) / (2.0 * d)
        gy = (self.height_at(x, y + d) - self.height_at(x, y - d)) / (2.0 * d)
        n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def slope_at(self, x, y) -> np.ndarray:
        """Steepness in degrees."""
        return np.degrees(np.arccos(np.clip(self.normal_at(x, y)[..., 2], -1.0, 1.0)))

    def on_turf(self, x, y) -> np.ndarray:
        """True for points on the island, false beyond its edge."""
        return self.plan.across(np.asarray(x, np.float64), np.asarray(y, np.float64)) < 1.0


def build(spec: dict | None = None, seed: int = 0, collection=None) -> dict:
    """Make the island in the current scene.

    Returns ``objects``, a ``report``, the name of the ``top`` for the grass module, the ``sampler``
    and the ``plan`` (outline and depth). The top has no material yet, so grass.build dresses it.
    """
    import bpy

    started = time.perf_counter()
    p = resolve(spec or {})
    plan = shape.Plan(p, seed)
    target = collection or bpy.context.scene.collection

    def show(name, points, quads, material, **attributes):
        obj = bpy.data.objects.new(name, _mesh(name, points, quads, attributes))
        if material is not None:
            obj.data.materials.append(material)
        target.objects.link(obj)
        return obj

    rock_field = shape.RockField(plan)
    axis = rock_field.frame[2]
    rock = shape.extract(rock_field, p.detail, plan, axis, largest=True)
    soil = shape.extract(shape.SoilField(plan), p.detail, plan, axis, largest=True)
    # the rock shader takes what lies below an object's origin for soiled, so the origin goes under the tip
    foot = np.array([0.0, 0.0, float(rock.points[:, 2].min()) - 1.0])
    stone = RockParams.from_dict({"stone": p.stone, "size": 1.2, "grain_size": 0.004, "speckle": 0.5, "weathering": p.weathering, "lichen": p.lichen,
                                  "moss": 0.0, "strata": 0.4, "bed_thickness": 0.5, "veins": 0.15})
    from .rock_material import BED, CAVITY, EDGE, rock_material
    keel = show("island_rock", rock.points - foot, rock.quads, _soiled(rock_material(stone, "island_rock"), p),
                **{CAVITY: rock.cavity, EDGE: rock.edge, BED: rock.bed, "gs_depth": rock.depth})
    keel.location = tuple(foot)
    earth = show("island_soil", soil.points, soil.quads, soil_material("island_soil", p), **{CAVITY: soil.cavity, EDGE: soil.edge, "gs_depth": soil.depth})
    top = show("island_top", *shape.turf(plan, max(p.detail * 1.5, 0.05)), None)
    torn, faces = shape.lip(plan, max(p.detail, 0.03))
    felt = show("island_lip", torn, faces, earth.data.materials[0], **{CAVITY: np.full(len(torn), 0.3), EDGE: np.full(len(torn), 0.2), "gs_depth": np.full(len(torn), 0.1)})
    objects = [top, felt, earth, keel]
    hanging = shape.roots(plan, soil)
    if hanging:
        offset = np.cumsum([0] + [len(v) for v, _ in hanging[:-1]])
        objects.append(show("island_roots", np.concatenate([v for v, _ in hanging]), np.concatenate([q + o for (_, q), o in zip(hanging, offset)]),
                            root_material("island_roots")))
    objects += _loose_stones(p, soil, seed, target)
    points = np.concatenate([rock.points, soil.points])
    report = {"size_m": [round(float(v), 2) for v in np.ptp(points, axis=0)], "tip_z_m": round(float(points[:, 2].min()), 2),
              "vertices": {"rock": len(rock.points), "soil": len(soil.points), "turf": len(top.data.vertices)},
              "stones": p.stones, "seconds": round(time.perf_counter() - started, 1), "seed": seed, "notes": list(p.notes)}
    return {"objects": objects, "report": report, "top": top.name, "sampler": Sampler(plan), "plan": plan}


def _mesh(name: str, points: np.ndarray, quads: np.ndarray, attributes: dict):
    import bpy

    quads = np.ascontiguousarray(quads, np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(points, np.float32).ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    for key, values in attributes.items():
        mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", np.ascontiguousarray(values, np.float32))
    return mesh


def _loose_stones(p: IslandParams, soil: shape.Solid, seed: int, target) -> list:
    """Stones bedded in the sides of the soil, a few shapes turned and scaled."""
    if p.stones <= 0:
        return []
    import bpy
    from mathutils import Euler, Matrix, Vector

    from .rock_material import rock_material
    from .rock_shape import make_rock
    from .rocks import _mesh_object

    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 6521])
    base = RockParams.from_dict({"size": 1.0, "width": 0.78, "height": 0.6, "roundness": 0.30, "facets": 14, "jointing": 0.3, "breaks": 2, "cracks": 0,
                                 "chipping": 0.5, "roughness": 0.4, "stone": p.stone, "weathering": min(1.0, p.weathering + 0.2), "lichen": 0.0, "moss": 0.0, "detail": 46})
    material = rock_material(replace(base, size=0.35, grain_size=0.003), "island_stones")
    shapes = [_mesh_object(make_rock(base, seed * 17 + k), f"island_stone_{k}", material).data for k in range(7)]
    # more of them the deeper the soil goes, none in the topsoil's first hand's breadth
    weight = np.where((soil.normal[:, 2] < 0.5) & (soil.depth > 0.15), 0.12 + _ramp(soil.depth, 0.5 * p.topsoil, 1.2 * p.soil_depth), 0.0)
    if weight.sum() <= 0:
        return []
    pick = rng.choice(len(soil.points), p.stones, p=weight / weight.sum())
    k = 1.4
    small = 0.20
    size = p.stone_size * (small ** -k + rng.random(p.stones) * (1.0 - small ** -k)) ** (-1.0 / k)
    out = []
    for i, s in zip(pick, size):
        at = soil.points[i] - soil.normal[i] * s * rng.uniform(-0.02, 0.22)
        obj = bpy.data.objects.new("island_stone", shapes[int(rng.integers(len(shapes)))])
        obj.matrix_world = Matrix.LocRotScale(Vector(at), Euler(rng.uniform(0.0, 2.0 * np.pi, 3)), Vector((s,) * 3))
        target.objects.link(obj)
        out.append(obj)
    return out


def _ramp(x, lo, hi):
    return shape._step(x, lo, hi)


# ------------------------------------------------------------------------------------- materials

def soil_material(name: str, p: IslandParams):
    """Earth in a fresh cut: a dark band under the turf that runs into paler, stonier ground with a wavy, smeared border."""
    import bpy

    from .rock_material import CAVITY, EDGE
    from .terrain_nodes import Graph

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    where = g.geometry("Position")
    depth, cavity, edge = g.attribute("gs_depth"), g.attribute(CAVITY), g.attribute(EDGE)
    broad = g.noise(where, 1.1, 4.0, 0.6)
    crumbs = g.noise(where, 16.0, 5.0, 0.68)
    grain = g.noise(where, 75.0, 4.0, 0.7)
    dark, pale = tuple(p.topsoil_color), tuple(p.subsoil_color)
    top = g.mix(g.step(crumbs, 0.35, 0.70), tuple(0.55 * c for c in dark), tuple(1.7 * c for c in dark))
    sub = g.mix(g.step(broad, 0.36, 0.62), tuple(0.62 * c for c in pale), pale)
    sub = g.mix(g.step(crumbs, 0.42, 0.72, 0.0, 0.55), sub, tuple(1.45 * c for c in pale))
    # iron stains and gray streaks along the layers
    x, y, z = g.split(where)
    layers = g.noise(g.combine(g.mul(x, 0.35), g.mul(y, 0.35), g.mul(z, 2.6)), 1.7, 4.0, 0.62)
    sub = g.mix(g.step(layers, 0.55, 0.70, 0.0, 0.55), sub, (0.165, 0.082, 0.036))
    sub = g.mix(g.step(layers, 0.44, 0.34, 0.0, 0.40), sub, (0.165, 0.135, 0.100))
    # tongues of dark soil reach down old root channels
    channels = g.noise(g.combine(g.mul(x, 3.2), g.mul(y, 3.2), g.mul(z, 0.7)), 1.0, 3.0, 0.6)
    level = g.add(depth, g.mul(g.sub(broad, 0.5), -0.6 * p.topsoil), g.mul(g.sub(channels, 0.5), -1.3 * p.topsoil), g.mul(g.sub(crumbs, 0.5), 0.18))
    # the first of it is behind the turf, which hangs over the edge
    hidden = 0.30 * p.overhang / 0.35 + 0.05
    color = g.mix(g.step(level, hidden + 0.55 * p.topsoil, hidden + 1.10 * p.topsoil), top, sub)
    # grit and small stones
    lumpy = g.vector("ADD", where, g.vector("SCALE", g.noise(where, 30.0, 2.0, color=True), scale=0.035))
    pebble = g.voronoi(lumpy, 17.0)
    kind, tint, _ = g.split(g.voronoi(lumpy, 17.0, output="Color"))
    # one cell in five holds a stone, each of its own size
    stones = g.step(g.sub(g.mul(g.step(kind, 0.80, 1.0), 0.40), pebble), 0.0, 0.05)
    color = g.mix(stones, color, g.mix(tint, (0.17, 0.145, 0.115), (0.40, 0.37, 0.31)))
    color = g.mix(g.step(grain, 0.60, 0.76, 0.0, 0.35), color, tuple(min(1.0, 1.9 * c) for c in pale))
    # damp in the hollows, dry and dusty where it sticks out
    color = g.scale_color(color, g.step(cavity, 0.15, 0.85, 1.05, 0.40))
    color = g.scale_color(color, g.step(edge, 0.30, 0.85, 1.0, 1.25))
    height = g.add(g.mul(crumbs, 0.045), g.mul(grain, 0.009), g.mul(stones, 0.012))
    g.output(g.principled(Base_Color=color, Roughness=0.96, Specular_IOR_Level=0.12, Normal=g.bump(height, 1.0, 0.8)))
    return mat


def _soiled(mat, p: IslandParams):
    """The rock material ``mat`` with what the ground leaves on it: earth washed down from above that stays on
    ledges and in joints, thick under the soil and gone a few meters below, and a warm stain all over."""
    from .rock_material import CAVITY
    from .terrain_nodes import Graph

    g = Graph.__new__(Graph)            # goes on drawing in the finished node tree
    g.tree = mat.node_tree
    surface = next(n for n in g.tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    clean = surface.inputs["Base Color"].links[0].from_socket
    where, depth, cavity = g.geometry("Position"), g.attribute("gs_depth"), g.attribute(CAVITY)
    _, _, up = g.split(g.geometry("Normal"))
    broad, fine = g.noise(where, 1.4, 4.0, 0.62), g.noise(where, 11.0, 5.0, 0.68)
    x, y, z = g.split(where)
    runs = g.noise(g.combine(g.mul(x, 2.4), g.mul(y, 2.4), g.mul(z, 0.35)), 1.0, 4.0, 0.6)
    near = g.step(g.add(depth, g.mul(g.sub(runs, 0.5), 3.2)), 1.15 * p.soil_depth, 1.15 * p.soil_depth + 2.2, 1.0, 0.0)
    hold = g.add(g.mul(up, 0.45), g.mul(cavity, 0.55), g.mul(near, 0.95), g.mul(g.sub(fine, 0.5), 1.1), g.mul(g.sub(broad, 0.5), 0.8))
    warm = g.vector("MULTIPLY", clean, g.mix(g.step(broad, 0.35, 0.65), (1.10, 0.97, 0.80), (1.02, 0.97, 0.90)))
    earth = g.mix(g.step(fine, 0.35, 0.7), tuple(0.55 * c for c in p.subsoil_color), tuple(1.15 * c for c in p.subsoil_color))
    g.plug(surface.inputs["Base Color"], g.mix(g.step(hold, 0.62, 1.05, 0.0, 0.88), warm, earth))
    return mat


def root_material(name: str):
    """Torn roots: brown skin, paler where it is rubbed."""
    import bpy

    from .terrain_nodes import Graph

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    where = g.geometry("Position")
    tone = g.noise(where, 9.0, 4.0, 0.65)
    fine = g.noise(where, 90.0, 3.0, 0.6)
    color = g.mix(g.step(tone, 0.34, 0.68), (0.062, 0.037, 0.021), (0.205, 0.130, 0.078))
    color = g.scale_color(color, g.step(fine, 0.3, 0.7, 0.75, 1.25))
    g.output(g.principled(Base_Color=color, Roughness=0.85, Specular_IOR_Level=0.25, Normal=g.bump(fine, 0.004, 0.6)))
    return mat


def describe() -> list[dict]:
    """The parameter table."""
    return IslandParams().describe()
