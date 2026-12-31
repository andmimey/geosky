"""A grown climber as Blender objects: one mesh of stems, one of leaf stalks, and instances of a few small models for the
leaves, the flowers and what holds the stems on.

A wall under ivy has tens of thousands of leaves and still weighs little, because each is a point that refers to one of twenty
leaf meshes. ``simplify`` in the climber's parameters leaves out leaves that a far camera cannot tell apart, and
``detail`` in its foliage says how fine the models are and whether stalks, rootlets and pads are made.
"""

from __future__ import annotations

import bpy
import numpy as np

from ..trees import bark
from ..trees.build import hidden_collection, mesh_object, twig_instancer
from ..trees.foliage import FoliageParams, _to_mesh
from ..trees.leaf_shading import Graph, _principled, hex_rgb, leaf_material, part_material, petal_material
from ..trees.mesh import TwigPoints
from . import mesh, models
from .models import LEAF, PART, PETAL, WING
from .moment import at
from .species import get


def build(plant, age: float, season: float = 0.54, foliage: dict | None = None, bark_spec: dict | None = None, collection=None, name: str = "climber") -> dict:
    """Make the objects of a plant (from :func:`geosky.climbers.grow`) at an age in years and a time of the year.

    Returns ``objects``, ``moment`` (see moment.py) and ``stats``.
    """
    species = get(plant.species)
    p = FoliageParams.from_dict({**species["foliage"], **(foliage or {})})
    now = at(plant, age, season)
    seed, detail = plant.seed, p.detail
    objects = []
    stems = mesh_object(f"{name}_stems", mesh.stems(now, plant.params.fuse, detail, seed), collection)
    stems.data.materials.append(bark.make_material({**species["bark"], **(bark_spec or {})}, seed))
    objects.append(stems)
    if len(now.leaves.size):
        if detail != "low":
            stalks = mesh_object(f"{name}_stalks", mesh.stalks(now, p.stalk_width, detail), collection)
            stalks.data.materials.append(stalk_material(f"{name}_stalk", p))
            objects.append(stalks)
        objects.append(_leaves(plant, now, p, species.get("plain"), collection, name))
    if len(now.flowers.size):
        objects.append(_flowers(plant, now, p, collection, name))
    if len(now.holdfasts.size) and detail != "low":
        objects.append(_holdfasts(plant, now, detail, collection, name))
    for obj in objects:
        obj["geosky_kind"] = "climber"
    tip = now.stems.pos[:, 2].max() - now.stems.pos[:, 2].min()
    stats = {"species": plant.species, "age": now.age, "height_m": round(float(tip), 2), "leaves": len(now.leaves.size), "flower_clusters": len(now.flowers.size),
             "stem_m": round(float(np.linalg.norm(now.stems.pos - now.stems.pos[np.maximum(now.stems.parent, 0)], axis=1).sum()), 1),
             "thickest_stem_cm": round(float(now.stems.radius.max()) * 200.0, 1), "triangles": 2 * len(stems.data.polygons)}
    return {"objects": objects, "moment": now, "stats": stats}


def _place(points: TwigPoints, which: np.ndarray, sources: list, collection, name: str, seed: int, more: dict | None = None):
    """Instances of the meshes ``sources``, one at each point, ``which`` saying which."""
    coll = hidden_collection(f"{name}_models")
    for obj in list(coll.objects):
        bpy.data.objects.remove(obj)
    for k, data in enumerate(sources):
        obj = bpy.data.objects.new(f"{name}_{k:04d}", data)       # instances count through the names in order
        coll.objects.link(obj)
    obj = twig_instancer(name, points, np.ones(len(points), bool), coll, collection, seed)
    obj.data.attributes["gs_variant"].data.foreach_set("value", which.astype(np.int32))
    for key, values in (more or {}).items():
        attr = obj.data.attributes.new(key, "FLOAT", "POINT")
        attr.data.foreach_set("value", values.astype(np.float32))
    return obj


def _points(position, forward, up, scale, light, rand) -> TwigPoints:
    n = len(scale)
    return TwigPoints(position, forward, up, scale, np.zeros(n, np.int64), light, rand, np.ones(n), np.zeros(n, np.int64))


def _leaves(plant, now, p: FoliageParams, plain: dict | None, collection, name: str):
    leaf, count = now.leaves, p.variants
    sets = models.leaf_models(p, plain, count, plant.seed)
    materials = {LEAF: leaf_material(f"{name}_leaf", p, hex_rgb(p.leaf_color), None), PART: part_material(f"{name}_part")}
    sources = [_to_mesh(f"{name}_leaf_{i}_{k}", m.arrays(), materials) for i, same in enumerate(sets) for k, m in enumerate(same)]
    pick = np.minimum((leaf.rand * 7919.0 % 1.0 * count).astype(np.int64), count - 1)
    if plain:
        steps = np.asarray(models.RIPENESS)
        # leaves between two steps go to one or the other by their number
        ripe = np.clip(leaf.plain * (len(steps) - 1) + (leaf.rand * 104729.0 % 1.0) - 0.5, 0, len(steps) - 1)
        pick = pick + np.rint(ripe).astype(np.int64) * count
    points = _points(leaf.base, leaf.tip, leaf.face, leaf.size, leaf.light, leaf.rand)
    return _place(points, pick, sources, collection, f"{name}_leaves", plant.seed, {"gs_turned": leaf.turned, "gs_young": leaf.young})


def _flowers(plant, now, p: FoliageParams, collection, name: str):
    f, variants = now.flowers, 3
    materials = {PART: part_material(f"{name}_flower_part"), PETAL: petal_material(f"{name}_petal", p), WING: petal_material(f"{name}_wing", _deeper(p))}
    step = np.clip(np.rint(f.stage * (models.STAGES - 1)), 0, models.STAGES - 1).astype(np.int64)
    used, which = np.unique(step, return_inverse=True)
    sources = [_to_mesh(f"{name}_raceme_{s}_{v}", models.raceme(p, plant.params.flower_length, s / (models.STAGES - 1), plant.seed, v).arrays(), materials)
               for s in used for v in range(variants)]
    rand = (f.key * 0.6180339) % 1.0
    turn = 2.0 * np.pi * ((f.key * 0.7548777) % 1.0)
    side = np.stack([np.cos(turn), np.sin(turn), np.zeros(len(turn))], axis=1)
    side = side - (side * f.way).sum(axis=1, keepdims=True) * f.way
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    return _place(_points(f.base, f.way, side, f.size, f.light, rand), which * variants + f.key % variants, sources, collection, f"{name}_flowers", plant.seed)


def _deeper(p: FoliageParams) -> FoliageParams:
    """The petals of wings and keel are darker than the standard."""
    from dataclasses import replace

    def dark(text: str, by: tuple) -> str:
        return "#" + "".join(f"{int(int(text[i:i + 2], 16) * k):02x}" for i, k in zip((1, 3, 5), by))

    return replace(p, petal_color=dark(p.petal_color, (0.72, 0.60, 0.86)), petal_base_color=dark(p.petal_color, (0.95, 0.90, 1.0)))


def _holdfasts(plant, now, detail: str, collection, name: str):
    h, variants = now.holdfasts, 6
    make = models.pads if plant.params.holdfast == "pads" else models.rootlets
    materials = {PART: part_material(f"{name}_hold")}
    sources = [_to_mesh(f"{name}_hold_{v}", make(detail, plant.seed, v).arrays(), materials) for v in range(variants)]
    # a pad's tendril leaves on the side away from the leaf; turning the model half way round puts it there
    forward = h.heading * h.side[:, None]
    rand = (h.key * 0.6180339) % 1.0
    # the model is drawn for a thin stem: a thick one carries it at its foot on either side
    return _place(_points(h.base, forward, h.normal, h.size, h.light, rand), h.key % variants, sources, collection, f"{name}_hold", plant.seed)


def stalk_material(name: str, p: FoliageParams):
    """Leaf stalks: the color of the leaf where they meet it, reddish or brown toward the stem."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    g = Graph(mat.node_tree)
    out = g.node("ShaderNodeOutputMaterial")
    rand, along = g.attribute("gs_rand").outputs["Factor"], g.attribute("gs_along").outputs["Factor"]
    green = hex_rgb(p.leaf_color)
    color = g.mix(g.mul(g.smooth(along, 0.2, 1.1), 0.7), hex_rgb(p.stalk_color), tuple(min(1.0, 1.7 * c) for c in green))
    if p.autumn_colors and not p.evergreen:
        color = g.mix(g.mul(g.attribute("gs_turned").outputs["Factor"], 0.7), color, hex_rgb(p.autumn_colors[-1]))
    color = g.scale_color(color, g.add(0.75, g.mul(rand, 0.5)))
    g.set(out.inputs["Surface"], _principled(g, color, 0.5, 0.35))
    return mat


# ----------------------------------------------------------------------------- wall
def wall_object(wall, face: str = "brick", seed: int = 0, collection=None, name: str = "wall"):
    """A :class:`~geosky.climbers.support.Wall` as an object. ``face``: brick or plaster."""
    corners, faces = wall.mesh()
    data = bpy.data.meshes.new(name)
    data.from_pydata(corners.tolist(), [], faces)
    data.update()
    own = (corners - wall.origin) @ wall.frame.T                    # to the right, out and up, in meters
    uv = data.uv_layers.new(name="wall")
    for poly in data.polygons:
        across = abs(np.array(poly.normal) @ wall.right) > 0.7
        flat = abs(poly.normal[2]) > 0.7
        for k in poly.loop_indices:
            x, y, z = own[data.loops[k].vertex_index]
            uv.data[k].uv = (y if across else x, y if flat else z)
    data.materials.append(_masonry(f"{name}_{face}", face, seed))
    obj = bpy.data.objects.new(name, data)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj["geosky_kind"] = "wall"
    return obj


def _masonry(name: str, face: str, seed: int):
    """Red brick in lime mortar, or old plaster. Both are computed, in meters."""
    if face not in ("brick", "plaster"):
        raise ValueError(f"wall face {face!r} is not known; use brick or plaster")
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    g = Graph(mat.node_tree)
    out = g.node("ShaderNodeOutputMaterial")
    uv = g.node("ShaderNodeUVMap", uv_map="wall").outputs[0]

    def noise(scale: float, detail: float = 4.0, shift: float = 0.0):
        n = g.node("ShaderNodeTexNoise", noise_dimensions="4D")
        g.set(n.inputs["Vector"], uv)
        g.set(n.inputs["W"], 3.1 * (seed % 1000) + shift)
        g.set(n.inputs["Scale"], scale)
        g.set(n.inputs["Detail"], detail)
        return n.outputs[0]

    wide, fine = noise(0.9, 5.0), noise(45.0, 6.0, 7.0)
    if face == "plaster":
        color = g.mix(g.smooth(wide, 0.35, 0.7), hex_rgb("#c9bda3"), hex_rgb("#b3a488"))
        color = g.scale_color(color, g.add(0.82, g.mul(fine, 0.36)))
        height = g.add(g.mul(noise(9.0, 5.0, 3.0), 1.0), g.mul(fine, 0.4))
        far, rough = 0.004, 0.92
    else:
        # the lines are not quite straight
        bend = g.node("ShaderNodeVectorMath", operation="ADD")
        wave = g.node("ShaderNodeCombineXYZ")
        g.set(wave.inputs[0], g.mul(g.sub(noise(5.0, 2.0, 11.0), 0.5), 0.012))
        g.set(wave.inputs[1], g.mul(g.sub(noise(4.0, 2.0, 17.0), 0.5), 0.010))
        g.set(bend.inputs[0], uv)
        g.set(bend.inputs[1], wave.outputs[0])
        brick = g.node("ShaderNodeTexBrick")
        g.set(brick.inputs["Vector"], bend.outputs[0])
        for key, value in (("Scale", 1.0), ("Mortar Size", 0.0055), ("Mortar Smooth", 0.35), ("Bias", 0.0), ("Brick Width", 0.225), ("Row Height", 0.075)):
            g.set(brick.inputs[key], value)
        g.set(brick.inputs["Color1"], (0.0, 0.0, 0.0))
        g.set(brick.inputs["Color2"], (1.0, 1.0, 1.0))
        g.set(brick.inputs["Mortar"], (0.5, 0.5, 0.5))
        one, joint = g.node("ShaderNodeSeparateColor"), brick.outputs["Fac"]
        g.set(one.inputs[0], brick.outputs["Color"])
        tone = one.outputs[0]
        clay = g.ramp(tone, [hex_rgb(c) for c in ("#6a4c40", "#8a6352", "#7a5748", "#96755f", "#846152")])
        clay = g.scale_color(clay, g.add(0.62, g.add(g.mul(fine, 0.45), g.mul(noise(14.0, 4.0, 23.0), 0.32))))
        lime = g.scale_color(hex_rgb("#a59a85"), g.add(0.7, g.mul(fine, 0.6)))
        color = g.mix(joint, clay, lime)
        color = g.mix(g.smooth(wide, 0.52, 0.78, 0.0, 0.35), color, hex_rgb("#5c5a4a"))       # weathering in wide patches
        height = g.add(g.mul(g.sub(1.0, joint), 1.0), g.mul(fine, 0.35))
        far, rough = 0.005, 0.9
    bump = g.node("ShaderNodeBump")
    g.set(bump.inputs["Strength"], 0.8)
    g.set(bump.inputs["Distance"], far)
    g.set(bump.inputs["Height"], height)
    g.set(out.inputs["Surface"], _principled(g, color, rough, 0.25, bump.outputs[0]))
    return mat
