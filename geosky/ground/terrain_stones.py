"""The loose stones of a desert as real stones, near the cameras.

Gravel can be painted, but a stone more than a few pixels wide needs a shape and a shadow. This module lays real ones out where a camera
sees them that large, and tells the ground shader from where on it has to paint them instead. Every place in the world either holds a stone or does
not, whatever the camera does, and a stone grows from nothing where it comes into reach, so a film of a moving camera shows no jumps.
"""

from __future__ import annotations

import numpy as np

from .terrain_covers import classes, stone_node
from .terrain_drawn import DRAWN, draw
from .terrain_noise import hash2
from .terrain_shape import smoothstep

PIXELS = 2.3                # width of a stone in the picture at which paint takes over
MOST_CELLS = 1500           # places looked at along each side of the area around a camera
SHAPES = 9
SHAPE = {"width": 0.76, "height": 0.52, "roundness": 0.16, "facets": 10, "jointing": 0.45, "breaks": 3, "cracks": 0, "irregularity": 0.35,
         "chipping": 0.55, "roughness": 0.30, "sink": 0.25}


def reach_of(size: float, scale: float, pixels: float) -> float:
    """Meters from a camera up to which stones of one class are real. ``pixels`` are what a meter covers one meter away."""
    return min(0.75 * size * pixels / PIXELS, 0.5 * MOST_CELLS / scale)


def lay(p, sampler, views, seed: int, keep_out=()) -> list[dict]:
    """Places, sizes and turns of the real stones, one dict of arrays for each class of :func:`~geosky.ground.terrain_covers.classes`.

    ``views`` are the cameras (:class:`geosky.people.cast.View`), ``keep_out`` holds ``(x, y, radius)`` of what stands on the ground."""
    out = []
    for k, one in enumerate(classes(p)):
        size, scale = one.size, one.scale
        cells, reach = [], 0.0
        for view in views:
            far = reach_of(size, scale, view.pixels)
            reach = max(reach, far)
            cells.append(_cells_in(view, far, scale))
        ij = np.unique(np.concatenate(cells), axis=0) if cells else np.zeros((0, 2), np.int64)
        i, j = ij[:, 0], ij[:, 1]
        x = (i + 0.1 + 0.8 * hash2(i, j, seed + k, 11)) / scale
        y = (j + 0.1 + 0.8 * hash2(i, j, seed + k, 12)) / scale
        share = one.share * p.stones * _stony(p, sampler, x, y, seed)
        spare = share - hash2(i, j, seed + k, 13)
        kept = spare > 0.0
        for cx, cy, radius in keep_out:
            kept &= np.hypot(x - cx, y - cy) > radius + 0.3 * size
        i, j, x, y, share, spare = (v[kept] for v in (i, j, x, y, share, spare))
        z, normal = sampler.height_at(x, y), sampler.normal_at(x, y)
        near = np.zeros(len(x))
        for view in views:
            away = np.sqrt((x - view.place[0]) ** 2 + (y - view.place[1]) ** 2 + (z - view.place[2]) ** 2)
            far = reach_of(size, scale, view.pixels)
            near = np.maximum(near, smoothstep(far, 0.72 * far, away))
        # A stone that is only just there is small, so that none jumps into being when a number changes.
        grown = near * smoothstep(0.0, 1.0, spare / np.maximum(0.12 * share, 1e-9)) * smoothstep(38.0, 30.0, np.degrees(np.arccos(np.clip(normal[:, 2], -1.0, 1.0))))
        grown = np.where(z < sampler.water_at(x, y), 0.0, grown)
        wide = size * (0.5 + 0.5 * hash2(i, j, seed + k, 14)) * grown
        there = wide > 0.08 * size
        i, j, x, y, z, normal, wide = (v[there] for v in (i, j, x, y, z, normal, wide))
        turn, lean = 2.0 * np.pi * hash2(i, j, seed + k, 15), 0.22 * (np.stack([hash2(i, j, seed + k, 16), hash2(i, j, seed + k, 17)], 1) - 0.5)
        out.append({"points": np.stack([x, y, z], 1), "size": wide, "frames": _frames(normal, turn, lean),
                    "shape": (SHAPES * hash2(i, j, seed + k, 18)).astype(np.int64), "pick": hash2(i, j, seed + k, 19), "shade": hash2(i, j, seed + k, 20),
                    "squash": 0.7 + 0.5 * hash2(i, j, seed + k, 21), "reach": reach})
    return out


def _cells_in(view, far: float, scale: float) -> np.ndarray:
    """The places within ``far`` meters of a camera that it can see, with some to spare for shadows that fall into the picture."""
    lo, hi = (np.floor((view.place[:2] + s * far) * scale).astype(np.int64) for s in (-1, 1))
    i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    i, j = i.ravel(), j.ravel()
    dx, dy = (i + 0.5) / scale - view.place[0], (j + 0.5) / scale - view.place[1]
    ahead = -view.turn[:2, 2]
    level = float(np.linalg.norm(ahead))
    inside = dx * dx + dy * dy < far * far
    if level > 0.5:                                      # a camera that looks down steeply sees ground on all sides
        ahead = ahead / level
        depth, side = dx * ahead[0] + dy * ahead[1], np.abs(dx * ahead[1] - dy * ahead[0])
        width = (view.width + abs(view.shift[0])) / level * 1.15
        inside &= (depth > -1.0) & (side < width * np.maximum(depth, 0.0) + 1.5)
    return np.stack([i[inside], j[inside]], 1)


def _stony(p, sampler, x, y, seed: int) -> np.ndarray:
    """Share of the ground under stones, 0 to 1, as the shader has it."""
    if "stony" in sampler.layers:
        return np.clip(sampler.layer_at("stony", x, y), 0.0, 1.0)
    return draw(x, y, p.fine_cell, p, seed)[1]["stony"] if p.landform in DRAWN and p.landform == "desert_plain" else np.full(len(x), 0.7)


def _frames(normal: np.ndarray, turn: np.ndarray, lean: np.ndarray) -> np.ndarray:
    """Rotation matrices that stand a stone on sloping ground, turned about the upright and leaning a little."""
    up = normal + np.stack([lean[:, 0], lean[:, 1], np.zeros(len(turn))], 1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    along = np.stack([np.cos(turn), np.sin(turn), np.zeros(len(turn))], 1)
    along -= up * np.einsum("ij,ij->i", along, up)[:, None]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    return np.stack([along, np.cross(up, along), up], axis=2)


# --------------------------------------------------------------------------------- Blender

def build(p, sampler, ground, views, seed: int = 0, keep_out=(), collection=None) -> dict:
    """Lay the stones into the scene and set the shader of the object ``ground`` to paint those farther off. Returns a report."""
    import bpy

    laid = lay(p, sampler, views, seed, keep_out)
    target = collection or bpy.context.scene.collection
    shapes = _shapes(p, seed) if any(len(one["size"]) for one in laid) else None
    tree = ground.data.materials[0].node_tree
    for k, one in enumerate(laid):
        for name, share in (("near", 0.62), ("far", 0.90)):
            tree.nodes[stone_node(k, name)].outputs[0].default_value = max(share * one["reach"], 0.001 if name == "far" else 0.0)
        if len(one["size"]):
            _object(f"stones_{k + 1}", one, shapes, target)
    return {"real": [len(one["size"]) for one in laid], "real_up_to_m": [round(one["reach"], 1) for one in laid],
            "largest_m": round(max((float(one["size"].max()) for one in laid if len(one["size"])), default=0.0), 3)}


def _object(name: str, one: dict, shapes, target) -> None:
    import bpy

    from ..trees.build import _euler_xyz, _instancer_nodes

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(one["points"]))
    mesh.vertices.foreach_set("co", one["points"].astype(np.float32).ravel())
    scale = one["size"][:, None] * np.stack([np.ones(len(one["size"])), np.ones(len(one["size"])), one["squash"]], 1)
    for key, sort, attribute, values in (("gs_rot", "FLOAT_VECTOR", "vector", _euler_xyz(one["frames"])), ("gs_scale", "FLOAT_VECTOR", "vector", scale),
                                         ("gs_variant", "INT", "value", one["shape"]), ("gs_pick", "FLOAT", "value", one["pick"]),
                                         ("gs_shade", "FLOAT", "value", one["shade"])):
        mesh.attributes.new(key, sort, "POINT").data.foreach_set(attribute, np.ascontiguousarray(values, np.int32 if sort == "INT" else np.float32).ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    target.objects.link(obj)
    obj.modifiers.new("geosky_scatter", "NODES").node_group = _instancer_nodes(name + "_nodes", shapes)


def _shapes(p, seed: int):
    """A handful of broken stones one meter long, from which all are made."""
    import bpy

    from ..trees.build import hidden_collection
    from .rock_shape import make_rock
    from .rocks import RockParams, _mesh_object
    from .terrain_covers import stone_material

    group = hidden_collection("geosky_desert_stones")
    material = stone_material(p, "desert_stone")
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 1801])
    for n in range(SHAPES):
        look = {**SHAPE, "width": rng.uniform(0.6, 0.95), "height": rng.uniform(0.35, 0.68), "roundness": rng.uniform(0.04, 0.34), "facets": int(rng.integers(8, 15))}
        obj = _mesh_object(make_rock(RockParams.from_dict(look), seed + 41 * n, 1.0, 40), f"desert_stone_{n + 1:02d}", material)
        for old in list(obj.users_collection):
            old.objects.unlink(obj)
        group.objects.link(obj)
    return group
