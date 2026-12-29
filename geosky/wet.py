"""Water in Blender: read the relief a bark really has, and wet a surface along the way a drop took.

The ways themselves are worked out in :mod:`geosky.water`, which knows nothing of Blender. This module
is the other half. :func:`unroll` lays a piece of trunk flat and reads its relief out of the very shader that draws
it, so that a drop is steered by the furrows in the picture. :func:`wet` puts a wet trail into a
material. Neither is used unless called, and a material that is not wetted is not touched.

Wet bark and stone look darker because water over a rough surface throws part of the light that comes back
from it down again, for another chance to be absorbed (A. Angstrom, "The albedo of various surfaces of
ground", Geografiska Annaler 7, 1925; J. Lekner and M. C. Dorf, "Why some things are darker when wet",
Applied Optics 27, 1988). Of the light a surface of reflectance ``a`` scatters, one part in n squared
gets out through water of refractive index n, and the rest goes round again, which leaves
``a / (n^2 (1 - a) + a)``. Water that has soaked into the pores darkens it a little more. The film itself is smooth and
shines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WATER = 1.33           # refractive index
FRONT = "geosky_wet_front"


@dataclass
class Unrolled:
    """A piece of trunk laid flat. Arrays are (rows, columns): rows go up the trunk, columns to the right as
    seen from outside. ``place`` is the bark without its relief, ``normal`` the way out of it, ``height`` the relief in
    meters, and ``window`` the part of the trunk's own map (u0, u1, v0, v1) that the arrays cover."""

    height: np.ndarray
    place: np.ndarray
    normal: np.ndarray
    window: tuple[float, float, float, float]
    cell: float

    def surface(self, x, y) -> np.ndarray:
        """Points on the bark, relief included, at places given in meters from the lower left corner."""
        from .water.heights import bilinear
        x, y = np.asarray(x) / self.cell, np.asarray(y) / self.cell
        at = lambda grid: np.stack([bilinear(grid[..., k], x, y) for k in range(3)], axis=-1)
        normal = at(self.normal)
        normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
        return at(self.place) + bilinear(self.height, x, y)[..., None] * normal

    def skin(self, level: float = 0.002) -> np.ndarray:
        """The way out of a film of water lying on the bark, (rows, columns, 3). The film fills whatever is finer than
        about ``level`` meters, so its skin is smoother than the bark and catches the sun in glints."""
        from .ground.terrain_erosion import blur
        lifted = self.place + blur(self.height, level / self.cell)[..., None] * self.normal
        out = np.cross(np.gradient(lifted, axis=1), np.gradient(lifted, axis=0))
        return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


def unroll(trunk, low: float, high: float, facing: float = 180.0, width: float = 0.6, cell: float = 0.0005) -> Unrolled:
    """Lay the bark of ``trunk`` flat and read its relief.

    ``trunk`` is an object made by ``bark.trunk_piece``, whose bark has true depth and which stands upright on the origin
    (the trunk of a grown tree leans and tapers, and is not handled). The piece
    runs from ``low`` to ``high`` meters above the ground and is ``width`` meters wide around the
    compass bearing ``facing``. Points are ``cell`` meters apart. The shader is evaluated by Cycles itself (a bake
    of one sample a point, on whatever device is set), so the relief is exactly the one rendered.
    """
    import bpy

    mesh = trunk.data
    uv = np.empty(2 * len(mesh.loops), np.float32)
    mesh.uv_layers["UVMap"].data.foreach_get("uv", uv)
    corners = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    points = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", points)
    uv, points = uv.reshape(-1, 2), points.reshape(-1, 3)[corners]
    # How the trunk's map lies on it: height above ground against v, and the bearing against u, both straight lines.
    up = np.polyfit(uv[:, 1], points[:, 2], 1)
    band = (points[:, 2] > low - 0.1) & (points[:, 2] < high + 0.1)
    bearing = np.degrees(np.arctan2(points[band, 0], points[band, 1]))
    away = (bearing - facing + 180.0) % 360.0 - 180.0
    near = np.abs(away) < 40.0
    if near.sum() < 8:
        raise ValueError(f"no bark of {trunk.name!r} between {low} and {high} m that faces {facing} degrees; unroll takes a bark.trunk_piece")
    # the map runs counterclockwise from above, a bearing clockwise, so to the right as seen from outside
    turn = np.polyfit(-away[near], uv[band][near, 0], 1)
    radius = float(np.hypot(points[band][near, 0], points[band][near, 1]).mean())
    half = np.degrees(0.5 * width / radius)
    window = (float(np.polyval(turn, -half)), float(np.polyval(turn, half)), (low - up[1]) / up[0], (high - up[1]) / up[0])
    size = int(round(width / cell)) + 1, int(round((high - low) / cell)) + 1

    copy = trunk.copy()
    copy.data = mesh.copy()
    copy.modifiers.clear()
    bpy.context.scene.collection.objects.link(copy)
    layer = copy.data.uv_layers.new(name="geosky_unrolled")
    flat = np.stack([(uv[:, 0] - window[0]) / (window[1] - window[0]), (uv[:, 1] - window[2]) / (window[3] - window[2])], axis=1)
    layer.data.foreach_set("uv", flat.astype(np.float32).ravel())
    copy.data.uv_layers.active = layer
    material = mesh.materials[0].copy()
    copy.data.materials.clear()
    copy.data.materials.append(material)
    try:
        got = _bake(copy, material, size)
    finally:
        data = copy.data
        bpy.data.objects.remove(copy)
        bpy.data.meshes.remove(data)
        bpy.data.materials.remove(material)
    return Unrolled(got["height"][..., 0], got["place"], got["normal"], window, cell)


def _bake(obj, material, size: tuple[int, int]) -> dict[str, np.ndarray]:
    """Relief, place and normal at every point of the unrolled map, read out as light."""
    import bpy

    tree = material.node_tree
    out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    lift = out.inputs["Displacement"].links[0].from_node
    material.displacement_method = "BUMP"
    height = lift.inputs["Height"].links[0].from_socket
    tree.links.remove(out.inputs["Displacement"].links[0])
    glow, shift, geometry = (tree.nodes.new(k) for k in ("ShaderNodeEmission", "ShaderNodeVectorMath", "ShaderNodeNewGeometry"))
    shift.operation, shift.inputs[1].default_value = "ADD", (100.0,) * 3      # light cannot be negative
    tree.links.new(shift.outputs[0], glow.inputs["Color"])
    tree.links.new(glow.outputs[0], out.inputs["Surface"])
    image = bpy.data.images.new("geosky_unrolled", *size, float_buffer=True, is_data=True)
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    for node in tree.nodes:
        node.select = False
    target.select, tree.nodes.active = True, target

    scene = bpy.context.scene
    before = scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising
    scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising = "CYCLES", 1, False
    made = {}
    try:
        for name, socket, gain in (("height", height, 1000.0), ("place", geometry.outputs["Position"], 1.0), ("normal", geometry.outputs["Normal"], 1.0)):
            scale = tree.nodes.new("ShaderNodeVectorMath")
            scale.operation, scale.inputs[1].default_value = "MULTIPLY", (gain,) * 3
            tree.links.new(socket, scale.inputs[0])
            tree.links.new(scale.outputs[0], shift.inputs[0])
            with bpy.context.temp_override(active_object=obj, object=obj, selected_objects=[obj], selected_editable_objects=[obj]):
                bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True, uv_layer="geosky_unrolled")
            pixels = np.empty(4 * size[0] * size[1], np.float32)
            image.pixels.foreach_get(pixels)
            made[name] = (pixels.reshape(size[1], size[0], 4)[..., :3].astype(np.float64) - 100.0) / gain
    finally:
        scene.render.engine, scene.cycles.samples, scene.cycles.use_denoising = before
        bpy.data.images.remove(image)
    return made


def wet(material, trail: dict, film: float = 1.0, soaked: float = 0.25, shine: float = 0.22, soft: float = 0.012,
        skin: np.ndarray | None = None, gloss: float = 0.08):
    """Wet a material along a trail and return the node that says how far the water has come.

    ``trail`` is what :func:`geosky.water.trail.trail_map` returns: how wet each place gets, how far along the
    way it lies, and the ``window`` of the surface's map (its ``UVMap``) that it covers. Set
    ``node.outputs[0].default_value`` to the distance in meters from the start of the way: bark behind that
    is wet, bark ahead of it dry, over about ``soft`` meters. Change it from picture to picture and the
    trail grows; nothing else in the scene moves.

    ``film`` is the strength of it all, ``soaked`` the share of light lost in wet pores on top of what the film
    takes, and ``shine`` the roughness of the wet bark. ``skin``, the normals of the water's own surface from
    :meth:`Unrolled.skin` on the same map as the trail, lays a clear film of roughness ``gloss`` over the bark, which glints
    where it faces halfway between the light and the camera. Without it there is no such film.
    """
    import bpy

    tree = material.node_tree
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")

    def node(kind, **settings):
        made = tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(made, key, value)
        return made

    def math(op, a, b, clamp=False):
        made = node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for socket, value in zip(made.inputs, (a, b)):
            plug(socket, value)
        return made.outputs[0]

    def plug(socket, value):
        if hasattr(value, "is_output"):
            tree.links.new(value, socket)
        else:
            socket.default_value = value

    def vector(op, a, b):
        made = node("ShaderNodeVectorMath", operation=op)
        plug(made.inputs[0], a)
        plug(made.inputs[1], b)
        return made.outputs[0]

    cover, reached = np.asarray(trail["cover"], np.float32), np.asarray(trail["reached"], np.float32)
    rows, columns = cover.shape
    image = bpy.data.images.new("geosky_wet", columns, rows, float_buffer=True, is_data=True)
    image.pixels.foreach_set(np.stack([cover, reached, np.zeros_like(cover), np.ones_like(cover)], axis=-1).ravel())
    image.pack()
    u0, u1, v0, v1 = trail["window"]
    own = node("ShaderNodeUVMap", uv_map="UVMap")
    at = node("ShaderNodeMapping", vector_type="POINT")
    at.inputs["Scale"].default_value = (1.0 / (u1 - u0), 1.0 / (v1 - v0), 1.0)
    at.inputs["Location"].default_value = (-u0 / (u1 - u0), -v0 / (v1 - v0), 0.0)
    tree.links.new(own.outputs[0], at.inputs["Vector"])
    picture = node("ShaderNodeTexImage", image=image, extension="CLIP", interpolation="Linear")
    tree.links.new(at.outputs[0], picture.inputs[0])
    parts = node("ShaderNodeSeparateColor")
    tree.links.new(picture.outputs["Color"], parts.inputs[0])
    front = node("ShaderNodeValue", name=FRONT, label="How far the water has come, in meters")
    front.outputs[0].default_value = 1e6
    behind = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
    plug(behind.inputs["Value"], math("SUBTRACT", front.outputs[0], parts.outputs[1]))
    plug(behind.inputs["From Min"], 0.0)
    plug(behind.inputs["From Max"], soft)
    amount = math("MULTIPLY", math("MULTIPLY", parts.outputs[0], behind.outputs[0]), film, clamp=True)
    # bark of index 1.5 under a film of water hardly reflects by itself: the light bends too little between the two
    under = 0.5 if skin is None else 0.5 * ((1.5 - WATER) / (1.5 + WATER)) ** 2 / 0.04
    _soak(tree, bsdf, amount, soaked, shine, under, vector, node, plug)
    if skin is not None:
        rows, columns = skin.shape[:2]
        normals = bpy.data.images.new("geosky_skin", columns, rows, float_buffer=True, is_data=True)
        normals.pixels.foreach_set(np.concatenate([skin, np.ones((rows, columns, 1))], axis=-1).astype(np.float32).ravel())
        normals.pack()
        facing = node("ShaderNodeTexImage", image=normals, extension="EXTEND", interpolation="Linear")
        tree.links.new(at.outputs[0], facing.inputs[0])
        tree.links.new(facing.outputs["Color"], bsdf.inputs["Coat Normal"])
        for name, value in (("Coat Weight", amount), ("Coat Roughness", gloss), ("Coat IOR", WATER)):
            plug(bsdf.inputs[name], value)
    return front


def _soak(tree, bsdf, amount, soaked: float, shine: float, mirror: float, vector, node, plug) -> None:
    """Darken the base color and smooth the surface of ``bsdf`` by ``amount``."""
    def before(name):
        socket = bsdf.inputs[name]
        if socket.links:
            return socket.links[0].from_socket
        value = socket.default_value
        return tuple(value)[:3] if hasattr(value, "__len__") else value

    dry = before("Base Color")
    n2 = WATER * WATER
    # a / (n^2 (1 - a) + a), color by color, less what the pores keep
    under = vector("ADD", vector("MULTIPLY", dry, (1.0 - n2,) * 3), (n2,) * 3)
    darker = vector("MULTIPLY", vector("DIVIDE", dry, under), (1.0 - soaked,) * 3)
    color = node("ShaderNodeMix", data_type="RGBA")
    for index, value in ((0, amount), (6, dry), (7, darker)):
        plug(color.inputs[index], value if hasattr(value, "is_output") or index == 0 else (*value, 1.0))
    tree.links.new(color.outputs[2], bsdf.inputs["Base Color"])
    for name, wet_value in (("Roughness", shine), ("Specular IOR Level", mirror), ("Diffuse Roughness", 0.0)):
        if name not in bsdf.inputs:
            continue
        mix = node("ShaderNodeMix", data_type="FLOAT")
        for index, value in ((0, amount), (2, before(name)), (3, wet_value)):
            plug(mix.inputs[index], value)
        tree.links.new(mix.outputs[0], bsdf.inputs[name])
