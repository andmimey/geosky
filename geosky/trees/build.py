"""Create Blender objects from tree data: the wood mesh and instanced foliage."""

from __future__ import annotations

import bpy
import numpy as np

from .mesh import MeshData, TwigPoints


def mesh_object(name: str, data: MeshData, collection=None, smooth: bool = True, uv_name: str = "UVMap") -> bpy.types.Object:
    """A Blender mesh object from numpy arrays, with a UV map and point attributes."""
    mesh = bpy.data.meshes.new(name)
    nv, nl, nf = len(data.verts), len(data.loops), len(data.loop_start)
    mesh.vertices.add(nv)
    mesh.loops.add(nl)
    mesh.polygons.add(nf)
    mesh.vertices.foreach_set("co", np.ascontiguousarray(data.verts, dtype=np.float32).ravel())
    mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(data.loops, dtype=np.int32))
    mesh.polygons.foreach_set("loop_start", np.ascontiguousarray(data.loop_start, dtype=np.int32))
    try:
        mesh.polygons.foreach_set("loop_total", np.ascontiguousarray(data.loop_total, dtype=np.int32))
    except (AttributeError, TypeError, RuntimeError):
        pass  # newer Blender derives face sizes from loop_start
    if data.uv is not None and len(data.uv) == nl:
        uv = mesh.uv_layers.new(name=uv_name)
        uv.data.foreach_set("uv", np.ascontiguousarray(data.uv, dtype=np.float32).ravel())
    for attr_name, values in data.attributes.items():
        values = np.asarray(values)
        if values.ndim == 2 and values.shape[1] == 3:
            attr = mesh.attributes.new(attr_name, "FLOAT_VECTOR", "POINT")
            attr.data.foreach_set("vector", np.ascontiguousarray(values, dtype=np.float32).ravel())
        else:
            attr = mesh.attributes.new(attr_name, "FLOAT", "POINT")
            attr.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.float32))
    mesh.update(calc_edges=True)
    mesh.validate(verbose=False)
    if smooth:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def _euler_xyz(mats: np.ndarray) -> np.ndarray:
    """XYZ Euler angles (as Blender defines them) of rotation matrices (M, 3, 3)."""
    sy = -mats[:, 2, 0]
    beta = np.arcsin(np.clip(sy, -1.0, 1.0))
    alpha = np.arctan2(mats[:, 2, 1], mats[:, 2, 2])
    gamma = np.arctan2(mats[:, 1, 0], mats[:, 0, 0])
    return np.stack([alpha, beta, gamma], axis=-1)


def _instancer_nodes(name: str, variants: bpy.types.Collection) -> bpy.types.NodeTree:
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = ng.nodes, ng.links
    n_in = nodes.new("NodeGroupInput")
    n_out = nodes.new("NodeGroupOutput")
    info = nodes.new("GeometryNodeCollectionInfo")
    info.inputs["Collection"].default_value = variants
    info.inputs["Separate Children"].default_value = True
    info.inputs["Reset Children"].default_value = True
    inst = nodes.new("GeometryNodeInstanceOnPoints")
    inst.inputs["Pick Instance"].default_value = True

    def named(attr: str, kind: str):
        node = nodes.new("GeometryNodeInputNamedAttribute")
        node.data_type = kind
        node.inputs["Name"].default_value = attr
        return node.outputs["Attribute"]

    to_rot = nodes.new("FunctionNodeEulerToRotation")
    links.new(named("gs_rot", "FLOAT_VECTOR"), to_rot.inputs[0])
    links.new(n_in.outputs[0], inst.inputs["Points"])
    links.new(info.outputs[0], inst.inputs["Instance"])
    links.new(named("gs_variant", "INT"), inst.inputs["Instance Index"])
    links.new(to_rot.outputs[0], inst.inputs["Rotation"])
    links.new(named("gs_scale", "FLOAT_VECTOR"), inst.inputs["Scale"])
    links.new(inst.outputs[0], n_out.inputs[0])
    return ng


def twig_instancer(name: str, points: TwigPoints, select: np.ndarray, variants: bpy.types.Collection,
                   collection=None, seed: int = 0, sleeve_unit: float | None = None, extra: dict | None = None) -> bpy.types.Object | None:
    """Scatter the objects of ``variants`` over the selected twig points.

    Instances are made by a Geometry Nodes modifier on a mesh of loose points, so a tree with
    tens of thousands of twigs stays one light object. Each instance receives ``gs_light`` and
    ``gs_rand`` so that leaf shaders can vary by exposure and by twig. With ``sleeve_unit``
    (the modeled length of a needle sleeve) each instance is stretched along its own axis to
    the length of the shoot segment it covers. ``extra`` has more numbers for the shader, by name, one for each of ``points``.
    """
    idx = np.nonzero(select)[0]
    count = len([o for o in variants.objects])
    if len(idx) == 0 or count == 0:
        return None
    rng = np.random.default_rng(seed + 31337)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(idx))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(points.position[idx], dtype=np.float32).ravel())
    euler = _euler_xyz(points.matrices()[idx])
    scale = np.repeat(points.scale[idx][:, None], 3, axis=1)
    if sleeve_unit:
        scale[:, 2] = points.length[idx] / sleeve_unit
    for attr_name, kind, field, values in (
        ("gs_rot", "FLOAT_VECTOR", "vector", euler),
        ("gs_scale", "FLOAT_VECTOR", "vector", scale),
        ("gs_variant", "INT", "value", rng.integers(0, count, len(idx))),
        ("gs_light", "FLOAT", "value", points.light[idx]),
        ("gs_rand", "FLOAT", "value", points.rand[idx]),
        *((k, "FLOAT", "value", v[idx]) for k, v in (extra or {}).items()),
    ):
        attr = mesh.attributes.new(attr_name, kind, "POINT")
        dtype = np.int32 if kind == "INT" else np.float32
        attr.data.foreach_set(field, np.ascontiguousarray(values, dtype=dtype).ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    mod = obj.modifiers.new("geosky_twigs", "NODES")
    mod.node_group = _instancer_nodes(name + "_nodes", variants)
    return obj


def hidden_collection(name: str) -> bpy.types.Collection:
    """A collection for instance sources: in the file, but not drawn or rendered on its own."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    coll.hide_render = True
    coll.hide_viewport = True
    return coll
