"""A plain suit, until there are clothes: dark and matte, round at the neck, sleeves to above the elbow, legs to above the ankle.

    cut = suit.Cut(data)                             # NumPy only; ``data`` from person.arrays
    cut(points, cut.arm_share)                       # meters inside the edge of the suit, below 0 on bare skin
    materials["suit"] = suit.wear(body, data, materials)

It is a layer on the skin and not a mesh of its own: the shader asks every point of the skin, not every vertex, how far it lies inside
the edge. So the edges are round and sharp at any distance whatever the mesh, and follow the body in any pose. Only whether a point is on
an arm at all, which matters far from any edge, comes from the mesh. The edge is worked out on the
unposed body from the person's own joints and the width of the neck.
"""

from __future__ import annotations

import numpy as np

from .surface import unit

MM = 0.001
#: Share of the upper arm and height above the ankle where it ends, and how far it stands off the neck, in meters.
SLEEVE, ANKLE, COLLAR = 0.60, 0.050, 0.012
#: How far the round neckline hangs below the joint of the neck, in front and behind, in meters.
FRONT, BACK = 0.070, 0.005
RISE = 0.035
THICK, HEM = 1.2 * MM, 11.0 * MM


class Cut:
    """Where the suit ends on one person. Left and right are the same: they are the mean of both."""

    def __init__(self, data, outfit=None):
        J = {n: i for i, n in enumerate(data["joint_names"])}
        joints, rest = np.asarray(data["rest_joints"], float), np.asarray(data["rest"], float)
        both = lambda name: 0.5 * (joints[J["left_" + name]] + joints[J["right_" + name]] * [-1, 1, 1])
        self.arm, elbow, knee, self.ankle = both("arm"), both("elbow"), both("knee"), both("foot")
        self.along, self.up = unit(elbow - self.arm), unit(knee - self.ankle)
        self.sleeve = SLEEVE * float(np.linalg.norm(elbow - self.arm))
        self.hem = .010 if outfit and outfit != "none" else ANKLE
        self.front = .035 if outfit in ("formal", "suit", "everyday", "streetwear") else FRONT
        self.waist = float(joints[J["spine_1"], 2])
        if outfit in ("formal", "suit"):
            self.along = unit(both("hand") - elbow)
            self.sleeve = float(np.linalg.norm(both("hand") - elbow)) - .024
            self.arm = elbow
        elif outfit == "athletic":
            self.sleeve *= .06
            self.hem = float(np.linalg.norm(knee - self.ankle)) + .065
        elif outfit == "streetwear":
            self.sleeve *= 1.42
        parts = [i for n, i in J.items() if n.endswith(("_arm", "_elbow")) or "_hand" in n]
        self.arm_share = np.isin(data["segment"], parts).astype(np.float32)               # of every vertex
        neck = joints[J["neck"]]
        ring = rest[abs(rest[:, 2] - neck[2] - 0.045) < 0.012]
        ring = ring[abs(ring[:, 0]) < 0.09]
        self.neck = np.array([0.0, 0.5 * (ring[:, 1].min() + ring[:, 1].max()), neck[2]])
        self.collar = float(np.quantile(abs(ring[:, 0]), 0.97)) + COLLAR

    def __call__(self, points, arm_share):
        p = np.asarray(points, float) * [1, 1, 1]
        p[:, 0] = abs(p[:, 0])
        sleeve = np.maximum(self.sleeve - (p - self.arm) @ self.along, 0.5 - np.asarray(arm_share, float))
        leg = (p - self.ankle) @ self.up - self.hem
        n = p - self.neck
        deep = BACK + (self.front - BACK) * np.clip(0.5 - n[:, 1] / 0.12, 0, 1) + RISE          # seen from the front an ellipse
        neck = np.hypot(n[:, 0], np.minimum(n[:, 2] - RISE, 0) * self.collar / deep) - self.collar
        return np.min([sleeve, leg, neck, 0.075 - n[:, 2]], axis=0)                      # and nothing above the shoulders

    def shirt(self, rest):
        """Distance inside the V where the shirt shows through a suit jacket."""
        x, y, z = (rest - self.neck).T
        return np.minimum(.30 * (z + .30) - np.abs(x), -y)

    def nodes(self, g):
        """The same as shader nodes."""
        low, high = lambda a, b: g.math("MINIMUM", a, b), lambda a, b: g.math("MAXIMUM", a, b)
        vector = lambda v: tuple(float(x) for x in v)
        rest = g.xyz(g.attr("rest", "Vector"))
        p = g.combine(g.math("ABSOLUTE", rest[0]), rest[1], rest[2])
        t = g.vec("DOT_PRODUCT", g.vec("SUBTRACT", p, vector(self.arm)), vector(self.along))
        sleeve = high(g.sub(self.sleeve, t), g.sub(0.5, g.attr("suit_arm")))
        leg = g.sub(g.vec("DOT_PRODUCT", g.vec("SUBTRACT", p, vector(self.ankle)), vector(self.up)), self.hem)
        n = g.xyz(g.vec("SUBTRACT", p, vector(self.neck)))
        deep = g.add(g.ramp(n[1], -0.06, 0.06, self.front, BACK, smooth=False), RISE)
        down = g.math("DIVIDE", g.mul(low(g.sub(n[2], RISE), 0.0), self.collar), deep)
        neck = g.sub(g.math("SQRT", g.add(g.mul(n[0], n[0]), g.mul(down, down))), self.collar)
        return low(low(sleeve, leg), low(neck, g.sub(0.075, n[2])))


#: linear RGB of the cloth if nobody chooses
COLOR = (0.025, 0.030, 0.038)


def _cloth(g, inside, color=COLOR, waist=None):
    """Knitted cloth, and its height over the skin."""
    P = g.attr("rest", "Vector")
    grain = g.sub(g.noise(P, 900.0, 2.0), 0.5)
    hem = g.ramp(g.math("ABSOLUTE", g.sub(inside, HEM)), 0.0, 1.1 * MM, 1.0, 0.0)
    height = g.sub(g.mul(g.ramp(inside, -0.1 * MM, 0.9 * MM), THICK), g.mul(hem, 0.35 * MM))
    bump = g.node("ShaderNodeBump", ins={"Height": g.mul(grain, 0.12 * MM), "Strength": 0.6, "Distance": 1.0}).outputs[0]

    def tint(bright):
        tone = lambda rgb: tuple(bright * c for c in rgb)
        if not isinstance(color, dict):
            return tone(color)
        top = tone(color["top"])
        if "jacket" in color:
            top = g.mix(g.math("GREATER_THAN", g.attr("shirt"), 0.), tone(color["jacket"]), top)
        return g.mix(g.math("GREATER_THAN", g.xyz(P)[2], waist), tone(color["trousers"]), top)

    cloth = g.node("ShaderNodeBsdfPrincipled", ins={
        "Base Color": g.mix(g.ramp(grain, -0.25, 0.25), tint(.8), tint(1.2)), "Roughness": 0.88,
        "Specular IOR Level": 0.25, "Sheen Weight": 0.12, "Sheen Roughness": 0.5, "Normal": bump}).outputs[0]
    return cloth, height


def wear(body, data, materials, color=COLOR):
    """Put the suit on: over the materials "skin" and "hands" up to its edge, and as a material of its own, which is returned, where
    there is nothing but suit. Call it when those materials are finished."""
    import bpy

    from . import face, skin
    cut = Cut(data, color.get("outfit") if isinstance(color, dict) else None)
    face._put(body.data, "suit_arm", cut.arm_share)
    if isinstance(color, dict) and "jacket" in color:
        face._put(body.data, "shirt", cut.shirt(data["rest"]))
    for name in ("skin", "hands"):
        g = skin.G.__new__(skin.G)                                                       # G() would empty the material
        g.t = materials[name].node_tree
        g.n = g.t.nodes
        node = lambda kind: next(n for n in g.n if n.bl_idname == kind)
        out, relief = node("ShaderNodeOutputMaterial"), node("ShaderNodeDisplacement")
        inside = cut.nodes(g)
        cloth, height = _cloth(g, inside, color, cut.waist)
        mix = g.node("ShaderNodeMixShader", ins={0: g.ramp(inside, -0.12 * MM, 0.12 * MM)})
        g.t.links.new(out.inputs["Surface"].links[0].from_socket, mix.inputs[1])
        g.t.links.new(cloth, mix.inputs[2])
        g.t.links.new(mix.outputs[0], out.inputs["Surface"])
        before = relief.inputs["Height"].links[0].from_socket
        g._set(relief.inputs["Height"], g.add(g.mul(before, g.ramp(inside, -0.3 * MM, 0.3 * MM, 1.0, 0.0)), height))
    mat = bpy.data.materials.new("suit")
    g = skin.G(mat)
    cloth, height = _cloth(g, cut.nodes(g), color, cut.waist)
    g.out(cloth, g.node("ShaderNodeDisplacement", ins={"Height": height, "Midlevel": 0.0, "Scale": 1.0}).outputs[0])
    mat.displacement_method = materials["skin"].displacement_method

    me = body.data
    slot = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", slot)
    over = [i for i, m in enumerate(me.materials) if m in (materials["skin"], materials["hands"])]
    slot[np.isin(slot, over) & (cut(data["rest"], cut.arm_share)[np.asarray(data["quads"])].min(1) > 0.025)] = len(me.materials)
    me.materials.append(mat)
    me.polygons.foreach_set("material_index", slot)
    return mat


def designed(skin):
    """Keep the original fashion portraits, including their plain suit."""
    if skin.aging:
        return False
    from .fashion import MODELS
    return any(skin.seed == m["seed"] and skin.melanin == m["skin"]["melanin"] for m in MODELS.values())


def outfit(body, data, dyes, seed):
    """Put a named outfit on its own mesh, keeping the skin's vertex numbering."""
    import bmesh
    import bpy
    from . import face, lod, plain, skin

    pattern = plain.Pattern(data["rest"], data["rest_joints"], data["joint_names"], data["segment"],
                            lod._triangles(data["quads"]), dyes["outfit"])
    covered, points, faces, color = pattern.dress(data["verts"], dyes, seed)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.faces.index_update()
    gone = covered[data["quads"]].all(1)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if gone[f.index]], context="FACES_ONLY")
    bm.to_mesh(body.data)
    bm.free()

    me = bpy.data.meshes.new("clothes")
    me.vertices.add(len(points))
    me.vertices.foreach_set("co", points.astype(np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    me.update(calc_edges=True)
    face._put(me, "dye", color)
    face._put(me, "rest", points)
    mat = bpy.data.materials.new("clothes")
    g = skin.G(mat)
    grain = g.noise(g.attr("rest", "Vector"), 900., 2.)
    bump = g.node("ShaderNodeBump", ins={"Height": g.mul(grain, .00012), "Strength": .6}).outputs[0]
    g.out(g.node("ShaderNodeBsdfPrincipled", ins={"Base Color": g.attr("dye", "Vector"), "Roughness": .88,
          "Specular IOR Level": .25, "Sheen Weight": .12, "Normal": bump}).outputs[0])
    me.materials.append(mat)
    face._link(body, "clothes", me, "geosky_clothes")
    return mat, covered
