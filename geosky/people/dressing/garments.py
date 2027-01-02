"""Sewn and draped garments in Blender: meshes, woven materials and stitching thread."""
import bpy
import numpy as np
from .finish import Finished


def mesh(name, v, faces, smooth=True):
    faces = np.asarray(faces)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.loops.add(faces.size); me.polygons.add(len(faces))
    me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, faces.shape[1], dtype=np.int32))
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.foreach_set("use_smooth", np.full(len(faces), smooth))
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


class Nodes:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.t = self.mat.node_tree
        self.t.nodes.clear()

    def __call__(self, kind, ins=None, **props):
        n = self.t.nodes.new("ShaderNode" + kind)
        for k, x in props.items():
            setattr(n, k, x)
        for k, x in (ins or {}).items():
            if isinstance(x, bpy.types.NodeSocket):
                self.t.links.new(x, n.inputs[k])
            else:
                n.inputs[k].default_value = x
        return n

    def mix(self, factor, a, b, blend="MIX"):
        node = self("Mix", {"Factor": factor}, data_type="RGBA", blend_type=blend)
        for socket, value in zip((i for i in node.inputs if i.type == "RGBA"), (a, b)):
            if isinstance(value, bpy.types.NodeSocket):
                self.t.links.new(value, socket)
            else:
                socket.default_value = value
        return next(o for o in node.outputs if o.type == "RGBA")

    def m(self, op, a, b=0.0, c=0.0):
        return self("Math", {0: a, 1: b, 2: c}, operation=op).outputs[0]


def cloth(name, color, pitch, twill, rough, sheen, relief, rib=False, fine=1.0, stripe=False, weave=""):
    """Woven cloth from the flat pattern: warp and weft as rounded threads, ``pitch`` meters apart. ``twill`` 0 gives a
    plain weave, 1 a two-up-one-down twill; ``rib`` draws the vertical columns of a jersey instead."""
    n = Nodes(name)
    uv = n("UVMap", uv_map="pattern").outputs[0]
    s = n("SeparateXYZ", {0: uv}).outputs
    x, y = n.m("DIVIDE", s[0], pitch), n.m("DIVIDE", s[1], pitch)
    if rib:                                                         # columns of small V stitches
        col = n.m("ABSOLUTE", n.m("SINE", n.m("MULTIPLY", x, np.pi)))
        slant = n.m("MULTIPLY", n.m("PINGPONG", x, 0.5), 1.4)
        loop = n.m("ABSOLUTE", n.m("SINE", n.m("MULTIPLY", n.m("ADD", n.m("MULTIPLY", y, 1.3), slant), np.pi)))
        height = n.m("ADD", n.m("MULTIPLY", col, 0.65), n.m("MULTIPLY", loop, 0.35))
        over = height
    else:
        fx, fy = n.m("FLOOR", x), n.m("FLOOR", y)
        if weave == "oxford":
            fx = n.m("FLOOR", n.m("MULTIPLY", x, .5))
            fy = n.m("FLOOR", n.m("MULTIPLY", y, .5))
        if weave == "herringbone":
            fx = n.m("PINGPONG", fx, 9.)
        if weave == "plain":
            twill = 0
        if weave == "nailhead":
            fx = n.m("FLOOR", n.m("MULTIPLY", x, .5))
            twill = 0
        if weave == "sateen":
            fy = n.m("MULTIPLY", fy, 2.)
        step = 5. if weave == "sateen" else 3.0 if twill else 2.0
        phase = n.m("FLOORED_MODULO", n.m("ADD" if not twill else "SUBTRACT", fx, fy), step)
        warp = n.m("GREATER_THAN", phase, 0.5)                      # 1 where the warp lies on top
        px = n.m("SINE", n.m("MULTIPLY", n.m("FRACT", x), np.pi))
        py = n.m("SINE", n.m("MULTIPLY", n.m("FRACT", y), np.pi))
        up = n.m("MULTIPLY", px, n.m("ADD", 0.6, n.m("MULTIPLY", py, 0.4)))
        down = n.m("MULTIPLY", py, n.m("ADD", 0.6, n.m("MULTIPLY", px, 0.4)))
        height = n.m("ADD", n.m("MULTIPLY", warp, up), n.m("MULTIPLY", n.m("SUBTRACT", 1.0, warp), down))
        over = n.m("ADD", n.m("MULTIPLY", warp, 0.75), 0.25)
    blotch = n("TexNoise", {"Vector": uv, "Scale": 900.0, "Detail": 2.0}).outputs[0]
    dirt = n("TexNoise", {"Vector": uv, "Scale": 9.0, "Detail": 4.0}).outputs[0]
    # seams: cloth lies double for the allowance, and is drawn in along the stitching line itself
    seam = n("Attribute", attribute_name="seam_d").outputs["Fac"]
    hem = n("Attribute", attribute_name="hem_d").outputs["Fac"]
    smooth = lambda v, a, b: n("MapRange", {0: v, 1: a, 2: b, 3: 1.0, 4: 0.0}, interpolation_type="SMOOTHSTEP").outputs[0]
    groove = smooth(seam, 0.0001, 0.0013)
    double = smooth(seam, 0.0060, 0.0110)
    depth = .012 if weave == "denim" else .021
    turned = smooth(hem, depth - .001, depth + .001)
    big = n.m("ADD", n.m("MULTIPLY", double, 0.00012), n.m("SUBTRACT", n.m("MULTIPLY", turned, 0.0004), n.m("MULTIPLY", groove, 0.0004)))
    distance = n("CameraData").outputs["View Distance"]
    far = n.m("MAXIMUM", fine, smooth(distance, .45, 1.6))
    small = n.m("MULTIPLY", n.m("MULTIPLY", height, relief * pitch), far)
    bump = n("Bump", {"Height": n.m("ADD", big, small), "Strength": 1.0, "Distance": 1.0})
    tone = n.m("ADD", 0.80, n.m("ADD", n.m("MULTIPLY", n.m("SUBTRACT", over, 0.6), n.m("MULTIPLY", far, 0.5)),
                                n.m("ADD", n.m("MULTIPLY", blotch, 0.22), n.m("MULTIPLY", dirt, 0.16))))
    tone = n.m("MULTIPLY", tone, n.m("SUBTRACT", 1.0, n.m("MULTIPLY", groove, 0.18)))
    if stripe:
        line = n.m("LESS_THAN", n.m("FLOORED_MODULO", s[0], 0.004), 0.0007)
        tone = n.m("MULTIPLY", tone, n.m("SUBTRACT", 1.0, n.m("MULTIPLY", line, 0.46)))
    value = n("CombineColor", {0: tone, 1: tone, 2: tone}).outputs[0]
    base = n.mix(1., (*color, 1.), value, "MULTIPLY")
    if weave == "denim":
        fade = n("Attribute", attribute_name="fade").outputs["Fac"]
        gain = n.m("ADD", 1., n.m("MULTIPLY", fade, .85))
        value = n("CombineColor", {0: gain, 1: gain, 2: gain}).outputs[0]
        base = n.mix(1., base, value, "MULTIPLY")
        weft = n.m("MULTIPLY", far, n.m("SUBTRACT", 1., warp))
        base = n.mix(n.m("MULTIPLY", .11, weft), base, (.72, .68, .59, 1.))
    if weave == "oxford":
        # Pair the coloured warp ends over a white filling.
        white = n.m("MULTIPLY", far, n.m("SUBTRACT", 1., warp))
        base = n.mix(white, base, (.88, .86, .82, 1.))
    b = n("BsdfPrincipled", {"Base Color": base, "Roughness": rough, "Sheen Weight": sheen, "Sheen Roughness": 0.4,
                             "Specular IOR Level": 0.25, "Normal": bump.outputs[0]})
    n("OutputMaterial", {"Surface": b.outputs[0]})
    return n.mat


def thread(name, color, metal=False):
    n = Nodes(name)
    b = n("BsdfPrincipled", {"Base Color": (*color, 1), "Roughness": .38 if metal else .7,
                             "Metallic": float(metal), "Sheen Weight": 0. if metal else .3})
    n("OutputMaterial", {"Surface": b.outputs[0]})
    return n.mat


LOOK = {"trousers": dict(color=(0.070, 0.082, 0.105), pitch=0.00055, twill=1, rough=0.85, sheen=0.25, relief=0.35, thick=0.0010, line=(0.13, 0.15, 0.19)),
        "tee": dict(color=(0.62, 0.60, 0.55), pitch=0.0007, twill=0, rough=0.9, sheen=0.2, relief=0.22, rib=True, thick=0.0009, line=(0.60, 0.58, 0.53))}

LOOK.update(
    wide=dict(LOOK["trousers"], color=(0.115, 0.125, 0.110), line=(0.15, 0.16, 0.14), pitch=0.00065),
    oversized=dict(LOOK["tee"], color=(0.37, 0.32, 0.26), line=(0.35, 0.30, 0.24), pitch=0.00085, thick=0.0013),
    shorts=dict(LOOK["trousers"], color=(0.043, 0.063, 0.091), line=(0.06, 0.08, 0.11), twill=0, pitch=0.0004, thick=0.0006),
    tank=dict(LOOK["tee"], color=(0.25, 0.34, 0.35), line=(0.22, 0.31, 0.32), pitch=0.0006),
    shirt=dict(color=(0.52, 0.66, 0.79), pitch=0.00034, twill=0, rough=0.78, sheen=0.24, relief=0.26, thick=0.00065, line=(0.44, 0.57, 0.69)),
    tailored=dict(LOOK["trousers"], color=(0.045, 0.048, 0.058), line=(0.06, 0.065, 0.078), pitch=0.00043, sheen=0.32),
)


def add(d, fine=0.0, close=False, colors=None, offset=None, surfaces=None):
    """Draw the finished clothes, keeping upper meshes and their thickness in ``surfaces`` if given.
    Move by ``offset`` meters. ``fine`` 1 shows single threads (close-ups only)."""
    if offset is not None:
        d = {k: d[k] + offset if k.endswith("_v") else d[k] for k in d.keys()}
    camera = bpy.context.scene.camera
    detail = close or fine or camera is None or np.linalg.norm(np.array(camera.matrix_world.translation) - d["body_v"].mean(0)) < 4
    quads = d["body_quads"][d["body_skin"][d["body_quads"]].all(axis=1)]
    made, finished, coat = [], {}, None
    if d.get("jacket", False):
        from .jacket import Jacket
        finished = {g: Finished(d, g, rounds=2) for g in ("tee", "trousers")}
        trim = list(finished["tee"].shirt(detail))
        tie = (colors or {}).get("shirt", {}).get("tie")
        coat = Jacket(finished["tee"], finished["trousers"], trim, tie, detail)
    for g in ("trousers", "tee"):
        if g + "_v" not in d:
            continue
        style = str(d.get(g + "_style", g))
        k = dict(LOOK.get(style, LOOK[g]))
        k.update((colors or {}).get(style, (colors or {}).get(g, {})))
        k.pop("tie", None)
        contrast = k.pop("binding", (.04, .05, .09) if style == "tank" else (.82, .81, .79))
        if style in ("tank", "shorts"):
            k.update(rough=.49, sheen=.32, rib=True, pitch=.00043, thick=.00055)
        if style == "tee":
            k.update(pitch=.00078, thick=.0011)
        if style == "shirt" and coat:
            k.update(pitch=.00025, rough=.68, sheen=.16)
        if style == "shirt" and not coat:
            k.update(weave="oxford", pitch=.00042)
        elif style == "wide":
            k.update(weave="sateen", pitch=.00044, rough=.64, sheen=.34)
        elif style == "trousers":
            k.update(weave="denim", pitch=.00068, twill=1, thick=.0012, line=(.44, .188, .046))
        elif style == "tailored" and not coat:
            k.update(rough=.92, sheen=.42, pitch=.00051)
        thick, tone = k.pop("thick"), k.pop("line")
        f = finished.get(g) or Finished(d, g, body=(d["body_v"], quads), rounds=2)
        show = (coat.show if g == "tee" else coat.legs) if coat else getattr(f, "show", slice(None))
        ob = mesh(g, f.v, f.tri[show])
        if surfaces is not None and g == "tee":
            surfaces.append((f.v, f.tri[show], thick))
        lay = ob.data.uv_layers.new(name="pattern")
        lay.data.foreach_set("uv", f.uv[show].reshape(-1, 2).astype(np.float32).ravel())
        for key in ("seam_d", "hem_d"):
            ob.data.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", getattr(f, key).astype(np.float32))
        if hasattr(f, "fade"):
            ob.data.attributes.new("fade", "FLOAT", "POINT").data.foreach_set("value", f.fade.astype(np.float32))
        material = cloth(g, fine=fine, **k)
        if coat and g == "trousers":
            wool = material
            k_wool = k
            if colors and "jacket" in colors:
                coat_style = dict(k, **colors["jacket"])
                coat_style.pop("line", None)
                k_wool = coat_style
                wool = cloth("jacket", fine=fine, **coat_style)
        ob.data.materials.append(material)
        if close:
            sub = ob.modifiers.new("round", "SUBSURF"); sub.levels = sub.render_levels = 1
            sub.uv_smooth = "NONE"
        sol = ob.modifiers.new("thickness", "SOLIDIFY"); sol.thickness = thick; sol.offset = 0.0; sol.use_rim = True
        if style == "trousers":
            # Solidify turns the inside faces over, so Backfacing cannot identify them.
            weft = dict(k, weave="", color=tuple(.32 + .5 * c for c in k["color"]))
            ob.data.materials.append(cloth("weft", fine=fine, **weft))
            sol.material_offset = 1
        edge = ob.modifiers.new("edge", "EDGE_SPLIT"); edge.split_angle = np.radians(70); edge.use_edge_sharp = False       # or the rim's own normals darken the last row of cloth in dots
        curves = bpy.data.curves.new(g + "_thread", "CURVE")
        curves.dimensions = "3D"; curves.bevel_depth = 0.00022; curves.bevel_resolution = 2
        for p in (() if coat or not detail else f.stitches()):
            sp = curves.splines.new("POLY"); sp.points.add(len(p) - 1)
            sp.points.foreach_set("co", np.c_[p, np.ones(len(p))].ravel().astype(np.float32))
        curves.materials.append(thread(g + "_thread", tone))
        t = bpy.data.objects.new(g + "_thread", curves); bpy.context.scene.collection.objects.link(t)
        made += [ob, t]
        parts = list(f.details(detail))
        if style == "shirt":
            parts.extend(coat.visible(trim) if coat else f.shirt(detail))
        pearl = thread("button", (.82, .84, .85)) if style == "shirt" else None
        copper = thread("copper", (.46, .16, .06), metal=True) if style == "trousers" else None
        tape = thread("binding", contrast) if style in ("tank", "shorts") else None
        rib = None
        for name, v, tri in parts:
            if not len(tri):
                continue
            part = mesh(name, v, tri)
            made.append(part)
            mat = material
            if name in ("edge", "stitch", "thread"):
                mat = curves.materials[0]
            elif name == "rib":
                if rib is None:
                    rib = cloth("rib", fine=fine, **dict(k, pitch=.00145, relief=.37))
                mat = rib
            elif name in ("binding", "cord", "chest band"):
                mat = tape
            elif name == "waist button" and style == "trousers":
                mat = thread("tack", (.36, .33, .29), metal=True)
            elif name == "rivet":
                mat = copper
            elif name.endswith("button"):
                mat = pearl or thread("horn", (.042, .032, .026))
            part.data.materials.append(mat)
            thickness = 0.
            if mat == material or name in ("binding", "rib"):
                _, uv = f.patterns.get(id(v), (None, None))
                uv = f.grain.get(id(v), uv)
                uv = uv[tri] if uv is not None else v[tri][:, :, ::2]
                part.data.uv_layers.new(name="pattern").data.foreach_set("uv", uv.astype(np.float32).ravel())
                for attr in ("seam_d", "hem_d"):
                    part.data.attributes.new(attr, "FLOAT", "POINT").data.foreach_set("value", np.ones(len(v), np.float32))
                rim = part.modifiers.new("turned edge", "SOLIDIFY")
                thickness = 2 * thick if name in ("stand", "fall") else .001
                rim.thickness = thickness
                rim.offset = 0.
            if surfaces is not None and g == "tee":
                surfaces.append((v, tri, thickness))
    if coat:
        thick = 0.0016
        horn = thread("horn", (0.016, 0.014, 0.013))
        pick = thread("pick", tuple(.72 * x for x in k_wool["color"]))
        knit = cloth("knit", (.035, .024, .032), .0011, 0, .72, .22, .30, rib=True) if coat.tie else None
        for name, v, tri in coat.pieces():
            ob = mesh(name, v, tri)
            made.append(ob)
            if name in ("horn", "coat button", "pick", "buttonhole", "thread"):
                if surfaces is not None:
                    surfaces.append((v, tri, 0.0))
                ob.data.materials.append(pick if name in ("pick", "thread") else horn)
                continue
            ob.data.materials.append(knit if name == "tie" else wool)
            uv = coat.pattern() if name == "jacket" else v[tri][:, :, ::2]
            ob.data.uv_layers.new(name="pattern").data.foreach_set("uv", uv.astype(np.float32).ravel())
            for attr in ("seam_d", "hem_d"):
                values = getattr(coat, attr) if name == "jacket" else np.ones(len(v))
                ob.data.attributes.new(attr, "FLOAT", "POINT").data.foreach_set("value", values.astype(np.float32))
            rim = ob.modifiers.new("wool", "SOLIDIFY")
            rim.thickness = thick if name == "jacket" else 1.6 * thick
            if surfaces is not None:
                surfaces.append((v, tri, rim.thickness))
            rim.offset = 0.0
            edge = ob.modifiers.new("edge", "EDGE_SPLIT")
            edge.split_angle = np.radians(70)
            edge.use_edge_sharp = False
    return made
