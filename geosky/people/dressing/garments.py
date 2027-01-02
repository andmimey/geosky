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
        step = 4. if weave == "denim" else 5. if weave == "sateen" else 3.0 if twill else 2.0
        phase = n.m("FLOORED_MODULO", n.m("ADD" if not twill else "SUBTRACT", fx, fy), step)
        warp = n.m("GREATER_THAN", phase, 0.5)                      # 1 where the warp lies on top
        px = n.m("SINE", n.m("MULTIPLY", n.m("FRACT", x), np.pi))
        py = n.m("SINE", n.m("MULTIPLY", n.m("FRACT", y), np.pi))
        up = n.m("MULTIPLY", px, n.m("ADD", 0.6, n.m("MULTIPLY", py, 0.4)))
        down = n.m("MULTIPLY", py, n.m("ADD", 0.6, n.m("MULTIPLY", px, 0.4)))
        height = n.m("ADD", n.m("MULTIPLY", warp, up), n.m("MULTIPLY", n.m("SUBTRACT", 1.0, warp), down))
        over = n.m("ADD", n.m("MULTIPLY", warp, 0.75), 0.25)
    # Resolve yarns at arm's length, then keep only the larger structures.
    # Even a close-up material can be seen from a second, distant camera.
    add = lambda a, b: n.m("ADD", a, b)
    mul = lambda a, b: n.m("MULTIPLY", a, b)
    def noise(scale, stretch=1., detail=1.):
        at = uv if stretch == 1 else n("CombineXYZ", {0: s[0], 1: mul(s[1], stretch)}).outputs[0]
        return add(-.5, n("TexNoise", {"Vector": at, "Scale": scale, "Detail": detail}).outputs[0])
    def smooth(v, a, b):
        return n("MapRange", {0: v, 1: a, 2: b, 3: 1., 4: 0.}, interpolation_type="SMOOTHSTEP").outputs[0]
    distance = n("CameraData").outputs["View Distance"]
    yarn = smooth(distance, .32 + .2 * fine, min(1.5, 1850 * pitch + .28) + .22 * fine)
    fleck = smooth(distance, .65, 2.35)
    wool = weave in ("lambswool", "plain", "nailhead", "herringbone", "flannel", "worsted")
    denim = weave == "denim"
    fiber = noise(1750, .57 if wool else .9, 0.)
    nap = noise(620, .48 if wool else 1.)
    tone = add(1., mul(.14, noise(18)))
    tone = add(tone, mul(fleck, mul(.68 if wool else .32, nap)))
    tone = add(tone, mul(yarn, mul(.76 if wool else .34, fiber)))
    tone = add(tone, mul(yarn, mul(.14 if wool else .31, add(over, -.63))))
    depth = .17 if weave == "flannel" else .32 if wool else .58
    small = mul(yarn, mul(pitch * relief * depth, height))
    small = add(small, mul(yarn, mul(.000095 if wool else .000045, fiber)))
    if rib or denim:
        slub = mul(fleck, noise(930, .065 if denim else .16))
        tone = add(tone, mul(.82 if denim else .38, slub))
        small = add(small, mul(.00012, slub))
    seam = n("Attribute", attribute_name="seam_d").outputs["Fac"]
    hem = n("Attribute", attribute_name="hem_d").outputs["Fac"]
    groove = smooth(seam, .0001, .0013)
    double = smooth(seam, .006, .011)
    depth = .012 if denim else .021
    turned = smooth(hem, depth - .001, depth + .001)
    big = add(mul(double, .00012), add(mul(turned, .0004), mul(groove, -.0004)))
    # Little dips between needle holes. Break up the turned edge too.
    edge = smooth(hem, 0., .003)
    row = smooth(n.m("ABSOLUTE", add(hem, -depth)), 0., .002)
    near = n.m("MAXIMUM", row, smooth(seam, .001, .004))
    needle = n.m("SINE", mul(1848., add(s[0], s[1])))
    big = add(big, mul(.000065, mul(near, mul(fleck, needle))))
    big = add(big, mul(.00032, mul(edge, noise(190))))
    tone = mul(tone, add(1., mul(groove, -.18)))
    if weave == "fleece":
        small = mul(.68, small)
        tone = add(tone, mul(.24, mul(fleck, noise(710., .6))))
        big = mul(groove, -.00058)
    if weave == "poplin":
        small = add(small, mul(yarn, mul(.000036, n.m("SINE", mul(4 * np.pi, y)))))
    if weave == "crepe":
        grain = mul(fleck, noise(1260., 1., 2.))
        small = add(small, mul(.00021, grain))
        tone = add(tone, mul(.46, grain))
    if weave == "lambswool":
        # Flecks of carded yarn and a soft halo even where the stitches merge.
        tone = mul(tone, add(1., mul(.46, noise(135, .72, 3.))))
        big = mul(groove, -.0007)
    if stripe:
        line = n.m("LESS_THAN", n.m("FLOORED_MODULO", s[0], .004), .0007)
        tone = mul(tone, add(.92, mul(smooth(distance, 1., 3.), add(.08, mul(-.46, line)))))
    if denim:
        # A diagonal float remains legible after the individual ends merge.
        diagonal = n.m("SINE", mul(2 * np.pi / 4, n.m("SUBTRACT", x, y)))
        twill = mul(fleck, diagonal)
        tone = add(tone, mul(.21, twill))
        small = add(small, mul(.000038, twill))
        fade = n("Attribute", attribute_name="fade").outputs["Fac"]
        rope = n.m("SINE", add(mul(680., add(s[0], s[1])), mul(6., noise(80))))
        worn = mul(n.m("MAXIMUM", near, edge), add(.39, mul(.34, mul(smooth(distance, 1.8, 4.), rope))))
        tone = mul(tone, add(1., add(worn, mul(fade, .92))))
        color = .78 * np.asarray(color) + .22 * np.mean(color)
    value = n("CombineColor", {0: tone, 1: tone, 2: tone}).outputs[0]
    base = n.mix(1., (*color, 1.), value, "MULTIPLY")
    if denim or weave == "oxford":
        # Keep the average amount of undyed filling as the weave fades.
        white = add(.25 if denim else .5, mul(yarn, n.m("SUBTRACT", .75 if denim else .5, warp)))
        if not denim:
            white = add(white, mul(.66, mul(fleck, noise(890, .24))))
        base = n.mix(mul(.095 if denim else .6, white), base, (.88, .86, .82, 1.))
    bump = n("Bump", {"Height": add(big, small), "Strength": 1., "Distance": 1.})
    b = n("BsdfPrincipled", {"Base Color": base, "Roughness": .96 if wool else max(.79, rough),
                             "Sheen Weight": .52 if weave == "lambswool" else .38 if weave == "flannel" else .28 if wool else min(sheen, .13), "Sheen Roughness": .78 if wool else .65,
                             "Specular IOR Level": .055 if wool else .15, "Normal": bump.outputs[0]})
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
    shirt_dress=dict(LOOK["tee"], rib=False, weave="poplin", pitch=.00029, relief=.21, thick=.00072),
    dress_skirt=dict(LOOK["tee"], rib=False, weave="poplin", pitch=.00029, relief=.21, thick=.00072),
    skirt=dict(LOOK["trousers"], weave="crepe", pitch=.0004, rough=.95, relief=.35, thick=.00083),
    tracksuit=dict(LOOK["tee"], pitch=.00063, rough=.66, relief=.24, thick=.0016),
    track_pants=dict(LOOK["tee"], pitch=.00063, rough=.66, relief=.24, thick=.0016),
    hoodie=dict(LOOK["tee"], weave="fleece", pitch=.00092, relief=.22, thick=.0028),
    sweater=dict(LOOK["tee"], weave="lambswool", pitch=.0021, relief=.51, thick=.0034),
    wide=dict(LOOK["trousers"], color=(0.115, 0.125, 0.110), line=(0.15, 0.16, 0.14), pitch=0.00065),
    oversized=dict(LOOK["tee"], color=(0.37, 0.32, 0.26), line=(0.35, 0.30, 0.24), pitch=0.00085, thick=0.0013),
    shorts=dict(LOOK["trousers"], color=(0.043, 0.063, 0.091), line=(0.06, 0.08, 0.11), twill=0, pitch=0.0004, thick=0.0006),
    tank=dict(LOOK["tee"], color=(0.25, 0.34, 0.35), line=(0.22, 0.31, 0.32), pitch=0.0006),
    shirt=dict(color=(0.52, 0.66, 0.79), pitch=0.00034, twill=0, rough=0.78, sheen=0.24, relief=0.26, thick=0.00065, line=(0.44, 0.57, 0.69)),
    tailored=dict(LOOK["trousers"], color=(0.045, 0.048, 0.058), line=(0.06, 0.065, 0.078), pitch=0.00043, sheen=0.32),
)


def _round(ob, thickness):
    """Roll the rim made by Solidify, leaving the folds alone."""
    bevel = ob.modifiers.new("folded edge", "BEVEL")
    bevel.width = .38 * thickness
    bevel.segments = 3
    bevel.limit_method = "ANGLE"
    bevel.angle_limit = np.radians(65)
    bevel.use_clamp_overlap = True


def add(d, fine=0.0, close=False, colors=None, offset=None, surfaces=None, look=None):
    """Draw the finished clothes, keeping upper meshes and their thickness in ``surfaces`` if given.
    Move by ``offset`` meters. ``fine`` 1 shows single threads (close-ups only)."""
    if offset is not None:
        d = {k: d[k] + offset if k.endswith("_v") else d[k] for k in d.keys()}
    camera = bpy.context.scene.camera
    detail = close or fine or camera is None or np.linalg.norm(np.array(camera.matrix_world.translation) - d["body_v"].mean(0)) < 4
    quads = d["body_quads"][d["body_skin"][d["body_quads"]].all(axis=1)]
    made, finished, coat = [], {}, None
    bottom = (colors or {}).get(str(d.get("trousers_style", "trousers")), (colors or {}).get("trousers", {}))
    folds = bottom.get("folds", 1.)
    belt = bottom.get("belt")
    if str(d.get("trousers_style")) == "dress_skirt" and belt is None:
        belt = (.064, .034, .022)
    if str(d.get("tee_style")) in ("shirt", "shirt_dress") and str(d.get("trousers_style")) in ("tailored", "skirt", "dress_skirt"):
        finished = {g: Finished(d, g, rounds=2, folds=folds) for g in ("tee", "trousers")}
        shirt, legs = finished["tee"], finished["trousers"]
        legs.belt = belt is not None
        if d.get("jacket", False):
            from .jacket import Jacket
            tie = (colors or {}).get("shirt", {}).get("tie")
            # Block the coat on the full shirt tails before tucking them away.
            coat = Jacket(shirt, legs, list(shirt.shirt(False)), tie, detail, look)
        shirt.tuck(legs)
    for g in ("trousers", "tee"):
        if g + "_v" not in d:
            continue
        style = str(d.get(g + "_style", g))
        k = dict(LOOK.get(style, LOOK[g]))
        k.update((colors or {}).get(style, (colors or {}).get(g, {})))
        k.pop("tie", None)
        k.pop("belt", None)
        k.pop("folds", None)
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
            k.update(weave="denim", pitch=.00068, twill=1, thick=.0012, line=(.56, .265, .068))
        elif style == "tailored" and not coat:
            k.update(weave="flannel", rough=.92, sheen=.42, pitch=.00051)
        elif style == "tailored":
            k.setdefault("weave", "worsted")
        thick, tone = k.pop("thick"), k.pop("line")
        f = finished.get(g) or Finished(d, g, body=(d["body_v"], quads), rounds=2, folds=folds)
        parts = list(f.details(detail))       # double seams mark their wear before the attributes go on
        show = (coat.show & f.show if g == "tee" else coat.legs) if coat else getattr(f, "show", slice(None))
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
        _round(ob, thick)
        edge = ob.modifiers.new("edge", "EDGE_SPLIT"); edge.split_angle = np.radians(70); edge.use_edge_sharp = False       # or the rim's own normals darken the last row of cloth in dots
        curves = bpy.data.curves.new(g + "_thread", "CURVE")
        curves.dimensions = "3D"; curves.bevel_depth = 0.00022; curves.bevel_resolution = 2
        for p in (() if coat or not detail else f.stitches()):
            sp = curves.splines.new("POLY"); sp.points.add(len(p) - 1)
            sp.points.foreach_set("co", np.c_[p, np.ones(len(p))].ravel().astype(np.float32))
        curves.materials.append(thread(g + "_thread", tone))
        t = bpy.data.objects.new(g + "_thread", curves); bpy.context.scene.collection.objects.link(t)
        made += [ob, t]
        if f.buttoned:
            parts.extend(coat.visible(f.shirt(detail)) if coat else f.shirt(detail))
        pearl = thread("button", (.82, .84, .85)) if style in ("shirt", "shirt_dress", "dress_skirt") else None
        copper = thread("copper", (.46, .16, .06), metal=True) if style == "trousers" else None
        tape = thread("binding", contrast) if style in ("tank", "shorts", "tracksuit") else None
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
            elif name in ("drawstring", "hood seam"):
                mat = thread(name, tone)
            elif name in ("tip", "zipper"):
                mat = thread(name, (.12, .11, .10), metal=True)
            elif name in ("binding", "cord", "chest band"):
                mat = tape
            elif name == "waist button" and style == "trousers":
                mat = thread("tack", (.36, .33, .29), metal=True)
            elif name == "belt":
                mat = thread("leather", belt)
            elif name == "buckle":
                mat = thread("buckle", (.46, .43, .37), metal=True)
            elif name == "rivet":
                mat = copper
            elif name.endswith("button"):
                mat = pearl or thread("horn", (.042, .032, .026))
            part.data.materials.append(mat)
            thickness = 0.
            if mat == material or name in ("binding", "rib", "belt"):
                _, uv = f.patterns.get(id(v), (None, None))
                uv = f.grain.get(id(v), uv)
                uv = uv[tri] if uv is not None else v[tri][:, :, ::2]
                part.data.uv_layers.new(name="pattern").data.foreach_set("uv", uv.astype(np.float32).ravel())
                for attr in ("seam_d", "hem_d"):
                    values = f.patch_edge.get(id(v)) if attr == "seam_d" else None
                    values = np.ones(len(v)) if values is None else values
                    part.data.attributes.new(attr, "FLOAT", "POINT").data.foreach_set("value", values.astype(np.float32))
                rim = part.modifiers.new("turned edge", "SOLIDIFY")
                thickness = 2 * thick if name in ("stand", "fall") or name == "belt" else .001
                if style == "hoodie":
                    thickness = .0026
                if name == "rib" and style == "sweater":
                    thickness = .0036
                rim.thickness = thickness
                rim.offset = 0.
                if name in ("stand", "fall", "placket", "sleeve placket", "belt", "leg patch", "rib"):
                    _round(part, thickness)
                if id(v) in f.patch_fade:
                    part.data.attributes.new("fade", "FLOAT", "POINT").data.foreach_set("value", f.patch_fade[id(v)].astype(np.float32))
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
            if name in ("horn", "coat button", "pick", "buttonhole", "lower hole", "thread"):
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
            _round(ob, rim.thickness)
            edge = ob.modifiers.new("edge", "EDGE_SPLIT")
            edge.split_angle = np.radians(70)
            edge.use_edge_sharp = False
    return made
