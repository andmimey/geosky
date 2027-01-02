"""Put the eyes, lips and hair of a person on its body in Blender: meshes, curves and their materials.

    from geosky.people import eyes, face, hair, surface
    person, _ = eyes.settle(surface.Figure.from_model(model, identity), look_at=camera)
    parts = eyes.parts(person)
    body = ...                                                  # a mesh object with person.vertices and person.quads
    face.add_parts(body, parts)
    materials = face.eye_materials(iris_radius=parts.iris_radius)      # give "eye_interior" and "eye_exterior" to the globes
    strands = hair.grow(person, parts.lids)
    face.add_hair(body, hair.thin(strands, distance))           # again for another distance: it replaces the old hair

The skin is not made here. All shapes come from ``eyes.py`` and ``hair.py``, which need no Blender.
"""

from __future__ import annotations

import bpy
import numpy as np

from ..scene import use_nodes
from .features import rings
from .eyes import EyeParams
from .surface import MM


# ---------------------------------------------------------------- nodes
def _socket(v):
    return isinstance(v, bpy.types.NodeSocket)


class _Nodes:
    """Short names for the shader nodes used here."""

    def __init__(self, mat):
        use_nodes(mat)
        self.t = mat.node_tree
        self.n = self.t.nodes
        self.n.clear()

    def link(self, out, into):
        self.t.links.new(out, into)

    def node(self, kind, **props):
        new = self.n.new(kind)
        ins = props.pop("ins", {})
        for k, v in props.items():
            setattr(new, k, v)
        for k, v in ins.items():
            sock = new.inputs[k]
            if _socket(v):
                self.link(v, sock)
            else:
                sock.default_value = v
        return new

    def attr(self, name, out="Fac"):
        return self.node("ShaderNodeAttribute", attribute_name=name).outputs[out]

    def math(self, op, a, b=None, c=None, clamp=False):
        new = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if _socket(v):
                self.link(v, new.inputs[i])
            else:
                new.inputs[i].default_value = v
        return new.outputs[0]

    def ramp(self, v, lo, hi, to_lo=0.0, to_hi=1.0, smooth=True):
        new = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
        self.link(v, new.inputs["Value"])
        for k, x in (("From Min", lo), ("From Max", hi), ("To Min", to_lo), ("To Max", to_hi)):
            new.inputs[k].default_value = x
        return new.outputs["Result"]

    def mix(self, fac, a, b):
        new = self.node("ShaderNodeMix", data_type="RGBA")
        for sock, v in ((new.inputs["Factor"], fac), (new.inputs["A"], a), (new.inputs["B"], b)):
            if _socket(v):
                self.link(v, sock)
            else:
                sock.default_value = v if not isinstance(v, tuple) or len(v) == 4 else (*v, 1.0)
        return new.outputs["Result"]

    def vec(self, x, y, z):
        return self.node("ShaderNodeCombineXYZ", ins={0: x, 1: y, 2: z}).outputs[0]

    def vmath(self, op, a, b=None):
        new = self.node("ShaderNodeVectorMath", operation=op)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if _socket(v):
                self.link(v, new.inputs[i])
            else:
                new.inputs[i].default_value = v
        return new.outputs[0]

    def voronoi(self, vec, scale, feature="F1", out="Distance", randomness=1.0):
        new = self.node("ShaderNodeTexVoronoi", feature=feature, ins={"Vector": vec, "Scale": scale, "Randomness": randomness})
        return new.outputs[out]

    def noise(self, vec, scale, detail=3.0, out="Fac"):
        new = self.node("ShaderNodeTexNoise", ins={"Vector": vec, "Scale": scale, "Detail": detail})
        return new.outputs[out]

    def out(self, surface, displacement=None):
        o = self.node("ShaderNodeOutputMaterial")
        self.link(surface, o.inputs["Surface"])
        if displacement is not None:
            self.link(displacement, o.inputs["Displacement"])

    def unseen_by_light(self, shader):
        """Clear for shadow and diffuse rays, so wet films do not darken what is under them."""
        clear = self.node("ShaderNodeBsdfTransparent")
        lp = self.node("ShaderNodeLightPath")
        fac = self.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
        m = self.node("ShaderNodeMixShader")
        self.link(fac, m.inputs[0])
        self.link(shader, m.inputs[1])
        self.link(clear.outputs[0], m.inputs[2])
        return m.outputs[0]


# ---------------------------------------------------------------- materials
def _material(name):
    return bpy.data.materials.get(name) or bpy.data.materials.new(name)


class _Made:
    """Materials by name, each made once."""

    def __init__(self):
        self.all = {}

    def new(self, name):
        self.all[name] = _material(name)
        return self.all[name]


def eye_materials(params: EyeParams | None = None, iris_radius: float = 0.00527) -> dict:
    """Name to material for everything ``eyes.parts`` builds, and for the globes: "eye_interior" for the body's faces in the
    group eye_interiors, "eye_exterior" for eye_exteriors, "teeth_gums" and "tongue"."""
    params, made = params or EyeParams(), _Made()
    dark = float(np.clip((params.skin - 0.25) / 0.65, 0, 1))                         # changes nothing on light skin
    toward = lambda color, to: tuple(np.array(color[:3]) * (1 - dark + dark * np.array(to)))
    Ri = float(iris_radius)
    veins_amount = params.veins
    # ---- the globe under the clear shell: sclera, iris, pupil
    g = _Nodes(made.new("eye_interior"))
    P = g.attr("eye_place", "Vector")
    side = g.attr("eye_side")
    sep = g.node("ShaderNodeSeparateXYZ", ins={0: P})
    x, y = sep.outputs[0], sep.outputs[1]
    d = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", x, x), g.math("MULTIPLY", y, y)))
    r = g.math("DIVIDE", d, Ri)
    dn = g.math("MAXIMUM", d, 1e-7)
    cx, sy = g.math("DIVIDE", x, dn), g.math("DIVIDE", y, dn)
    seed = g.math("MULTIPLY", side, 3.7)
    # ---- iris
    offset, radius, strength, edge, darkness = rings(params.seed)
    iris_seed = g.math("ADD", seed, offset) if offset else seed
    polar = g.vec(g.math("MULTIPLY", cx, 6.0), g.math("MULTIPLY", sy, 6.0), g.math("ADD", g.math("MULTIPLY", r, 0.7), iris_seed))
    ring = g.vec(g.math("MULTIPLY", cx, 2.0), g.math("MULTIPLY", sy, 2.0), iris_seed)
    # Coarse bundles survive a portrait where the individual fibres disappear.
    fibre = g.noise(polar, 2.4 + .045 * offset if params.seed else 7., 6.0)
    fine = g.noise(polar, 19.0, 3.0)
    wob = g.math("SUBTRACT", g.noise(ring, 2.2, 2.0), 0.5)
    iris = np.array(params.iris[:3])
    glow = min(1.0, float(iris.mean()) / 0.08)                                       # a dark iris has no pale heart
    if params.seed:
        inner = tuple(np.clip(iris * [2.1, 1.75, 1.35] + glow * np.array([.06, .026, 0]), 0, 1))
        c = g.mix(g.ramp(r, radius - .08, radius + .2), inner, tuple(iris))
    else:
        inner = tuple(np.clip(iris * 1.45 + glow * np.array([0.14, 0.08, 0.0]), 0, 1))
        c = g.mix(g.ramp(r, 0.36, 0.62), inner, tuple(iris))
    coll_r = g.math("ADD", radius, g.math("MULTIPLY", wob, 0.14))                      # collarette: a wavy pale ring
    coll = g.math("MULTIPLY", g.ramp(g.math("ABSOLUTE", g.math("SUBTRACT", r, coll_r)), 0.0, 0.07, 1.0, 0.0), strength)
    c = g.mix(coll, c, tuple(np.clip(iris * 2.1 + glow * np.array([0.12, 0.08, 0.02]), 0, 1)))
    if params.seed:
        c = g.mix(g.ramp(fibre, .36, .58), tuple(iris * .25), c)
    else:
        c = g.mix(g.ramp(fibre, 0.30, 0.72), tuple(iris * 0.42), c)
    c = g.mix(g.math("MULTIPLY", g.ramp(fine, 0.5, 0.75), 0.35), c, tuple(np.clip(iris * 1.9, 0, 1)))
    crypt = g.math("MULTIPLY", g.ramp(g.noise(polar, 2.6, 2.0), 0.52, 0.70), g.ramp(r, 0.50, 0.62))
    c = g.mix(g.math("MULTIPLY", crypt, 0.55), c, tuple(iris * 0.25))
    dull = params.dullness
    if dull:
        grey = tuple(.37 * iris + .63 * iris.mean())
        c = g.mix(.69*dull, c, grey)
    rim = tuple(iris * .09) if params.seed else (0.025, 0.028, 0.03, 1.0)
    c = g.mix(g.math("MULTIPLY", g.ramp(r, edge - .09*dull, 1.0), darkness * (1 - .81*dull)), c, rim)
    if params.seed:
        # Soft occlusion below the upper lid, in addition to the cast shadow.
        top = 1 - params.upper_cover * MM / Ri
        shade = g.ramp(g.math("DIVIDE", y, Ri), top - .68, top, 0., .43)
        c = g.mix(shade, c, (0., 0., 0.))
    pd = params.pupil / 1.13                                            # the cornea magnifies the pupil by about 13%
    pr = g.math("DIVIDE", g.math("ADD", pd * MM / 2, g.math("MULTIPLY", side, -0.15 * MM / 4)), Ri)
    pr = g.math("MULTIPLY", pr, g.math("ADD", 1.0, g.math("MULTIPLY", wob, 0.10)))   # never a perfect circle
    ruff = g.ramp(g.math("SUBTRACT", r, pr), 0.0, 0.035, 1.0, 0.0)
    c = g.mix(g.math("MULTIPLY", ruff, 0.8), c, (0.035, 0.02, 0.012, 1.0))           # pupillary ruff
    pupil = g.ramp(g.math("SUBTRACT", r, pr), -0.012, 0.012, 1.0, 0.0)
    c = g.mix(pupil, c, (0.0, 0.0, 0.0, 1.0))
    iris_h = g.math("ADD", g.math("MULTIPLY", fibre, 0.6), g.math("MULTIPLY", fine, 0.4))
    # ---- sclera
    cor = g.node("ShaderNodeSeparateXYZ", ins={0: g.attr("eye_corner", "Vector")})
    near_med = g.ramp(cor.outputs[0], 0.0020, 0.0110, 1.0, 0.0)
    near_lat = g.ramp(cor.outputs[1], 0.0010, 0.0090, 1.0, 0.0)
    far = g.ramp(r, 1.5, 2.6)
    white = g.mix(g.math("MULTIPLY", far, 0.55), (0.56, 0.53, 0.50, 1.0), (0.56, 0.43, 0.33, 1.0))      # yellower away from the iris
    white = g.mix(g.math("MULTIPLY", g.noise(P, 240.0, 3.0), 0.25), white, (0.46, 0.45, 0.47, 1.0))     # faint grey-blue patches
    white = g.mix(g.math("MULTIPLY", near_med, .80 - .46*dull), white, (0.56, 0.25, 0.20, 1.0))                   # pink conjunctiva at the inner corner
    white = g.mix(g.math("MULTIPLY", near_lat, .65 - .26*dull), white, (0.56, 0.30, 0.24, 1.0))
    lnr = g.math("MULTIPLY", g.math("LOGARITHM", g.math("MAXIMUM", r, 0.5), 2.718), 3.2)
    wig = g.node("ShaderNodeTexNoise", ins={"Vector": g.vec(g.math("MULTIPLY", cx, 3.0), g.math("MULTIPLY", sy, 3.0), g.math("ADD", lnr, seed)), "Scale": 1.6, "Detail": 3.0}).outputs["Color"]
    horiz = g.math("ADD", 0.25, g.math("MULTIPLY", g.math("MULTIPLY", cx, cx), 0.75))                   # vessels come in from the corners
    patch = g.ramp(g.noise(g.vec(cx, sy, seed), 1.3, 2.0), 0.28, 0.66)
    vein = None
    for k, (A, M, w0, w1, gain, r0, r1) in enumerate(((2.3, 1.0, 0.012, 0.060, 1.0, 1.22, 1.9), (5.6, 2.3, 0.02, 0.07, 0.55, 1.12, 1.6), (12.0, 5.0, 0.03, 0.08, 0.3, 1.08, 1.35))):
        V = g.vec(g.math("MULTIPLY", cx, A), g.math("MULTIPLY", sy, A), g.math("ADD", g.math("MULTIPLY", lnr, M), g.math("ADD", seed, 11.0 * k)))
        V = g.vmath("ADD", V, g.vmath("SCALE", wig, None))
        V.node.inputs[3].default_value = 0.55 if k == 0 else 0.35
        dist = g.voronoi(V, 1.0, "DISTANCE_TO_EDGE")
        width = g.ramp(r, r0, 2.6, w0, w1, smooth=False)                             # thin toward the iris
        line = g.math("SUBTRACT", 1.0, g.math("DIVIDE", dist, width), clamp=True)
        line = g.math("MULTIPLY", g.math("MULTIPLY", line, g.ramp(r, r0, r1)), gain)
        vein = line if vein is None else g.math("MAXIMUM", vein, line)
    vein = g.math("MULTIPLY", g.math("MULTIPLY", vein, horiz), g.math("ADD", 0.25, g.math("MULTIPLY", patch, 0.75)))
    white = g.mix(g.math("MULTIPLY", vein, 0.75 * veins_amount, clamp=True), white, (0.45, 0.10, 0.08, 1.0))
    # ---- limbus: iris and white run into each other over about a millimetre, unevenly
    edge = g.math("ADD", r, g.math("MULTIPLY", wob, 0.05))
    is_white = g.ramp(edge, 0.90 - .055*dull, 1.10 + .04*dull)
    white = g.mix(g.ramp(edge, 1.22, 0.98), white, (0.36, 0.37, 0.40, 1.0))          # grey-blue haze where the white thins over the cornea edge
    if dull:
        # Include the pink corners and the pale haze next to the iris.
        white = g.vmath("MULTIPLY", white, (1-.31*dull, 1-.34*dull, 1-.47*dull))
    white = g.vmath("MULTIPLY", white, toward((1, 1, 1), (0.62, 0.57, 0.49)))     # pigment in the white, too
    c = g.mix(is_white, c, white)
    if params.arcus:
        ring = g.math("MULTIPLY", g.ramp(edge, .79, .94), g.ramp(edge, 1.08, .96))
        c = g.mix(g.math("MULTIPLY", ring, .72*params.arcus), c, (.42, .43, .41, 1.))
    bump = g.node("ShaderNodeBump", ins={"Strength": 0.35, "Distance": 0.00006, "Height": g.math("MULTIPLY", iris_h, g.math("SUBTRACT", 1.0, is_white))})
    bsdf = g.node("ShaderNodeBsdfPrincipled", ins={"Base Color": c, "Roughness": g.math("ADD", 0.45, g.math("MULTIPLY", pupil, 0.5)),
                                                   "Subsurface Weight": g.math("MULTIPLY", is_white, 0.7), "Subsurface Radius": (1.0, 0.55, 0.42),
                                                   "Subsurface Scale": 0.0004, "Specular IOR Level": g.math("MULTIPLY", g.math("SUBTRACT", 1.0, pupil), 0.2),
                                                   "Normal": bump.outputs[0]})
    g.out(bsdf.outputs[0])
    # ---- the wet clear shell: cornea and the tear film over the white
    g = _Nodes(made.new("eye_exterior"))
    P = g.attr("eye_place", "Vector")
    sep = g.node("ShaderNodeSeparateXYZ", ins={0: P})
    d = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", sep.outputs[0], sep.outputs[0]), g.math("MULTIPLY", sep.outputs[1], sep.outputs[1])))
    over_white = g.ramp(g.math("DIVIDE", d, Ri), 1.02, 1.25)
    h = g.math("ADD", g.noise(P, 700.0, 2.0), g.math("MULTIPLY", g.noise(P, 2600.0, 2.0), 0.4))
    bump = g.node("ShaderNodeBump", ins={"Strength": g.math("MULTIPLY", over_white, 0.5), "Distance": 0.00004, "Height": h})   # conjunctiva is not optically flat
    # Sharp to look through, but the tear film breaks the mirror up a little: the horizon must not cut the pupil with a ruler.
    film = g.node("ShaderNodeBump", ins={"Strength": 1.0, "Distance": 0.00002, "Height": g.noise(P, 330.0, 2.0), "Normal": bump.outputs[0]})
    see = g.node("ShaderNodeBsdfRefraction", ins={"Color": (1, 1, 1, 1), "Roughness": g.math("MULTIPLY", over_white, 0.06), "IOR": 1.376, "Normal": bump.outputs[0]})
    soft_ = g.node("ShaderNodeBsdfGlossy", ins={"Roughness": params.glare, "Normal": film.outputs[0]})
    sharp = g.node("ShaderNodeBsdfGlossy", ins={"Roughness": 0.03, "Normal": film.outputs[0]})
    both = g.node("ShaderNodeMixShader", ins={0: 0.25})
    g.link(soft_.outputs[0], both.inputs[1])
    g.link(sharp.outputs[0], both.inputs[2])
    glass = g.node("ShaderNodeMixShader", ins={0: g.node("ShaderNodeFresnel", ins={"IOR": 1.376, "Normal": bump.outputs[0]}).outputs[0]})
    g.link(see.outputs[0], glass.inputs[1])
    g.link(both.outputs[0], glass.inputs[2])
    g.out(g.unseen_by_light(glass.outputs[0]))
    # ---- tear meniscus
    g = _Nodes(made.new("tears"))
    water = g.node("ShaderNodeBsdfPrincipled", ins={"Base Color": (1, 1, 1, 1), "Roughness": 0.07, "IOR": 1.336, "Transmission Weight": 1.0})
    g.out(g.unseen_by_light(water.outputs[0]))
    # ---- lid margin: a wet pink film over the skin, fading out past the lash line
    g = _Nodes(made.new("lid_edge"))
    t = g.attr("film_t"); s = g.attr("film_s")
    # over the skin like a stain and a film of water, so any skin shader and any skin tone shows through
    wet = g.ramp(t, 0.22, 0.62, 1.0, 0.0)
    amount = g.math("MULTIPLY", g.ramp(t, 0.15, 0.9, 1.0, 0.0), params.lid_red)
    tint = g.mix(g.noise(g.vec(g.math("MULTIPLY", s, 900.0), g.math("MULTIPLY", t, 3.0), 0.0), 1.0, 3.0), toward((0.95, 0.68, 0.70), (0.92, 1.0, 0.92)), toward((0.98, 0.78, 0.78), (0.92, 1.0, 0.92)))
    glands = g.voronoi(g.vec(g.math("MULTIPLY", s, 1150.0), g.math("MULTIPLY", t, 2.2), 0.0), 1.0, "F1")   # meibomian openings, about 0.9 mm apart
    gl = g.math("MULTIPLY", g.ramp(glands, 0.10, 0.22, 1.0, 0.0), g.ramp(g.math("ABSOLUTE", g.math("SUBTRACT", t, 0.40)), 0.05, 0.12, 1.0, 0.0))
    tint = g.mix(g.math("MULTIPLY", gl, 0.5), tint, (1.0, 0.96, 0.86, 1.0))
    if params.seed:
        # The wet strip catches the sky. Leave a little shadow at the lash roots.
        tint = g.mix(.42, tint, (.50, .31, .30))
    tint = g.mix(amount, (1, 1, 1, 1), tint)
    h = g.math("ADD", g.noise(g.vec(g.math("MULTIPLY", s, 2500.0), g.math("MULTIPLY", t, 5.0), 0.0), 1.0, 3.0), g.math("MULTIPLY", gl, 0.6))
    bump = g.node("ShaderNodeBump", ins={"Strength": 0.5, "Distance": 0.00004, "Height": h})
    through = g.node("ShaderNodeBsdfTransparent", ins={"Color": tint})
    gloss = g.node("ShaderNodeBsdfGlossy", ins={"Color": (1, 1, 1, 1), "Roughness": 0.13, "Normal": bump.outputs[0]})
    fres = g.node("ShaderNodeFresnel", ins={"IOR": 1.38, "Normal": bump.outputs[0]}).outputs[0]
    m = g.node("ShaderNodeMixShader")
    g.link(g.math("MULTIPLY", fres, g.math("MULTIPLY", wet, params.lid_wet), clamp=True), m.inputs[0])
    g.link(through.outputs[0], m.inputs[1])
    g.link(gloss.outputs[0], m.inputs[2])
    g.out(m.outputs[0])
    # ---- the shade line in the fold of the upper lid
    g = _Nodes(made.new("lid_fold"))
    t = g.attr("fold_t"); s_ = g.attr("fold_s")
    line = g.math("MULTIPLY", g.ramp(g.math("ABSOLUTE", t), 0.0, 0.9, 1.0, 0.0), g.math("MULTIPLY", g.ramp(s_, 0.02, 0.35), g.ramp(s_, 0.98, 0.75)))
    line = g.math("MULTIPLY", line, 0.75 * min(1.0, params.fold) ** 1.5)
    g.out(g.node("ShaderNodeBsdfTransparent", ins={"Color": g.mix(line, (1, 1, 1, 1), (0.66, 0.47, 0.43, 1.0))}).outputs[0])
    # ---- caruncle and plica
    for name, base, sss, tr in (("caruncle", (0.60, 0.21, 0.175), 0.0010, 0.20), ("plica", (0.62, 0.20, 0.17), 0.0008, 0.75)):
        if dull:
            base = np.array(base) * (1-.29*dull, 1+.32*dull, 1+.38*dull)
        base = toward(base, (0.62, 0.62, 0.62))
        g = _Nodes(made.new(name))
        L = g.attr("local", "Vector")
        lumps = g.voronoi(L, 2.6, "F1")
        dots = g.ramp(g.voronoi(L, 5.0, "F1"), 0.12, 0.3, 1.0, 0.0)
        col = g.mix(g.ramp(g.noise(L, 1.5, 3.0), 0.35, 0.7), base, tuple(np.array(base) * np.array([1.18, 1.25, 1.2])))
        if name == "caruncle":
            col = g.mix(g.math("MULTIPLY", dots, 0.18), col, (0.80, 0.60, 0.42, 1.0))    # sebaceous glands show as pale yellow points
        bump = g.node("ShaderNodeBump", ins={"Strength": 0.6, "Distance": 0.00012, "Height": g.math("ADD", lumps, g.math("MULTIPLY", g.noise(L, 9.0, 2.0), 0.3))})
        flesh = g.node("ShaderNodeBsdfPrincipled", subsurface_method="RANDOM_WALK",
                       ins={"Base Color": col, "Roughness": 0.35, "Subsurface Weight": 1.0, "Subsurface Radius": (1.0, 0.35, 0.25), "Subsurface Scale": sss,
                            "Coat Weight": 1.0, "Coat Roughness": 0.10, "Coat IOR": 1.34, "Normal": bump.outputs[0], "Coat Normal": bump.outputs[0]})
        # the edge thins out into the white of the eye: tr is the height (mm; share of the ridge for the plica) where it is full
        clear = g.node("ShaderNodeBsdfTransparent")
        m = g.node("ShaderNodeMixShader", ins={0: g.ramp(g.attr("flesh_h"), 0.0, tr, 0.0, 1.0 if name == "caruncle" else 0.4)})
        g.link(clear.outputs[0], m.inputs[1])
        g.link(flesh.outputs[0], m.inputs[2])
        g.out(m.outputs[0])
    # ---- lips: a film over the skin. Tints the vermilion to a crisp border, wet toward the seam.
    mat = made.new("lip_film")
    g = _Nodes(mat)
    sd = g.attr("lip_border"); seam = g.attr("lip_meet"); R = g.attr("rest", "Vector")
    wav = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(R, 500.0, 2.0), 0.5), 0.0005)
    border = (.35 + .56*dull) * MM
    verm = g.ramp(g.math("ADD", sd, wav), -border, border)
    inner = g.ramp(seam, 0.0045, 0.0008, 0.0, 1.0)                                    # wet part toward the mouth
    var = g.noise(R, 160.0, 3.0)
    tint = g.mix(var, (0.86, 0.66, 0.66, 1.0), (0.93, 0.74, 0.72, 1.0))               # outer lip: a little deeper than the skin gives
    tint = g.mix(inner, tint, (0.80, 0.50, 0.52, 1.0))                                # redder, more blood toward the wet line
    strength = params.lip_color * (1 - 0.35 * dark)
    tint = g.mix(g.math("MULTIPLY", verm, strength), (1, 1, 1, 1), tint)
    roll = g.math("MULTIPLY", g.ramp(sd, -0.0016, -0.0002), g.ramp(sd, -0.0002, 0.0004, 1.0, 0.0))    # the pale roll just outside the border
    through = g.node("ShaderNodeBsdfTransparent", ins={"Color": tint})
    gloss = g.node("ShaderNodeBsdfGlossy", ins={"Color": (1, 1, 1, 1), "Roughness": g.ramp(inner, 0.0, 1.0, 0.40, 0.17)})
    fres = g.node("ShaderNodeFresnel", ins={"IOR": 1.36}).outputs[0]
    wetness = g.math("MULTIPLY", verm, g.ramp(inner, 0.0, 1.0, 0.12 * (1 - 0.6 * dark), 0.9 * (1 - 0.35 * dark)))
    wetness = g.math("ADD", g.math("MULTIPLY", wetness, params.lip_wet), g.math("MULTIPLY", roll, 0.25 * (1 - dark) * (1 - .58*dull)))
    m = g.node("ShaderNodeMixShader")
    g.link(g.math("MULTIPLY", fres, wetness, clamp=True), m.inputs[0])
    g.link(through.outputs[0], m.inputs[1])
    g.link(gloss.outputs[0], m.inputs[2])
    lift = g.node("ShaderNodeDisplacement", ins={"Height": 0.00010, "Midlevel": 0.0, "Scale": 1.0})
    g.out(m.outputs[0], lift.outputs[0])
    mat.displacement_method = "DISPLACEMENT"
    # ---- mouth
    g = _Nodes(made.new("teeth_gums"))
    tooth = g.node("ShaderNodeSeparateXYZ", ins={0: g.attr("tooth", "Vector")})                      # tone, near the neck, far back
    R = g.attr("rest", "Vector")
    ivory = g.mix(tooth.outputs[0], (0.74, 0.665, 0.525, 1.0), (0.63, 0.535, 0.385, 1.0))               # no two are alike
    ivory = g.mix(g.ramp(tooth.outputs[1], 0.0, 0.16, 0.30, 0.0), ivory, (0.47, 0.455, 0.43, 1.0))       # the edge is enamel alone, and dark behind
    ivory = g.mix(g.math("MULTIPLY", tooth.outputs[1], 0.45), ivory, (0.62, 0.48, 0.32, 1.0))           # the root shows through near the gum
    ivory = g.mix(g.math("MULTIPLY", g.noise(R, 500.0, 2.0), 0.25), ivory, (0.80, 0.72, 0.58, 1.0))
    back = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", tooth.outputs[2], 0.62))                         # cheeks and lips take the light away
    ivory = g.vmath("MULTIPLY", ivory, g.vec(back, back, back))
    c = g.mix(g.attr("gums"), ivory, (0.55, 0.20, 0.20, 1.0))
    bump = g.node("ShaderNodeBump", ins={"Strength": 0.25, "Distance": 0.00005, "Height": g.noise(R, 900.0, 2.0)})
    g.out(g.node("ShaderNodeBsdfPrincipled", ins={"Base Color": c, "Roughness": 0.27, "Specular IOR Level": 0.35, "Subsurface Weight": 0.5,
                                                  "Subsurface Radius": (1.0, 0.75, 0.5), "Subsurface Scale": 0.0015, "Normal": bump.outputs[0]}).outputs[0])
    g = _Nodes(made.new("tongue"))
    g.out(g.node("ShaderNodeBsdfPrincipled", ins={"Base Color": (0.55, 0.22, 0.22, 1.0), "Roughness": 0.3, "Subsurface Weight": 0.8, "Subsurface Scale": 0.003}).outputs[0])
    return made.all


# absorption of the two pigments of hair in red, green and blue, as the Principled Hair shader has them
EUMELANIN, PHEOMELANIN = np.array([0.506, 0.841, 1.653]), np.array([0.343, 0.733, 1.924])
#: toward the sun: how even the absorption of dark hair gets over the colors, and how much there is more of it
SUN_EVEN, SUN_MORE = 0.2, 0.4
#: refraction of hair seen from the side, and seen along its length
HAIR_IOR, HAIR_IOR_END_ON = 1.55, 1.2


def _sun():
    """The way to the sun, or None: the strongest sun lamp there is."""
    lamps = [ob for ob in bpy.context.scene.objects if ob.type == "LIGHT" and ob.data.type == "SUN" and not ob.hide_render]
    if not lamps:
        return None
    lamp = max(lamps, key=lambda ob: ob.data.energy)
    return (lamp.matrix_world if lamp.parent else lamp.matrix_basis).to_3x3().col[2].normalized()        # matrix_world is late for a new lamp


def hair_material(strands) -> bpy.types.Material:
    """Hair by its pigment, read from the curves: each hair has its own, and its tip is lighter.

    One hair of dark brown lets enough light through to glow orange with the sun behind it, which real dark hair hardly does. More
    pigment would cure that and turn it black in front light. So dark hair absorbs more, and more evenly over the colors, only where
    one looks toward the sun. With the sun behind the camera hardly anything changes, and hair of medium brown and lighter stays as it is.
    The sun is read when the hair is made: set the sky first."""
    mat = _material("hair_" + strands.name)
    g = _Nodes(mat)
    along = g.node("ShaderNodeHairInfo").outputs["Intercept"]
    lighter = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.ramp(along, 0.15, 1.0), float(strands.bleach)))
    left = g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.math("MULTIPLY", g.attr("pigment"), lighter)), 1e-4)
    much = g.math("MULTIPLY", g.math("LOGARITHM", left, float(np.e)), -1.0)
    if strands.deep[0] > 0:                                                 # only the roots, which show at the front line and nowhere else
        much = g.math("MULTIPLY", much, g.ramp(along, 0.04, float(strands.deep[1]), 1.0 + float(strands.deep[0]), 1.0))
    color = EUMELANIN * (1 - strands.red) + PHEOMELANIN * strands.red
    own = strands.pigment[strands.pigment > 0.1]                         # without the gray hairs
    dark = float(np.clip((np.median(own) - 0.46) / 0.20, 0, 1)) if len(own) else 0.0
    even = color + (color @ [0.2126, 0.7152, 0.0722] - color) * min(SUN_EVEN + 0.35 * strands.thin, 1) * dark
    toward, sun = 0.0, _sun() if dark > 0 else None
    if sun is not None:
        dot = g.node("ShaderNodeVectorMath", operation="DOT_PRODUCT", ins={0: g.node("ShaderNodeNewGeometry").outputs["Incoming"], 1: tuple(-sun)})
        toward = g.ramp(dot.outputs["Value"], 0.0, 0.5)
    absorb = [g.math("MULTIPLY", much, g.math("ADD", float(a), g.math("MULTIPLY", toward, float(b * (1 + (SUN_MORE + 0.9 * strands.thin) * dark) - a)))) for a, b in zip(color, even)]
    if strands.dye:
        from .style import DYES
        # Invert the reflectance approximation in figures.hair_color. Keep variation along the strand.
        dye = np.square(np.log(np.clip(np.array(DYES[strands.dye]) / .65, .001, 1)) / 3.8)
        strength = g.math("MULTIPLY", lighter, g.ramp(g.attr("pigment"), 0., 1., .85, 1.15))
        absorb = [g.math("MULTIPLY", float(a), strength) for a in dye]
        if strands.dye == "two-tone":
            absorb = [g.math("ADD", a, g.ramp(along, .12, .42, dark, 0.)) for a, dark in zip(absorb, (1.5, 1.8, 2.2))]
    # hair that runs toward the eye mirrors the sun over its whole length, and brown hair looks gray there: less of a mirror at that angle
    seen = g.node("ShaderNodeNewGeometry")
    end_on = g.math("ABSOLUTE", g.node("ShaderNodeVectorMath", operation="DOT_PRODUCT", ins={0: seen.outputs["Tangent"], 1: seen.outputs["Incoming"]}).outputs["Value"])
    shader = g.node("ShaderNodeBsdfHairPrincipled", parametrization="ABSORPTION", ins={
        "Absorption Coefficient": g.vec(*absorb), "Random Roughness": 0.12, "IOR": g.ramp(end_on, 0.35, 0.85, HAIR_IOR, HAIR_IOR_END_ON)})
    g.out(shader.outputs[0])
    return mat


# ---------------------------------------------------------------- objects
def _put(data, name, values, domain="POINT"):
    values = np.asarray(values, np.float32)
    old = data.attributes.get(name)
    if old:
        data.attributes.remove(old)
    vector = values.ndim == 2
    data.attributes.new(name, "FLOAT_VECTOR" if vector else "FLOAT", domain).data.foreach_set("vector" if vector else "value", values.ravel())


def _link(body, name, data, mark):
    ob = bpy.data.objects.new(name, data)
    (body.users_collection[0] if body.users_collection else bpy.context.scene.collection).objects.link(ob)
    ob.parent = body
    ob[mark] = True
    return ob


def _clear(body, mark):
    for ob in [o for o in body.children if o.get(mark)]:
        data = ob.data
        bpy.data.objects.remove(ob)
        if not data.users:
            (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.hair_curves).remove(data)


def add_parts(body, parts, params: EyeParams | None = None) -> list:
    """Lay the surfaces of ``eyes.parts`` on the body, with their materials, and put its values on the body's vertices.
    Parts laid before are replaced. Returns the new objects, children of ``body``."""
    _clear(body, "geosky_face")
    for name, values in parts.values.items():
        _put(body.data, name, values)
    materials, made = eye_materials(params, parts.iris_radius), []
    for sheet in parts.sheets:
        me = bpy.data.meshes.new(sheet.name)
        faces = np.asarray(sheet.quads, np.int32)
        me.vertices.add(len(sheet.vertices))
        me.vertices.foreach_set("co", np.asarray(sheet.vertices, np.float32).ravel())
        me.loops.add(faces.size)
        me.loops.foreach_set("vertex_index", faces.ravel())
        me.polygons.add(len(faces))
        me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 4, dtype=np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        me.update(calc_edges=True)
        for name, values in sheet.values.items():
            _put(me, name, values)
        me.materials.append(materials[sheet.material])
        made.append(_link(body, sheet.name, me, "geosky_face"))
    return made


def add_hair(body, strands: list) -> list:
    """Draw the strands as Blender curves on the body. Hair drawn before is replaced. Returns the new objects."""
    _clear(body, "geosky_hair")
    made = []
    for s in strands:
        n, steps, _ = s.points.shape
        curves = bpy.data.hair_curves.new(s.name)
        curves.surface = body
        curves.add_curves([steps] * n)
        curves.set_types(type="POLY")
        curves.position_data.foreach_set("vector", np.ascontiguousarray(s.points, np.float32).ravel())
        _put(curves, "radius", (s.radius[:, None] * s.width).ravel())
        _put(curves, "pigment", s.pigment, "CURVE")
        curves.materials.append(hair_material(s))
        made.append(_link(body, s.name, curves, "geosky_hair"))
    return made
