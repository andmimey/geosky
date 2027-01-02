"""Shader nodes for leaves, needles, petals, young stems and small parts.

Everything is computed from attributes stored in the twig meshes; there are no image textures.

* UV map ``leaf_uv``: distance from the vein (signed) and distance along it, in blade lengths.
  Leaf stalks sit at exactly (0, 0).
* ``lf_rand``: random number per leaf. ``lf_edge``: 0 on the vein, 1 on the margin.
* ``lf_color``: linear color of small parts, with gloss in the fourth channel.
* ``gs_light`` and ``gs_rand`` come from the instancer: sky exposure and a random number per twig.
* ``gs_turned`` and ``gs_young`` come from it too when the tree is shown at a time of year given as a
  number: how far autumn has come on this twig, and how much of the color of new leaves it still has.
* ``gs_tone`` and ``gs_dry`` come from it for conifers with sprays (see sprays.py): a tone from -1 to 1 and how far a spray has died.
"""

from __future__ import annotations

from statistics import NormalDist

import bpy

from .. import leaf_optics
from .leaf_twigs import hex_rgb

#: what the color of a leaf is multiplied by when it grew in deep shade, and in full sun (``sun_leaves``)
SHADE_LEAF, SUN_LEAF = (1.10, 1.12, 1.02), (0.90, 0.86, 0.84)
#: the middle and the spread of the noise that picks the worn boughs, with what each leaf adds to it
WORN_MIDDLE, WORN_SPREAD = 0.5, 0.11


#: needles stand in each other's shade, which a plain blade in their place does not show
BLADE_SHADE = 0.52


class Graph:
    """A thin layer over a node tree so that shader math reads like math."""

    def __init__(self, tree: bpy.types.NodeTree):
        self.tree = tree

    def node(self, kind: str, **props):
        n = self.tree.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def set(self, socket, value) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif isinstance(value, (tuple, list)) and socket.type == "RGBA" and len(value) == 3:
            socket.default_value = (*value, 1.0)
        else:
            socket.default_value = value

    def math(self, op: str, a, b=0.0, c=0.0, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for socket, value in zip(n.inputs, (a, b, c)):
            self.set(socket, value)
        return n.outputs[0]

    def add(self, a, b):
        return self.math("ADD", a, b)

    def sub(self, a, b):
        return self.math("SUBTRACT", a, b)

    def mul(self, a, b):
        return self.math("MULTIPLY", a, b)

    def smooth(self, x, lo, hi, to_lo=0.0, to_hi=1.0):
        """Smooth step from ``to_lo`` at ``lo`` to ``to_hi`` at ``hi`` (``lo`` may exceed ``hi``)."""
        n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for socket, value in zip(n.inputs, (x, lo, hi, to_lo, to_hi)):
            self.set(socket, value)
        return n.outputs[0]

    def mix(self, fac, a, b, mode="MIX"):
        """Blend two colors."""
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=mode)
        self.set(n.inputs[0], fac)
        self.set(n.inputs[6], a)
        self.set(n.inputs[7], b)
        return n.outputs[2]

    def scale_color(self, color, k):
        n = self.node("ShaderNodeVectorMath", operation="SCALE")
        self.set(n.inputs[0], color)
        self.set(n.inputs[3], k)
        return n.outputs[0]

    def attribute(self, name: str, source="GEOMETRY"):
        return self.node("ShaderNodeAttribute", attribute_name=name, attribute_type=source)

    def random(self, a, b):
        """Three random numbers from two inputs."""
        xy = self.node("ShaderNodeCombineXYZ")
        self.set(xy.inputs[0], self.mul(a, 91.7))
        self.set(xy.inputs[1], self.mul(b, 57.3))
        n = self.node("ShaderNodeTexWhiteNoise", noise_dimensions="2D")
        self.set(n.inputs[0], xy.outputs[0])
        sep = self.node("ShaderNodeSeparateColor")
        self.set(sep.inputs[0], n.outputs[1])
        return sep.outputs[0], sep.outputs[1], sep.outputs[2]

    def ramp(self, fac, colors):
        n = self.node("ShaderNodeValToRGB")
        el = n.color_ramp.elements
        if len(colors) == 1:  # a new ramp has two stops, and the second would stay white
            colors = [colors[0]] * 2
        while len(el) < len(colors):
            el.new(0.5)
        for i, c in enumerate(colors):
            el[i].position = i / max(len(colors) - 1, 1)
        for i, c in enumerate(colors):
            el[i].color = (*c, 1.0)
        self.set(n.inputs[0], fac)
        return n.outputs[0]


def _material(name: str) -> tuple[bpy.types.Material, Graph, bpy.types.Node]:
    """An empty node material, its graph helper and its output node."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    g = Graph(mat.node_tree)
    out = g.node("ShaderNodeOutputMaterial")
    return mat, g, out


def _principled(g: Graph, color, roughness, specular=0.5, normal=None):
    """A reflecting surface. Returns its shader socket."""
    n = g.node("ShaderNodeBsdfPrincipled")
    g.set(n.inputs["Base Color"], color)
    g.set(n.inputs["Roughness"], roughness)
    g.set(n.inputs["Specular IOR Level"], specular)
    if normal is not None:
        g.set(n.inputs["Normal"], normal)
    return n.outputs[0]


def _thin(g: Graph, surface, glow, share):
    """Mix a front surface with light that comes through the leaf. Returns the shader socket."""
    tr = g.node("ShaderNodeBsdfTranslucent")
    g.set(tr.inputs["Color"], glow)
    mix = g.node("ShaderNodeMixShader")
    g.set(mix.inputs[0], share)
    g.set(mix.inputs[1], surface)
    g.set(mix.inputs[2], tr.outputs[0])
    return mix.outputs[0]


def _blend(g: Graph, share, one, other):
    """``other`` by its ``share``, and ``one`` for the rest. Returns the shader socket."""
    mix = g.node("ShaderNodeMixShader")
    for socket, value in zip(mix.inputs, (share, one, other)):
        g.set(socket, value)
    return mix.outputs[0]


def leaf_material(name: str, p, base_color, autumn: float | None, glow_saturation: float = 1.08, fresh: bool = False) -> bpy.types.Material:
    """Blades and needles. ``base_color`` is linear RGB, ``autumn`` 0 (green) to 1 (all turned).

    With ``autumn=None`` the season is read from each twig instead, so one material serves the whole
    year: ``base_color`` is then the summer color and new leaves start from ``spring_color``.
    ``glow_saturation`` is the color strength of the light that comes through, against that of the leaf.
    ``fresh`` says that all leaves have just opened and ``base_color`` is that of spring.
    Foliage of ``detail`` "far" is one mesh that carries what the shader otherwise reads from each twig.
    """
    mat, g, out = _material(name)
    by_twig = autumn is None
    seat = "GEOMETRY" if p.detail == "far" else "INSTANCER"
    leaf = g.attribute("lf_rand").outputs["Factor"]
    edge = g.attribute("lf_edge").outputs["Factor"]
    light = g.attribute("gs_light", seat).outputs["Factor"]
    twig = g.attribute("gs_rand", seat).outputs["Factor"]
    r1, r2, r3 = g.random(leaf, twig)
    uv = g.node("ShaderNodeSeparateXYZ")
    g.set(uv.inputs[0], g.node("ShaderNodeUVMap", uv_map="leaf_uv").outputs[0])
    u, v = g.math("ABSOLUTE", uv.outputs[0]), uv.outputs[1]
    back = g.node("ShaderNodeNewGeometry").outputs["Backfacing"]
    needle = p.leaf_type in ("needle", "bundle", "tuft", "scale")

    # --- green, by light and by chance
    c = base_color
    spread = p.color_variation
    young = g.attribute("gs_young", seat).outputs["Factor"] if by_twig else 0.0

    def leafy(tint):
        """A color made from the leaf color: that of new leaves on a twig that has just opened."""
        old = tint(c)
        return g.mix(young, old, tint(hex_rgb(p.spring_color))) if by_twig else old

    thick = 0.0 if needle else p.sun_leaves
    dim, full = (tuple(a + thick * (b - a) for a, b in zip(*tints)) for tints in (((0.66, 0.75, 0.74), SHADE_LEAF), ((1.30, 1.12, 0.92), SUN_LEAF)))
    shade = leafy(lambda c: (c[0] * dim[0], c[1] * dim[1], c[2] * dim[2]))
    sunny = leafy(lambda c: (min(c[0] * full[0], 1.0), min(c[1] * full[1], 1.0), c[2] * full[2]))
    lit = g.math("ADD", g.smooth(light, 0.05, 0.85), g.mul(g.sub(r1, 0.5), 0.7 * spread), clamp=True)
    color = g.mix(lit, shade, sunny)
    bright = g.add(1.0 - 0.36 * spread, g.add(g.mul(r2, 0.36 * spread), g.mul(twig, 0.36 * spread)))
    color = g.scale_color(color, bright)
    # some leaves lean yellow, a few are older and duller
    color = g.mix(g.smooth(r3, 0.70, 1.0, 0.0, 0.30 * spread), color, leafy(lambda c: (min(c[0] * 1.9, 1.0), min(c[1] * 1.35, 1.0), c[2] * 0.7)))

    if needle and p.sprays > 0.0:
        color = _spray_color(g, p, color, seat)
    if needle and p.detail == "far":
        color = g.scale_color(color, BLADE_SHADE)
    worn = None
    if p.worn_leaves > 0.0 and not needle:
        # boughs yellow together: the same slow noise through the crown for every leaf on them, and leaves in the shade go first
        place = g.node("ShaderNodeTexNoise", noise_dimensions="3D")
        g.set(place.inputs["Vector"], g.node("ShaderNodeNewGeometry").outputs["Position"] if p.detail == "far" else g.node("ShaderNodeObjectInfo").outputs["Location"])
        g.set(place.inputs["Scale"], 0.55)
        g.set(place.inputs["Detail"], 1.0)
        tired = g.add(place.outputs[0], g.add(g.mul(g.sub(r1, 0.5), 0.16), g.mul(g.sub(0.5, light), 0.08)))
        least = WORN_MIDDLE + WORN_SPREAD * NormalDist().inv_cdf(1.0 - p.worn_leaves)
        worn = g.smooth(tired, least - 0.02, least + 0.06)
        color = g.mix(worn, color, leafy(lambda c: (min(c[0] * 2.3, 1.0), min(c[1] * 1.5, 1.0), c[2] * 0.7)))

    if not needle:
        # faint mottling and a few small brown flecks, different on every leaf
        flat_uv = g.node("ShaderNodeUVMap", uv_map="leaf_uv").outputs[0]
        noise = g.node("ShaderNodeTexNoise", noise_dimensions="4D")
        g.set(noise.inputs["Vector"], flat_uv)
        g.set(noise.inputs["W"], g.mul(leaf, 40.0))
        g.set(noise.inputs["Scale"], 5.0)
        g.set(noise.inputs["Detail"], 3.0)
        color = g.scale_color(color, g.smooth(noise.outputs[0], 0.30, 0.70, 1.0 - 0.16 * spread, 1.0 + 0.12 * spread))
        fleck = g.mul(g.smooth(noise.outputs[0], 0.735, 0.76), g.smooth(r2, 0.45, 0.8))
        if worn is not None:                        # and brown margins on those that are worn
            fleck = g.math("MAXIMUM", fleck, g.mul(worn, g.smooth(g.add(noise.outputs[0], g.mul(edge, 0.3)), 0.72, 0.84)))
        color = g.mix(g.mul(fleck, 0.7 * min(spread, 1.0)), color, (0.10, 0.062, 0.026))

    # --- veins
    if needle:
        vein = 0.0
        ridge = g.smooth(u, 0.16, 0.04)
    else:
        half = g.mul(p.vein_width, g.sub(1.15, g.math("MINIMUM", v, 1.0)))
        mid = g.smooth(u, g.mul(half, 1.7), g.mul(half, 0.5))
        s = g.mul(g.sub(v, g.mul(u, p.vein_slope)), p.veins)
        s = g.add(s, g.mul(g.math("SIGN", uv.outputs[0]), 0.17))
        dist = g.math("ABSOLUTE", g.sub(g.math("FRACT", s), 0.5))
        narrow = 0.8 * p.vein_width * p.veins   # side veins are a little finer than the midrib
        side = g.smooth(dist, 1.35 * narrow, 0.35 * narrow)
        side = g.mul(side, g.smooth(edge, 1.02, 0.55, 0.15, 1.0))
        fine_n = g.node("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
        g.set(fine_n.inputs["Vector"], flat_uv)
        g.set(fine_n.inputs["Scale"], p.veins * 4.5)
        fine = g.smooth(fine_n.outputs[0], 0.10, 0.0)
        vein = g.math("MAXIMUM", mid, g.math("MAXIMUM", g.mul(side, 0.60), g.mul(fine, 0.08)))

    # --- autumn: each leaf turns at its own time, margins before veins
    green = 1.0 if by_twig or autumn < 0.2 else 0.0
    amount = None
    if by_twig and p.autumn_colors and not p.evergreen:
        # every leaf starts at its own time within its twig, and moves along the palette as it dries
        palette = [hex_rgb(h) for h in p.autumn_colors]
        when = g.attribute("gs_turned", seat).outputs["Factor"]
        if p.turn_together:
            stage, by_leaf, by_shoot = g.add(when, g.mul(g.sub(0.5, leaf), 0.13)), 0.22, 0.12
            begun = when                            # no leaf turns before its twig does
        else:
            begun = stage = g.sub(g.mul(when, 1.45), g.mul(leaf, 0.45))
            by_leaf, by_shoot = 0.42, 0.30
        age = g.math("ADD", g.mul(stage, 0.95), g.add(g.mul(g.sub(r1, 0.5), by_leaf), g.mul(g.sub(twig, 0.5), by_shoot)), clamp=True)
        turned = g.scale_color(g.ramp(age, palette), g.add(0.72, g.mul(r2, 0.5)))
        # the green goes from the margin first and stays longest along the veins
        ahead = stage if needle else g.add(stage, g.sub(g.mul(edge, 0.07), g.mul(vein, 0.07)))
        amount = g.mul(g.smooth(ahead, 0.04, 0.34), g.smooth(begun, 0.0, 0.02))
        color = g.mix(amount, color, turned)
        green = g.sub(1.0, amount)
        if not needle:
            dry = g.add(g.mul(edge, 0.28), g.add(noise.outputs[0], g.mul(g.sub(r3, 1.0), 0.70)))
            dry = g.smooth(g.add(dry, g.mul(stage, 0.50)), 0.94, 1.18)
            color = g.mix(g.mul(dry, g.mul(amount, 0.85)), color, (0.13, 0.066, 0.026))
    elif not by_twig and autumn > 0 and p.autumn_colors:
        palette = [hex_rgb(h) for h in p.autumn_colors]
        pick = g.math("ADD", g.mul(r1, 0.62), g.mul(twig, 0.38))
        turned = g.scale_color(g.ramp(pick, palette), g.add(0.72, g.mul(r2, 0.5)))
        when = g.add(g.mul(leaf, 0.42), g.add(g.mul(twig, 0.38), g.mul(g.sub(1.0, light), 0.20)))
        if not needle:
            when = g.sub(when, g.sub(g.mul(edge, 0.10), g.mul(vein, 0.10)))
        level = autumn * 1.35 - 0.12
        amount = g.smooth(when, level + 0.02, level - 0.24)
        color = g.mix(amount, color, turned)
        if not needle:
            # dry brown patches grow in from the margin
            dry = g.add(g.mul(edge, 0.28), g.add(noise.outputs[0], g.mul(g.sub(r3, 1.0), 0.70)))
            dry = g.smooth(dry, 0.92 - 0.50 * autumn, 1.16 - 0.50 * autumn)
            color = g.mix(g.mul(dry, g.mul(amount, 0.85)), color, (0.13, 0.066, 0.026))

    if not needle:
        pale = g.mix(0.55, g.scale_color(color, 2.0), hex_rgb(p.vein_color))
        color = g.mix(g.mul(vein, p.vein_contrast), color, pale)

    # --- underside
    under = g.mix(p.underside, color, hex_rgb(p.underside_color))
    if needle:
        # two pale bands of breathing pores beside the ridge
        band = g.mul(g.smooth(u, 0.06, 0.14), g.smooth(u, 0.44, 0.34))
        under = g.mix(g.mul(band, p.underside), color, hex_rgb(p.underside_color))
        color = g.mix(g.mul(ridge, 0.25), color, g.scale_color(color, 1.5))
    front = g.mix(back, color, under)

    if not needle or p.leaf_type == "tuft":
        # stalks carry the coordinates (0, 0)
        stalk = g.math("LESS_THAN", g.add(u, g.math("ABSOLUTE", v)), 1e-5)
        front = g.mix(stalk, front, hex_rgb(p.stalk_color)) if not needle else front

    normal = None
    if p.detail == "high" and not needle:
        rib = g.add(g.mul(g.sub(1.0, g.mul(dist, 2.0)), -0.35), g.mul(vein, -0.5))
        bump = g.node("ShaderNodeBump")
        g.set(bump.inputs["Strength"], 0.55)
        g.set(bump.inputs["Distance"], p.leaf_length * 0.012)
        g.set(bump.inputs["Height"], g.add(rib, g.mul(fine_n.outputs[0], 0.07)))
        normal = bump.outputs[0]
    gloss = p.gloss * (0.4 if needle and p.detail == "far" else 1.0)      # a spray of needles does not shine as one plate does
    rough = g.add(0.68 - 0.40 * gloss, g.add(g.mul(back, 0.22 * gloss + 0.05), g.mul(r2, 0.08)))
    if thick > 0.0:
        rough = g.sub(rough, g.mul(g.sub(1.0, back), g.smooth(light, 0.3, 0.9, 0.0, 0.14 * thick)))
    natural = p.natural_leaf_light and not needle
    if natural:
        shares, usual = leaf_optics.LEAF, base_color
        if p.pale_young_leaves and (by_twig or fresh):
            new = young if by_twig else 1.0
            shares = [g.mix(new, grown, opening) for grown, opening in zip(leaf_optics.LEAF, leaf_optics.YOUNG)]
            usual = g.mix(new, base_color, hex_rgb(p.spring_color))
        if worn is not None:
            shares = [g.mix(worn, fit, tired) for fit, tired in zip(shares, leaf_optics.WORN)]
            usual = g.mix(worn, usual, leafy(lambda c: (min(c[0] * 2.3, 1.0), min(c[1] * 1.5, 1.0), c[2] * 0.7)))
        if thick > 0.0:
            shares = [shares[0], g.scale_color(shares[1], g.smooth(light, 0.1, 0.9, 1.0 + 0.35 * thick, 1.0 - 0.25 * thick))]
        living = leaf_optics.tissue(mat, shares, front, usual, rough, normal, p.grazing_sheen)
        if amount is None:                          # no leaf turns
            g.set(out.inputs["Surface"], living)
            return mat
        left = green if by_twig else g.sub(1.0, amount)
        if p.dry_leaf_light:
            g.set(out.inputs["Surface"], _blend(g, left, leaf_optics.dried(mat, front, color, vein, rough), living))
            return mat
    share = p.translucency * (0.55 if needle else 1.0)
    # part of the light goes through, so the reflecting part is raised to keep the stated color
    front = g.scale_color(front, 1.08 / (1.0 - share))
    surface = _principled(g, front, rough, g.sub(0.30 + 0.35 * gloss, g.mul(back, 0.20)) if gloss == p.gloss else 0.10, normal)

    hsv = g.node("ShaderNodeHueSaturation")
    g.set(hsv.inputs["Hue"], g.sub(0.5, g.mul(green, 0.014)) if by_twig else 0.5 - 0.014 * green)
    g.set(hsv.inputs["Saturation"], glow_saturation)
    # dry leaves are brown right through and pass no more light than before; those just out are pale as they are
    grown = g.mul(green, g.sub(1.0, g.mul(young, 0.8)))
    g.set(hsv.inputs["Value"], g.add(2.1, g.mul(grown, p.glow - 2.1)))
    g.set(hsv.inputs["Factor"], 1.0)
    g.set(hsv.inputs["Color"], g.scale_color(color, g.sub(1.0, g.mul(vein, 0.35))) if not needle else color)
    painted = _thin(g, surface, hsv.outputs[0], share)
    if natural:
        painted = _blend(g, left, painted, living)  # what has turned keeps its painted color
    g.set(out.inputs["Surface"], painted)
    return mat



def _spray_color(g, p, color, seat: str):
    """The green of a conifer's foliage with the tone of its twig, bough and tree in it, and brown where the spray is dying."""
    tone = g.attribute("gs_tone", seat).outputs["Factor"]
    if p.detail == "far":                       # copies of one tree share their mesh, so they get a tone here
        tone = g.add(tone, g.mul(g.sub(g.node("ShaderNodeObjectInfo").outputs["Random"], 0.5), 0.6))
    k = p.spray_variation

    def tinted(*factors):
        n = g.node("ShaderNodeVectorMath", operation="MULTIPLY")
        g.set(n.inputs[0], color)
        g.set(n.inputs[1], tuple(1.0 + k * (f - 1.0) for f in factors))
        return n.outputs[0]

    color = g.mix(g.smooth(tone, -1.0, 1.0), tinted(0.45, 0.62, 0.86), tinted(1.85, 1.45, 1.05))
    if p.dying <= 0.0:
        return color
    dry = g.attribute("gs_dry", seat).outputs["Factor"]
    light = g.add(0.75, g.mul(g.attribute("lf_rand").outputs["Factor"], 0.5))
    dead = hex_rgb(p.dying_color)
    yellow = tuple(0.5 * a + 0.5 * b for a, b in zip(dead, hex_rgb("#8d8a3a")))
    color = g.mix(g.smooth(dry, 0.0, 0.45), color, g.scale_color(yellow, light))
    return g.mix(g.smooth(dry, 0.40, 1.0), color, g.scale_color(dead, light))


def stem_material(name: str, p) -> bpy.types.Material:
    """Bark of young shoots: smooth, faintly mottled, greener toward the tip, with pale pores."""
    mat, g, out = _material(name)
    base = hex_rgb(p.stem_color)
    uv = g.node("ShaderNodeUVMap", uv_map="leaf_uv").outputs[0]
    scale = g.node("ShaderNodeVectorMath", operation="MULTIPLY")
    g.set(scale.inputs[0], uv)
    g.set(scale.inputs[1], (5.0, 160.0, 1.0))
    noise = g.node("ShaderNodeTexNoise")
    g.set(noise.inputs["Vector"], scale.outputs[0])
    g.set(noise.inputs["Scale"], 1.0)
    twig = g.attribute("gs_rand", "INSTANCER").outputs["Factor"]
    color = g.scale_color(base, g.add(0.65, g.add(g.mul(noise.outputs[0], 0.5), g.mul(twig, 0.2))))
    pores = g.node("ShaderNodeTexVoronoi")
    g.set(pores.inputs["Vector"], scale.outputs[0])
    g.set(pores.inputs["Scale"], 1.2)
    pale = tuple(min(1.0, 0.10 + 2.2 * c) for c in base)
    color = g.mix(g.smooth(pores.outputs[0], 0.16, 0.08, 0.0, 0.45), color, pale)
    g.set(out.inputs["Surface"], _principled(g, color, 0.55, 0.35))
    return mat


def petal_material(name: str, p) -> bpy.types.Material:
    """Petals: deeper color at the base and outside, thin enough to glow."""
    mat, g, out = _material(name)
    flower = g.attribute("lf_rand").outputs["Factor"]
    edge = g.attribute("lf_edge").outputs["Factor"]
    twig = g.attribute("gs_rand", "INSTANCER").outputs["Factor"]
    r1, r2, _ = g.random(flower, twig)
    uv = g.node("ShaderNodeSeparateXYZ")
    g.set(uv.inputs[0], g.node("ShaderNodeUVMap", uv_map="leaf_uv").outputs[0])
    back = g.node("ShaderNodeNewGeometry").outputs["Backfacing"]
    tip, base = hex_rgb(p.petal_color), hex_rgb(p.petal_base_color)
    fade = g.add(uv.outputs[1], g.add(g.mul(g.sub(r1, 0.5), 0.5), g.mul(edge, 0.10)))
    # the outside of a petal keeps the deeper color further up than the inside
    outside = g.smooth(fade, 0.0, 0.75)
    inside = g.smooth(fade, -0.15, 0.45)
    color = g.mix(g.mix(back, inside, outside), base, tip)
    streak = g.math("ABSOLUTE", g.math("SINE", g.mul(uv.outputs[0], 17.0)))
    color = g.mix(g.mul(g.sub(1.0, streak), 0.10), color, base)
    color = g.scale_color(color, g.add(0.92, g.mul(r2, 0.10)))
    g.set(out.inputs["Surface"], _thin(g, _principled(g, color, 0.55, 0.25), color, 0.48))
    return mat


def part_material(name: str) -> bpy.types.Material:
    """Buds, berries, cones, catkins: colored by the ``lf_color`` attribute."""
    mat, g, out = _material(name)
    a = g.attribute("lf_color")
    rand = g.attribute("lf_rand").outputs["Factor"]
    noise = g.node("ShaderNodeTexNoise")
    coord = g.node("ShaderNodeTexCoord")
    g.set(noise.inputs["Vector"], coord.outputs["Object"])
    g.set(noise.inputs["Scale"], 700.0)
    color = g.scale_color(a.outputs["Color"], g.add(0.62, g.add(g.mul(noise.outputs[0], 0.5), g.mul(rand, 0.25))))
    rough = g.sub(0.85, g.mul(a.outputs["Alpha"], 0.75))
    g.set(out.inputs["Surface"], _principled(g, color, rough, 0.45))
    return mat
