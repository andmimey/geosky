"""Shaders for blades, painted plant parts and the soil under them."""

from __future__ import annotations

import bpy
import numpy as np

from .. import leaf_optics
from .grass_colors import BLUISH, BROWN, FRESH, ROOT, STRAW, YELLOWISH, shift_green, withers
from .grass_nodes import NOISE_MEAN, NOISE_SPREAD, Net, field_pattern

def _surface(net: Net, color, translucent, roughness, specular, normal=None):
    """Plant tissue: matte reflection with a waxy gloss, plus light that passes through."""
    front = net.node("ShaderNodeBsdfPrincipled", {"Base Color": color, "Roughness": roughness, "Specular IOR Level": specular, "Normal": normal})
    back = net.node("ShaderNodeBsdfTranslucent", {"Color": translucent})
    return net.node("ShaderNodeAddShader", {0: front.outputs[0], 1: back.outputs[0]}).outputs[0]


def _new(name: str):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None or not mat.node_tree.nodes:
        mat.use_nodes = True
    mat.node_tree.nodes.clear()
    net = Net(mat.node_tree)
    return mat, net, net.node("ShaderNodeOutputMaterial")


def _plant(net: Net, name: str):
    """A value given to each plant. It sits on the instance, or on the mesh where plants were made real;
    whichever is missing reads as zero."""
    return net.add(net.attribute(name, "INSTANCER")["Factor"], net.attribute(name)["Factor"])


def _sheen(net: Net, color, amount: float):
    """Paler color on plants that the wind has bent over: their blades lie broadside to the sky."""
    if amount <= 0:
        return color
    laid = net.mul(_plant(net, "plant_laid"), amount)
    gray = net.dot(color, (0.30, 0.55, 0.15))
    pale = net.vec("ADD", net.vec("SCALE", color, 1.45), net.vec("SCALE", net.join(1.0, 1.0, 0.75), net.mul(gray, 0.45)))
    return net.color(color, pale, laid)


def blade_material(name: str, hue: float, dryness: float, lightness: float, variation: float, translucency: float, gloss: float, sheen: float = 0.0,
                   natural_leaf_light: bool = False, field=None, grazing_sheen: float = 0.0):
    """Blade shader: pale root, green middle, yellower tip, withered parts in straw and brown.

    With ``natural_leaf_light`` the living part sends back and lets through as much light as real leaves do.
    ``field`` is (amount, size in meters, shift): stretches of the field that are greener, or yellower and more withered."""
    mat, net, out = _new(name)
    stretch = 0.0
    if field and field[0] > 0:
        stretch = net.mul(field[0], field_pattern(net, net.node("ShaderNodeNewGeometry").outputs["Position"], field[1], field[2]))
    along, across, rand = net.split(net.attribute("blade")["Vector"])[:3]
    withered = net.attribute("dry")["Factor"]
    tint, patch, plant_dry = (_plant(net, name) for name in ("plant_tint", "plant_patch", "plant_dry"))
    tone = lambda c: tuple(shift_green(c, hue, dryness, lightness))

    # Three scales of variation: whole patches, single plants and single blades.
    area = net.smooth(patch, NOISE_MEAN - 1.6 * NOISE_SPREAD, NOISE_MEAN + 1.6 * NOISE_SPREAD)
    blend = net.add(net.mul(area, 0.40), net.add(net.mul(tint, 0.30), net.mul(rand, 0.30)))
    spread = net.add(0.5, net.mul(net.sub(blend, 0.5), 2.2 * variation))
    spread = net.sub(spread, net.mul(stretch, 0.50))             # a lush stretch is bluer green, a poor one yellower
    green = net.color(tone(BLUISH), tone(FRESH), net.smooth(spread, 0.0, 0.5))
    green = net.color(green, tone(YELLOWISH), net.smooth(spread, 0.5, 1.05))
    flicker = net.math("FRACT", net.mul(rand, 7.31))
    level = net.add(1.0 - 0.32 * variation, net.mul(flicker, 0.64 * variation))
    level = net.mul(level, net.add(1.0 - 0.20 * variation, net.mul(area, 0.40 * variation)))
    level = net.mul(level, net.sub(1.0, net.mul(stretch, 0.12)))  # and darker, as deep grass is
    green = net.color(green, tone(ROOT), net.mul(net.sub(1.0, net.smooth(along, 0.0, 0.30)), 0.65))
    green = net.color(green, tone(YELLOWISH), net.mul(net.smooth(along, 0.55, 1.0), 0.35))
    rib = net.sub(1.0, net.smooth(net.math("ABSOLUTE", across), 0.0, 0.28))
    green = net.color(green, tone(YELLOWISH * 1.25), net.mul(rib, 0.35))

    # A blade also withers when its own number falls inside the plant's share of dead blades.
    chance = net.math("FRACT", net.mul(rand, 3.77))
    plant_dry = net.math("SUBTRACT", plant_dry, net.mul(stretch, field_withers(dryness)), clamp=True)
    lost = net.math("LESS_THAN", chance, plant_dry)
    dead = net.math("MAXIMUM", withered, lost)
    straw = net.color(tuple(STRAW), tuple(BROWN), net.smooth(net.math("FRACT", net.mul(rand, 13.7)), 0.35, 1.0))
    straw = net.color(straw, tuple(BROWN * 0.8), net.mul(net.sub(1.0, net.smooth(along, 0.0, 0.35)), 0.6))
    color = net.color(green, straw, dead)
    color = _sheen(net, net.vec("SCALE", color, level), sheen)
    through = net.vec("MULTIPLY", color, tuple(np.array([1.12, 1.10, 0.55]) * translucency))
    through = net.vec("SCALE", through, net.sub(1.0, net.mul(dead, 0.5)))
    rough = net.lerp(0.42, 0.75, dead)
    surface = _surface(net, color, through, rough, net.mul(0.42 * gloss, net.sub(1.0, net.mul(dead, 0.6))))
    if natural_leaf_light:
        living = leaf_optics.tissue(mat, leaf_optics.BLADE, color, tone(FRESH), rough, sheen=grazing_sheen)
        surface = net.node("ShaderNodeMixShader", {0: dead, 1: living, 2: surface}).outputs[0]
    net.plug(surface, out.inputs["Surface"])
    return mat


def field_withers(dryness: float) -> float:
    """How much larger the share of withered blades is in the poorest stretch of a field, and smaller in the lushest,
    with field_patches at 1. Green fields differ a little, half-dry ones a lot, and straw is straw everywhere. A field without
    a dead leaf has none in any stretch."""
    return (0.18 + 1.3 * dryness * (1.0 - dryness)) * withers(dryness)


def paint_material(name: str, sheen: float = 0.0, natural_leaf_light: bool = False, grazing_sheen: float = 0.0):
    """Shader for parts that carry their own color; alpha is the share of light passing through.

    Green tissue passes on more light than petals do and shifts it toward yellow, as the blades around it
    do, so that herbs do not stand out dark and bluish where the sun shines through the grass.
    ``natural_leaf_light`` gives the green parts the light of real leaves, and leaves petals as they are.
    """
    mat, net, out = _new(name)
    paint = net.attribute("paint")
    gloss = net.attribute("gloss")["Factor"]
    tint = _plant(net, "plant_tint")
    color = net.vec("SCALE", paint["Color"], net.add(0.88, net.mul(tint, 0.24)))
    share = paint["Alpha"]
    red, green, blue = net.split(paint["Color"])[:3]
    leafy = net.smooth(net.div(green, net.math("MAXIMUM", net.math("MAXIMUM", red, blue), 1e-3)), 1.10, 1.45)
    color = net.color(color, _sheen(net, color, sheen), leafy)
    front = net.vec("SCALE", color, net.sub(1.0, net.mul(net.mul(share, 0.55), net.sub(1.0, leafy))))
    back = net.vec("SCALE", color, net.mul(share, 0.80))
    back = net.vec("MULTIPLY", back, net.join(net.lerp(1.0, 2.9, leafy), net.lerp(1.0, 2.8, leafy), net.lerp(1.0, 1.4, leafy)))
    surface = _surface(net, front, back, net.lerp(0.65, 0.25, gloss), net.lerp(0.20, 0.60, gloss))
    if natural_leaf_light:
        living = leaf_optics.tissue(mat, leaf_optics.LEAF, color, FRESH, net.lerp(0.65, 0.25, gloss), sheen=grazing_sheen)
        surface = net.node("ShaderNodeMixShader", {0: leafy, 1: surface, 2: living}).outputs[0]
    net.plug(surface, out.inputs["Surface"])
    return mat


def soil_material(name: str, soil, cover, moss: float, canopy=None, focus=(0.0, 0.0), canopy_start: float = 0.0, field=None, canopy_range=None):
    """Ground between the plants: crumbly soil, matted dead grass and a little moss.

    ``soil`` is the bare earth color (paths and trunks), ``cover`` how much thatch lies on it.
    The mesh attribute ``wear`` (1 on paths) strips the thatch and packs the earth lighter. Past
    ``canopy_start`` meters from ``focus`` the color fades to ``canopy``, the mean color of the
    grass, so that a field can end without a visible edge.
    """
    mat, net, out = _new(name)
    where = net.node("ShaderNodeNewGeometry").outputs["Position"]
    edge = net.mul(net.sub(net.noise(where, 2.6, 4.0, 0.65), 0.5), 0.9)
    worn = net.attribute("wear")["Factor"]
    wear = net.math("ADD", worn, net.mul(edge, net.smooth(worn, 0.02, 0.35)), clamp=True)
    soil = np.asarray(soil, float)
    grain = net.noise(where, 95.0, 5.0, 0.7)
    crumbs = net.noise(where, 24.0, 4.0, 0.65)
    broad = net.noise(where, 1.3, 3.0, 0.55)
    earth = net.color(tuple(soil * 0.45), tuple(soil * 1.25), net.smooth(crumbs, 0.32, 0.68))
    earth = net.color(earth, tuple(soil * 1.9), net.mul(net.smooth(grain, 0.56, 0.74), 0.6))
    # Matted straw: noise stretched in two directions reads as short lying fibers.
    fibers = None
    for angle, scale in ((0.4, 160.0), (1.7, 145.0), (2.6, 175.0)):
        turned = net.node("ShaderNodeMapping", {"Vector": where, "Rotation": (0, 0, angle), "Scale": (1.0, 0.10, 1.0)}).outputs[0]
        line = net.smooth(net.noise(turned, scale, 2.0, 0.6), 0.55, 0.70)
        fibers = line if fibers is None else net.math("MAXIMUM", fibers, line)
    thatch = net.color(tuple(BROWN * 0.40), tuple(STRAW * 0.62), net.mul(fibers, net.smooth(grain, 0.25, 0.7)))
    green = net.color(thatch, (0.050, 0.068, 0.020), net.mul(net.smooth(broad, 0.42, 0.62), moss))
    mat_share = net.mul(net.smooth(net.add(broad, net.mul(net.sub(crumbs, 0.5), 0.5)), 0.62 - 0.42 * cover, 0.78 - 0.42 * cover), net.sub(1.0, net.smooth(wear, 0.25, 0.75)))
    color = net.color(earth, green, mat_share)
    packed = net.color(tuple(np.minimum(soil * [2.2, 2.5, 2.3], 0.6)), tuple(np.minimum(soil * [3.4, 3.9, 3.7], 0.7)), net.smooth(net.add(net.mul(broad, 0.6), net.mul(crumbs, 0.4)), 0.36, 0.62))
    color = net.color(color, packed, net.mul(net.smooth(wear, 0.35, 0.85), 0.8))
    if canopy is not None:
        flat = net.vec("MULTIPLY", net.vec("SUBTRACT", where, (*focus, 0.0)), (1, 1, 0))
        far = net.smooth(net.length(flat), canopy_start * 0.75, canopy_start * 1.05)
        mottled = net.color(tuple(np.asarray(canopy) * 0.8), tuple(np.asarray(canopy) * 1.2), net.noise(where, 0.05, 6.0, 0.6))
        if field and field[0] > 0 and canopy_range is not None:
            # Past the last blade the field keeps its stretches: the same pattern, in the mean colors of poor and lush grass.
            stretch = net.mul(field[0], field_pattern(net, where, field[1], field[2]))
            poor, lush = (net.color(tuple(np.asarray(c) * 0.8), tuple(np.asarray(c) * 1.2), net.noise(where, 0.05, 6.0, 0.6)) for c in canopy_range)
            mottled = net.color(mottled, poor, net.math("MULTIPLY", stretch, -1.0, clamp=True))
            mottled = net.color(mottled, lush, net.math("MULTIPLY", stretch, 1.0, clamp=True))
        color = net.color(color, mottled, far)
    height = net.add(net.mul(crumbs, 0.7), net.add(net.mul(grain, 0.25), net.mul(fibers, net.mul(mat_share, 0.35))))
    bump = net.node("ShaderNodeBump", {"Height": height, "Strength": 0.7, "Distance": 0.012}).outputs[0]
    bsdf = net.node("ShaderNodeBsdfPrincipled", {"Base Color": color, "Roughness": 0.95, "Specular IOR Level": 0.15, "Normal": bump})
    net.plug(bsdf.outputs[0], out.inputs["Surface"])
    return mat
