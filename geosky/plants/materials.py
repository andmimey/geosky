"""Skin, spines, petals and leaves of the plants. No image textures: every color is worked out from the values on the mesh."""

from __future__ import annotations

import hashlib

import bpy

from ..ground.terrain_nodes import Graph
from ..trees.leaf_twigs import hex_rgb
from . import tissue
from .climber import look as climber

CORK = (0.180, 0.150, 0.118)
CORK_DARK = (0.075, 0.058, 0.044)
WAX = (0.330, 0.400, 0.360)
SCAB = (0.150, 0.098, 0.058)
HOLE = (0.012, 0.009, 0.007)


def make(kind: str, p, label: str):
    """The material ``kind`` for a plant with parameters ``p``, made once for all plants that look the same."""
    shared = kind in climber.READY or kind in climber.MAKERS                       # materials of the trees read many numbers
    looks = repr((kind, [(k, v) for k, v in sorted(p.to_dict().items()) if isinstance(v, str) or k in USED or shared]))
    if kind == "pad" and getattr(p, "trunk", 0.0) > 0.0:
        looks += "trunk"
    if kind in tissue.MAKERS:                                                     # their colors are on the mesh
        looks = repr((kind, [getattr(p, k, None) for k in tissue.USED if kind != "raft" and k != "color_dry" or kind == "raft"]))
    name = f"plant_{label}_{kind}_{hashlib.sha1(looks.encode()).hexdigest()[:6]}"
    mat = bpy.data.materials.get(name)
    if mat is None and kind in climber.READY:
        return climber.READY[kind](name, p)
    if mat is None:
        mat = bpy.data.materials.new(name)
        MAKERS[kind](Graph(mat), p)
    return mat


#: numbers that a material reads from the parameters, besides every color
USED = ("wax", "blemish", "wool", "areole_spacing", "girth", "prints", "spots", "tooth_spacing")


def _vector(g: Graph, name: str):
    return g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=name).outputs["Vector"]


def _own(g: Graph, name: str):
    """A value given to each scattered piece."""
    return g.node("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=name).outputs["Fac"]


def _facing(g: Graph, blend: float = 0.35):
    n = g.node("ShaderNodeLayerWeight")
    n.inputs["Blend"].default_value = blend
    return n.outputs["Facing"]


def _skin(g: Graph, p) -> None:
    """The skin of a cactus stem: young green at the tip, waxy and duller below, cork at the foot of an old plant."""
    rest, rib, tip = _vector(g, "gs_rest"), g.attribute("gs_rib"), g.attribute("gs_tip")
    cork, fuzz, wool, scar = (g.attribute(f"gs_{k}") for k in ("cork", "fuzz", "wool", "scar"))
    broad = g.noise(rest, 3.0, 4.0, 0.6)
    patch = g.noise(rest, 14.0, 5.0, 0.65)
    fine = g.noise(rest, 160.0, 4.0, 0.7)
    pores = g.voronoi(rest, 900.0)
    old, young = hex_rgb(p.color), hex_rgb(p.color_young)
    color = g.mix(g.step(tip, 0.02, 1.6 * max(p.girth, 0.05), 1.0, 0.0), old, young)
    mottle = g.noise(rest, 55.0, 5.0, 0.7)
    crease = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 7.0)), 22.0, 4.0, 0.65)       # the skin wrinkles across the stem
    color = g.scale_color(color, g.add(0.62, g.mul(0.22, broad), g.mul(0.24, patch), g.mul(0.30, mottle)))
    # yellower where the sun has burnt the ribs
    color = g.mix(g.mul(g.step(broad, 0.50, 0.70), g.step(rib, 0.7, 0.1), 0.30), color, g.vector("MULTIPLY", color, (1.45, 1.18, 0.72)))
    # wax lies on the flanks and is rubbed off along the ridge; it is whitest where one looks along the skin
    wax = g.mul(p.wax, g.add(g.mul(0.42, g.step(patch, 0.25, 0.70)), g.mul(0.55, _facing(g, 0.25))), g.step(rib, 0.0, 0.35, 0.55, 1.0))
    color = g.mix(wax, color, WAX)
    # light reaches the bottom of a groove only from above, and dust gathers there
    color = g.scale_color(color, g.step(rib, 0.72, 1.0, 1.0, 0.72))
    speck = g.voronoi(g.vector("ADD", rest, g.vector("SCALE", g.noise(rest, 60.0, 3.0, color=True), scale=0.02)), 34.0)
    if p.blemish > 0.0:
        spots = g.mul(g.step(speck, 0.20, 0.10), g.step(g.noise(rest, 7.0, 3.0), 0.66 - 0.16 * p.blemish, 0.74 - 0.16 * p.blemish))
        frost = g.mul(g.step(g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.45)), 5.2, 6.0, 0.72), 0.70 - 0.10 * p.blemish, 0.76 - 0.10 * p.blemish), g.step(rib, 0.75, 0.2), 0.8)
        color = g.mix(g.math("MAXIMUM", spots, g.mul(frost, p.blemish)), color, SCAB)
        nicks = g.step(g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.35)), 95.0, 3.0, 0.6), 0.74 - 0.05 * p.blemish, 0.80 - 0.05 * p.blemish)
        color = g.mix(g.mul(nicks, 0.7), color, g.scale_color(SCAB, 1.25))
    # cork: gray-brown, split lengthwise into plates
    plates = g.voronoi(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.28)), 55.0, feature="DISTANCE_TO_EDGE")
    bark = g.mix(g.step(plates, 0.0, 0.14), CORK_DARK, g.scale_color(CORK, g.add(0.65, g.mul(0.8, patch))))
    ragged = g.step(g.add(cork, g.mul(g.sub(patch, 0.5), 0.9), g.mul(g.sub(fine, 0.5), 0.3)), 0.30, 0.55)
    ragged = g.mul(ragged, g.step(cork, 0.01, 0.10))
    color = g.mix(ragged, color, bark)
    color = g.mix(g.step(scar, 0.05, 0.45), color, g.scale_color(CORK, 0.95))
    color = g.mix(g.step(scar, 0.62, 0.90), color, HOLE)
    # from far off the spines are a veil over the ridges
    row = g.mul(fuzz, g.step(rib, 0.60, 0.05), g.invert(g.mul(cork, 0.8)))
    veil = g.mix(g.step(tip, 0.01, 0.12 * max(p.girth, 0.05), 1.0, 0.0), hex_rgb(p.spine_color), hex_rgb(p.spine_young))
    # half of them stand in the shade of the others
    color = g.mix(g.mul(row, 0.42), color, g.scale_color(veil, 0.66))
    rough = g.mix_value(ragged, g.step(patch, 0.3, 0.7, 0.42, 0.58), 0.92)
    relief = g.add(g.mul(fine, 0.0006), g.mul(pores, 0.00012), g.mul(patch, 0.0012), g.mul(crease, 0.0022), g.mul(mottle, 0.0010), g.mul(ragged, g.step(plates, 0.0, 0.12), 0.0045))
    if p.wool > 0.0:
        curls = g.noise(rest, 420.0, 5.0, 0.75, 1.5)
        color = g.mix(wool, color, g.scale_color(hex_rgb(p.wool_color), g.step(curls, 0.25, 0.75, 0.70, 1.15)))
        rough = g.mix_value(wool, rough, 1.0)
        relief = g.add(relief, g.mul(wool, curls, 0.006))
    normal = g.bump(relief, 1.0, 1.0)
    g.output(g.principled(Base_Color=color, Roughness=rough, Normal=normal, Specular_IOR_Level=0.42,
                          Subsurface_Weight=0.06, Subsurface_Radius=(0.006, 0.010, 0.003), Subsurface_Scale=1.0))


def _spine(g: Graph, p) -> None:
    """Horn: colored in its first year, gray when old, a little light passing through."""
    along, pick, felt = (g.attribute(f"gs_{k}") for k in ("along", "pick", "felt"))
    years, own = _own(g, "gs_years"), _own(g, "gs_rand")
    grown = g.mix(g.step(g.add(years, g.mul(own, 0.8)), 0.6, 2.8), hex_rgb(p.spine_young), hex_rgb(p.spine_color))
    color = g.mix(g.step(g.add(years, g.mul(g.sub(own, 0.5), 14.0)), 12.0, 45.0), grown, hex_rgb(p.spine_old))
    color = g.scale_color(color, g.mul(g.step(pick, 0.0, 1.0, 0.72, 1.28, smooth=False), g.step(along, 0.0, 0.25, 0.80, 1.0), g.step(along, 0.80, 1.0, 1.0, 0.62)))
    pad = g.mix(g.step(years, 1.0, 12.0), (0.40, 0.33, 0.22), (0.20, 0.18, 0.15))
    color = g.mix(felt, color, pad)
    front = g.principled(Base_Color=color, Roughness=g.mix_value(felt, 0.42, 1.0), Specular_IOR_Level=g.mix_value(felt, 0.5, 0.05))
    through = g.node("ShaderNodeBsdfTranslucent")
    g.plug(through.inputs["Color"], g.scale_color(color, 1.25))
    g.output(g.mix_shader(g.mul(0.28, g.invert(felt)), front, through.outputs[0]))


def _petal(g: Graph, p) -> None:
    """Petals, filaments and fruit: their color is on the mesh, with how much light passes through."""
    color, soft = _vector(g, "gs_color"), g.attribute("gs_soft")
    front = g.principled(Base_Color=color, Roughness=0.48, Specular_IOR_Level=0.35)
    through = g.node("ShaderNodeBsdfTranslucent")
    g.plug(through.inputs["Color"], color)
    g.output(g.mix_shader(soft, front, through.outputs[0]))


def _trunk_bark(g: Graph, rest, patch, fine):
    """Color and height of the bark of a prickly pear that has become a tree: gray scales of uneven size, torn rather than cut, in rough furrows that
    run up the trunk, and smoother gray between them."""
    torn = g.vector("ADD", rest, g.vector("SCALE", g.noise(rest, 60.0, 5.0, 0.75, color=True), scale=0.034))
    scales = g.voronoi(g.vector("MULTIPLY", torn, (1.0, 1.0, 0.55)), 62.0, feature="DISTANCE_TO_EDGE")
    small = g.voronoi(g.vector("MULTIPLY", torn, (1.0, 1.0, 0.75)), 170.0, feature="DISTANCE_TO_EDGE")
    split = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.16)), 70.0, 6.0, 0.74)
    run = g.noise(g.vector("MULTIPLY", torn, (1.0, 1.0, 0.13)), 52.0, 4.0, 0.62)
    where = g.noise(rest, 13.0, 3.0, 0.6)                                 # rough here, worn smooth there
    breaks = g.noise(rest, 34.0, 4.0, 0.7)                                # no seam goes all the way around a scale
    seam = g.mul(g.step(scales, 0.060, 0.0), g.step(breaks, 0.50, 0.62), g.step(where, 0.36, 0.58))
    furrow = g.mul(g.step(run, 0.43, 0.34), g.step(where, 0.28, 0.50, 0.35, 1.0))
    gap = g.math("MAXIMUM", g.mul(seam, 0.75), furrow)
    chip = g.mul(g.step(small, 0.10, 0.0), g.step(patch, 0.40, 0.62))
    color = g.mix(g.step(patch, 0.30, 0.70), g.scale_color(CORK, 0.95), (0.232, 0.214, 0.190))
    color = g.scale_color(color, g.add(0.48, g.mul(0.58, split), g.mul(0.42, where), g.mul(0.22, fine)))
    color = g.mix(g.mul(gap, 0.60), color, CORK_DARK)
    color = g.mix(g.mul(chip, 0.34), color, g.scale_color(CORK_DARK, 1.6))
    height = g.add(g.mul(split, 0.0080), g.mul(gap, -0.0055), g.mul(chip, -0.0014), g.mul(fine, 0.0008))
    return color, height


def _pad(g: Graph, p) -> None:
    """The skin of a flat pad: waxy, scabbed and scratched, and cork where a pad has become part of the trunk."""
    rest, edge, years = _vector(g, "gs_rest"), g.attribute("gs_edge"), g.attribute("gs_years")
    cork, fuzz, own, dry, along = (g.attribute(f"gs_{k}") for k in ("cork", "fuzz", "rand", "wrinkle", "along"))
    broad = g.noise(rest, 9.0, 4.0, 0.6)
    patch = g.noise(rest, 38.0, 5.0, 0.65)
    fine = g.noise(rest, 260.0, 4.0, 0.7)
    color = g.mix(g.step(years, 0.15, 1.6), hex_rgb(p.color_young), hex_rgb(p.color))
    color = g.scale_color(color, g.add(0.62, g.mul(0.26, own), g.mul(0.28, broad), g.mul(0.22, patch)))
    color = g.mix(g.mul(g.step(broad, 0.52, 0.72), 0.35), color, g.vector("MULTIPLY", color, (1.5, 1.2, 0.7)))
    wax = g.mul(p.wax, g.step(years, 0.05, 0.6), g.add(g.mul(0.50, g.step(patch, 0.30, 0.62)), g.mul(0.5, _facing(g, 0.25))))
    color = g.mix(wax, color, WAX)
    # the rim of an old pad is worn and reddish, its foot corky
    color = g.mix(g.mul(g.step(edge, 0.90, 1.0), g.step(years, 0.8, 4.0), g.step(patch, 0.35, 0.65), 0.55), color, SCAB)
    if p.blemish > 0.0:
        spots = g.step(g.voronoi(g.vector("ADD", rest, g.vector("SCALE", g.noise(rest, 80.0, 3.0, color=True), scale=0.012)), 42.0), 0.17, 0.08)
        spots = g.mul(spots, g.step(g.noise(rest, 11.0, 3.0), 0.62 - 0.14 * p.blemish, 0.70 - 0.14 * p.blemish), g.step(years, 0.5, 3.0))
        scratch = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 9.0)), 16.0, 5.0, 0.7)
        scabs = g.mul(g.step(scratch, 0.70 - 0.05 * p.blemish, 0.76 - 0.05 * p.blemish), g.step(years, 1.0, 5.0), 0.7)
        color = g.mix(g.math("MAXIMUM", spots, scabs), color, g.scale_color(SCAB, 1.3))
    plates = g.voronoi(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.6)), 60.0, feature="DISTANCE_TO_EDGE")
    bark = g.mix(g.step(plates, 0.0, 0.14), CORK_DARK, g.scale_color(CORK, g.add(0.65, g.mul(0.8, patch))))
    trunk = float(getattr(p, "trunk", 0.0)) > 0.0
    if trunk:
        bark, furrows = _trunk_bark(g, rest, patch, fine)
    rough_edge = g.step(g.add(cork, g.mul(g.sub(patch, 0.5), 0.9), g.mul(g.sub(0.5, along), 0.5)), 0.32, 0.55)
    rough_edge = g.mul(rough_edge, g.step(cork, 0.01, 0.12))
    color = g.mix(rough_edge, color, bark)
    # areoles that are not drawn: a dot each, in rows
    dots = g.step(g.voronoi(rest, 1.05 / max(p.areole_spacing, 1e-3), randomness=0.25), 0.30, 0.12)
    color = g.mix(g.mul(fuzz, dots, 0.55), color, hex_rgb(p.spine_color))
    wrinkle = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.25)), 60.0, 3.0, 0.6)
    relief = g.add(g.mul(fine, 0.0005), g.mul(patch, 0.0016), g.mul(broad, 0.004), g.mul(dry, wrinkle, 0.006), g.mul(rough_edge, furrows if trunk else g.mul(g.step(plates, 0.0, 0.12), 0.004)))
    normal = g.bump(relief, 1.0, 1.0)
    g.output(g.principled(Base_Color=color, Roughness=g.mix_value(rough_edge, g.step(patch, 0.3, 0.7, 0.44, 0.60), 0.92), Normal=normal, Specular_IOR_Level=0.40,
                          Subsurface_Weight=0.06, Subsurface_Radius=(0.006, 0.010, 0.003), Subsurface_Scale=1.0))


def _leaf(g: Graph, p) -> None:
    """A thick leaf: bloom of wax, the prints of its neighbor's teeth, a horny edge, a dry tip, and straw when it is dead."""
    rest = _vector(g, "gs_rest")
    along, side, meters, dead, young, own = (g.attribute(f"gs_{k}") for k in ("along", "side", "meters", "dead", "young", "rand"))
    aside = g.math("ABSOLUTE", side)
    fibre = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.03)), 420.0, 3.0, 0.6)
    broad = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.35)), 9.0, 4.0, 0.6)
    patch = g.noise(rest, 45.0, 5.0, 0.68)
    color = g.mix(young, hex_rgb(p.color), hex_rgb(p.color_young))
    color = g.scale_color(color, g.add(0.68, g.mul(0.22, own), g.mul(0.24, broad), g.mul(0.12, fibre)))
    wax = g.mul(p.wax, g.add(0.12, g.mul(0.50, g.step(patch, 0.25, 0.65)), g.mul(0.42, _facing(g, 0.3))), g.step(broad, 0.70, 0.45, 0.55, 1.0))
    color = g.mix(wax, color, (0.36, 0.44, 0.42))
    if p.prints > 0.0:
        # a row of scallops runs beside each edge, a tooth's distance apart, and fainter ones across
        saw = g.math("PINGPONG", meters, 0.5 * p.tooth_spacing)
        line = g.math("ABSOLUTE", g.sub(aside, g.add(0.58, g.mul(g.sub(broad, 0.5), 0.3), g.mul(saw, 4.5))))
        print_ = g.mul(g.step(line, 0.055, 0.012), g.step(along, 0.10, 0.25), g.step(along, 0.95, 0.75), g.step(patch, 0.30, 0.52))
        color = g.mix(g.mul(print_, 0.42 * p.prints), color, (0.46, 0.53, 0.48))
        band = g.step(g.noise(g.combine(own, 0.0, meters), 26.0, 2.0), 0.46, 0.62)
        color = g.scale_color(color, g.mix_value(g.mul(band, p.prints), 1.0, 0.88))
    if p.spots > 0.0:
        fleck = g.voronoi(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.42)), 120.0)
        fleck = g.mul(g.step(fleck, 0.34, 0.20), g.step(g.noise(rest, 40.0, 2.0), 0.42, 0.55), g.step(along, 0.9, 0.5, 0.2, 1.0))
        color = g.mix(g.mul(fleck, 0.75 * p.spots), color, (0.52, 0.58, 0.44))
    # sun reddens an edge, and the tooth line is horn
    rim = g.step(aside, 0.955, 0.995)
    color = g.mix(g.mul(rim, 0.75), color, hex_rgb(p.horn_color))
    if p.blemish > 0.0:
        scab = g.mul(g.step(g.voronoi(g.vector("ADD", rest, g.vector("SCALE", g.noise(rest, 70.0, 3.0, color=True), scale=0.02)), 26.0), 0.14, 0.06), g.step(broad, 0.62 - 0.2 * p.blemish, 0.7 - 0.2 * p.blemish))
        tip = g.step(g.add(along, g.mul(g.sub(patch, 0.5), 0.10), g.mul(own, 0.05)), 1.0 - 0.10 * p.blemish, 1.04 - 0.10 * p.blemish)
        color = g.mix(g.mul(g.math("MAXIMUM", scab, tip), g.invert(young), 0.85), color, SCAB)
    # a leaf dries from its tip and its edges inward
    front = g.add(g.mul(dead, 2.2), g.mul(along, 0.7), g.mul(aside, 0.25), g.mul(g.sub(patch, 0.5), 0.5))
    dry = g.mul(g.step(front, 1.25, 1.65), g.step(dead, 0.02, 0.12))
    straw = g.scale_color(hex_rgb(p.color_dead), g.add(0.45, g.mul(0.6, fibre), g.mul(0.35, broad)))
    color = g.mix(dry, color, straw)
    relief = g.add(g.mul(fibre, 0.0007), g.mul(patch, 0.0006), g.mul(dry, fibre, 0.004))
    rough = g.mix_value(dry, g.mix_value(p.wax, 0.34, 0.52), 0.9)
    g.output(g.principled(Base_Color=color, Roughness=rough, Normal=g.bump(relief, 1.0, 1.0), Specular_IOR_Level=0.42,
                          Subsurface_Weight=0.08, Subsurface_Radius=(0.008, 0.014, 0.004), Subsurface_Scale=1.0))


def _horn(g: Graph, p) -> None:
    """Teeth and end spines: dark and polished, paler toward the foot, gray when dead."""
    along, dead = g.attribute("gs_along"), g.attribute("gs_dead")
    color = g.scale_color(hex_rgb(p.horn_color), g.step(along, 0.0, 0.9, 1.35, 0.60))
    color = g.mix(g.mul(dead, 0.7), color, (0.16, 0.14, 0.12))
    g.output(g.principled(Base_Color=color, Roughness=0.38, Specular_IOR_Level=0.5))


MAKERS = {"pad": _pad, "leaf": _leaf, "horn": _horn, "skin": _skin, "spine": _spine, "petal": _petal, **climber.MAKERS, **tissue.MAKERS}
