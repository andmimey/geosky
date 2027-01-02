"""Thin leaves, stalks, wood and down of the plants in strips.py and its neighbors. The color of every point is worked out with the shape, in NumPy, as
the share of light that it sends back; the shaders here add what is finer than the mesh, and let light through as real leaves do.

A small shape that is drawn at many places has ``gs_shade`` on its mesh, 1 for plain, and takes its color from ``gs_tint`` of each place. Where
nothing is repeated the color is on the mesh, as ``gs_color``. ``gs_dead`` and ``gs_dry`` say in the same two ways how far tissue has dried."""

from __future__ import annotations

import numpy as np

from .. import leaf_optics
from ..ground.terrain_nodes import Graph
from ..trees.leaf_twigs import hex_rgb

#: what a green leaf lets through against what it sends back, in red, green and blue, and the same for a dry one. From the numbers of leaf_optics.py
THROUGH = tuple(t / r for r, t in zip(*leaf_optics.LEAF))
DRY_THROUGH = (0.34, 0.28, 0.18)


def rgb(text: str) -> np.ndarray:
    return np.array(hex_rgb(text), float)


def blend(a, b, share) -> np.ndarray:
    """Color ``a`` passing into ``b``, for arrays of shares."""
    share = np.asarray(share, float)[..., None]
    return np.asarray(a, float) * (1.0 - share) + np.asarray(b, float) * share


def _paint(g: Graph) -> tuple:
    """The color of a point and how dry it is, from the mesh or from the place where a small shape stands."""
    vector = lambda kind, name: g.node("ShaderNodeAttribute", attribute_type=kind, attribute_name=name).outputs["Vector"]
    value = lambda kind, name: g.node("ShaderNodeAttribute", attribute_type=kind, attribute_name=name).outputs["Fac"]
    color = g.vector("ADD", vector("GEOMETRY", "gs_color"), g.vector("SCALE", vector("INSTANCER", "gs_tint"), scale=value("GEOMETRY", "gs_shade")))
    return color, g.math("ADD", value("GEOMETRY", "gs_dead"), value("INSTANCER", "gs_dry"), clamp=True), vector("GEOMETRY", "gs_rest")


def _tissue(g: Graph, p) -> None:
    """A thin leaf or a green stalk: light sent back, light let through and a waxy gloss, with the fine lines of its veins. Dry, it is dull and lets little through."""
    color, dead, rest = _paint(g)
    side = g.math("ABSOLUTE", g.attribute("gs_side"))
    fibre = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.02)), 900.0, 2.0, 0.6)
    blotch = g.noise(rest, 38.0, 4.0, 0.65)
    color = g.scale_color(color, g.add(0.72, g.mul(0.28, fibre), g.mul(0.28, blotch)))
    color = g.mix(g.mul(g.step(side, 0.10, 0.0), 0.30, g.invert(dead)), color, g.scale_color(color, 1.55))                       # the midrib is paler
    color = g.mix(g.mul(dead, g.step(blotch, 0.52, 0.70), 0.55), color, g.vector("MULTIPLY", color, (0.55, 0.47, 0.40)))         # mold and weather on dry leaves
    color = g.vector("MAXIMUM", color, (leaf_optics.GLOSS + 0.002,) * 3)                                                        # the gloss is taken off it
    thin = p.translucency
    share = g.mix(dead, tuple(thin * v for v in THROUGH), tuple(thin * v for v in DRY_THROUGH))
    one = (1.0, 1.0, 1.0)
    rough = g.mix_value(dead, 0.62 - 0.34 * p.gloss, 0.85)
    relief = g.bump(g.add(g.mul(fibre, 0.0004), g.mul(dead, blotch, 0.0012)), 1.0, 1.0)
    g.output(leaf_optics.tissue(g.material, (color, g.vector("MULTIPLY", color, share)), one, one, rough, relief))


def _raft(g: Graph, p) -> None:
    """The leaf of a water lily: waxy, with veins that run from the stalk to the rim and fork on the way, red underneath, and brown in spots when it is old."""
    color, rest, along, turn, worn = (g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="gs_color").outputs["Vector"], g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="gs_rest").outputs["Vector"],
                                     *(g.attribute(f"gs_{k}") for k in ("along", "turn", "worn")))
    broad, fine = g.noise(rest, 14.0, 4.0, 0.6), g.noise(rest, 170.0, 4.0, 0.7)
    bent = g.add(turn, g.mul(0.16, broad))
    ray = lambda count, width: g.step(g.math("ABSOLUTE", g.math("SINE", g.mul(0.5 * count, bent))), width, 0.0)
    veins = g.math("MAXIMUM", g.mul(ray(17.0, 0.16), g.step(along, 1.0, 0.45)), g.mul(ray(34.0, 0.13), g.step(along, 0.35, 0.60), g.step(along, 1.05, 0.80), 0.7))
    color = g.scale_color(color, g.add(0.50, g.mul(0.62, broad), g.mul(0.38, fine)))
    color = g.mix(g.mul(0.42, veins), color, g.scale_color(color, 1.7))
    # a dull film of dust and dried water, thickest away from the rim, and dark specks that insects leave
    film = g.mul(g.step(g.noise(rest, 21.0, 5.0, 0.75), 0.46, 0.74), g.step(along, 1.0, 0.7))
    color = g.mix(g.mul(0.30, film), color, (0.19, 0.19, 0.14))
    speck = g.mul(g.step(g.noise(rest, 260.0, 2.0, 0.5), 0.70, 0.76), g.step(broad, 0.44, 0.56))
    color = g.mix(g.mul(0.65, speck), color, (0.045, 0.035, 0.018))
    # brown grows from the rim inward and along the veins as it ages, through ochre, with torn soft borders
    spot = g.add(g.mul(0.62, g.noise(rest, 30.0, 6.0, 0.72)), g.mul(0.38, g.noise(rest, 120.0, 4.0, 0.7)))
    edge = g.add(g.mul(g.step(along, 0.80, 1.0), 0.16), g.mul(0.03, veins))
    near = g.add(spot, edge, g.mul(0.34, worn))
    color = g.mix(g.mul(0.75, worn, g.step(near, 0.60, 0.80)), color, (0.20, 0.125, 0.045))
    brown = g.step(near, 0.72, 0.88)
    color = g.mix(g.mul(0.85, brown), color, g.scale_color(hex_rgb(p.color_dry), g.add(0.45, g.mul(0.7, fine), g.mul(0.35, broad))))
    below = g.node("ShaderNodeNewGeometry").outputs["Backfacing"]
    color = g.mix(g.mul(0.75, below), color, (0.17, 0.075, 0.055))
    color = g.vector("MAXIMUM", color, (leaf_optics.GLOSS + 0.002,) * 3)
    rough = g.add(0.46 - 0.34 * p.gloss, g.mul(0.16, fine), g.mul(0.3, brown), g.mul(0.22, film))
    relief = g.bump(g.add(g.mul(broad, 0.006), g.mul(veins, -0.0006), g.mul(fine, 0.0003)), 1.0, 1.0)
    one = (1.0, 1.0, 1.0)
    share = tuple(p.translucency * v for v in THROUGH)
    g.output(leaf_optics.tissue(g.material, (color, g.vector("MULTIPLY", color, share)), one, one, rough, relief))


def _wood(g: Graph, p) -> None:
    """Bark of shrubs: split lengthwise, gray with weather on top of its color."""
    color, _, rest = _paint(g)
    crack = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.07)), 420.0, 4.0, 0.7)
    broad = g.noise(g.vector("MULTIPLY", rest, (1.0, 1.0, 0.3)), 45.0, 4.0, 0.65)
    color = g.scale_color(color, g.add(0.40, g.mul(0.75, g.step(crack, 0.30, 0.68)), g.mul(0.45, broad)))
    g.output(g.principled(Base_Color=color, Roughness=0.88, Specular_IOR_Level=0.22, Normal=g.bump(g.add(g.mul(crack, 0.0022), g.mul(broad, 0.0015)), 1.0, 1.0)))


def _down(g: Graph, p) -> None:
    """Hairs and felt too fine to draw one by one: a reed's plume, the head of a bulrush."""
    color, _, rest = _paint(g)
    nap = g.noise(rest, 1400.0, 3.0, 0.7)
    clump = g.noise(rest, 160.0, 3.0, 0.6)
    color = g.scale_color(color, g.add(0.45, g.mul(0.62, nap), g.mul(0.48, clump)))
    front = g.principled(Base_Color=color, Roughness=1.0, Specular_IOR_Level=0.05, Normal=g.bump(g.add(g.mul(nap, 0.0006), g.mul(clump, 0.0018)), 1.0, 1.0))
    through = g.node("ShaderNodeBsdfTranslucent")
    g.plug(through.inputs["Color"], color)
    g.output(g.mix_shader(0.25, front, through.outputs[0]))


MAKERS = {"tissue": _tissue, "raft": _raft, "wood": _wood, "down": _down}
#: numbers that these materials read from the parameters
USED = ("translucency", "gloss", "color_dry")
