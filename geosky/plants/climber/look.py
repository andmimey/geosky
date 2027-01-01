"""The materials of climbers and of the walls they grow on. Leaves, petals and bark are those of the trees, so that an ivy and the
oak under it are lit alike. Nothing here is an image: brick and plaster are computed too, in meters."""

from __future__ import annotations

from dataclasses import replace

from ...ground.terrain_nodes import Graph
from ...trees import bark, leaf_shading
from ...trees.leaf_twigs import hex_rgb
from . import params


def _bark(name: str, p):
    return bark.make_material({"preset": "generic", **params.bark(p)})


def _blade(name: str, p):
    return leaf_shading.leaf_material(name, params.foliage(p), hex_rgb(p.leaf_color), None)


def _trim(name: str, p):
    return leaf_shading.part_material(name)


def _standard(name: str, p):
    return leaf_shading.petal_material(name, params.foliage(p))


def _wing(name: str, p):
    """Wings and keel of a pea flower are darker than its standard."""
    def dark(text: str, by: tuple) -> str:
        return "#" + "".join(f"{int(int(text[i:i + 2], 16) * k):02x}" for i, k in zip((1, 3, 5), by))

    return leaf_shading.petal_material(name, replace(params.foliage(p), petal_color=dark(p.petal_color, (0.72, 0.60, 0.86)), petal_base_color=dark(p.petal_color, (0.95, 0.90, 1.0))))


#: materials that come ready from the trees: a function of a name and the parameters
READY = {"bark": _bark, "blade": _blade, "trim": _trim, "standard": _standard, "wing": _wing}


def _stalk(g: Graph, p) -> None:
    """Leaf stalks: the color of the leaf where they meet it, reddish or brown toward the stem."""
    rand, along = g.attribute("gs_rand"), g.attribute("gs_along")
    color = g.mix(g.mul(g.step(along, 0.2, 1.1), 0.7), hex_rgb(p.stalk_color), tuple(min(1.0, 1.7 * c) for c in hex_rgb(p.leaf_color)))
    if p.autumn_colors and not p.evergreen:
        color = g.mix(g.mul(g.attribute("gs_turned"), 0.7), color, hex_rgb(p.autumn_colors[-1]))
    g.output(g.principled(Base_Color=g.scale_color(color, g.add(0.75, g.mul(rand, 0.5))), Roughness=0.5, Specular_IOR_Level=0.35))


def _face(g: Graph):
    """The place on a wall in meters: along it, and up."""
    return g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="gs_wall").outputs["Vector"]


def _plaster(g: Graph, p) -> None:
    """Old lime plaster, a little uneven."""
    at = _face(g)
    fine = g.noise(at, 45.0, 6.0)
    color = g.mix(g.step(g.noise(at, 0.9, 5.0), 0.35, 0.7), hex_rgb("#c9bda3"), hex_rgb("#b3a488"))
    relief = g.add(g.noise(at, 9.0, 5.0), g.mul(fine, 0.4))
    g.output(g.principled(Base_Color=g.scale_color(color, g.add(0.82, g.mul(fine, 0.36))), Roughness=0.92, Specular_IOR_Level=0.25, Normal=g.bump(relief, 0.004, 0.8)))


def _brick(g: Graph, p) -> None:
    """Red brick in lime mortar, 22 by 7 centimeters, each brick in its own tone."""
    at = _face(g)
    fine, wide = g.noise(at, 45.0, 6.0), g.noise(at, 0.9, 5.0)
    # the lines are not quite straight
    away = g.combine(g.mul(g.sub(g.noise(at, 5.0, 2.0), 0.5), 0.012), g.mul(g.sub(g.noise(at, 4.0, 2.0), 0.5), 0.010), 0.0)
    brick = g.node("ShaderNodeTexBrick")
    for name, value in (("Vector", g.vector("ADD", at, away)), ("Scale", 1.0), ("Mortar Size", 0.0055), ("Mortar Smooth", 0.35), ("Bias", 0.0), ("Brick Width", 0.225), ("Row Height", 0.075),
                        ("Color1", (0.0, 0.0, 0.0)), ("Color2", (1.0, 1.0, 1.0)), ("Mortar", (0.5, 0.5, 0.5))):
        g.plug(brick.inputs[name], value)
    joint, tone = brick.outputs["Fac"], g.split(brick.outputs["Color"])[0]
    clay = hex_rgb("#6a4c40")
    for k, other in enumerate(("#8a6352", "#7a5748", "#96755f", "#846152")):
        clay = g.mix(g.step(tone, 0.25 * k, 0.25 * (k + 1), smooth=False), clay, hex_rgb(other))
    clay = g.scale_color(clay, g.add(0.62, g.mul(fine, 0.45), g.mul(g.noise(at, 14.0, 4.0), 0.32)))
    color = g.mix(joint, clay, g.scale_color(hex_rgb("#a59a85"), g.add(0.7, g.mul(fine, 0.6))))
    color = g.mix(g.step(wide, 0.52, 0.78, 0.0, 0.35), color, hex_rgb("#5c5a4a"))                    # weathering in wide patches
    g.output(g.principled(Base_Color=color, Roughness=0.9, Specular_IOR_Level=0.25, Normal=g.bump(g.add(g.invert(joint), g.mul(fine, 0.35)), 0.005, 0.8)))


#: materials drawn here, in the same way as those of the other forms
MAKERS = {"stalk": _stalk, "brick": _brick, "plaster": _plaster}
