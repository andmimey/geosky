"""What lies on the ground where no turf does: the gravel and earth of a desert, the moss and lichen of the tundra, and wind-worked sand.

Each function adds its part to the ground shader of :mod:`geosky.ground.terrain_material` and returns a color and a relief in meters.
Where the parts lie comes from layers on the mesh. Land made for a cover brings them along; :func:`layers` works them out for any other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .terrain_nodes import Graph
from .terrain_noise import fbm2
from .terrain_shape import smoothstep

WASH = "geosky_wash"        # 1 on the sandy floor of a dry wash
STONY = "geosky_stony"      # share of the ground that gravel and stones cover, 0 to 1
MOIST = "geosky_moist"      # 1 where water stands or lies just below the surface
RAISED = "geosky_raised"    # 1 on dry rims and the tops of hummocks

@dataclass(frozen=True)
class StoneClass:
    """Loose stones of one size: real close to a camera, painted beyond."""

    size: float             # longest side of the largest, in meters
    scale: float            # places for one along a meter
    share: float            # how many of the places hold one where stones lie thickest


def classes(p) -> list[StoneClass]:
    """The stones that are single things to the eye, from the largest down. What is smaller counts as gravel."""
    sizes = ((p.stone_size, 0.075), (p.stone_size / 2.3, 0.24), (p.stone_size / 5.2, 0.62))
    return [StoneClass(size, 1.04 / size, share) for size, share in sizes if size >= 0.02]


def stone_node(k: int, which: str) -> str:
    """Name of the shader node that holds the distance at which class ``k`` begins (near) and ends (far) to be painted."""
    return f"geosky_stones_{k}_{which}"


# Surface colors as linear reflectance.
EARTH = (0.300, 0.212, 0.142)
STONE = (0.215, 0.172, 0.138)
VARNISH = (0.042, 0.029, 0.022)
QUARTZ = (0.560, 0.500, 0.430)
DESERT_ROCK = (0.205, 0.142, 0.100)
DESERT_SCRUB = ((0.048, 0.050, 0.026), (0.110, 0.108, 0.062))
MOSS = (0.082, 0.088, 0.028)
MOSS_DEEP = (0.034, 0.040, 0.016)
SEDGE_GREEN = (0.150, 0.146, 0.050)
SEDGE_STRAW = (0.300, 0.215, 0.098)
LICHEN = (0.430, 0.410, 0.290)
LICHEN_DULL = (0.250, 0.240, 0.165)
DWARF_SHRUB = (0.042, 0.046, 0.019)
DWARF_RUST = (0.190, 0.066, 0.026)
PEAT = (0.024, 0.017, 0.011)


def layers(cover: str, x, y, slope, flow, hollow, seed: int) -> dict:
    """The layers a cover needs, on land that was not made for it: the drainage lines are its washes and its wet ground.
    ``slope`` is in degrees."""
    if cover == "desert":
        wash = smoothstep(0.50, 0.66, flow + 0.12 * fbm2(x / 11.0, y / 11.0, seed + 1701, 3)) * smoothstep(14.0, 7.0, slope)
        stony = (0.72 + 0.45 * fbm2(x / 38.0, y / 38.0, seed + 1702, 3)) * (1.0 - 0.8 * wash)
        return {"wash": wash.astype(np.float32), "stony": np.clip(stony, 0.0, 1.0).astype(np.float32)}
    if cover == "tundra":
        moist = 0.35 + 0.6 * flow + 0.35 * hollow
        return {"moist": np.clip(moist, 0.0, 1.0).astype(np.float32), "raised": smoothstep(0.2, -0.6, hollow).astype(np.float32)}
    return {}


def scaled(color, by) -> tuple:
    return tuple(c * by for c in color)


def between(a, b, t: float) -> tuple:
    return tuple(x + (y - x) * t for x, y in zip(a, b))


# ------------------------------------------------------------------------------------------- stones

def stone_tint(g: Graph, pick, shade, p):
    """The color of one stone from two numbers of its own, 0 to 1. Painted stones and real ones share it."""
    base = tuple(p.stone_color or STONE)
    warm = (base[0] * 1.42, base[1] * 1.18, base[2] * 1.02)
    cool = (base[0] * 0.80, base[1] * 0.80, base[2] * 0.93)
    color = g.mix(g.step(pick, 0.30, 0.62), cool, base)
    color = g.mix(g.step(pick, 0.66, 0.82), color, warm)
    color = g.scale_color(color, g.step(shade, 0.0, 1.0, 0.62, 1.42, smooth=False))
    # Desert varnish: the older the stone, the darker, and never all of them alike.
    dark = g.step(g.add(shade, g.mul(pick, 0.35)), 1.45 - 1.6 * p.varnish, 1.85 - 1.6 * p.varnish, 0.0, 0.88)
    color = g.mix(dark, color, VARNISH)
    return g.mix(g.step(pick, 0.955, 0.965, 0.0, 0.85), color, QUARTZ)


def mean_stone(p) -> tuple:
    """What stones look like from so far away that none stands out."""
    base = tuple(p.stone_color or STONE)
    return between(base, VARNISH, min(max(0.95 * p.varnish - 0.05, 0.0), 0.85))


def _painted_stones(g: Graph, pos, p, scale: float, share, color, relief, amount=1.0):
    """Stones about ``0.7 / scale`` meters across laid over a color. ``share`` is the part of the places that holds one."""
    cell = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
    g.plug(cell.inputs["Vector"], pos)
    g.plug(cell.inputs["Scale"], scale)
    distance = cell.outputs["Distance"]
    pick, shade, width = g.split(cell.outputs["Color"])
    chosen = g.step(g.sub(share, g.math("FRACT", g.mul(g.add(pick, width), 7.13))), -0.01, 0.01)
    inside = g.sub(g.add(0.26, g.mul(width, 0.26)), distance)
    mask = g.mul(chosen, g.step(inside, 0.0, 0.06), amount)
    color = g.mix(mask, color, stone_tint(g, pick, shade, p))
    return color, g.add(relief, g.mul(chosen, g.step(inside, 0.0, 0.24), amount, 0.24 / scale))


def stone_material(p, name: str):
    """Surface of the real stones: their own two numbers give the color, and dust lies at the foot and in the dents."""
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)

    def own(attribute):
        return g.node("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name=attribute).outputs["Fac"]

    pick, shade = own("gs_pick"), own("gs_shade")
    place = g.vector("ADD", g.coords("Object"), g.combine(g.mul(pick, 31.0), g.mul(shade, 17.0), 0.0))
    broad, fine = g.noise(place, 2.6, 4.0, 0.62), g.noise(place, 21.0, 4.0, 0.7)
    _, _, up = g.split(g.coords("Object"))
    color = g.scale_color(stone_tint(g, pick, shade, p), g.mul(g.step(broad, 0.3, 0.7, 0.78, 1.22), g.step(fine, 0.3, 0.7, 0.82, 1.18)))
    dust = g.step(g.add(up, g.mul(g.sub(broad, 0.5), 0.22), g.mul(g.sub(fine, 0.5), 0.10)), 0.02, 0.17, 0.62, 0.05)
    color = g.mix(dust, color, scaled(p.soil_color or EARTH, 1.05))
    relief = g.add(g.mul(broad, 0.020), g.mul(fine, 0.007))
    normal = g.bump(relief, 0.2, 0.7)
    g.output(g.principled(Base_Color=color, Roughness=g.step(shade, 0.2, 0.9, 0.88, 0.62), Normal=normal, Specular_IOR_Level=0.3))
    return mat


def desert(g: Graph, p, pos, slope, tuft):
    """Bare earth, gravel and stones. Returns color and relief."""
    wash, stony = g.attribute(WASH), g.attribute(STONY)
    earth = tuple(p.soil_color or EARTH)
    x, y, _ = g.split(pos)
    flat = g.combine(x, y, 0.0)
    distance = g.node("ShaderNodeCameraData").outputs["View Distance"]
    wide = g.noise(flat, 1.0 / 27.0, 5.0, 0.6, distortion=0.5)
    blotch = g.noise(flat, 1.0 / 3.4, 5.0, 0.64)
    crumb = g.noise(pos, 60.0, 4.0, 0.72)
    # Redder where the ground is old, paler where dust and silt have settled.
    color = g.mix(g.step(wide, 0.36, 0.66), (earth[0] * 0.90, earth[1] * 0.82, earth[2] * 0.74), (earth[0] * 1.12, earth[1] * 1.14, earth[2] * 1.17))
    color = g.scale_color(color, g.mul(g.step(blotch, 0.28, 0.72, 0.80, 1.18), g.step(crumb, 0.28, 0.72, 0.78, 1.20)))
    relief = g.add(g.mul(crumb, 0.006), g.mul(g.noise(pos, 13.0, 4.0, 0.62), 0.018), g.mul(blotch, 0.10))

    # The floor of a wash is coarse pale sand, sorted into streaks along the way the water ran.
    az = math.radians((p.view_direction + 204.0) % 360.0)
    down = g.add(g.mul(x, math.sin(az)), g.mul(y, math.cos(az)))
    across = g.sub(g.mul(x, math.cos(az)), g.mul(y, math.sin(az)))
    streak = g.noise(g.combine(g.mul(down, 0.10), across, 3.0), 1.5, 5.0, 0.62, distortion=0.6)
    pale = between(earth, (0.52, 0.45, 0.35), 0.42)
    sand = g.mix(g.step(streak, 0.36, 0.66), scaled(pale, 0.72), pale)
    sand = g.scale_color(sand, g.step(g.noise(pos, 150.0, 2.0, 0.7), 0.25, 0.75, 0.80, 1.18))
    color = g.mix(wash, color, sand)
    relief = g.mix_value(wash, relief, g.add(g.mul(streak, 0.05), g.mul(crumb, 0.004)))

    amount = g.mul(stony, p.stones)
    color, relief = _painted_stones(g, pos, p, 120.0, g.mul(amount, 1.15), color, relief, g.step(distance, 6.0, 14.0, 1.0, 0.0))
    color, relief = _painted_stones(g, g.vector("ADD", pos, (3.1, 7.7, 0.0)), p, 60.0, g.mul(amount, 1.05), color, relief, g.step(distance, 12.0, 30.0, 1.0, 0.0))
    # What would be single stones is painted only where the real ones have become too small to see.
    for k, one in enumerate(classes(p)):
        far = g.step(distance, _named(g, stone_node(k, "near"), 0.0), _named(g, stone_node(k, "far"), 0.001))
        gone = 620.0 * one.size                          # too small to tell apart in any but a very large picture
        color, relief = _painted_stones(g, g.vector("ADD", pos, (9.4 + 3.7 * k, 2.3 * k, 0.0)), p, one.scale, g.mul(amount, one.share), color, relief,
                                        g.mul(far, g.step(distance, gone, 2.6 * gone, 1.0, 0.0)))
    # Farther off they run together into the tone of the whole.
    cover = g.mul(g.step(amount, 0.0, 0.85, 0.0, 0.80, smooth=False), g.step(distance, 12.0, 90.0))
    grain = g.noise(flat, 1.0 / 0.9, 5.0, 0.72)
    tone = g.scale_color(mean_stone(p), g.step(grain, 0.30, 0.70, 0.70, 1.35))
    color = g.mix(cover, color, tone)

    # Low bushes stand all over such a plain. From afar they are what one sees of it; close up real plants belong there.
    if p.scrub > 0.0:
        bush = g.noise(flat, 1.0 / 2.2, 3.0, 0.62)
        crowd = g.add(g.mul(g.sub(wide, 0.5), 0.30), 0.13 * p.scrub, g.mul(wash, 0.03))
        mask = g.mul(g.step(g.add(bush, crowd), 0.605, 0.640), g.step(distance, 70.0, 420.0), g.step(slope, 34.0, 20.0))
        color = g.mix(g.mul(mask, 0.88), color, g.mix(g.step(tuft, 0.35, 0.65), *DESERT_SCRUB))
        relief = g.add(relief, g.mul(mask, 0.5))
    return color, relief


def _named(g: Graph, name: str, value: float):
    """A number in the shader that can be found again and set once the cameras are known."""
    node = g.node("ShaderNodeValue")
    node.name = name
    node.outputs[0].default_value = value
    return node.outputs[0]


# ------------------------------------------------------------------------------------------- tundra

def tundra(g: Graph, p, pos, patch):
    """Moss, lichen, sedge, dwarf shrubs and peat. Returns color, relief and how wet the ground is."""
    x, y, _ = g.split(pos)
    flat = g.combine(x, y, 0.0)
    distance = g.node("ShaderNodeCameraData").outputs["View Distance"]
    moist, raised = g.attribute(MOIST), g.attribute(RAISED)
    mats = g.noise(flat, 1.0 / 1.9, 5.0, 0.66, distortion=0.4)
    spots = g.noise(flat, 1.0 / 0.32, 5.0, 0.68)
    fuzz = g.noise(pos, 38.0, 4.0, 0.75)
    fields = g.noise(flat, 1.0 / 34.0, 5.0, 0.6, distortion=0.6)

    # Sedge and moss make the ground color: greener where water is near, straw where the leaves of last year still stand.
    straw = g.step(g.add(g.mul(fields, 0.45), g.mul(patch, 0.30), g.mul(spots, 0.25), g.mul(moist, -0.10)), 0.60 - 0.40 * p.dryness, 0.76 - 0.40 * p.dryness)
    color = g.mix(straw, SEDGE_GREEN, SEDGE_STRAW)
    moss = g.mix(g.step(spots, 0.35, 0.65), MOSS_DEEP, MOSS)
    color = g.mix(g.mul(g.step(g.add(g.mul(mats, 0.7), g.mul(spots, 0.3), g.mul(raised, 0.08)), 0.47, 0.60), 0.85), color, moss)
    # Dwarf birch and heather keep to ground that drains.
    shrubs = g.mul(g.step(g.add(g.mul(patch, 0.55), g.mul(mats, 0.45), g.mul(raised, 0.13), g.mul(moist, -0.16)), 0.575 - 0.14 * p.heath, 0.625 - 0.14 * p.heath), min(1.4 * p.heath, 1.0))
    rust = between(DWARF_SHRUB, DWARF_RUST, min(1.3 * p.dryness, 1.0))
    color = g.mix(g.mul(shrubs, 0.85), color, g.mix(g.step(spots, 0.38, 0.66), DWARF_SHRUB, rust))
    # Lichen lies like old snow on the driest and most open places.
    pale = g.add(g.mul(raised, 0.42), g.mul(mats, 0.40), g.mul(spots, 0.42), g.mul(fields, 0.25), g.mul(moist, -0.30))
    crust = g.mul(g.step(pale, 0.93 - 0.46 * p.lichen, 1.05 - 0.46 * p.lichen), 1.0 if p.lichen > 0.0 else 0.0)
    color = g.mix(g.mul(crust, 0.92), color, g.mix(g.step(fuzz, 0.32, 0.68), LICHEN_DULL, LICHEN))
    # Peat shows where water stands in spring.
    soaked = g.step(g.add(moist, g.mul(g.sub(spots, 0.5), 0.55), g.mul(g.sub(mats, 0.5), 0.45)), 0.80, 1.06)
    earth = tuple(p.soil_color or PEAT)
    color = g.mix(g.mul(soaked, 0.82), color, g.mix(g.step(spots, 0.4, 0.7), earth, scaled(MOSS_DEEP, 1.1)))
    if p.bare_soil > 0.0:
        # Frost stirs the ground and leaves bare gray scars.
        scar = g.step(g.add(g.voronoi(flat, 1.0 / 5.5), g.mul(g.sub(mats, 0.5), 0.35), g.mul(moist, 0.12)), 0.05 + 0.20 * p.bare_soil, 0.02 + 0.13 * p.bare_soil)
        color = g.mix(g.mul(scar, 0.85), color, g.mix(spots, (0.120, 0.102, 0.080), (0.215, 0.190, 0.155)))
    # Moss is full of small shadows; from afar they are lost and leave broader ones between the tussocks.
    color = g.scale_color(color, g.step(fuzz, 0.28, 0.72, 0.55, 1.42))
    middle = g.step(distance, 30.0, 160.0)
    color = g.scale_color(color, g.mix_value(middle, 1.0, g.step(g.noise(flat, 1.0 / 1.3, 5.0, 0.7), 0.32, 0.68, 0.66, 1.34)))
    relief = g.add(g.mul(spots, 0.085), g.mul(fuzz, 0.016), g.mul(mats, 0.12), g.mul(shrubs, spots, 0.12), g.mul(middle, mats, 0.4))
    return color, relief, g.mul(soaked, 0.8)


# --------------------------------------------------------------------------------------------- sand

def worked_sand(g: Graph, p, pos, slope, sand):
    """Wind ripples that fork and run together, on all but the slip faces. Returns the color of the sand and the relief."""
    x, y, _ = g.split(pos)
    az = math.radians(p.wind_direction)
    down = g.add(g.mul(x, math.sin(az)), g.mul(y, math.cos(az)))
    across = g.sub(g.mul(x, math.cos(az)), g.mul(y, math.sin(az)))
    flat = g.combine(down, across, 0.0)
    distance = g.node("ShaderNodeCameraData").outputs["View Distance"]
    # Two trains of ripples of nearly one length, each strong where the other is weak. Where they are equal, crests end or fork.
    bend = g.add(g.mul(g.noise(flat, 0.24, 2.0, 0.45), 1.05), g.mul(g.noise(flat, 1.25, 2.0, 0.5), 0.085))
    first = g.mul(g.add(down, bend), 2.0 * math.pi / 0.115)
    second = g.mul(g.add(down, g.mul(across, 0.06), bend), 2.0 * math.pi / 0.122)
    a = g.noise(flat, 0.40, 2.0, 0.5)
    a, b = g.step(a, 0.40, 0.60), g.step(a, 0.60, 0.40)
    even = g.add(g.mul(a, g.math("COSINE", first)), g.mul(b, g.math("COSINE", second)))
    odd = g.add(g.mul(a, g.math("SINE", first)), g.mul(b, g.math("SINE", second)))
    turn = g.add(g.mul(g.math("ARCTAN2", odd, even), 0.5 / math.pi), 0.5)
    # A long back toward the wind and a short steep front.
    wave = g.math("MINIMUM", g.mul(turn, 1.0 / 0.68), g.mul(g.invert(turn), 1.0 / 0.32))
    wave = g.step(wave, 0.0, 1.0)
    strength = g.step(g.noise(flat, 0.16, 4.0, 0.6), 0.30, 0.62, 0.45, 1.0)
    fades = g.mul(strength, g.step(slope, 29.0, 23.0), g.step(distance, 28.0, 75.0, 1.0, 0.0), p.ripples)
    grain = g.noise(pos, 260.0, 2.0, 0.7)
    color = g.scale_color(sand, g.step(grain, 0.25, 0.75, 0.86, 1.12))
    # Coarser, paler grains ride on the crests and dark ones gather between them.
    color = g.scale_color(color, g.mix_value(fades, 1.0, g.add(0.90, g.mul(wave, 0.15))))
    # On a slip face sand runs down in tongues, one over the other.
    tongues = g.noise(g.combine(g.mul(down, 0.10), across, 0.0), 0.75, 5.0, 0.6, distortion=0.4)
    sliding = g.step(slope, 26.0, 31.0)
    relief = g.add(g.mul(wave, fades, 0.0085), g.mul(sliding, tongues, 0.06), g.mul(g.noise(flat, 0.6, 4.0, 0.55), 0.035), g.mul(grain, 0.0004))
    return color, relief
