"""Procedural stone: mineral grain, veins, layers, stains, lichen and moss. No image textures.

The shader works in the rock's own meters, so grain keeps its size on small and large rocks
alike. It reads three values stored on the mesh (cavity, edge and position across the
layering) and works out by itself which surfaces face up and how close they are to the ground.
"""

from __future__ import annotations

from .terrain_nodes import Graph

CAVITY = "geosky_cavity"
EDGE = "geosky_edge"
BED = "geosky_bed"
GROWTH = "geosky_growth"

# Stone types: (dark, light, second mineral, stain), as linear reflectance.
STONES = {
    "granite": ((0.115, 0.107, 0.098), (0.300, 0.282, 0.258), (0.040, 0.037, 0.035), (0.260, 0.175, 0.110)),
    "limestone": ((0.215, 0.202, 0.176), (0.420, 0.400, 0.355), (0.330, 0.300, 0.250), (0.190, 0.160, 0.115)),
    "sandstone": ((0.270, 0.175, 0.105), (0.480, 0.350, 0.225), (0.200, 0.110, 0.065), (0.300, 0.140, 0.070)),
    "slate": ((0.055, 0.058, 0.064), (0.150, 0.152, 0.158), (0.090, 0.085, 0.082), (0.170, 0.115, 0.070)),
    "basalt": ((0.045, 0.043, 0.042), (0.125, 0.120, 0.115), (0.070, 0.062, 0.055), (0.140, 0.085, 0.050)),
}
MOSS_GREEN = (0.085, 0.112, 0.022)
MOSS_BROWN = (0.085, 0.070, 0.026)
LICHEN_PALE = (0.470, 0.480, 0.420)
LICHEN_GREEN = (0.285, 0.305, 0.130)
LICHEN_OCHRE = (0.340, 0.200, 0.060)
LICHEN_BLACK = (0.036, 0.036, 0.032)
SOIL_STAIN = (0.085, 0.060, 0.040)
PATINA = (0.56, 0.52, 0.44)


def rock_material(p, name: str):
    """Material for rocks built with the parameters ``p`` (a RockParams)."""
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    dark, light, mineral, stain = STONES[p.stone]
    where = g.coords("Object")
    # Instances of one shape get their own patch of pattern and their own brightness.
    own = g.object_info("Random")
    # Patterns keep their size in meters on boulders and shrink with stones below about a meter.
    fit = min(1.0, p.size / 1.2)
    where = g.vector("SCALE", where, scale=1.0 / fit)
    pos = g.vector("ADD", where, g.combine(g.mul(own, 37.0), g.mul(own, 53.0), g.mul(own, 71.0)))
    cavity = g.attribute(CAVITY)
    edge = g.attribute(EDGE)
    unit = fit / max(p.grain_size, 1e-4)

    # ----------------------------------------------------------------------- bare stone
    cloud = g.noise(pos, 1.9, 6.0, 0.62)
    mottled = g.noise(pos, 13.0, 5.0, 0.68)
    speck = g.noise(pos, 0.55 * unit, 2.0, 0.6)
    tone = g.add(g.mul(cloud, 0.55), g.mul(mottled, 0.45))
    color = g.mix(g.step(tone, 0.36, 0.64), dark, light)
    if p.stone in ("granite", "basalt"):
        crystals = g.voronoi(pos, 0.5 * unit, output="Color")
        kind, shine, _ = g.split(crystals)
        color = g.mix(g.step(kind, 0.60, 0.72, 0.0, 0.55 * p.speckle), color, mineral)
        color = g.mix(g.step(shine, 0.70, 0.85, 0.0, 0.40 * p.speckle), color, g.scale_color(light, 1.35))
    else:
        color = g.scale_color(color, g.step(speck, 0.3, 0.7, 1.0 - 0.18 * p.speckle, 1.0 + 0.14 * p.speckle))
    if p.strata > 0.0 or p.stone in ("sandstone", "slate"):
        level = g.add(g.attribute(BED), g.mul(g.sub(cloud, 0.5), 0.06 * p.size))
        bands = g.noise(g.combine(0.0, 0.0, level), 2.2 / max(p.bed_thickness * p.size * 0.5, 0.02), 5.0, 0.7)
        color = g.mix(g.step(bands, 0.42, 0.62, 0.0, 0.60), color, g.scale_color(color, 0.52))
        color = g.mix(g.step(bands, 0.36, 0.44, 0.30, 0.0), color, mineral)
    if p.veins > 0.0:
        # A vein is a thin sheet: a tilted plane, slightly wavy, that pinches out in places.
        for normal, gap in (((0.62, 0.35, 0.70), 0.74), ((-0.48, 0.71, 0.52), 1.13)):
            across = g.add(g.vector("DOT_PRODUCT", pos, normal, output=1), g.mul(g.sub(cloud, 0.5), 0.30),
                           g.mul(g.sub(mottled, 0.5), 0.02))
            off = g.math("ABSOLUTE", g.sub(g.math("FRACT", g.mul(across, 1.0 / gap)), 0.5))
            width = g.mul(g.step(g.noise(pos, 1.6, 3.0), 0.47, 0.68), 0.014)
            line = g.step(g.sub(width, off), 0.0, 0.003)
            color = g.mix(g.mul(line, p.veins), color, (0.50, 0.48, 0.44))

    # ------------------------------------------------------------------------ weathering
    # A film of dust, algae and iron dulls and darkens stone. It takes hold in blotches that widen into each other.
    film = g.step(g.add(g.mul(cloud, 0.7), g.mul(mottled, 0.3), g.mul(cavity, 0.12)), 0.72 - 0.62 * p.weathering, 0.86 - 0.62 * p.weathering)
    # Under it lies clean stone, which is lighter for being full of fresh crystal faces.
    color = g.scale_color(color, 1.38 - 0.38 * p.weathering)
    color = g.mix(g.mul(film, 0.35 + 0.35 * p.weathering), color, g.vector("MULTIPLY", color, PATINA))
    rust = g.step(g.noise(pos, 1.05, 6.0, 0.70), 0.54, 0.68, 0.0, 0.62)
    color = g.mix(g.mul(rust, p.weathering), color, stain)
    # Fresh stone shows on worn edges, and dust and damp darken the corners.
    color = g.scale_color(color, g.step(edge, 0.25, 0.75, 1.0, 1.0 + 0.22 * p.weathering))
    color = g.scale_color(color, g.step(cavity, 0.15, 0.80, 1.0, 0.42))
    # Rain leaves dark streaks down the sides.
    x, y, z = g.split(pos)
    streaks = g.noise(g.combine(x, y, g.mul(z, 0.12)), 5.0, 5.0, 0.65)
    facing = g.geometry("Normal")
    _, _, up = g.split(facing)
    side = g.mul(g.step(up, 0.75, 0.35), g.step(up, -0.5, 0.0))
    color = g.scale_color(color, g.invert(g.mul(g.step(streaks, 0.52, 0.68), side, 0.42 * p.weathering)))
    color = g.scale_color(color, g.step(own, 0.0, 1.0, 0.82, 1.14, smooth=False))

    # ---------------------------------------------------------------------------- lichen
    crusted = 0.0
    if p.lichen > 0.0:
        ragged = g.vector("ADD", pos, g.vector("SCALE", g.noise(pos, 24.0, 4.0, 0.65, color=True), scale=0.07))
        exposed = g.mul(g.step(up, -0.35, 0.45), g.step(cavity, 0.60, 0.25))
        kinds = ((6.0, 5.1, LICHEN_BLACK), (5.0, 0.0, LICHEN_PALE), (11.0, 3.7, LICHEN_GREEN),
                 (9.0, 8.3, LICHEN_OCHRE))
        plates = g.voronoi(ragged, 210.0, feature="DISTANCE_TO_EDGE")
        for scale, shift, tint in kinds:
            place = g.vector("ADD", ragged, (shift, shift, shift))
            spots = g.voronoi(place, scale, output="Distance")
            pick, size_of, _ = g.split(g.voronoi(place, scale, output="Color"))
            share = p.lichen * (0.40 if tint is LICHEN_OCHRE else 1.0)
            radius = g.mul(g.step(pick, 1.0 - 0.90 * share, 1.0 - 0.60 * share), g.add(0.20, g.mul(size_of, 0.34)))
            inside = g.sub(radius, spots)
            spot = g.step(inside, 0.0, 0.018)
            colony = g.step(g.noise(pos, 1.7, 3.0, 0.55), 0.60 - 0.28 * p.lichen, 0.66 - 0.28 * p.lichen)
            crust = g.scale_color(tint, g.mul(g.step(plates, 0.0, 0.16, 0.45, 1.0), g.step(g.noise(pos, 80.0, 4.0, 0.75), 0.25, 0.75, 0.60, 1.15),
                                              g.step(inside, 0.01, 0.09, 1.18, 0.95)))
            cover = g.mul(spot, exposed, colony)
            color = g.mix(g.mul(cover, 0.85), color, crust)
            crusted = g.math("MAXIMUM", crusted, cover)

    # ----------------------------------------------------------------------- fine relief
    grit = g.noise(pos, 0.42 * unit, 4.0, 0.7)
    wobble = g.vector("SCALE", g.noise(pos, 9.0, 2.0, color=True), scale=0.12)
    pits = g.step(g.voronoi(g.vector("ADD", pos, wobble), 21.0), 0.05, 0.32)
    relief = g.add(g.mul(mottled, 0.026), g.mul(grit, 1.1 * p.grain_size / fit), g.mul(pits, 0.006),
                   g.mul(cloud, 0.03))
    roughness = 0.88
    if p.stone in ("granite", "basalt"):
        # Freshly split crystals catch the light on their flat sides; weather dulls them.
        roughness = g.step(shine, 0.55, 0.95, 0.80 + 0.08 * p.weathering, 0.36 + 0.50 * p.weathering)
    # Rain and wind leave a smoother skin where the film lies, the hollows stay rough, and lichen is chalky.
    roughness = g.mix_value(g.mul(film, g.invert(cavity), 0.8 * p.weathering), roughness, 0.70)
    if p.lichen > 0.0:
        roughness = g.mix_value(crusted, roughness, 0.96)

    # ------------------------------------------------------------------ moss and ground line
    _, _, world_z = g.split(g.geometry("Position"))
    _, _, origin_z = g.split(g.object_info("Location"))
    over_ground = g.sub(world_z, origin_z)
    if p.moss > 0.0:
        cushion = g.noise(pos, 3.1, 6.0, 0.66)
        tuft = g.noise(pos, 48.0, 4.0, 0.7)
        sprigs = g.voronoi(pos, 170.0)
        damp = g.step(over_ground, 0.0, 0.35 * p.size, 0.16, 0.0)
        hold = g.add(g.mul(up, 0.42), g.mul(cavity, 0.34), g.mul(g.sub(cushion, 0.5), 1.5), damp)
        moss_mask = g.step(g.add(hold, g.mul(g.sub(tuft, 0.5), 0.30)), 0.76 - 0.85 * p.moss, 0.83 - 0.85 * p.moss)
        moss = g.mix(g.step(g.noise(pos, 6.0, 3.0), 0.40, 0.66), MOSS_GREEN, MOSS_BROWN)
        moss = g.scale_color(moss, g.mul(g.step(tuft, 0.3, 0.72, 0.45, 1.45), g.step(sprigs, 0.10, 0.75, 1.40, 0.70)))
        color = g.mix(moss_mask, color, moss)
        # A cushion is thin at its rim, and small scraps lie flat.
        thick = g.step(hold, 0.76 - 0.85 * p.moss, 0.98 - 0.85 * p.moss)
        relief = g.mix_value(moss_mask, relief, g.add(0.014, g.mul(tuft, 0.022), g.mul(cushion, 0.02), g.mul(sprigs, -0.004)))
        roughness = g.mix_value(moss_mask, roughness, 1.0)
    if p.greenery > 0.0:
        # Under and around living moss the stone carries a film of roots, algae and soil, thickest where the moss is oldest.
        film_edge = g.add(g.attribute(GROWTH), g.mul(g.sub(mottled, 0.5), 0.5), g.mul(g.sub(g.noise(pos, 60.0, 3.0, 0.7), 0.5), 0.4))
        rooted = g.step(film_edge, 0.02, 0.22)
        color = g.mix(g.mul(rooted, 0.92), color, g.mix(g.step(mottled, 0.35, 0.65), (0.030, 0.034, 0.012), (0.070, 0.085, 0.022)))
        roughness = g.mix_value(rooted, roughness, 0.95)
    soil_edge = g.add(over_ground, g.mul(g.sub(mottled, 0.5), 0.12 * p.size), g.mul(g.sub(cloud, 0.5), 0.10 * p.size))
    # The stain of the ground wears off with the stone it is on.
    color = g.mix(g.step(soil_edge, 0.0, 0.07 * p.size, 0.75 * (1.0 - min(1.0, 2.0 * p.wear)), 0.0), color, SOIL_STAIN)
    if p.wet > 0.0:
        # Water fills the pores of the stone: it reflects less from inside and more from its skin.
        soaked = g.mul(g.step(g.add(g.mul(cavity, 0.8), mottled), 0.25, 0.85, 0.45, 1.0), p.wet)
        color = g.scale_color(color, g.invert(g.mul(soaked, 0.42)))
        roughness = g.mix_value(soaked, roughness, 0.30)

    normal = g.bump(relief, fit, p.surface_grain)
    sheen = g.mul(moss_mask, 0.35) if p.moss > 0.0 else 0.0
    g.output(g.principled(Base_Color=color, Roughness=roughness, Normal=normal, Specular_IOR_Level=0.35, Sheen_Weight=sheen,
                          Sheen_Roughness=0.6, Sheen_Tint=(0.55, 0.70, 0.30)))
    if p.moss > 0.0:
        # Moss stands on the stone in cushions a centimeter or two thick, so it shows in the outline too.
        lift = g.node("ShaderNodeDisplacement")
        g.plug(lift.inputs["Height"], g.mul(moss_mask, thick, g.add(0.004, g.mul(g.step(tuft, 0.30, 0.72), 0.009), g.mul(g.step(cushion, 0.4, 0.7), 0.008)), fit))
        g.plug(lift.inputs["Midlevel"], 0.0)
        g.plug(lift.inputs["Scale"], 1.0)
        out = next(n for n in g.tree.nodes if n.type == "OUTPUT_MATERIAL")
        g.tree.links.new(lift.outputs[0], out.inputs["Displacement"])
        mat.displacement_method = "DISPLACEMENT"
    return mat
