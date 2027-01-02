"""Procedural materials for the ground. No image textures.

The ground shader layers grass-colored turf, bare soil, sand, scree, rock and snow. Where each
one shows is decided by steepness, by hollows and drainage lines (stored on the mesh as
attributes by the terrain builder) and by noise, the way the real covers sort themselves:
soil and grass hold on gentle ground, rock breaks through where it is steep, scree collects
under the rock and in gullies, and grass stays greener where water gathers.
"""

from __future__ import annotations

import math

from . import geology
from . import terrain_covers as covers
from .terrain_nodes import Graph

SLOPE = "geosky_slope"      # steepness in degrees / 90
FLOW = "geosky_flow"        # 0 on ridges, 1 in the main drainage lines
HOLLOW = "geosky_hollow"    # -1 on crests, 0 on even ground, 1 in hollows
TALUS = "geosky_talus"      # 1 on the fans of loose blocks below a cliff
BEDDING = "geosky_bedding"  # 1 where a cliff shows its beds, 0 where the rock is shattered
PEAKS = "geosky_peaks"      # 1 on the high peaks at the head of a valley
CATCH = "geosky_catch"      # meters by which the snow line lies lower where snow gathers, below 0 where it does not stay
SCAR = "geosky_scar"        # 1 where rock has broken away
SPLIT = "geosky_split"      # 1 where joints have split the rock
GRAVEL = "geosky_gravel"    # 1 on the bed and bars of a river
DAMP = "geosky_damp"        # 1 in old channels on a valley floor
ABOVE = "geosky_above"      # height in meters above the river's water
REST = "geosky_rest"        # height the textures are laid out by, for land whose height changes with age
SHORE = "geosky_shore"      # height in meters above the nearest pond, lake or sea and the reach of its waves
DRY = "geosky_dry"          # 0 in and beside that water, 1 where grass can grow
STONE = "geosky_stone"      # with geology: share of the ground without soil
FACE = "geosky_face"        # with geology: 1 on standing rock, 0 on loose stone
LEVEL = "geosky_level"      # with geology: place in the pile of beds, in meters
COARSE = "geosky_coarse"    # with geology: 1 where the mesh is too coarse for blocks and thin beds
BEDS = ("geosky_bed_r", "geosky_bed_g", "geosky_bed_b")     # with geology: color of the bed
GROUND_LAYERS = {"stone": STONE, "face": FACE, "level": LEVEL, "coarse": COARSE, "bed_r": BEDS[0], "bed_g": BEDS[1], "bed_b": BEDS[2],
                 "slope": SLOPE, "flow": FLOW, "hollow": HOLLOW, "talus": TALUS, "bedding": BEDDING, "gravel": GRAVEL, "damp": DAMP, "above": ABOVE,
                 "peaks": PEAKS, "catch": CATCH, "scar": SCAR, "split": SPLIT, "rest": REST, "shore": SHORE, "dry": DRY, "wash": covers.WASH, "stony": covers.STONY, "moist": covers.MOIST, "raised": covers.RAISED}
# On the water surface:
DEPTH = "geosky_depth"      # water depth in meters
FOAM = "geosky_foam"        # 0 on gentle reaches, 1 where the bed is steep
ALONG = "geosky_along"      # meters up the river
BESIDE = "geosky_beside"    # meters to the right of its middle line

# Surface colors as linear reflectance.
TURF_GREEN = (0.105, 0.128, 0.040)
TURF_DEEP = (0.060, 0.082, 0.026)
TURF_STRAW = (0.285, 0.222, 0.105)
HEATH = (0.105, 0.074, 0.046)
SCRUB_DARK = (0.026, 0.032, 0.013)
SCRUB_LIGHT = (0.070, 0.068, 0.028)
CROWN = 5.0                 # distance between trees in the painted forest, in meters
FOREST_DARK = (0.012, 0.019, 0.009)
FOREST_LIGHT = (0.052, 0.068, 0.027)
SOIL_DARK = (0.070, 0.047, 0.030)
SOIL_LIGHT = (0.175, 0.125, 0.082)
ROCK_DARK = (0.044, 0.040, 0.036)
ROCK_LIGHT = (0.185, 0.168, 0.145)
SCREE_DARK = (0.092, 0.081, 0.068)
SCREE_LIGHT = (0.215, 0.190, 0.158)
SAND_DRY = (0.440, 0.310, 0.180)
SAND_CORAL = (0.700, 0.640, 0.530)
SAND_WET = (0.150, 0.105, 0.066)
MUD_DARK = (0.030, 0.023, 0.015)
MUD_LIGHT = (0.085, 0.066, 0.043)
SNOW = (0.82, 0.84, 0.87)
GRAVEL_DARK = (0.150, 0.142, 0.130)
GRAVEL_LIGHT = (0.350, 0.332, 0.302)
RIVER_SAND = (0.330, 0.285, 0.220)
MIST_HEIGHT = 20.0          # meters over which mist on a valley floor thins to a third


def ground_material(p, name: str, water_level: float | None = None, haze: dict | None = None, river: bool = False,
                    rest: bool = False, shore: dict | None = None, calm: float = 0.0):
    """Material for the land surface. ``p`` is a TerrainParams.

    ``river`` turns on gravel, wet edges and damp ground from the river layers. With ``rest`` the
    textures are laid out by the stored resting height, so that they stay on the ground while the ground
    itself rises or sinks from frame to frame. ``shore`` says that the land carries the layer of its height above
    the water around it, and what that shore is made of: ``mud`` and ``pale`` sand, both 0 to 1. ``run`` is how high waves run up it, in meters.
    ``calm`` from 0 to 1 is for mountains of dry rock seen from kilometers off: blotches of the rock even out, and the gullies fill with pale rubble.
    """
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    pos = g.geometry("Position")
    east, north_, height = g.split(pos)
    if p.world_radius is not None:
        # on a ball, height is the distance from its middle
        middle = (p.stage_x, p.stage_y, -p.world_radius)
        height = g.sub(g.vector("DISTANCE", pos, middle, output=1), p.world_radius)
    if rest:
        pos = g.combine(east, north_, g.attribute(REST))
    slope = g.mul(g.attribute(SLOPE), 90.0)
    flow = g.attribute(FLOW)
    hollow = g.attribute(HOLLOW)
    damp = g.attribute(DAMP) if river else 0.0
    cliffs = river and p.cliff_bands
    beds = geology.applies(p)
    falls, split = cliffs and bool(p.rockfalls), cliffs and p.split_rock != "none"

    # Shared noises, from field-sized patches down to grain.
    broad = g.noise(pos, 1.0 / 95.0, 4.0, 0.55, distortion=0.4)
    patch = g.noise(pos, 1.0 / 11.0, 5.0, 0.62)
    tuft = g.noise(pos, 1.0 / 0.55, 4.0, 0.65)
    thatch = g.noise(pos, 46.0, 3.0, 0.7)
    distance = g.node("ShaderNodeCameraData").outputs["View Distance"]
    soil, soil_relief = _stony_soil(g, pos, patch, tuft, p.soil_color)
    roughness = 0.95
    if p.cover == "desert":
        color, relief_fine = covers.desert(g, p, pos, slope, tuft)
    elif p.cover == "tundra":
        color, relief_fine, soaked = covers.tundra(g, p, pos, patch)
        roughness = g.mix_value(soaked, roughness, 0.42)
    else:
        color, relief_fine = _turf(g, p, pos, slope, flow, hollow, damp, broad, patch, tuft, thatch, distance, soil, soil_relief)

    # ------------------------------------------------------------------------------- sand
    dune_grain = g.noise(pos, 220.0, 2.0, 0.6)
    drift = g.step(g.add(g.mul(broad, 0.6), g.mul(patch, 0.4)), 0.36, 0.64)
    shored = water_level is not None or shore is not None
    mud, pale = (shore.get("mud", 0.0), shore.get("pale", 0.0)) if shore is not None else (0.0, 0.0)
    dry = tuple(a + (b - a) * pale for a, b in zip(p.sand_color or SAND_DRY, SAND_CORAL))
    sand = g.mix(drift, g.scale_color(dry, 0.84), dry)
    sand = g.mix(g.step(dune_grain, 0.3, 0.7, 0.0, 0.18), sand, SAND_WET if p.sand_color is None else covers.scaled(dry, 0.35))
    if p.ripples > 0.0:
        sand, sand_relief = covers.worked_sand(g, p, pos, slope, sand)
    sand_mask = p.sand
    if shored:
        above = g.attribute(SHORE) if shore is not None else g.sub(height, water_level)
        reach = 0.25 + 1.6 * p.beach
        strip = g.step(g.add(above, g.mul(g.sub(patch, 0.5), 1.1 * reach)), 0.75 * reach, 1.25 * reach, 1.0, 0.0)
        strip = g.mul(strip, g.step(slope, 24.0, 12.0), 1.0 if p.beach > 0.0 else 0.0)
        sand_mask = g.math("MAXIMUM", sand_mask, strip)
        if p.shingle > 0.0:
            gravel = g.step(g.add(g.mul(patch, 0.5), g.mul(tuft, 0.5)),
                            0.70 - 0.60 * p.shingle, 0.80 - 0.60 * p.shingle)
            sand = g.mix(gravel, sand, g.mix(0.45, soil, SCREE_LIGHT))
        wet = g.step(g.add(above, g.mul(g.sub(patch, 0.5), 0.12)), 0.04, 0.16, 1.0, 0.0)
        if mud:
            # Mud reaches as far up as the water keeps the ground soaked. Under water it covers everything but the odd stone.
            sand = g.mix(g.mul(mud, g.step(g.add(patch, g.mul(above, -0.8)), 0.30, 0.60)), sand, g.mix(tuft, MUD_DARK, MUD_LIGHT))
        if shore is not None:
            # No turf under water, whatever the strip above it is.
            soaked = g.step(g.add(above, g.mul(g.sub(patch, 0.5), 0.10), g.mul(g.sub(tuft, 0.5), 0.10)), 0.02, 0.09, 1.0, 0.0)
            sand_mask = g.math("MAXIMUM", sand_mask, soaked)
        sand = g.mix(wet, sand, g.scale_color(sand, 0.45 + 0.25 * pale))
    color = g.mix(sand_mask, color, sand)
    if p.ripples <= 0.0:
        sand_relief = _wind_ripples(g, pos, p) if p.sand > 0.0 else g.add(g.mul(tuft, 0.05), g.mul(thatch, 0.004))
    if shored and p.shingle > 0.0:
        sand_relief = g.mix_value(gravel, sand_relief, soil_relief)
    relief_fine = g.mix_value(sand_mask, relief_fine, sand_relief)

    # Roughness follows the cover: wet stone and damp gullies shine a little, dry ground does not.
    run = shore.get("run", 0.0) if shore is not None else 0.0
    if run > 0.0:
        # Sand that a wave has just left keeps a film of water and mirrors the sky.
        film = g.mul(g.step(g.add(above, g.mul(g.sub(patch, 0.5), 0.2 * run)), -0.45 * run, 0.05 * run, 1.0, 0.0),
                     g.step(above, -1.7 * run, -1.3 * run), sand_mask)
        roughness = g.mix_value(film, roughness, 0.20)
        relief_fine = g.mix_value(film, relief_fine, g.mul(relief_fine, 0.35))
    if p.boulders > 0.0:
        color, relief_fine = _boulders(g, p, pos, broad, g.step(distance, 30.0, 90.0), color, relief_fine)

    # -------------------------------------------------------------------------------- forest
    if p.forest > 0.0 and not (river and p.slope_belts):
        color, relief_fine = _forest(g, p, pos, height, slope, flow, patch, color, relief_fine, river)
    if river and p.floodplain:
        color, relief_fine = _floodplain(g, p, pos, broad, patch, damp, color, relief_fine)

    # -------------------------------------------------------------------------- river gravel
    if river:
        color, relief_fine, wet_bank = _river_gravel(g, pos, patch, tuft, color, relief_fine, p.gravel_bars)
        roughness = g.mix_value(wet_bank, roughness, 0.28)

    # --------------------------------------------------------------------- scree and rock
    # Plants climb far up a face where ledges hold soil, and thin out toward the heights.
    ledges = g.noise(g.vector("MULTIPLY", pos, (1.0, 1.0, 2.2)), 1.0 / 38.0, 6.0, 0.66)
    top = p.snow_line if p.snow_line is not None and p.snow_line > 0.0 else 1.6 * max(p.relief, 1.0)
    ragged = g.add(g.mul(g.sub(patch, 0.5), 24.0), g.mul(g.sub(ledges, 0.5), 62.0), g.mul(g.sub(tuft, 0.5), 9.0),
                   g.step(height, 0.35 * top, 1.1 * top, 0.0, 15.0))
    if shore is not None:
        # Sand and silt settle on the bed of still water and leave only its steepest rock bare.
        ragged = g.add(ragged, g.step(above, -0.25, 0.35, -25.0, 0.0))
    steep = g.add(slope, ragged, g.mul(hollow, -7.0))
    loose = g.add(slope, ragged, g.mul(hollow, 10.0), g.mul(flow, 6.0))
    scree_mask = g.mul(g.step(loose, p.rock_slope - 9.0, p.rock_slope - 3.0), p.scree)
    if cliffs:
        debris = g.mul(g.attribute(TALUS), g.step(slope, 44.0, 25.0))
        scree_mask = g.math("MAXIMUM", scree_mask, debris)
    if beds:
        # Where soil lies has been worked out from the beds; the shader only frays the edge.
        fray = g.add(g.mul(g.sub(patch, 0.5), 0.55), g.mul(g.sub(ledges, 0.5), 0.50), g.mul(g.sub(tuft, 0.5), 0.25))
        scree_mask = g.step(g.add(g.attribute(STONE), fray), 0.36, 0.64)
        if shore is not None:
            scree_mask = g.mul(scree_mask, g.step(above, -0.25, 0.35, 0.2, 1.0))
    large, _, _ = g.split(g.voronoi(pos, 1.7, output="Color"))
    small, _, _ = g.split(g.voronoi(pos, 7.0, output="Color"))
    # Slides of different age and stone size lie side by side, drawn out down the slope.
    slides = g.noise(g.vector("MULTIPLY", pos, (1.0, 1.0, 0.25)), 1.0 / 17.0, 5.0, 0.66, distortion=0.3)
    age = g.add(g.mul(g.sub(slides, 0.5), 2.0), g.mul(g.sub(ledges, 0.5), 1.1), g.mul(hollow, -0.10))
    stone = p.rock_color or (covers.DESERT_ROCK if p.cover == "desert" else None)
    if beds:
        stone = p.rock_color or geology.mean_color(geology.resolve(p.geology))
    scree_dark, scree_light = (SCREE_DARK, SCREE_LIGHT) if stone is None else (covers.scaled(stone, 0.62), covers.scaled(stone, 1.42))
    scree = g.mix(g.add(g.mul(large, 0.35), g.mul(small, 0.35), 0.10, age), g.scale_color(scree_dark, 0.75), scree_light)
    scree_relief = g.add(g.mul(g.voronoi(pos, 1.7), -0.30), g.mul(g.voronoi(pos, 7.0), -0.08))
    if beds:
        scree = g.mix(0.35, scree, g.scale_color(g.combine(*(g.attribute(k) for k in BEDS)), g.step(slides, 0.3, 0.7, 0.8, 1.35)))
    if cliffs:
        blocks = g.voronoi(pos, 0.47)
        scree = g.scale_color(scree, g.step(g.add(slides, g.mul(blocks, 0.18)), 0.44, 0.72, 1.0, 0.52))
        scree_relief = g.sub(scree_relief, g.mul(debris, blocks, 0.75))
    # Little of the sky reaches the bottom of a gully between the loose blocks.
    scree = g.scale_color(scree, g.step(hollow, 0.15, 1.1, 1.0, 0.74))
    color = g.mix(scree_mask, color, scree)
    roughness = g.mix_value(scree_mask, roughness, 0.92)
    relief_fine = g.mix_value(scree_mask, relief_fine, scree_relief)

    rock, rock_relief = _bedrock(g, pos, broad, patch, hollow, flow, stone)
    if beds:
        rock, rock_relief, courses = _beds(g, pos, distance)
    if calm > 0.0:
        mean = covers.scaled(stone or ROCK_LIGHT, 0.92)
        shade = g.step(g.add(g.mul(broad, 0.5), g.mul(g.noise(pos, 1.0 / 210.0, 5.0, 0.6), 0.5)), 0.34, 0.66, 0.74, 1.24)
        rock = g.mix(calm, rock, g.scale_color(mean, shade))
        rubble = g.mul(g.step(g.add(flow, g.mul(hollow, 0.35)), 0.16, 0.62), calm)
        rock = g.mix(g.mul(rubble, 0.65), rock, covers.scaled(stone or ROCK_LIGHT, 1.55))
        rock_relief = g.mul(rock_relief, 1.0 - 0.45 * calm)
        # Hard beds crop out as broken ledges, dark with desert varnish, on the faces that are rock and not rubble.
        hard = g.noise(g.combine(g.mul(east, 0.13), g.mul(north_, 0.13), g.add(height, g.mul(east, 0.11), g.mul(north_, -0.07))), 1.0 / 26.0, 5.0, 0.66)
        craggy = g.noise(pos, 1.0 / 33.0, 6.0, 0.70)
        bare = g.mul(g.step(slope, 22.0, 34.0), g.step(g.noise(pos, 1.0 / 260.0, 3.0, 0.55), 0.38, 0.56), g.sub(1.0, g.mul(rubble, 0.8)))
        ledge = g.mul(g.step(g.add(g.mul(hard, 0.65), g.mul(craggy, 0.35)), 0.49, 0.545), bare)
        rock = g.mix(g.mul(ledge, 0.75 * calm), rock, g.scale_color(mean, 0.50))
        rock_relief = g.add(rock_relief, g.mul(ledge, 4.5 * calm), g.mul(craggy, bare, 9.0 * calm))
    if cliffs:
        # By the true height, since the ledges are part of the mesh.
        bedded, steps = _strata(g, g.geometry("Position"), broad, patch, rock, rock_relief)
        bed = g.attribute(BEDDING)
        rock, rock_relief = g.mix(bed, rock, bedded), g.mix_value(bed, rock_relief, steps)
    light = [1.0]
    if split:
        # dark seams that cross the face on a slant
        across = g.add(east, g.mul(north_, -0.50), g.mul(height, 0.78), g.mul(broad, 32.0))
        seam = g.noise(g.combine(across, g.mul(north_, 0.16), g.mul(height, 0.12)), 1.0 / 22.0, 3.0, 0.57)
        crack = g.mul(g.attribute(SPLIT), g.step(seam, 0.43, 0.30))
        light.append(g.mul(crack, -0.43))
        rock_relief = g.sub(rock_relief, g.mul(crack, 2.3))
    if falls:
        light.append(g.mul(g.attribute(SCAR), 0.17))          # fresh rock is paler
    if len(light) > 1:
        rock = g.scale_color(rock, g.add(*light))
    rock_mask = g.step(steep, p.rock_slope - 1.5, p.rock_slope + 2.5)
    if beds:
        rock_mask = g.mul(g.step(g.add(g.attribute(FACE), g.mul(fray, 0.8)), 0.36, 0.64), scree_mask)
    if falls:
        rock_mask = g.math("MAXIMUM", rock_mask, g.step(g.attribute(SCAR), 0.12, 0.55))
    color = g.mix(rock_mask, color, rock)
    relief_fine = g.mix_value(rock_mask, relief_fine, rock_relief)
    seep = g.step(g.add(hollow, g.mul(flow, 0.6), g.mul(g.sub(ledges, 0.5), 1.6)), 0.45, 1.30)
    roughness = g.mix_value(rock_mask, roughness, g.mix_value(seep, g.step(tuft, 0.3, 0.7, 0.66, 0.90), 0.38))
    if river and p.slope_belts:
        color, relief_fine = _belts(g, p, pos, height, slope, flow, hollow, broad, ledges, patch, color, relief_fine)

    # ------------------------------------------------------------------------------- snow
    if p.snow_line is not None:
        span = max(0.16 * p.relief, 20.0)
        # Snow lasts longer in hollows and on slopes that face away from the midday sun.
        _, north, _ = g.split(g.geometry("Normal"))
        lying = g.add(height, g.mul(g.sub(broad, 0.5), 2.0 * span), g.mul(g.sub(ledges, 0.5), 2.4 * span),
                      g.mul(g.sub(patch, 0.5), 0.8 * span), g.mul(hollow, 0.45 * span), g.mul(north, 0.9 * span))
        holds = g.add(slope, g.mul(g.sub(patch, 0.5), 22.0), g.mul(g.sub(ledges, 0.5), 30.0), g.mul(hollow, -12.0))
        if beds:
            # Far off a mesh no longer shows single ledges: snow lies on the soft beds and slides off the hard ones between them.
            holds = g.add(holds, g.mul(g.sub(courses, 0.5), 95.0, g.math("MAXIMUM", g.step(distance, 600.0, 2500.0), g.attribute(COARSE))))
        snow_mask = g.mul(g.step(lying, p.snow_line - 0.06 * span, p.snow_line + 0.10 * span),
                          g.step(holds, 54.0, 47.0))
        if cliffs and p.snowfields:
            # On the peaks it lies by what gathers there. Small shelves hold a little more, and steep rock shows through.
            shelf = g.step(holds, 44, 24)
            load = g.add(height, g.attribute(CATCH), g.mul(shelf, 135), g.mul(g.sub(broad, 0.5), 510),
                         g.mul(g.sub(ledges, 0.5), 350), g.mul(g.sub(patch, 0.5), 260))
            field = g.mul(g.step(load, p.snow_line + 230, p.snow_line + 445), g.step(height, p.snow_line - 160, p.snow_line + 110),
                          g.step(holds, 48, 69, 1, 0))
            snow_mask = g.mix_value(g.attribute(PEAKS), snow_mask, field)
        if shore is not None:
            snow_mask = g.mul(snow_mask, g.step(above, 0.0, 0.1))
        color = g.mix(snow_mask, color, SNOW)
        relief_fine = g.mix_value(snow_mask, relief_fine, g.mul(patch, 0.25))
        roughness = g.mix_value(snow_mask, roughness, g.step(patch, 0.35, 0.65, 0.48, 0.72))

    normal = g.bump(relief_fine, 1.0, p.surface_grain)
    surface = g.principled(Base_Color=color, Roughness=roughness, Normal=normal, Specular_IOR_Level=0.25)
    if haze:
        surface = add_haze(g, surface, haze)
    g.output(surface)
    return mat


def _turf(g: Graph, p, pos, slope, flow, hollow, damp, broad, patch, tuft, thatch, distance, soil, soil_relief):
    """Grass from fresh green to straw, heath, low bushes, and bare earth between them. Returns color and relief."""
    lush = g.add(g.mul(damp, 0.55), g.mul(flow, 0.35), g.mul(hollow, 0.22), g.mul(g.sub(broad, 0.5), 1.7), g.mul(g.sub(patch, 0.5), 0.9),
                 g.mul(g.sub(tuft, 0.5), 0.5))
    straw = g.step(g.sub(0.5, lush), 0.95 - p.dryness * 1.1, 1.45 - p.dryness * 1.1)
    turf = g.mix(g.step(tuft, 0.35, 0.68), TURF_DEEP, TURF_GREEN)
    turf = g.mix(g.mul(straw, g.step(tuft, 0.2, 0.62, 0.55, 1.0)), turf, TURF_STRAW)
    heath_mask = g.mul(g.step(g.noise(pos, 1.0 / 42.0, 6.0, 0.62, distortion=0.8), 0.53, 0.60),
                       g.step(g.add(hollow, g.mul(flow, 0.7)), 0.45, 0.05), p.heath)
    heath = g.mix(g.step(patch, 0.4, 0.65), HEATH, g.scale_color(HEATH, 0.5))
    color = g.mix(heath_mask, turf, heath)
    # Rushes and low bushes: separate dark clumps, thick in some places and missing in others.
    clump = g.noise(pos, 1.0 / 2.6, 3.0, 0.6)
    crowd = g.add(g.mul(g.sub(g.noise(pos, 1.0 / 60.0, 4.0, 0.6), 0.5), 0.75), g.mul(hollow, 0.03), 0.10 * p.scrub,
                  g.mul(damp, 0.055))
    # Close up they would read as stains, so they fade in with distance from the camera.
    away = g.step(distance, 80.0, 600.0)
    clump_mask = g.mul(g.step(g.add(clump, crowd), 0.605, 0.645), away, 1.0 if p.scrub > 0.0 else 0.0)
    color = g.mix(g.mul(clump_mask, 0.85), color, g.mix(g.step(tuft, 0.35, 0.65), SCRUB_DARK, SCRUB_LIGHT))
    # Gaps between the blades are dark, tips are light.
    color = g.scale_color(color, g.step(thatch, 0.30, 0.70, 0.45, 1.50))
    relief_fine = g.add(g.mul(tuft, 0.10), g.mul(thatch, 0.018), g.mul(patch, 0.4), g.mul(clump_mask, 0.35),
                        g.mul(heath_mask, g.mul(patch, 0.5)))

    # From some way off single blades are lost and tussocks a stride or two wide give turf its grain.
    middle = g.step(distance, 40.0, 220.0)
    tussock = g.noise(pos, 1.0 / 2.4, 5.0, 0.68)
    color = g.scale_color(color, g.mix_value(middle, 1.0, g.step(tussock, 0.32, 0.68, 0.62, 1.38)))
    relief_fine = g.add(relief_fine, g.mul(middle, tussock, 0.9))

    bare = g.add(g.mul(patch, 0.45), g.mul(tuft, 0.40), g.mul(thatch, 0.15), g.mul(g.step(slope, 12.0, 40.0), 0.10))
    soil_mask = g.step(bare, 0.76 - 0.62 * p.bare_soil, 0.86 - 0.62 * p.bare_soil)
    color = g.mix(soil_mask, color, soil)
    relief_fine = g.mix_value(soil_mask, relief_fine, g.add(g.mul(tuft, 0.08), g.mul(patch, 0.4), soil_relief))
    return color, relief_fine


def _boulders(g: Graph, p, pos, broad, away, color, relief):
    """Single gray blocks on open ground, in loose groups. For distances at which only their shape shows."""
    x, y, _ = g.split(pos)
    flat = g.vector("ADD", g.combine(x, y, 0.0), g.vector("SCALE", g.noise(pos, 0.7, 3.0, 0.6, color=True), scale=1.1))
    for spacing, shift in ((9.0, 0.0), (4.0, 31.0)):
        spot = g.vector("ADD", flat, (shift, shift, 0.0))
        near = g.voronoi(spot, 1.0 / spacing)
        pick, shade, girth = g.split(g.voronoi(spot, 1.0 / spacing, output="Color"))
        chosen = g.step(g.add(pick, g.mul(g.sub(broad, 0.5), 0.9)), 1.0 - 0.30 * p.boulders, 1.02 - 0.30 * p.boulders)
        inside = g.sub(g.mul(chosen, g.add(0.10, g.mul(girth, 0.16))), near)
        mask = g.mul(g.step(inside, 0.0, 0.03), away)
        color = g.mix(mask, color, g.mix(shade, ROCK_LIGHT, SCREE_LIGHT))
        relief = g.add(relief, g.mul(g.step(inside, 0.0, 0.16), away, 0.30 * spacing))
    return color, relief


def _forest(g: Graph, p, pos, height, slope, flow, patch, color, relief, river: bool):
    """Conifers seen from afar: a dark, grainy cover with ragged edges, clearings and avalanche tracks."""
    x, y, _ = g.split(pos)
    flat = g.combine(x, y, 0.0)              # trees stand upright, so slopes do not stretch the pattern
    stands = g.noise(flat, 1.0 / 420.0, 6.0, 0.62, distortion=0.5)
    fringe = g.add(g.mul(g.sub(stands, 0.5), 0.9 * p.relief), g.mul(g.sub(patch, 0.5), 0.12 * p.relief))
    low = g.step(g.add(height, fringe), p.tree_line - 0.05 * p.relief, p.tree_line + 0.04 * p.relief, 0.0, 1.0)
    # The denser the forest is meant to be, the smaller the clearings and the steeper the ground it holds.
    open_ = g.add(g.mul(low, 0.6), g.step(slope, p.rock_slope - 5.0, p.rock_slope + 8.0, 0.0, 0.5),
                  g.step(flow, 0.62, 0.80, 0.0, 0.25))
    if river:
        # Floods and old channels keep the ground along a river open.
        open_ = g.add(open_, g.step(g.attribute(GRAVEL), 0.02, 0.35, 0.0, 0.4), g.mul(g.attribute(DAMP), 0.30))
    grows = g.sub(g.add(stands, g.mul(g.sub(patch, 0.5), 0.30)), g.add(open_, 0.68 - 0.42 * p.forest))
    away = g.step(g.node("ShaderNodeCameraData").outputs["View Distance"], 350.0, 900.0)
    thick = g.step(grows, -0.045, 0.045)
    # Single trees stand out along the edges, where the cover breaks up crown by crown.
    shade, tint, girth = g.split(g.voronoi(flat, 1.0 / CROWN, output="Color"))
    crown = g.math("DIVIDE", g.voronoi(flat, 1.0 / CROWN), g.add(0.70, g.mul(girth, 0.55)))
    # Inside a stand the crowns close up; only its rim shows ground between them.
    closed = g.step(grows, 0.0, 0.10)
    mask = g.mul(g.step(g.sub(g.mul(thick, 1.35), shade), 0.0, 0.12),
                 g.math("MAXIMUM", g.step(crown, 0.62, 0.50), closed), away)
    trees = g.mix(g.add(g.mul(tint, 0.6), g.mul(patch, 0.4)), FOREST_DARK, FOREST_LIGHT)
    trees = g.scale_color(trees, g.step(crown, 0.0, 0.6, 1.25, 0.35))
    crowns = g.mul(g.step(crown, 0.0, 0.62, 1.0, 0.0, smooth=False), g.add(3.0, g.mul(tint, 4.0)))
    return g.mix(mask, color, trees), g.mix_value(mask, relief, crowns)


def _groves(g: Graph, p, pos, patch, thick, color, relief):
    """Groups of conifers, small ones between taller ones, where ``thick`` is above about a half. Returns color and relief."""
    x, y, _ = g.split(pos)
    flat = g.combine(x, y, 0.0)
    shade = g.noise(flat, 1.0 / 32.0, 3.0, 0.6)
    tall = g.step(g.voronoi(flat, 1.0 / 10.5), 0.12, 0.69, 1.0, 0.0)
    young = g.step(g.voronoi(flat, 1.0 / 4.7), 0.08, 0.64, 1.0, 0.0)
    tips = g.math("MAXIMUM", g.mul(tall, g.add(0.35, shade)), g.mul(0.66, young))
    groups = g.add(g.mul(g.sub(shade, 0.5), 1.8), g.mul(g.sub(patch, 0.5), 1.2))
    trees = g.mix(g.add(0.32, groups, g.mul(tips, 0.62)), (0.008, 0.015, 0.010), (0.045, 0.084, 0.032))
    cover = g.step(g.add(thick, groups, g.mul(tips, 0.30)), 0.38, 0.67)
    if p.near_trees is not None:
        # They come in as the single trees thin out. Between those the ground shows.
        from .terrain_trees import reach

        near, far = reach(p)
        cover = g.mul(cover, g.step(g.node("ShaderNodeCameraData").outputs["View Distance"], near, far))
    crowns = g.add(g.mul(tips, 4.5), g.mul(groups, 3.5), 2.0)
    return g.mix(cover, color, trees), g.mix_value(cover, relief, crowns)


def _floodplain(g: Graph, p, pos, broad, patch, damp, color, relief):
    """A valley floor as floods leave it: damp swales, open gravel, and higher ground where trees can close up."""
    above = g.attribute(ABOVE)
    high = g.step(above, 0.45, 2.6)
    terrace = g.noise(pos, 1.0 / 205.0, 4.0, 0.57, distortion=0.55)
    green = g.add(g.mul(damp, 0.85), g.mul(g.sub(broad, 0.5), 2.4), g.mul(patch, 0.42))
    grass = g.mix(g.add(g.mul(terrace, 0.65), green), (0.226, 0.169, 0.073), (0.072, 0.121, 0.038))
    scrub = g.step(g.add(damp, g.mul(patch, 1.4), g.sub(broad, 0.5)), 0.88, 1.22)
    grass = g.mix(scrub, grass, (0.025, 0.058, 0.022))
    ground = g.mix(high, (0.108, 0.091, 0.064), grass)
    banks = g.add(g.mul(0.45, patch), g.mul(1.8, scrub), g.mul(1.4, terrace))
    stands = g.add(g.mul(g.sub(terrace, 0.5), 4.5), g.mul(g.sub(broad, 0.5), 2.2), g.mul(damp, -0.88), g.mul(high, 0.53))
    ground, banks = _groves(g, p, pos, patch, stands, ground, banks)
    floor = g.mul(g.step(above, 0.0, 0.24), g.step(above, 8.0, 27.0, 1.0, 0.0))
    return g.mix(floor, color, ground), g.mix_value(floor, relief, banks)


def _belts(g: Graph, p, pos, height, slope, flow, hollow, broad, ledges, patch, color, relief):
    """Forest that climbs the sheltered slopes, cut by snow chutes, with open turf above the last trees. Returns color and relief."""
    _, north, _ = g.split(g.geometry("Normal"))
    line = p.tree_line
    open_top = line + 0.64 * ((p.snow_line or 1.8 * line) - line)
    broken = g.add(g.mul(g.sub(broad, 0.5), 330.0), g.mul(g.sub(ledges, 0.5), 225.0), g.mul(g.sub(patch, 0.5), 94.0))
    cold = g.add(height, g.mul(north, 95.0), g.mul(hollow, -64.0), broken)
    chute = g.step(g.add(flow, g.mul(hollow, 0.34)), 0.64, 0.96)
    grass = g.mix(g.step(g.add(broad, g.mul(hollow, 0.07)), 0.38, 0.62), (0.146, 0.109, 0.046), (0.069, 0.122, 0.032))
    grass = g.scale_color(grass, g.step(patch, 0.35, 0.65, 0.63, 1.25))
    # A few steps of bare rock do not leave a whole spur bare: only the steepest faces and the paths of falling rock
    # interrupt a low stand.
    stand = g.noise(pos, 1.0 / 180.0, 4.0, 0.56, distortion=0.45)
    shelter = g.add(g.mul(g.sub(stand, 0.5), 2.2), g.mul(hollow, 0.12))
    stands = g.add(g.step(cold, line - 50, line + 60, 1.18, -0.65), shelter,
                   g.step(slope, 38.0, 58.0, 0.0, -1.15), g.mul(chute, -0.96))
    grows = g.mul(g.step(slope, 45.0, 61.0, 1.0, 0.0), g.step(cold, open_top - 50, open_top + 33, 1.0, 0.0),
                  g.step(g.attribute(ABOVE), 7.0, 21.0), g.invert(g.mul(chute, 0.70)))
    if p.cliff_bands:
        grows = g.mul(grows, g.invert(g.step(g.attribute(TALUS), 0.34, 0.94)))
        if p.rockfalls:
            grows = g.mul(grows, g.invert(g.step(g.attribute(SCAR), 0.05, 0.42)))
        if p.split_rock != "none":
            grows = g.mul(grows, g.invert(g.mul(g.attribute(SPLIT), g.step(slope, 29.0, 49.0))))
    cover, hills = _groves(g, p, pos, patch, stands, grass, g.add(g.mul(ledges, 1.4), g.mul(patch, 0.4)))
    return g.mix(grows, color, cover), g.mix_value(grows, relief, hills)


def _river_gravel(g: Graph, pos, patch, tuft, color, relief, overgrown: bool = False):
    """Bars and bed of a river: cobbles, strips of sand, dark and wet along the water. Also returns the wet part.

    With ``overgrown`` banks there is dark soil under bushes along the water wherever no fresh gravel lies.
    """
    amount = g.add(g.attribute(GRAVEL), g.mul(g.sub(patch, 0.5), 0.55), g.mul(g.sub(tuft, 0.5), 0.35))
    mask = g.step(amount, 0.42, 0.62)
    large, tint, _ = g.split(g.voronoi(pos, 3.2, output="Color"))
    small, _, _ = g.split(g.voronoi(pos, 13.0, output="Color"))
    # Floods sort the load: pale bars of clean cobble, darker lanes of coarse stone, tongues of sand.
    drift = g.noise(pos, 1.0 / 19.0, 5.0, 0.64, distortion=0.8)
    lanes = g.noise(pos, 1.0 / 47.0, 5.0, 0.62, distortion=1.2)
    tone = g.add(g.mul(large, 0.35), g.mul(small, 0.25), 0.20, g.mul(g.sub(drift, 0.5), 1.6), g.mul(g.sub(lanes, 0.5), 1.8))
    stones = g.mix(tone, GRAVEL_DARK, GRAVEL_LIGHT)
    stones = g.mix(g.step(tint, 0.6, 1.0, 0.0, 0.25), stones, SCREE_LIGHT)
    stones = g.mix(g.step(drift, 0.57, 0.66), stones, RIVER_SAND)
    # Willow and herbs take hold on the older, higher parts.
    herbs = g.mul(g.step(g.add(g.mul(patch, 0.6), g.mul(lanes, 0.7)), 0.70, 0.80), g.step(g.attribute(ABOVE), 0.25, 0.8))
    stones = g.mix(g.mul(herbs, 0.75), stones, TURF_GREEN)
    wet = g.step(g.add(g.attribute(ABOVE), g.mul(g.sub(patch, 0.5), 0.5), g.mul(g.sub(lanes, 0.5), 0.8)), 0.10, 0.62, 1.0, 0.0)
    stones = g.scale_color(stones, g.step(wet, 0.0, 1.0, 1.0, 0.46))
    if overgrown:
        # Cobbles below the waterline still show through the shallow margins.
        earth = g.mix(g.step(lanes, 0.41, 0.60), (0.034, 0.038, 0.021), (0.084, 0.074, 0.047))
        fringe = g.step(g.add(g.attribute(ABOVE), g.mul(g.sub(drift, 0.5), 2.7)), 0.0, 0.90, 1.0, 0.0)
        color = g.mix(fringe, color, earth)
        stones = g.mix(g.mul(fringe, 0.72), stones, earth)
        wet = g.mul(wet, 0.46)
    bumps = g.add(g.mul(g.voronoi(pos, 3.2), -0.12), g.mul(g.voronoi(pos, 13.0), -0.035))
    return g.mix(mask, color, stones), g.mix_value(mask, relief, bumps), g.mul(mask, wet)


def _stony_soil(g: Graph, pos, patch, tuft, tone_of=None):
    """Earth with crumbs and half-buried stones of three sizes. Returns color and relief."""
    crumb = g.noise(pos, 75.0, 4.0, 0.7)
    tone = g.add(g.mul(patch, 0.35), g.mul(tuft, 0.30), g.mul(crumb, 0.35))
    dark, light = (SOIL_DARK, SOIL_LIGHT) if tone_of is None else (covers.scaled(tone_of, 0.55), covers.scaled(tone_of, 1.4))
    color = g.mix(g.step(tone, 0.38, 0.62), dark, light)
    relief = g.add(g.mul(crumb, 0.012), g.mul(g.noise(pos, 17.0, 3.0, 0.6), 0.03))
    wobble = g.vector("SCALE", g.noise(pos, 22.0, 2.0, 0.6, color=True), scale=0.035)
    for scale, share, shift in ((55.0, 0.50, 0.0), (19.0, 0.34, 3.1), (6.5, 0.16, 7.7)):
        spot = g.vector("ADD", g.vector("ADD", pos, wobble), (shift, shift, shift))
        distance = g.voronoi(spot, scale, output="Distance")
        pick, shade, width = g.split(g.voronoi(spot, scale, output="Color"))
        radius = g.mul(g.step(pick, 1.0 - share, 1.0 - share + 0.02), g.add(0.22, g.mul(width, 0.22)))
        inside = g.sub(radius, distance)
        stone = g.mix(shade, SCREE_DARK, SCREE_LIGHT)
        color = g.mix(g.step(inside, 0.0, 0.05), color, stone)
        relief = g.add(relief, g.mul(g.step(inside, 0.0, 0.30), 0.40 / scale))
    return color, relief


def _wind_ripples(g: Graph, pos, p):
    """Fine asymmetric ripples across the wind, a hand's width apart."""
    az = math.radians(p.wind_direction)
    down = g.vector("DOT_PRODUCT", pos, (math.sin(az), math.cos(az), 0.0), output=1)
    bend = g.mul(g.noise(pos, 1.4, 3.0, 0.5), 0.55)
    phase = g.mul(g.add(down, bend), 7.0)
    wave = g.math("PINGPONG", phase, 0.5)
    return g.mul(g.math("POWER", g.mul(wave, 2.0), 1.4), 0.012)


def _strata(g: Graph, pos, broad, patch, rock, relief):
    """Rock in thin beds with broken vertical joints, for the risers of larger steps. Returns color and relief."""
    x, y, z = g.split(pos)
    level = g.add(z, g.mul(x, 0.13), g.mul(y, -0.065), g.mul(g.sub(broad, 0.5), 42.0), g.mul(g.sub(patch, 0.5), 4.0))
    hardness = g.noise(g.combine(g.mul(x, 0.05), g.mul(y, 0.05), level), 1.0 / 13.0, 3.0, 0.54)
    ledge = g.step(hardness, 0.47, 0.55)
    split = g.voronoi(g.combine(x, y, g.mul(z, 0.22)), 1.0 / 23.0, feature="DISTANCE_TO_EDGE")
    solid = g.step(split, 0.025, 0.105)
    block = g.mul(solid, ledge)
    stone = g.scale_color(rock, g.add(0.46, g.mul(solid, 0.29), g.mul(block, 0.43)))
    return stone, g.add(g.mul(relief, 0.38), g.mul(solid, 1.05), g.mul(block, 1.65))


def _beds(g: Graph, pos, distance):
    """Standing rock in the color of its bed: cracks and chutes that run down the faces and, where the mesh cannot carry them (far off, or
    everywhere on a coarse mesh), the joints and the beds one size larger, without which walls look like wax. Returns color, relief, and the pattern of the thin beds."""
    x, y, z = g.split(pos)
    level = g.attribute(LEVEL)
    crack = g.noise(g.combine(x, y, g.mul(z, 0.28)), 1.0 / 5.5, 7.0, 0.70, distortion=0.35)
    grain = g.noise(pos, 1.0 / 1.3, 5.0, 0.68)
    joints = g.noise(g.combine(x, y, g.mul(z, 0.22)), 1.0 / 46.0, 6.0, 0.66, distortion=0.5)
    courses = g.noise(g.combine(g.mul(x, 0.06), g.mul(y, 0.06), level), 1.0 / 17.0, 4.0, 0.62, distortion=0.25)
    thin = g.noise(g.combine(g.mul(x, 0.008), g.mul(y, 0.008), level), 1.0 / 7.0, 3.0, 0.6)
    stain = g.noise(g.combine(x, y, g.mul(z, 0.4)), 1.0 / 130.0, 4.0, 0.6)
    wide = g.math("MAXIMUM", g.step(distance, 900.0, 3500.0), g.attribute(COARSE))
    upright = g.combine(x, y, g.mul(z, 0.30))
    chute = g.step(g.math("ABSOLUTE", g.sub(g.noise(upright, 1.0 / 24.0, 6.0, 0.64, distortion=0.4), 0.5)), 0.0, 0.055)
    masses = g.noise(upright, 1.0 / 75.0, 5.0, 0.62, distortion=0.5)
    banks = g.noise(g.combine(g.mul(x, 0.10), g.mul(y, 0.10), level), 1.0 / 60.0, 3.0, 0.6, distortion=0.3)
    tone = g.mul(g.step(crack, 0.33, 0.66, 0.52, 1.40, smooth=False), g.step(grain, 0.3, 0.7, 0.80, 1.20, smooth=False))
    far = g.mul(g.step(joints, 0.34, 0.64, 0.66, 1.26, smooth=False), g.step(courses, 0.34, 0.66, 0.78, 1.20, smooth=False))
    tone = g.mul(tone, g.mix_value(wide, 1.0, far), g.step(thin, 0.32, 0.68, 0.80, 1.20, smooth=False), g.step(stain, 0.32, 0.68, 0.76, 1.24, smooth=False),
                 g.step(chute, 0.0, 1.0, 0.62, 1.06))
    relief = g.add(g.mul(crack, 3.8), g.mul(grain, 1.0), g.mul(chute, 1.6), g.mul(wide, g.add(g.mul(joints, 30.0), g.mul(courses, 10.0), g.mul(masses, 14.0), g.mul(banks, 26.0))))
    return g.scale_color(g.combine(*(g.attribute(k) for k in BEDS)), tone), relief, courses


def _bedrock(g: Graph, pos, broad, patch, hollow, flow, stone=None):
    """Weathered rock face: tilted beds of varying hardness, joints, stains. Returns color and relief."""
    x, y, z = g.split(pos)
    bent = g.add(g.mul(g.sub(broad, 0.5), 34.0), g.mul(g.sub(patch, 0.5), 7.0))
    level = g.add(z, g.mul(x, 0.10), g.mul(y, -0.07), bent)
    beds = g.noise(g.combine(0.0, 0.0, level), 0.055, 7.0, 0.74)
    # Joints and rain streaks run down the face, so stretch the patterns vertically.
    upright = g.combine(x, y, g.mul(z, 0.30))
    masses = g.noise(upright, 1.0 / 75.0, 5.0, 0.62, distortion=0.5)
    faces = g.noise(upright, 0.055, 9.0, 0.66)
    shift = g.vector("SCALE", g.noise(pos, 0.5, 4.0, 0.6, color=True), scale=1.6)
    joints = g.voronoi(g.vector("ADD", upright, shift), 0.42, feature="DISTANCE_TO_EDGE")
    crack = g.step(joints, 0.0, 0.05)
    fine = g.noise(pos, 1.7, 7.0, 0.72)
    # Creases where the noise changes sign make sharp chutes and corners between the rock masses.
    crease = g.noise(upright, 1.0 / 24.0, 6.0, 0.64, distortion=0.4)
    chute = g.step(g.math("ABSOLUTE", g.sub(crease, 0.5)), 0.0, 0.055)
    nook = g.step(g.math("ABSOLUTE", g.sub(g.noise(upright, 1.0 / 6.5, 5.0, 0.64), 0.5)), 0.0, 0.06)
    tone = g.add(g.mul(beds, 0.40), g.mul(masses, 0.45), g.mul(faces, 0.45), g.mul(fine, 0.12), g.mul(hollow, -0.07))
    dark, light, rust = (ROCK_DARK, ROCK_LIGHT, (0.130, 0.092, 0.062)) if stone is None else [covers.scaled(stone, k) for k in (0.36, 1.45, 0.75)]
    color = g.mix(g.step(tone, 0.61, 0.81), dark, light)
    color = g.scale_color(color, g.mul(g.step(chute, 0.0, 1.0, 0.50, 1.06), g.step(nook, 0.0, 1.0, 0.68, 1.06)))
    stain = g.step(g.noise(upright, 0.022, 7.0, 0.66), 0.50, 0.64, 0.0, 0.60)
    color = g.mix(stain, color, rust)
    # Joints are only a few hands wide: from afar they would turn into even speckle.
    near = g.step(g.node("ShaderNodeCameraData").outputs["View Distance"], 60.0, 500.0, 1.0, 0.0)
    color = g.scale_color(color, g.invert(g.mul(g.invert(crack), near, 0.45)))
    # Damp gullies are dark, exposed crests are pale.
    color = g.scale_color(color, g.step(g.add(hollow, g.mul(flow, 0.5)), -0.6, 1.0, 1.22, 0.55))
    relief = g.add(g.mul(beds, 5.0), g.mul(masses, 9.0), g.mul(faces, 6.0), g.mul(chute, 2.2), g.mul(nook, 0.7),
                   g.mul(fine, g.mul(near, 0.6)),
                   g.mul(crack, g.mul(near, 0.25)))
    return color, relief


def sky_settings() -> dict | None:
    """Settings of the sky in the current world, for the haze color: those of the model of clear air and, where the sky is in
    a state of its own, that state (see :mod:`geosky.sky.states`)."""
    import bpy

    from ..sky import states

    world = bpy.context.scene.world
    if world is None or world.node_tree is None:
        return None
    sky = next((n for n in world.node_tree.nodes if n.type == "TEX_SKY"), None)
    background = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if sky is None or background is None:
        return None
    names = ("sky_type", "sun_elevation", "sun_rotation", "altitude", "air_density", "aerosol_density",
             "ozone_density")
    return {"sky": {k: getattr(sky, k) for k in names}, "strength": background.inputs["Strength"].default_value, "state": states.current()}


def sky_light(g: Graph, sky_info: dict, rise: float, name: str = ""):
    """Color of the sky behind what is being shaded, just above the horizon: ``rise`` is the height over the length of that line
    of sight. ``sky_info`` comes from :func:`sky_settings`. Times its ``strength`` it is the light of the sky there."""
    from ..sky import states

    x, y, _ = g.split(g.vector("SCALE", g.geometry("Incoming"), scale=-1.0))
    state = sky_info.get("state")
    if state is not None:
        level = g.vector("NORMALIZE", g.combine(x, y, 0.0))
        return states.light(g, g.vector("NORMALIZE", g.vector("ADD", level, (0.0, 0.0, 0.012))), states.plain(state))
    sky = g.node("ShaderNodeTexSky", **sky_info["sky"])
    sky.sun_disc = False
    if name:
        sky.name = name
    g.plug(sky.inputs["Vector"], g.vector("NORMALIZE", g.combine(x, y, rise)))
    return sky.outputs[0]


def haze_for(p, river: bool) -> dict | None:
    """What :func:`add_haze` needs for the air over the land and its water, or None if there is no haze."""
    sky = sky_settings() if p.visibility is not None else None
    if sky is None:
        return None
    haze = {"sky": sky, "visibility": p.visibility, "mist": p.mist if river else 0.0}
    if p.clear_slopes:
        haze["clear_slopes"] = p.near_haze
    if p.drifting_mist:
        haze["mist_wind"] = p.wind_direction
    return haze


def add_haze(g: Graph, surface, haze: dict, above=None):
    """Fade a surface toward the color of the sky at the horizon with distance.

    This stands in for the air between the camera and the hills. It acts only on what the camera
    sees, directly or mirrored in water, so it adds no light to the scene and no noise.
    ``above`` is the height above the river for things that do not have it as an attribute, as the land does.
    """
    from ..sky import states

    sky_info = haze["sky"]
    sky = sky_light(g, sky_info, 0.045, "geosky_haze_sky")
    distance = g.node("ShaderNodeLightPath").outputs["Ray Length"]
    clear = haze.get("clear_slopes")
    if clear is not None and clear < 1.0:
        # Even above the mist, a little bright horizon light veils nearby cliffs.
        distance = g.mul(distance, g.step(distance, 420.0, 2450.0, clear, 1.0))
    per_meter = 3.9 / (haze["visibility"] * 1000.0)
    # Blue light scatters most, so dark hills turn blue before they turn pale.
    kept = [g.math("EXPONENT", g.mul(distance, -per_meter * k)) for k in states.fades(sky_info.get("state"))]
    if haze.get("mist", 0.0) > 0.0:
        above = g.attribute(ABOVE) if above is None else above
        left = _mist(g, haze["mist"], haze.get("mist_wind"), above)
        if clear is not None:
            # The water itself lies at height 0 and has no slope, so it keeps its mist.
            away = g.node("ShaderNodeCameraData").outputs["View Distance"]
            hill = g.math("MAXIMUM", g.step(above, 6.0, 42.0), g.step(g.attribute(SLOPE), 0.13, 0.39))
            left = g.mix_value(g.mul(hill, g.step(away, 1100.0, 3100.0, 1.0, 0.0)), left, 1.0)
        kept = [g.mul(k, left) for k in kept]
    lost = [g.invert(k) for k in kept]
    mean_lost = g.math("MAXIMUM", g.mul(g.add(*lost), 1.0 / 3.0), 1e-5)
    tint = g.vector("SCALE", g.combine(*lost), scale=g.math("DIVIDE", 1.0, mean_lost))
    glow = g.node("ShaderNodeEmission")
    g.plug(glow.inputs["Color"], g.vector("MULTIPLY", sky, tint))
    glow.inputs["Strength"].default_value = sky_info["strength"]
    glow.name = "geosky_haze_glow"
    path = g.node("ShaderNodeLightPath")
    seen = g.math("MAXIMUM", path.outputs["Is Camera Ray"], path.outputs["Is Glossy Ray"])
    return g.mix_shader(g.mul(mean_lost, seen), surface, glow.outputs[0])


def _mist(g: Graph, amount: float, wind: float | None, above):
    """Share of the light that comes through the mist on a valley floor, for a camera well above it.

    The mist thins out exponentially with height above the river, so the length of the way through it
    follows from the height ``above`` the river of what is seen and the steepness of the line of sight. It lies in
    one even layer, or with ``wind``, a compass bearing in degrees, in patches drawn out along the wind.
    """
    x, y, _ = g.split(g.geometry("Position"))
    dx, dy, climb = g.split(g.geometry("Incoming"))
    above = g.math("MAXIMUM", above, 0.0)
    if wind is None:
        banks = g.step(g.noise(g.combine(x, y, 0.0), 1.0 / 330.0, 5.0, 0.6, distortion=0.4), 0.36, 0.66, 0.25, 1.75)
    else:
        # The same wisps cross water, bars and trees, and thicker patches spill up the sides.
        az = math.radians(wind)

        def bank(u, v):
            along = g.add(g.mul(u, math.sin(az)), g.mul(v, math.cos(az)))
            across = g.sub(g.mul(u, math.cos(az)), g.mul(v, math.sin(az)))
            sheet = g.noise(g.combine(g.mul(along, 0.38), across, 17.0), 1.0 / 260.0, 4.0, 0.55, distortion=0.5)
            wisp = g.noise(g.combine(u, v, 31.0), 1.0 / 95.0, 3.0, 0.6)
            return g.add(sheet, g.mul(g.sub(wisp, 0.5), 0.4))

        # At a shallow angle the line of sight crosses more than one wisp, so it is looked at in three places.
        # The far end alone can cut a sharp trench through the mist above shaded ground.
        rise = g.math("MAXIMUM", climb, 0.08)
        samples = []
        for meters, weight in ((6.0, 0.46), (28.0, 0.35), (68.0, 0.19)):
            length = g.math("DIVIDE", meters, rise)
            value = bank(g.add(x, g.mul(dx, length)), g.add(y, g.mul(dy, length)))
            samples.append(g.mul(g.step(value, 0.385, 0.62), weight))
        patch = g.add(*samples)
        banks = g.mix_value(patch, 0.22, 2.0)
        above = g.mul(above, g.mix_value(patch, 0.65, 0.40))
    depth = g.mul(g.math("EXPONENT", g.mul(above, -1.0 / MIST_HEIGHT)), banks,
                  g.math("DIVIDE", 0.13 * amount, g.math("MAXIMUM", climb, 0.05)))
    seen = g.node("ShaderNodeLightPath").outputs["Is Camera Ray"]
    return g.math("EXPONENT", g.mul(depth, seen, -1.0))


def haze_materials(materials, visibility: float) -> int:
    """Put the same haze on finished materials of other things, such as trees and rocks. Returns how many it changed.

    ``visibility`` is that of the terrain, in kilometers. Call it once per scene, after everything is
    built. Materials that are already hazy, or that have no surface shader, are left alone.
    """
    sky, done = sky_settings(), 0
    if sky is None:
        return 0
    for mat in {m.name: m for m in materials if m is not None and m.node_tree is not None}.values():
        out = mat.node_tree.get_output_node("CYCLES")
        if out is None or not out.inputs["Surface"].links or "geosky_haze_glow" in mat.node_tree.nodes:
            continue
        g = Graph(mat, keep=True)
        hazy = add_haze(g, out.inputs["Surface"].links[0].from_socket, {"sky": sky, "visibility": visibility})
        g.tree.links.new(hazy, out.inputs["Surface"])
        done += 1
    return done


def water_material(p, name: str, haze: dict | None = None, river: bool = False):
    """Material for the water that belongs to the land: a river, or level water. ``p`` is a TerrainParams.

    It is the one material of :mod:`geosky.water.look`, with ``waves``, ``water_clarity`` and ``water_silt`` turned into a wind
    and what is in the water. A river has smooth pools and ruffled runs along its length, and white water where it is steep.
    """
    from ..water import look, optics, waves

    # Short waves only: neither a river nor the water of a landform has the room for more.
    wind = 6.0 * p.waves ** 0.8
    sea = waves.Sea(wind=wind, wind_toward=p.wind_direction, fetch=60.0 if river else 1500.0)
    return look.water_material(look.Look(optics=optics.with_sight(p.water_clarity, p.water_silt), waves=waves.Waves(sea, 7, 0.0, waves.PATCHES[1]),
                                         foam=0.0, light_net=0.0 if river else 0.5, patchiness=0.6, lanes=60.0, sun_height=_sun_height(),
                                         river={"width": p.river_width, "white_water": p.white_water, "bars": p.gravel_bars} if river else None), name, haze)


def _sun_height() -> float:
    """Sine of the sun's elevation in the current scene, not less than a low evening sun has."""
    sky = sky_settings()
    return max(math.sin(sky["sky"]["sun_elevation"]), 0.05) if sky else 0.5
