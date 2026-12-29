"""Procedural materials for the ground and for water. No image textures.

The ground shader layers grass-colored turf, bare soil, sand, scree, rock and snow. Where each
one shows is decided by steepness, by hollows and drainage lines (stored on the mesh as
attributes by the terrain builder) and by noise, the way the real covers sort themselves:
soil and grass hold on gentle ground, rock breaks through where it is steep, scree collects
under the rock and in gullies, and grass stays greener where water gathers.
"""

from __future__ import annotations

from .terrain_nodes import Graph

SLOPE = "geosky_slope"      # steepness in degrees / 90
FLOW = "geosky_flow"        # 0 on ridges, 1 in the main drainage lines
HOLLOW = "geosky_hollow"    # -1 on crests, 0 on even ground, 1 in hollows
GRAVEL = "geosky_gravel"    # 1 on the bed and bars of a river
DAMP = "geosky_damp"        # 1 in old channels on a valley floor
ABOVE = "geosky_above"      # height in meters above the river's water
REST = "geosky_rest"        # height the textures are laid out by, for land whose height changes with age
GROUND_LAYERS = {"slope": SLOPE, "flow": FLOW, "hollow": HOLLOW, "gravel": GRAVEL, "damp": DAMP, "above": ABOVE,
                 "rest": REST}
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
SOIL_DARK = (0.070, 0.047, 0.030)
SOIL_LIGHT = (0.175, 0.125, 0.082)
ROCK_DARK = (0.044, 0.040, 0.036)
ROCK_LIGHT = (0.185, 0.168, 0.145)
SCREE_DARK = (0.092, 0.081, 0.068)
SCREE_LIGHT = (0.215, 0.190, 0.158)
SAND_DRY = (0.440, 0.310, 0.180)
SAND_WET = (0.150, 0.105, 0.066)
SNOW = (0.82, 0.84, 0.87)
GRAVEL_DARK = (0.150, 0.142, 0.130)
GRAVEL_LIGHT = (0.400, 0.380, 0.345)
RIVER_SAND = (0.330, 0.285, 0.220)
WATER_DEEP = (0.010, 0.022, 0.024)
WATER_SILT = (0.170, 0.255, 0.250)


def ground_material(p, name: str, water_level: float | None = None, haze: dict | None = None, river: bool = False,
                    rest: bool = False):
    """Material for the land surface. ``p`` is a TerrainParams.

    ``river`` turns on gravel, wet edges and damp ground from the river layers. With ``rest`` the
    textures are laid out by the stored resting height, so that they stay on the ground while the ground
    itself rises or sinks from frame to frame.
    """
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    pos = g.geometry("Position")
    east, north_, height = g.split(pos)
    if rest:
        pos = g.combine(east, north_, g.attribute(REST))
    slope = g.mul(g.attribute(SLOPE), 90.0)
    flow = g.attribute(FLOW)
    hollow = g.attribute(HOLLOW)
    damp = g.attribute(DAMP) if river else 0.0

    # Shared noises, from field-sized patches down to grain.
    broad = g.noise(pos, 1.0 / 95.0, 4.0, 0.55, distortion=0.4)
    patch = g.noise(pos, 1.0 / 11.0, 5.0, 0.62)
    tuft = g.noise(pos, 1.0 / 0.55, 4.0, 0.65)
    thatch = g.noise(pos, 46.0, 3.0, 0.7)

    # -------------------------------------------------------------------- turf and heath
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
    away = g.step(g.node("ShaderNodeCameraData").outputs["View Distance"], 80.0, 300.0)
    clump_mask = g.mul(g.step(g.add(clump, crowd), 0.605, 0.645), away, 1.0 if p.scrub > 0.0 else 0.0)
    color = g.mix(g.mul(clump_mask, 0.85), color, g.mix(g.step(tuft, 0.35, 0.65), SCRUB_DARK, SCRUB_LIGHT))
    # Gaps between the blades are dark, tips are light.
    color = g.scale_color(color, g.step(thatch, 0.30, 0.70, 0.45, 1.50))
    relief_fine = g.add(g.mul(tuft, 0.10), g.mul(thatch, 0.018), g.mul(patch, 0.4), g.mul(clump_mask, 0.35),
                        g.mul(heath_mask, g.mul(patch, 0.5)))

    # -------------------------------------------------------------------------- bare soil
    soil, soil_relief = _stony_soil(g, pos, patch, tuft)
    bare = g.add(g.mul(patch, 0.45), g.mul(tuft, 0.40), g.mul(thatch, 0.15), g.mul(g.step(slope, 12.0, 40.0), 0.10))
    soil_mask = g.step(bare, 0.76 - 0.62 * p.bare_soil, 0.86 - 0.62 * p.bare_soil)
    color = g.mix(soil_mask, color, soil)
    relief_fine = g.mix_value(soil_mask, relief_fine, g.add(g.mul(tuft, 0.08), g.mul(patch, 0.4), soil_relief))

    # ------------------------------------------------------------------------------- sand
    dune_grain = g.noise(pos, 220.0, 2.0, 0.6)
    drift = g.step(g.add(g.mul(broad, 0.6), g.mul(patch, 0.4)), 0.36, 0.64)
    sand = g.mix(drift, g.scale_color(SAND_DRY, 0.84), SAND_DRY)
    sand = g.mix(g.step(dune_grain, 0.3, 0.7, 0.0, 0.18), sand, SAND_WET)
    sand_mask = p.sand
    if water_level is not None:
        above = g.sub(height, water_level)
        reach = 0.25 + 1.6 * p.beach
        shore = g.step(g.add(above, g.mul(g.sub(patch, 0.5), 1.1 * reach)), 0.75 * reach, 1.25 * reach, 1.0, 0.0)
        shore = g.mul(shore, g.step(slope, 24.0, 12.0), 1.0 if p.beach > 0.0 else 0.0)
        sand_mask = g.math("MAXIMUM", sand_mask, shore)
        if p.shingle > 0.0:
            gravel = g.step(g.add(g.mul(patch, 0.5), g.mul(tuft, 0.5)),
                            0.70 - 0.60 * p.shingle, 0.80 - 0.60 * p.shingle)
            sand = g.mix(gravel, sand, g.mix(0.45, soil, SCREE_LIGHT))
        wet = g.step(g.add(above, g.mul(g.sub(patch, 0.5), 0.12)), 0.04, 0.16, 1.0, 0.0)
        sand = g.mix(wet, sand, g.scale_color(sand, 0.45))
    color = g.mix(sand_mask, color, sand)
    sand_relief = _wind_ripples(g, pos, p) if p.sand > 0.0 else g.add(g.mul(tuft, 0.05), g.mul(thatch, 0.004))
    if water_level is not None and p.shingle > 0.0:
        sand_relief = g.mix_value(gravel, sand_relief, soil_relief)
    relief_fine = g.mix_value(sand_mask, relief_fine, sand_relief)

    # -------------------------------------------------------------------------- river gravel
    if river:
        color, relief_fine = _river_gravel(g, pos, patch, tuft, color, relief_fine)

    # --------------------------------------------------------------------- scree and rock
    # Plants climb far up a face where ledges hold soil, and thin out toward the heights.
    ledges = g.noise(g.vector("MULTIPLY", pos, (1.0, 1.0, 2.2)), 1.0 / 38.0, 6.0, 0.66)
    top = p.snow_line if p.snow_line is not None and p.snow_line > 0.0 else 1.6 * max(p.relief, 1.0)
    ragged = g.add(g.mul(g.sub(patch, 0.5), 24.0), g.mul(g.sub(ledges, 0.5), 62.0), g.mul(g.sub(tuft, 0.5), 9.0),
                   g.step(height, 0.35 * top, 1.1 * top, 0.0, 15.0))
    steep = g.add(slope, ragged, g.mul(hollow, -7.0))
    loose = g.add(slope, ragged, g.mul(hollow, 10.0), g.mul(flow, 6.0))
    scree_mask = g.mul(g.step(loose, p.rock_slope - 9.0, p.rock_slope - 3.0), p.scree)
    large, _, _ = g.split(g.voronoi(pos, 1.7, output="Color"))
    small, _, _ = g.split(g.voronoi(pos, 7.0, output="Color"))
    scree = g.mix(g.add(g.mul(large, 0.5), g.mul(small, 0.5)), SCREE_DARK, SCREE_LIGHT)
    scree_relief = g.add(g.mul(g.voronoi(pos, 1.7), -0.30), g.mul(g.voronoi(pos, 7.0), -0.08))
    color = g.mix(scree_mask, color, scree)
    relief_fine = g.mix_value(scree_mask, relief_fine, scree_relief)

    rock, rock_relief = _bedrock(g, pos, broad, patch, hollow, flow)
    rock_mask = g.step(steep, p.rock_slope - 1.5, p.rock_slope + 2.5)
    color = g.mix(rock_mask, color, rock)
    relief_fine = g.mix_value(rock_mask, relief_fine, rock_relief)
    roughness = 0.95

    # ------------------------------------------------------------------------------- snow
    if p.snow_line is not None:
        span = max(0.16 * p.relief, 20.0)
        # Snow lasts longer in hollows and on slopes that face away from the midday sun.
        _, north, _ = g.split(g.geometry("Normal"))
        lying = g.add(height, g.mul(g.sub(broad, 0.5), 2.0 * span), g.mul(g.sub(ledges, 0.5), 2.4 * span),
                      g.mul(g.sub(patch, 0.5), 0.8 * span), g.mul(hollow, 0.45 * span), g.mul(north, 0.9 * span))
        holds = g.add(slope, g.mul(g.sub(patch, 0.5), 22.0), g.mul(g.sub(ledges, 0.5), 30.0), g.mul(hollow, -12.0))
        snow_mask = g.mul(g.step(lying, p.snow_line - 0.06 * span, p.snow_line + 0.10 * span),
                          g.step(holds, 54.0, 47.0))
        color = g.mix(snow_mask, color, SNOW)
        relief_fine = g.mix_value(snow_mask, relief_fine, g.mul(patch, 0.25))
        roughness = g.step(snow_mask, 0.0, 1.0, 0.95, 0.6)

    normal = g.bump(relief_fine, 1.0, p.surface_grain)
    surface = g.principled(Base_Color=color, Roughness=roughness, Normal=normal, Specular_IOR_Level=0.25)
    if haze:
        surface = add_haze(g, surface, haze)
    g.output(surface)
    return mat


def _river_gravel(g: Graph, pos, patch, tuft, color, relief):
    """Bars and bed of a river: cobbles, strips of sand, dark and wet along the water."""
    amount = g.add(g.attribute(GRAVEL), g.mul(g.sub(patch, 0.5), 0.55), g.mul(g.sub(tuft, 0.5), 0.35))
    mask = g.step(amount, 0.42, 0.62)
    large, tint, _ = g.split(g.voronoi(pos, 3.2, output="Color"))
    small, _, _ = g.split(g.voronoi(pos, 13.0, output="Color"))
    stones = g.mix(g.add(g.mul(large, 0.40), g.mul(small, 0.35), g.mul(patch, 0.25)), GRAVEL_DARK, GRAVEL_LIGHT)
    stones = g.mix(g.step(tint, 0.6, 1.0, 0.0, 0.25), stones, SCREE_LIGHT)
    drift = g.noise(pos, 1.0 / 19.0, 4.0, 0.6, distortion=0.6)
    stones = g.mix(g.step(drift, 0.55, 0.66), stones, RIVER_SAND)
    wet = g.step(g.add(g.attribute(ABOVE), g.mul(g.sub(patch, 0.5), 0.25)), 0.02, 0.22, 1.0, 0.0)
    stones = g.scale_color(stones, g.step(wet, 0.0, 1.0, 1.0, 0.42))
    bumps = g.add(g.mul(g.voronoi(pos, 3.2), -0.12), g.mul(g.voronoi(pos, 13.0), -0.035))
    return g.mix(mask, color, stones), g.mix_value(mask, relief, bumps)


def _stony_soil(g: Graph, pos, patch, tuft):
    """Earth with crumbs and half-buried stones of three sizes. Returns color and relief."""
    crumb = g.noise(pos, 75.0, 4.0, 0.7)
    tone = g.add(g.mul(patch, 0.35), g.mul(tuft, 0.30), g.mul(crumb, 0.35))
    color = g.mix(g.step(tone, 0.38, 0.62), SOIL_DARK, SOIL_LIGHT)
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
    import math

    az = math.radians(p.wind_direction)
    down = g.vector("DOT_PRODUCT", pos, (math.sin(az), math.cos(az), 0.0), output=1)
    bend = g.mul(g.noise(pos, 1.4, 3.0, 0.5), 0.55)
    phase = g.mul(g.add(down, bend), 7.0)
    wave = g.math("PINGPONG", phase, 0.5)
    return g.mul(g.math("POWER", g.mul(wave, 2.0), 1.4), 0.012)


def _bedrock(g: Graph, pos, broad, patch, hollow, flow):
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
    color = g.mix(g.step(tone, 0.61, 0.81), ROCK_DARK, ROCK_LIGHT)
    color = g.scale_color(color, g.mul(g.step(chute, 0.0, 1.0, 0.50, 1.06), g.step(nook, 0.0, 1.0, 0.68, 1.06)))
    stain = g.step(g.noise(upright, 0.022, 7.0, 0.66), 0.50, 0.64, 0.0, 0.60)
    color = g.mix(stain, color, (0.130, 0.092, 0.062))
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
    """Settings of the sky texture in the current world, for the haze color."""
    import bpy

    world = bpy.context.scene.world
    if world is None or world.node_tree is None:
        return None
    sky = next((n for n in world.node_tree.nodes if n.type == "TEX_SKY"), None)
    background = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if sky is None or background is None:
        return None
    names = ("sky_type", "sun_elevation", "sun_rotation", "altitude", "air_density", "aerosol_density",
             "ozone_density")
    return {"sky": {k: getattr(sky, k) for k in names}, "strength": background.inputs["Strength"].default_value}


def add_haze(g: Graph, surface, haze: dict):
    """Fade a surface toward the color of the sky at the horizon with distance.

    This stands in for the air between the camera and the hills. It acts only on what the camera
    sees, directly or mirrored in water, so it adds no light to the scene and no noise.
    """
    sky_info = haze["sky"]
    back = g.vector("SCALE", g.geometry("Incoming"), scale=-1.0)
    x, y, _ = g.split(back)
    sky = g.node("ShaderNodeTexSky")
    sky.sky_type = sky_info["sky"]["sky_type"]
    sky.sun_disc = False
    for key, value in sky_info["sky"].items():
        setattr(sky, key, value)
    sky.name = "geosky_haze_sky"
    g.plug(sky.inputs["Vector"], g.vector("NORMALIZE", g.combine(x, y, 0.045)))
    distance = g.node("ShaderNodeLightPath").outputs["Ray Length"]
    per_meter = 3.9 / (haze["visibility"] * 1000.0)
    # Blue light scatters most, so dark hills turn blue before they turn pale.
    kept = [g.math("EXPONENT", g.mul(distance, -per_meter * k)) for k in (0.72, 0.95, 1.45)]
    lost = [g.invert(k) for k in kept]
    mean_lost = g.math("MAXIMUM", g.mul(g.add(*lost), 1.0 / 3.0), 1e-5)
    tint = g.vector("SCALE", g.combine(*lost), scale=g.math("DIVIDE", 1.0, mean_lost))
    glow = g.node("ShaderNodeEmission")
    g.plug(glow.inputs["Color"], g.vector("MULTIPLY", sky.outputs[0], tint))
    glow.inputs["Strength"].default_value = sky_info["strength"]
    glow.name = "geosky_haze_glow"
    path = g.node("ShaderNodeLightPath")
    seen = g.math("MAXIMUM", path.outputs["Is Camera Ray"], path.outputs["Is Glossy Ray"])
    return g.mix_shader(g.mul(mean_lost, seen), surface, glow.outputs[0])


def water_material(p, name: str, haze: dict | None = None, river: bool = False):
    """Material for a calm or wind-ruffled water surface, clear at the edge and dark where deep.

    A river has smooth pools and ruffled runs along its length, and white water where it is steep.
    """
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    pos = g.geometry("Position")
    distance = g.node("ShaderNodeCameraData").outputs["View Distance"]
    if river:
        along, beside = g.attribute(ALONG), g.attribute(BESIDE)
        length = 1.0 / max(3.0 * p.river_width, 6.0)
        runs = g.noise(g.combine(g.mul(along, length), g.mul(beside, 2.2 * length), 0.0), 1.0, 4.0, 0.62)
        steep = g.attribute(FOAM)
        gusts = g.step(g.add(runs, g.mul(steep, 0.4)), 0.42, 0.62, 0.30, 1.0)
    else:
        # Wind leaves some areas smooth and others rippled.
        gusts = g.step(g.noise(pos, 1.0 / 60.0, 3.0, 0.55, distortion=0.5), 0.40, 0.62, 0.25, 1.0)
    swell = g.noise(g.vector("MULTIPLY", pos, (1.0, 1.7, 1.0)), 0.35, 3.0, 0.5)
    ripple = g.noise(g.vector("MULTIPLY", pos, (1.0, 1.5, 1.0)), 2.4, 4.0, 0.6)
    height = g.add(g.mul(swell, 0.20), g.mul(ripple, g.mul(gusts, 0.055)))
    near = g.step(distance, 40.0, 900.0, 1.0, 0.25)
    normal = g.bump(height, 1.0, g.mul(near, p.waves))
    # Far off the ripples are smaller than a pixel and act as roughness instead.
    rough = g.mul(g.step(distance, 60.0, 1500.0, 0.03, 0.22), g.step(gusts, 0.25, 1.0, 0.5, 1.0), max(p.waves, 0.05))
    murk = [a + (b - a) * p.water_silt ** 1.5 for a, b in zip(WATER_DEEP, WATER_SILT)]
    body = g.principled(Base_Color=tuple(murk), Roughness=rough, IOR=1.333, Normal=normal,
                        Specular_IOR_Level=0.5)
    clear = g.node("ShaderNodeBsdfTransparent")
    clear.inputs["Color"].default_value = (0.70, 0.82, 0.80, 1.0)
    glint = g.node("ShaderNodeBsdfGlossy")
    g.plug(glint.inputs["Roughness"], rough)
    g.plug(glint.inputs["Normal"], normal)
    fresnel = g.node("ShaderNodeFresnel")
    fresnel.inputs["IOR"].default_value = 1.333
    g.plug(fresnel.inputs["Normal"], normal)
    shallow = g.mix_shader(fresnel.outputs[0], clear.outputs[0], glint.outputs[0])
    clarity = p.water_clarity * (1.0 - 0.75 * p.water_silt)
    opacity = g.invert(g.math("EXPONENT", g.mul(g.attribute(DEPTH), -1.0 / clarity)))
    surface = g.mix_shader(opacity, shallow, body)
    if river and p.white_water > 0.0:
        # Streaks a few meters long, drawn out along the current.
        streaks = g.noise(g.combine(g.mul(along, 0.16), g.mul(beside, 0.55), 0.0), 1.0, 5.0, 0.68, distortion=0.4)
        white = g.step(g.add(streaks, g.mul(steep, 0.55 * p.white_water)), 0.78, 0.98)
        froth = g.principled(Base_Color=(0.78, 0.80, 0.80), Roughness=0.7, Normal=normal, Specular_IOR_Level=0.2)
        surface = g.mix_shader(g.mul(white, 0.9), surface, froth)
    if haze:
        surface = add_haze(g, surface, haze)
    g.output(surface)
    return mat
