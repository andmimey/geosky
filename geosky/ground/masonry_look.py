"""The materials of stone, brick, concrete and asphalt, for paving and walls. Everything is worked out in the shader; no images.

What belongs to one stone, and where water, moss and dirt are, comes with the mesh as attributes (see :data:`LAYERS`). The shader adds what is smaller
than the mesh can carry: the crystals of granite, the grain of sandstone, pores, and the fur of moss.
"""

from __future__ import annotations

from .terrain_nodes import Graph

UNIT = "geosky_unit"        # color of the unit; its alpha is the share of joint
GREEN = "geosky_green"      # moss
WET = "geosky_wet"          # 0 dry, 1 wet, above 1 standing water
WORN = "geosky_worn"        # 1 where many feet pass
DIRT = "geosky_dirt"
GROWN = "geosky_algae"      # the thin green and black film of walls
SALT = "geosky_salt"        # white bloom where damp dries out
LICHEN = "geosky_lichen"    # crusts of lichen
LAYERS = (UNIT, GREEN, WET, WORN, DIRT, GROWN, SALT, LICHEN)


def _grain(g: Graph, kind: str, pos, color, joint):
    """The surface of a unit from close by: its color, its relief in millimeters and its roughness."""
    if kind == "granite":
        # Three minerals: gray glassy quartz, pale or pink feldspar, and black mica, each crystal a few millimeters wide.
        cells = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
        g.plug(cells.inputs["Vector"], pos)
        cells.inputs["Scale"].default_value = 430.0
        pick, other, _ = g.split(cells.outputs["Color"])
        color = g.scale_color(color, g.step(pick, 0.0, 1.0, 0.72, 1.30, smooth=False))
        color = g.mix(g.step(other, 0.86, 0.92), color, g.scale_color(color, 0.36))
        pale = g.vector("ADD", g.scale_color(color, 1.25), (0.055, 0.045, 0.040))
        color = g.mix(g.mul(g.step(pick, 0.70, 0.78), 0.7), color, pale)
        relief = g.add(g.mul(pick, 0.25), g.mul(g.noise(pos, 130.0, 4.0, 0.65), 1.6), g.mul(g.noise(pos, 32.0, 3.0, 0.6), 2.0))
        return color, relief, 0.62
    if kind == "basalt":
        pits = g.step(g.voronoi(pos, 190.0), 0.10, 0.26)
        color = g.scale_color(color, g.step(g.noise(pos, 420.0, 3.0, 0.7), 0.3, 0.7, 0.8, 1.2))
        return color, g.add(g.mul(pits, 0.7), g.mul(g.noise(pos, 60.0, 5.0, 0.65), 1.8)), 0.55
    if kind in ("sandstone", "limestone"):
        sand = g.noise(pos, 900.0, 2.0, 0.6)
        color = g.scale_color(color, g.step(g.noise(pos, 130.0, 5.0, 0.72), 0.30, 0.70, 0.70, 1.20))
        bed = g.noise(g.vector("MULTIPLY", pos, (1.0, 1.0, 7.0)), 9.0, 5.0, 0.6, distortion=0.5)
        color = g.scale_color(color, g.add(0.80, g.mul(sand, 0.18), g.mul(bed, 0.24)))
        rust = g.step(g.noise(pos, 3.1, 4.0, 0.6), 0.52, 0.78, 0.0, 0.45 if kind == "sandstone" else 0.15)
        color = g.mix(rust, color, g.vector("MULTIPLY", color, (1.12, 0.84, 0.60)))
        pits = g.step(g.noise(pos, 75.0, 3.0, 0.6), 0.62, 0.74)
        color = g.mix(g.mul(pits, 0.55), color, g.scale_color(color, 0.45))
        relief = g.add(g.mul(sand, 0.35), g.mul(g.noise(pos, 48.0, 5.0, 0.68), 2.8), g.mul(pits, -1.3))
        return color, relief, 0.82
    if kind == "slate":
        cleave = g.noise(g.vector("MULTIPLY", pos, (1.0, 1.0, 1.0)), 14.0, 6.0, 0.55, distortion=0.8)
        color = g.scale_color(color, g.step(cleave, 0.3, 0.7, 0.85, 1.15))
        return color, g.add(g.mul(cleave, 3.0), g.mul(g.noise(pos, 200.0, 2.0, 0.6), 0.3)), 0.48
    if kind in ("brick", "yellow_brick"):
        # Fired clay: a sandy skin with creases and pits, dark specks and pale bloom.
        sand = g.noise(pos, 700.0, 2.0, 0.65)
        cloud = g.noise(pos, 24.0, 4.0, 0.62)
        color = g.scale_color(color, g.add(0.72, g.mul(sand, 0.22), g.mul(cloud, 0.36)))
        speck = g.step(g.voronoi(pos, 230.0), 0.20, 0.10)
        color = g.mix(g.mul(speck, g.step(g.noise(pos, 31.0, 2.0, 0.5), 0.45, 0.65)), color, (0.035, 0.025, 0.022))
        crease = g.step(g.math("ABSOLUTE", g.sub(g.noise(g.vector("MULTIPLY", pos, (1.0, 1.0, 3.0)), 30.0, 4.0, 0.6, distortion=1.2), 0.5)), 0.0, 0.035)
        pits = g.step(g.noise(pos, 120.0, 2.0, 0.5), 0.64, 0.72)
        return color, g.add(g.mul(sand, 0.4), g.mul(cloud, 1.4), g.mul(crease, 0.8), g.mul(pits, -1.4)), 0.88
    if kind == "asphalt":
        # Stones of several colors in black binder that wears off their tops.
        cells = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
        g.plug(cells.inputs["Vector"], pos)
        cells.inputs["Scale"].default_value = 165.0
        pick, other, third = g.split(cells.outputs["Color"])
        stone = g.mix(other, (0.055, 0.055, 0.058), (0.235, 0.220, 0.200))
        bare = g.mul(g.step(cells.outputs["Distance"], 0.50, 0.30), g.step(g.add(third, g.mul(g.attribute(WORN), 0.35)), 0.45, 0.75))
        color = g.mix(g.mul(bare, 0.85), g.scale_color(color, g.step(pick, 0.0, 1.0, 0.72, 1.1)), stone)
        small = g.voronoi(pos, 420.0)
        relief = g.add(g.mul(g.step(cells.outputs["Distance"], 0.65, 0.1), 2.0), g.mul(g.step(small, 0.6, 0.1), 0.7), g.mul(g.noise(pos, 40.0, 3.0, 0.6), 1.2))
        return color, relief, 0.80
    if kind == "soil":
        crumbs = g.noise(pos, 55.0, 5.0, 0.72)
        color = g.scale_color(color, g.step(crumbs, 0.25, 0.75, 0.55, 1.45))
        straw = g.step(g.noise(g.vector("MULTIPLY", pos, (1.0, 0.12, 1.0)), 150.0, 2.0, 0.6), 0.62, 0.70)
        color = g.mix(g.mul(straw, 0.5), color, (0.23, 0.17, 0.09))
        return color, g.add(g.mul(crumbs, 7.0), g.mul(g.noise(pos, 260.0, 2.0, 0.6), 1.5)), 0.95
    # Concrete: fine sand, pale and dark clouds, and the pores that air left.
    sand = g.noise(pos, 620.0, 3.0, 0.7)
    cloud = g.noise(pos, 4.5, 5.0, 0.62)
    color = g.scale_color(color, g.add(0.74, g.mul(sand, 0.22), g.mul(cloud, 0.30)))
    pores = g.step(g.voronoi(pos, 120.0), 0.11, 0.05)
    some = g.step(g.noise(pos, 11.0, 2.0, 0.5), 0.45, 0.6)
    color = g.mix(g.mul(pores, some, 0.7), color, g.scale_color(color, 0.35))
    return color, g.add(g.mul(sand, 0.5), g.mul(g.noise(pos, 70.0, 4.0, 0.6), 0.8), g.mul(pores, some, -2.0)), 0.80


def masonry_material(name: str, kind: str, mortar: tuple = (0.20, 0.165, 0.115), filled: bool = False, sunny: bool = True):
    """Material of a unit of ``kind``. ``mortar`` is what fills the joints: sand and dirt between setts, or lime in a wall (``filled``)."""
    import bpy

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    pos = g.geometry("Position")
    unit = g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=UNIT)
    joint = unit.outputs["Alpha"]
    worn, dirt, wet = g.attribute(WORN), g.attribute(DIRT), g.attribute(WET)
    color, relief, rough = _grain(g, kind, pos, unit.outputs["Color"], joint)
    sand = g.noise(pos, 520.0, 3.0, 0.7)
    crumbs = g.noise(pos, 90.0, 4.0, 0.7)
    if kind == "asphalt":
        between = g.scale_color((0.030, 0.027, 0.024), g.step(crumbs, 0.3, 0.7, 0.6, 1.6))
    else:
        between = g.scale_color(mortar, g.add(g.step(sand, 0.25, 0.75, 0.62, 1.30), g.step(crumbs, 0.3, 0.7, -0.18, 0.18)))
        if not filled:
            # Dust and rotted leaves are darker than the sand below them.
            between = g.mix(g.step(g.noise(pos, 2.3, 3.0, 0.6), 0.35, 0.65, 0.15, 0.80), between, (0.050, 0.038, 0.025))
    color = g.mix(joint, color, between)
    relief = g.mix_value(joint, relief, g.add(g.mul(sand, 1.0), g.mul(crumbs, 2.4)))

    # Grime: a gray film, thickest in every small hollow, thinnest where feet rub it off.
    film = g.mul(dirt, g.step(g.add(g.noise(pos, 7.0, 5.0, 0.68), g.mul(g.sub(0.5, worn), 0.35)), 0.32, 0.78))
    color = g.mix(g.mul(film, 0.62), color, g.vector("ADD", g.scale_color(color, 0.42), (0.010, 0.009, 0.007)))
    if not filled and kind != "soil":
        # Spots that feet press flat: gum, and drips of oil on a road.
        spots = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="2D", feature="F1")
        g.plug(spots.inputs["Vector"], pos)
        spots.inputs["Scale"].default_value = 4.2
        chance, wide, _ = g.split(spots.outputs["Color"])
        edge = g.add(spots.outputs["Distance"], g.mul(g.sub(g.noise(pos, 70.0, 2.0, 0.5), 0.5), 0.035))
        there = g.mul(g.math("LESS_THAN", edge, g.step(wide, 0.0, 1.0, 0.025, 0.075, smooth=False)), g.math("LESS_THAN", chance, g.mul(g.mul(worn, dirt), 0.55)))
        color = g.mix(g.mul(there, g.sub(1.0, joint), 0.66), color, (0.040, 0.037, 0.034))
    if filled:
        film = g.attribute(GROWN)
        streaky = g.step(g.add(film, g.mul(g.sub(g.noise(g.vector("MULTIPLY", pos, (1.0, 1.0, 0.25)), 26.0, 5.0, 0.7), 0.5), 0.7)), 0.25, 0.85)
        dark = g.mix(g.noise(pos, 1.7, 3.0, 0.6), (0.026, 0.028, 0.022), (0.045, 0.056, 0.024))
        color = g.mix(g.mul(streaky, 0.80), color, dark)
        bloom = g.step(g.add(g.attribute(SALT), g.mul(g.sub(g.noise(pos, 38.0, 5.0, 0.72), 0.5), 0.9)), 0.35, 0.95)
        color = g.mix(g.mul(bloom, 0.55), color, (0.66, 0.64, 0.60))
        # Lichen grows outward in crusts from where a spore fell: gray and white over much of an old stone, yellow and black in small colonies.
        amount = g.attribute(LICHEN)
        for scale, chance, tint, rim, most, shift in ((7.0, 1.0, (0.215, 0.225, 0.180), (0.330, 0.335, 0.290), 0.80, 0.0), (16.0, 0.90, (0.440, 0.440, 0.400), (0.300, 0.305, 0.270), 0.66, 5.1),
                                                      (30.0, 0.42, (0.070, 0.066, 0.056), (0.105, 0.100, 0.085), 0.50, 13.7), (21.0, 0.46, (0.330, 0.200, 0.045), (0.400, 0.275, 0.080), 0.55, 9.3)):
            at = g.vector("ADD", pos, (shift, 0.37 * shift, 0.71 * shift))
            bent = g.vector("ADD", at, g.vector("SCALE", g.vector("SUBTRACT", g.noise(at, 2.6 * scale, 4.0, 0.7, color=True), (0.5, 0.5, 0.5)), scale=0.95 / scale))
            spots = g.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="F1")
            g.plug(spots.inputs["Vector"], bent)
            spots.inputs["Scale"].default_value = scale
            luck, wide, _ = g.split(spots.outputs["Color"])
            colony = g.step(g.noise(at, 0.22 * scale, 3.0, 0.6), 0.44, 0.60)
            gap = g.sub(g.add(0.06, g.mul(most, wide, wide)), spots.outputs["Distance"])
            there = g.mul(g.step(gap, 0.0, 0.10), g.math("LESS_THAN", luck, g.mul(amount, chance, colony)))
            crumb = g.step(g.noise(at, 240.0, 4.0, 0.75), 0.3, 0.7, 0.60, 1.28)
            holes = g.step(g.noise(at, 75.0, 4.0, 0.7), 0.36, 0.50)
            crust = g.scale_color(g.mix(g.step(gap, 0.02, 0.22), rim, tint), crumb)
            there = g.mul(there, holes)
            color = g.mix(g.mul(there, 0.78), color, crust)
            relief = g.add(relief, g.mul(there, crumb, 0.9))

    # Moss.
    green = g.attribute(GREEN)
    fur, tuft = g.noise(pos, 640.0, 2.0, 0.7), g.noise(pos, 110.0, 4.0, 0.65)
    covers = g.step(g.add(green, g.mul(g.sub(g.add(g.mul(fur, 0.5), g.mul(tuft, 0.5)), 0.5), 0.9)), 0.35, 0.62)
    hue = g.mix(g.step(g.noise(pos, 3.4, 4.0, 0.6), 0.35, 0.68), (0.030, 0.052, 0.010), (0.088, 0.112, 0.019))
    hue = g.mix(g.step(g.noise(pos, 13.0, 3.0, 0.6), 0.60, 0.75), hue, (0.135, 0.105, 0.032))
    moss = g.scale_color(hue, g.step(g.add(g.mul(fur, 0.6), g.mul(tuft, 0.4)), 0.3, 0.72, 0.35, 1.75))
    color = g.mix(covers, color, moss)
    relief = g.mix_value(covers, relief, g.add(g.mul(fur, 3.2), g.mul(tuft, 4.5)))

    # Water darkens what it soaks and lies on top where there is more of it.
    soaked, pool = g.step(wet, 0.05, 0.9), g.step(wet, 1.0, 1.06)
    porous = 0.50 if kind in ("granite", "basalt", "slate") else 0.42
    color = g.mix(soaked, color, g.scale_color(color, porous))
    color = g.mix(pool, color, g.scale_color(color, g.step(wet, 1.0, 2.0, 0.85, 0.45)))
    gloss = g.mix_value(soaked, g.mix_value(worn, rough, rough * 0.82), 0.28)
    gloss = g.mix_value(covers, gloss, 0.95)
    gloss = g.mix_value(pool, gloss, 0.02)
    rough_normal = g.bump(relief, 0.001, g.mix_value(pool, 1.0, 0.0))
    film = g.mix_value(pool, g.mul(soaked, 0.35), 1.0)
    body = g.node("ShaderNodeBsdfPrincipled")
    for key, value in {"Base Color": color, "Roughness": gloss, "Specular IOR Level": g.mix_value(covers, 0.45, 0.15), "Normal": rough_normal, "Coat Weight": film, "Coat Roughness": 0.03, "Coat IOR": 1.33}.items():
        g.plug(body.inputs[key], value)
    g.output(body.outputs[0])
    return mat
