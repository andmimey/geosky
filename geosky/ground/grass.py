"""Grass and ground cover: lawns, meadows, dry fields and rough grass, generated from numbers.

``build(spec, seed)`` models a few dozen tufts, seed stalks and wildflowers in numpy and sows them
over a ground mesh with Geometry Nodes. Everything is instanced, so a 50 m meadow holds a few
hundred thousand plants and well under a gigabyte.

A spec names a preset, overrides any :class:`GrassParams` field and says where the grass goes::

    {"preset": "meadow", "area": {"center": [0, 0], "size": 50},
     "exclude": [{"x": 4, "y": 6, "radius": 0.4, "falloff": 5.0, "strength": 0.8}],
     "paths": [{"points": [[-20, 0], [0, 3], [20, 2]], "width": 1.2}],
     "view": True, "flower_density": 12, "dryness": 0.3}

Placement keys are listed in :data:`PLACEMENT`. With ``view`` only the ground the camera sees is
sown, and the grass gets coarser with distance, so a field can run to the horizon. Set up the camera
before calling ``build`` and build again after moving it.

Wind bends the plants where they stand. The parameters of the ``wind`` group describe a steady wind and a
gust that crosses the field, and ``wind_time`` says which moment to show, so any still can be made again
from its spec alone. For a sequence build once and move the moment with :func:`set_wind_time`::

    grown = grass.build({"preset": "meadow", "view": True, "wind_lean": 0.05, "gust_strength": 0.5})
    for k in range(36):
        grass.set_wind_time(grown["objects"][0], -1.0 + 0.1 * k)
        render.still(f"{k + 1:04d}.png")
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np

from .. import environments
from ..paramset import P, ParamSet
from . import field, grass_colors, grass_wind
from . import flora_geometry as flora
from . import grass_geometry as geo

PLACEMENT = {
    "on": "Name of an existing mesh object to grow on, flat or hilly. Plants are dropped onto it from above.",
    "area": "Used when 'on' is not given: {center: [x, y] or [x, y, z], size: meters or [width, depth], hollow: {rise, distance, dip}}. A ground mesh with soil is made. Default 10 m around the origin. With hollow the viewpoint (or the center) lies in a shallow bowl whose rim, rise meters higher (default 5), is distance meters away (default 50); dip (default 0.4) is how far the ground first falls. A camera near the ground then sees the surface of the field and not only its edge; use it to show a gust crossing.",
    "exclude": "List of circles {x, y, radius, falloff, strength, only}. No grass within radius meters, back to full at radius + falloff. strength (default 1) below 1 only thins it. For a tree use two: the trunk (radius 0.4, falloff 0.3) and the shade of the crown (radius 1, falloff 4, strength 0.7). only: 'flowers' keeps the grass and leaves out flowering plants.",
    "groups": "List of {kind, x, y, radius, count, size}: extra plants of one kind sown close together at a chosen place, such as poppies beside a rock or a few seed heads near the camera. kind is a flower species or a seed head (panicle, spike, rye, oat); about count plants (default 5) stand within radius meters (default 0.3); size (default 1) scales them.",
    "stand": "List of single plants at places of the picture: {species, across, top, distance}, with across from the left edge (0) to the right (1), top the place of the highest point from the top (0) to the bottom (1), and distance in meters from the camera. The size follows. They are modeled down to the petal, so this is how to put plants at the lens. All keys: geosky params grass.stand.",
    "paths": "List of {points: [[x, y], ...], width, wear, falloff}. Grass is worn short along the line; wear 1 (default) is bare earth, 0.5 is a faint track. Corners are rounded.",
    "view": "True for the active camera, or the name of a camera object. Sows only what it sees and coarsens with distance. Use it for large fields.",
    "focus": "[x, y] or [x, y, z] of a viewpoint. Coarsens with distance from there, in all directions.",
    "radius": "Farthest distance in meters from the camera or focus that gets grass. Default: 600 with view, no limit otherwise.",
    "clearing": "With view and a camera lower than the grass: meters kept free around the lens, default 0.45. 0 lets blades touch it.",
    "density_map": "Name of a float attribute (0 to 1) on the ground mesh that multiplies density, such as a mask painted by the terrain module.",
    "ground_material": "auto (soil material on ground made here and on objects without a material), replace, or keep.",
    "max_plants": "Upper limit of instances, default 900000. Beyond it density is lowered and the report says so.",
    "name": "Name of the grass object, default 'grass'.",
}


@dataclass
class GrassParams(ParamSet):
    # --------------------------------------------------------------------- growth
    height: float = P(0.10, 0.01, 1.5, "Height of the leaves in meters, without seed stalks. Lawn 0.03 to 0.05, park 0.06 to 0.1, meadow 0.25 to 0.45. Raise it to hide the ground and soften the horizon line.", "growth")
    height_variation: float = P(0.3, 0.0, 0.8, "Spread of blade length. 0 looks clipped by a machine; 0.3 is natural; above 0.5 is ragged.", "growth")
    density: float = P(90.0, 1.0, 400.0, "Tufts per square meter (a tuft is 30 to 45 blades, or 200 in a mown lawn). Raise it if soil shows between plants, lower it for poor, stony ground. Render time grows slowly with it.", "growth")
    blade_width: float = P(2.6, 0.8, 12.0, "Width of a normal blade in millimeters. 1.5 is fine fescue, 3 is ordinary turf, 6 and up is coarse pasture. Broad-bladed tufts are 2.4 times this.", "growth")
    broad: float = P(0.25, 0.0, 1.0, "Share of tufts that are broad-bladed grasses with long arching leaves: their blades are 2.4 times as wide as blade_width and a little taller and more bent. More makes a lush, juicy meadow (0.9 in the preset lush); less makes it wiry.", "growth")
    bend: float = P(0.9, 0.0, 2.5, "How far blades arch over from root to tip, in radians. 0.3 stands stiff, 1 droops, 2 falls back to the ground.", "growth")
    mown: float = P(0.0, 0.0, 1.0, "Share of blades cut off square at the height value. 1 is a fresh cut, 0.6 a lawn a week later, 0 never mown. Any value above 0 switches from tufts to an even turf.", "growth")
    stalks: float = P(0.0, 0.0, 300.0, "Flowering stems with seed heads per square meter. 30 to 60 gives a June meadow its haze of heads; 100 and more a hay field.", "growth")
    stalk_height: float = P(0.65, 0.05, 2.0, "Height of the seed heads in meters. Keep it 1.4 to 2 times the leaf height.", "growth")
    seed_heads: list = P(["panicle", "spike", "rye", "oat"], doc="Kinds of seed head to mix: panicle (open and airy), spike (dense cylinder), rye (flat ear), oat (nodding, large). One kind looks sown; three or four look wild.", group="growth")
    rusty_heads: float = P(0.0, 0.0, 1.0, "Share of seed heads that ripen red-brown, with the stem under them, as bents, red fescue and sorrel do. 0 leaves them all straw. 0.6 with stalks over 100 gives a late hayfield its red-brown cast, from the blades at the lens to the horizon.", "color")
    tussocks: float = P(0.0, 0.0, 8.0, "Large old clumps per square meter, 30 to 50 cm across, arching like fountains. 1 to 2 makes rough, ungrazed ground.", "growth")
    herbs: float = P(0.0, 0.0, 40.0, "Broad-leaved plants per square meter (plantain rosettes, clover mats). A few break up the texture of pure grass and make it believable.", "growth")
    thatch: float = P(0.5, 0.0, 1.0, "Dead blades lying at the base. Hides soil and gives depth; lower it for a groomed lawn.", "growth")

    # ----------------------------------------------------------------- patchiness
    clumpiness: float = P(0.4, 0.0, 1.0, "How unevenly the grass stands: thick clumps next to thin spots, with height following. 0.1 for a lawn, 0.5 for a meadow, 0.9 for rough ground.", "patchiness")
    sparse: bool = P(False, doc="For ground with wide gaps between the plants, as in a desert: the distance is sown as thinly as the foreground. Without it distant grass always closes to a turf, which is right from about 30 tufts per square meter up.", group="patchiness")
    clump_size: float = P(0.9, 0.1, 20.0, "Size of those clumps in meters.", "patchiness")
    field_patches: float = P(0.35, 0.0, 1.0, "How much the field differs from one stretch to the next, over tens of meters: greener, taller and thicker here, yellower, shorter and thinner there, as soil and water differ across any real field. 0 is one even carpet to the horizon, which gives a made picture away at once; 0.35 an ordinary meadow; 0.7 rough pasture or a field in a dry year.", "patchiness")
    field_patch_size: float = P(28.0, 4.0, 300.0, "Size of those stretches in meters. Seen from eye height they lie in the picture as long flat bands.", "patchiness")
    bare: float = P(0.0, 0.0, 0.9, "Share of the ground left bare in ragged spots. 0.02 to 0.08 for a worn lawn, 0.2 for dry, poor soil.", "patchiness")

    # ---------------------------------------------------------------------- color
    hue_shift: float = P(0.0, -1.0, 1.0, "Moves the green: -1 olive and yellowish (late summer, sandy soil), +1 bluish (spring, rich wet soil). Stay within 0.5 of 0 for most scenes.", "color")
    dryness: float = P(0.10, 0.0, 1.0, "Share of withered blades and brown tips. 0 is a field without a single dead leaf, 0.05 spring, 0.3 August, 0.85 a straw-colored field. What lies on the ground is set by thatch.", "color")
    lightness: float = P(1.0, 0.4, 1.8, "Multiplies leaf brightness. Change exposure first; use this to match grass to other plants.", "color")
    color_variation: float = P(0.6, 0.0, 1.0, "Differences in green between blades, plants and patches. Below 0.3 looks like a carpet.", "color")
    translucency: float = P(0.85, 0.0, 1.2, "Light passing through the leaves. This is what makes backlit grass glow; 0 makes it look like painted metal.", "color")
    natural_leaf_light: bool = P(False, doc="Give green blades and herbs the share of light that real ones send back and let through: about 16 and 13 percent in green for blades, and less in red and blue. This makes them darker than most painted colors. hue_shift, lightness and translucency then do little to the green; straw, seed heads and flowers still follow them, and the differences between single plants stay.", group="color")
    grazing_sheen: float = P(0.0, 0.0, 1.0, "With natural_leaf_light, how much more the waxy skin of blades and leaves mirrors where it is seen at a slant. 0 mirrors 2 percent from every side, 1 follows Fresnel's law: the pale silvery sheen of a field under a gray or hazy sky, strongest toward the horizon and toward the light. Without it a field in flat light looks like felt.", "color")
    gloss: float = P(1.0, 0.0, 2.0, "Waxy sheen. Visible as pale streaks when you look toward the sun. Lower for dry grass.", "color")

    # -------------------------------------------------------------------- flowers
    flower_density: float = P(0.0, 0.0, 80.0, "Flowering plants per square meter, averaged over the ground. 1 to 3 is sprinkled, 10 is a flower meadow.", "flowers")
    flower_mix: dict | None = P(None, doc="Weights per species, for example {'daisy': 3, 'dandelion': 1}. Species: " + ", ".join(k for k in flora.SPECIES) + ". Leave empty for daisy, clover and buttercup.", group="flowers")
    flower_patchiness: float = P(0.6, 0.0, 1.0, "0 spreads each species evenly, 1 gathers it in drifts with empty ground between. Real meadows are near 0.6.", "flowers")
    flower_drift_size: float = P(3.0, 0.3, 30.0, "Size of those drifts in meters.", "flowers")
    flower_scale: float = P(1.0, 0.4, 2.0, "Size of the flowering plants against their natural size. Raise it when flowers drown in tall grass.", "flowers")

    # ------------------------------------------------------------- other plants, crop
    plants: list | None = P(None, doc="Kinds of plants sown among the grass, each in its own way: a list of {species, density, height, patchiness, patch_size, range}. Use it in place of flower_mix when kinds should differ in number, height and grouping, which is what makes a field look grown and not mixed. They keep their color to the horizon. All keys: geosky params grass.plants.", group="plants")
    crop: dict | str | None = P(None, doc="A field of cereal: the name of a preset (wheat, green_wheat, short_wheat), or {preset, ears, height, row_spacing, row_direction, droop, awns, ripeness}. It stands among the grass of the spec, so give that little: the grass preset grain_field does. All keys: geosky params grass.crop.", group="plants")

    # ----------------------------------------------------------------------- wind
    wind_direction: float = P(90.0, 0.0, 360.0, "Compass bearing the wind blows toward: the grass bends that way and gusts travel that way. A gust that comes at a slant toward the camera shows its front best.", "wind")
    wind_lean: float = P(0.0, 0.0, 1.0, "Steady bend, as sideways shift of the tips per unit of height. 0.05 is a calm day, 0.1 a breeze, 0.4 a strong wind. Stems bend in a curve from a stiff root and keep their length.", "wind")
    gust_strength: float = P(0.0, 0.0, 1.0, "Bend a passing gust adds at its height, in the same measure as wind_lean. 0 for no gust, 0.3 a soft puff, 0.5 a clear wave through a meadow, 0.8 a squall that lays it over.", "wind")
    gust_speed: float = P(6.0, 0.5, 40.0, "Meters a second at which the gust crosses the field. 3 to 5 is lazy, 8 to 12 a fresh wind.", "wind")
    gust_length: float = P(7.0, 0.5, 100.0, "Meters from the front of the gust to where the grass stands up again. Shorter than the visible field shows a band of bent grass that travels; longer bends the whole view at once.", "wind")
    gust_turbulence: float = P(0.4, 0.0, 1.0, "Unevenness of the gust. 0 is a ruler-straight front, 0.4 a natural ragged one with stronger and weaker streaks, 1 a confused, blustery wind.", "wind")
    gust_count: int = P(1, 1, 60, "Gusts in the train, one behind the other at uneven distances. 1 is a single gust that passes and leaves the field calm; use many for a long shot.", "wind")
    wind_sway: float = P(0.6, 0.0, 1.0, "How freely plants swing after the push: 0 follows the wind like a flag on a pole, 0.6 springs back past upright and settles, 1 nods for a long time. Tall stems swing slower than short leaves. Has no effect without wind.", "wind")
    gust_sheen: float = P(0.35, 0.0, 1.0, "How much paler grass looks while it is bent over, because its blades then lie broadside to the sky. This is what draws a gust as a moving wave on a distant field. 0.2 is faint, 0.35 natural, 0.7 silvery like ripe barley. 0 leaves only the bending.", "wind")
    wind_time: float = P(0.0, -600.0, 600.0, "Moment to show, in seconds since the front of the first gust passed the camera (or the middle of the area). Negative while the gust is still on its way. The same value always gives the same picture.", "wind")
    wind_play: bool = P(False, doc="True adds the seconds of Blender's timeline to wind_time, so the field moves when the file is played and takes motion blur. Leave it off for stills without blur.", group="wind")

    # --------------------------------------------------------------------- mowing
    mow_stripe_width: float = P(0.0, 0.0, 5.0, "Width in meters of light and dark mowing stripes (0.5 to 1 is usual). 0 for none.", "mowing")
    mow_direction: float = P(0.0, 0.0, 360.0, "Compass bearing the mower drove. Stripes show best when you look along them.", "mowing")
    mow_lean: float = P(0.45, 0.0, 1.0, "How far the roller laid the blades over; more gives stronger stripes.", "mowing")

    # --------------------------------------------------------------------- ground
    ground_relief: float = P(0.03, 0.0, 0.5, "Height in meters of gentle bumps in ground made from 'area'. 0 for a flat plane.", "ground")
    normal_align: float = P(0.15, 0.0, 1.0, "0 grows straight up on slopes, 1 square to the ground.", "ground")
    max_slope: float = P(50.0, 5.0, 90.0, "Steepest ground in degrees that carries grass; it thins out from three quarters of this.", "ground")
    soil_color: list = P([0.075, 0.052, 0.033], doc="Bare earth as linear RGB. Loam [0.075, 0.052, 0.033], sand [0.30, 0.23, 0.14], red clay [0.16, 0.07, 0.035].", group="ground")

    # --------------------------------------------------------------------- detail
    detail_distance: float = P(14.0, 1.0, 200.0, "With view or focus: distance in meters shown in full detail, for a 35 mm lens (it scales with focal length). Raise it if nearby grass looks coarse.", "detail")
    variants: int = P(10, 2, 40, "Different models made of each kind of plant. 6 to 12 hides repetition.", "detail")
    smooth: int = P(1, 1, 4, "Pieces that each near blade is bent from, times this. 2 or 3 for a camera closer than a meter, which sees the corners otherwise.", "detail")


PRESETS = {
    "lawn": {
        "description": "Mown garden lawn, 4 cm, even and dense, with a little thatch and few dead blades. Add mow_stripe_width 0.6 for stripes.",
        "environments": ["city"],
        "height": 0.040, "mown": 1.0, "density": 130.0, "blade_width": 2.3, "bend": 0.45, "clumpiness": 0.22, "height_variation": 0.25,
        "dryness": 0.07, "thatch": 0.35, "herbs": 0.6, "color_variation": 0.5, "clump_size": 1.4, "ground_relief": 0.015, "hue_shift": 0.05,
    },
    "park": {
        "description": "Public park lawn, 7 to 9 cm, a week after mowing, with daisies, dandelions and patches of clover.",
        "environments": ["city"],
        "height": 0.075, "mown": 0.55, "density": 120.0, "blade_width": 2.6, "bend": 0.8, "clumpiness": 0.4, "dryness": 0.10, "thatch": 0.5,
        "herbs": 1.5, "flower_density": 32.0, "flower_mix": {"daisy": 9.0, "clover": 5.0, "dandelion": 0.5}, "flower_patchiness": 0.65, "clump_size": 1.1, "bare": 0.01,
    },
    "meadow": {
        "description": "Early-summer hay meadow, 30 to 70 cm, mixed grasses in seed with oxeye daisies, buttercups, red clover, poppies and cornflowers. Much of it is straw-colored stems and heads; for fresh green growth take lush.",
        "environments": ["meadow"],
        "height": 0.33, "density": 85.0, "blade_width": 2.6, "broad": 0.28, "bend": 1.0, "stalks": 60.0, "stalk_height": 0.68, "clumpiness": 0.5, "dryness": 0.12,
        "thatch": 0.6, "herbs": 2.5, "flower_density": 11.0, "flower_mix": {"oxeye": 2.0, "buttercup": 2.4, "red_clover": 1.4, "poppy": 0.8, "cornflower": 0.8, "yarrow": 0.5},
        "color_variation": 0.7,
    },
    "lush": {
        "description": "Growth of late spring, knee-high: broad, arching, deep green leaves, no seed heads and not one dead blade, with leafy herbs, white umbellifers and a little yellow.",
        "environments": ["meadow", "forest"],
        "height": 0.44, "density": 62.0, "blade_width": 5.6, "broad": 0.92, "bend": 1.35, "stalks": 0.0, "dryness": 0.0, "thatch": 0.0, "clumpiness": 0.5, "herbs": 6.0,
        "hue_shift": 0.1, "color_variation": 0.7, "natural_leaf_light": True, "grazing_sheen": 1.0, "flower_density": 0.0,
        "plants": [{"species": "goosefoot", "density": 3.0, "height": 0.85, "patchiness": 0.5, "patch_size": 2.2},
                   {"species": "cow_parsley", "density": 0.35, "height": 0.75, "patchiness": 0.35, "patch_size": 14.0},
                   {"species": "cow_parsley", "density": 0.6, "height": 0.65, "patchiness": 0.75, "patch_size": 2.6},
                   {"species": "charlock", "density": 0.3, "height": 0.95, "patchiness": 0.8, "patch_size": 5.0}],
    },
    "grain_field": {
        "description": "Ripe bearded wheat in drill rows, about a meter tall, with a little dry undergrowth. Change the cereal with crop: {ears, height, droop, ripeness, row_direction}.",
        "environments": ["meadow"],
        "height": 0.26, "density": 14.0, "sparse": True, "blade_width": 2.4, "broad": 0.15, "bend": 1.0, "stalks": 0.0, "dryness": 0.9, "thatch": 0.5, "herbs": 0.4, "clumpiness": 0.6,
        "field_patches": 0.25, "flower_density": 0.0, "gloss": 0.6, "hue_shift": -0.3, "natural_leaf_light": True, "soil_color": [0.16, 0.115, 0.07], "crop": {"preset": "wheat"},
    },
    "dry_field": {
        "description": "Late-summer grass gone to straw, 30 to 60 cm, full of ripe seed heads, with a few last flowers.",
        "environments": ["meadow"],
        "height": 0.27, "density": 70.0, "blade_width": 2.4, "broad": 0.12, "bend": 1.0, "stalks": 95.0, "stalk_height": 0.58, "clumpiness": 0.55, "dryness": 0.85,
        "thatch": 0.9, "bare": 0.03, "seed_heads": ["oat", "panicle", "rye"], "flower_density": 0.5, "flower_mix": {"yarrow": 1.0, "poppy": 0.4, "cornflower": 0.4},
        "gloss": 0.6, "hue_shift": -0.4,
    },
    "desert_tufts": {
        "description": "Dry bunchgrass of the desert: single straw-colored tufts and tussocks, ankle to knee high, with wide bare ground between them.",
        "environments": ["desert"],
        "height": 0.16, "density": 1.0, "sparse": True, "blade_width": 1.6, "broad": 0.0, "bend": 0.9, "stalks": 0.5, "stalk_height": 0.34, "seed_heads": ["panicle", "spike"],
        "tussocks": 0.09, "clumpiness": 0.9, "clump_size": 2.6, "bare": 0.6, "dryness": 0.93, "thatch": 0.05, "herbs": 0.12, "gloss": 0.5, "hue_shift": -0.6,
        "height_variation": 0.5, "color_variation": 0.8, "soil_color": [0.30, 0.21, 0.14],
    },
    "tundra": {
        "description": "Low sedge and grass of the tundra, 5 to 15 cm, thin and uneven over moss, green mixed with the straw of last year.",
        "environments": ["tundra"],
        "height": 0.07, "density": 15.0, "sparse": True, "blade_width": 1.5, "broad": 0.0, "bend": 0.8, "stalks": 3.0, "stalk_height": 0.17, "seed_heads": ["spike"],
        "tussocks": 0.15, "clumpiness": 0.9, "clump_size": 1.5, "bare": 0.35, "dryness": 0.55, "thatch": 0.35, "herbs": 1.0, "gloss": 0.6, "hue_shift": -0.35,
        "height_variation": 0.5, "color_variation": 0.9, "soil_color": [0.045, 0.034, 0.022],
    },
    "wild": {
        "description": "Rough, ungrazed ground: arching tussocks 40 to 60 cm tall, thin spots between them, old straw among the green.",
        "environments": ["meadow", "forest", "mountain", "wetland", "coast"],
        "height": 0.24, "density": 60.0, "blade_width": 2.8, "broad": 0.3, "bend": 1.25, "stalks": 16.0, "stalk_height": 0.70, "tussocks": 1.7, "clumpiness": 0.85, "clump_size": 1.3,
        "dryness": 0.32, "thatch": 0.9, "herbs": 3.5, "bare": 0.03, "flower_density": 1.2, "flower_mix": {"yarrow": 1.2, "buttercup": 1.0, "red_clover": 0.6}, "hue_shift": -0.25,
        "height_variation": 0.4, "color_variation": 0.8,
    },
    "woodland": {
        "description": "Thin grass of a wood: single soft tufts a hand high where light falls through, bare between them.",
        "environments": ["forest"],
        "height": 0.13, "density": 110.0, "sparse": True, "blade_width": 2.6, "broad": 0.35, "bend": 1.4, "stalks": 3.0, "stalk_height": 0.34, "seed_heads": ["panicle"],
        "clumpiness": 0.95, "clump_size": 0.8, "dryness": 0.14, "thatch": 0.05, "herbs": 7.0, "height_variation": 0.6, "color_variation": 0.7, "hue_shift": 0.1,
    },
    "joints": {
        "description": "Weeds of paving: small tufts of meadow grass and rosettes of plantain in the joints, a hand high where nobody walks.",
        "environments": ["city"],
        "height": 0.050, "density": 260.0, "sparse": True, "blade_width": 1.7, "broad": 0.10, "bend": 1.15, "stalks": 14.0, "stalk_height": 0.13, "seed_heads": ["panicle"],
        "clumpiness": 0.85, "clump_size": 0.5, "dryness": 0.18, "thatch": 0.10, "herbs": 9.0, "height_variation": 0.6, "color_variation": 0.9, "hue_shift": -0.1,
    },
}

DEFAULT_FLOWERS = {"daisy": 2.0, "clover": 1.0, "buttercup": 1.0}

# Faces of the carrier mesh carry one of these numbers; each layer sows on one of them.
NEAR, MIDDLE, FAR, HORIZON, NEAR_TO_MIDDLE, NEAR_TO_FAR, PAST_NEAR = range(7)
GROUPS = 100  # the first group of a spec has this number, the next one more

# How fast each kind of seed head swings against a plain stem of its height.
STALK_RATE = {"panicle": 1.05, "spike": 0.95, "rye": 1.1, "oat": 0.85}
# How far each kind gives way in the same wind. A dense spike stands on a stout stem.
STALK_GIVE = {"panicle": 1.0, "spike": 0.7, "rye": 1.0, "oat": 1.0}


def resolve(spec: dict) -> tuple[GrassParams, dict, list[str]]:
    """Split a spec into parameters (preset plus overrides), placement and notes."""
    spec = dict(spec)
    preset = spec.pop("preset", "meadow")
    if preset not in PRESETS:
        raise ValueError(f"Unknown grass preset {preset!r}. Known: {sorted(PRESETS)}")
    place = {k: spec.pop(k) for k in PLACEMENT if k in spec}
    values = environments.values(PRESETS[preset])
    params = GrassParams.from_dict({**values, **spec})
    unknown = set(params.seed_heads) - set(geo.SEED_HEADS)
    if unknown:
        raise ValueError(f"Unknown seed_heads {sorted(unknown)}. Known: {sorted(geo.SEED_HEADS)}")
    unknown = set(params.flower_mix or {}) - set(flora.SPECIES)
    if unknown:
        raise ValueError(f"Unknown flowers {sorted(unknown)}. Known: {sorted(flora.SPECIES)}")
    notes = list(params.notes)
    field.sown(params.plants, notes)                 # a wrong name or key stops here
    field.crop_of(params.crop, notes)
    field.standing(place.get("stand"), notes)
    return params, place, notes


# --------------------------------------------------------------------------------------- layers
def _tone(params: GrassParams):
    return lambda color: grass_colors.shift_green(color, params.hue_shift, params.dryness, params.lightness)


def _models(make, count: int, seed: int, salt: int) -> list:
    return [make(np.random.default_rng([seed, salt, i])) for i in range(count)]


def _mean_blades(models) -> float:
    return float(np.mean([m.blades for m in models]))


@dataclass
class Viewpoint:
    """Where detail is measured from, and how far each level of detail reaches over the ground."""

    focus: tuple[float, float, float]
    above: float                # height over the ground
    zoom: float                 # focal length against a 35 mm lens
    limit: float                # last distance with grass
    detail: float               # reach of full detail along the line of sight

    def on_ground(self, distance: float) -> float:
        """Horizontal distance of ground that is ``distance`` meters away in space."""
        return min(math.sqrt(max(distance ** 2 - self.above ** 2, 0.0)), self.limit)

    @property
    def breaks(self) -> list[float]:
        """Ground distances where the near, middle, far and horizon levels end."""
        return [self.on_ground(self.detail * k) for k in (1.0, 4.0, 16.0)] + [self.limit]


def plan_layers(params: GrassParams, seed: int, viewpoint: Viewpoint | None) -> list[dict]:
    """Model every plant and decide how densely each kind is sown.

    Without a ``viewpoint`` everything gets full detail. Returns one dict per layer: name, models, level, density,
    footprint, scales, start and end distance, and drift settings.
    """
    p, tone = params, _tone(params)
    breaks = viewpoint.breaks if viewpoint else None
    width = p.blade_width / 1000.0
    quick = grass_wind.swing_rate(p.height)
    slow = grass_wind.swing_rate(p.stalk_height, 0.95)
    base = geo.BladeStyle(p.height, width, p.bend, p.dryness, 0.40, p.height_variation, p.mown)
    layers: list[dict] = []

    def layer(name, models, level, density, footprint=0.05, scale=(0.8, 1.25), drift=0.0, drift_size=3.0, clumped=True, start=None, end=None, rate=quick, give=1.0):
        if density > 0 and models:
            layers.append(dict(name=name, models=models, level=level, density=density, footprint=footprint, scale=scale,
                               drift=drift, drift_size=drift_size, clumped=clumped, start=start, end=end, rate=rate, give=give))

    near = breaks[0] if breaks else None
    middle = breaks[1] if breaks else None
    count = p.variants

    # Ground layer: turf plugs for lawns, single tufts otherwise.
    if p.mown > 0:
        turf = _models(lambda r: geo.patch(r, base, 200, 0.15, spread=0.36, segments=4 * p.smooth), count, seed, 1)
        layer("turf", turf, NEAR, p.density, 0.06, (0.85, 1.15), end=near)
        blades = p.density * _mean_blades(turf)
        if p.broad > 0:
            wide = replace(base, width=width * 1.8, height=p.height * 1.05, bend=p.bend * 1.2)
            coarse = _models(lambda r: geo.tuft(r, wide, 9, 0.03 + 0.2 * p.height, 0.7, 5 * p.smooth), count, seed, 2)
            layer("coarse turf", coarse, NEAR, p.density * p.broad * 0.35, 0.05, drift=0.4, drift_size=1.2, end=near)
    else:
        fine = _models(lambda r: geo.tuft(r, replace(base, height=p.height * r.uniform(0.75, 1.1)), 15, 0.025 + 0.07 * p.height, 0.42, 5 * p.smooth), count, seed, 1)
        layer("fine tufts", fine, NEAR, p.density * (1 - p.broad), 0.05, end=near)
        wide = replace(base, width=width * 2.4, height=p.height * 1.15, bend=p.bend * 1.25, fold=0.55, kinked=0.10)
        broad = _models(lambda r: geo.tuft(r, wide, 6, 0.02 + 0.05 * p.height, 0.5, 7 * p.smooth), count, seed, 2)
        layer("broad tufts", broad, NEAR, p.density * p.broad, 0.05, drift=0.35, drift_size=2.2, end=near, rate=0.86 * quick)
        blades = p.density * ((1 - p.broad) * _mean_blades(fine) + p.broad * 2.4 * _mean_blades(broad))
    dead = _models(lambda r: geo.litter(r, 0.10, 34, 0.03 + 0.28 * min(p.height, 0.35), width * 1.1), max(4, count // 2), seed, 3)
    layer("thatch", dead, NEAR, 90.0 * p.thatch, 0.08, clumped=False, end=near)

    # Seed stalks, tussocks and herbs keep their full models through the middle distance.
    for i, kind in enumerate(p.seed_heads if p.stalks > 0 else []):
        culms = 3
        models = _models(lambda r: geo.stalk_clump(r, kind, p.stalk_height, culms, 0.05, p.dryness, width * 1.2, tone, p.rusty_heads), count, seed, 10 + i)
        layer(f"stalks {kind}", models, NEAR_TO_MIDDLE, p.stalks / culms / len(p.seed_heads), 0.05, (0.8, 1.2), 0.45, 2.6, end=middle,
              rate=slow * STALK_RATE[kind], give=STALK_GIVE[kind])
    if p.tussocks > 0:
        old = replace(base, height=max(p.height * 1.9, 0.2), width=width * 1.05, bend=p.bend * 1.15, dryness=min(1.0, p.dryness + 0.12 * grass_colors.withers(p.dryness)), fold=0.6, variation=0.35, kinked=0.09)
        models = _models(lambda r: geo.tuft(r, old, 130, 0.10, 0.75, 7 * p.smooth), count, seed, 20)
        layer("tussocks", models, NEAR_TO_FAR, p.tussocks, 0.15, (0.65, 1.35), clumped=False, end=breaks[2] if breaks else None, rate=0.8 * quick)
    if p.herbs > 0:
        low = float(np.clip(p.height / 0.11, 0.35, 1.0)) if p.mown > 0 else min(1.0, 0.45 + p.height * 1.8)
        for i, (name, share) in enumerate((("plantain", 0.6), ("clover", 0.4))):
            models = _models(lambda r: flora.SPECIES[name][0](r, low * (1.0 if name == "plantain" else 1.25), tone), count, seed, 30 + i)
            layer(f"herbs {name}", models, NEAR_TO_MIDDLE, p.herbs * share, 0.06, drift=0.5, drift_size=1.6, end=middle)

    mix = p.flower_mix or DEFAULT_FLOWERS
    total = sum(max(w, 0.0) for w in mix.values())
    if p.flower_density > 0 and total > 0:
        for i, (name, weight) in enumerate(sorted(mix.items())):
            density = p.flower_density * max(weight, 0.0) / total
            make, _, _, head = flora.SPECIES[name]
            size = p.flower_scale * _flower_size(name, p)
            rate = grass_wind.swing_rate(flora.SPECIES[name][1] * size)
            # Full models until a head shrinks to about a pixel, then specks until it is a tenth of one.
            switch = float(np.clip(viewpoint.on_ground(head * 900.0 * viewpoint.zoom), near, middle)) if viewpoint else None
            layer(f"flower {name}", _models(lambda r: make(r, size, tone), count, seed, 40 + i), NEAR_TO_MIDDLE, density, 0.05,
                  (0.85, 1.2), p.flower_patchiness, p.flower_drift_size, clumped=False, end=switch, rate=rate)
            fades = min(breaks[2], viewpoint.on_ground(head * 5000.0 * viewpoint.zoom)) if viewpoint else 0.0
            if viewpoint and fades > switch:
                spots, share = 0.6, _drift_share(p.flower_patchiness)
                wanted = 2.2 * density / share * np.pi * spots ** 2 / 1.6
                heads = max(3, round(wanted))
                models = _models(lambda r: flora.far_flowers(r, name, size, spots, heads, 1.6, tone), 5, seed, 60 + i)
                layer(f"far {name}", models, PAST_NEAR, 1.6 / (np.pi * spots ** 2) * share * min(1.0, wanted / 0.3), spots * 0.7, (0.9, 1.1),
                      p.flower_patchiness, p.flower_drift_size, clumped=False, start=switch, end=fades, rate=rate)

    if breaks:
        # Distant levels: discs of turf with the same leaf area in fewer, wider blades.
        blend = replace(base, width=width * (1.0 if p.mown > 0 else 1.0 + 0.3 * p.broad), kinked=0.03)
        for name, level, radius, cover, widen, segments, start, end in (
            ("middle grass", MIDDLE, 0.19, 3.6, 1.8, 3, near, middle),
            ("far grass", FAR, 0.60, 3.2, 5.0, 2, middle, breaks[2]),
            ("horizon grass", HORIZON, 2.4, 2.6, 18.0, 2, breaks[2], breaks[3]),
        ):
            sown = cover / (np.pi * radius ** 2)
            n = blades / sown / widen
            if p.sparse and n < 8:
                # Single tufts of eight wide blades, as many as it takes for the same leaf area.
                radius, sown = 0.35 * radius if level == HORIZON else 0.3 * radius + 0.03, blades / widen / 8
            if n > 5000:
                widen, n = widen * n / 5000, 5000
            stalks = 0 if level == MIDDLE else round(p.stalks / sown / max(widen * 0.5, 1.0))
            style = replace(blend, height=blend.height * (1.0 + 0.25 * min(p.tussocks, 2.0)) if level == HORIZON else blend.height)
            models = _models(lambda r: geo.far_patch(r, style, radius, int(max(n, 8)), stalks, p.stalk_height, widen, segments, tone, p.rusty_heads), max(4, count // 2), seed, 80 + level)
            layer(name, models, level, sown, radius * 0.75, (0.85, 1.15), start=start, end=end)

    crop = field.crop_of(p.crop)
    if crop is not None:
        layers += field.crop_layers(crop, p, seed, viewpoint, tone, wind=p.wind_lean > 0 or p.gust_strength > 0)
    return layers + field.plant_layers(field.sown(p.plants), p, seed, viewpoint, tone)


def group_layers(params: GrassParams, seed: int, groups: list[dict]) -> tuple[list[dict], dict]:
    """Layers for the ``groups`` of a spec, and the ground each is sown on (level number to cells)."""
    p, tone = params, _tone(params)
    layers, cells = [], {}
    for i, group in enumerate(groups):
        unknown = set(group) - {"kind", "x", "y", "radius", "count", "size"}
        if unknown:
            raise ValueError(f"groups: unknown key {sorted(unknown)}. Known: kind, x, y, radius, count, size")
        kind, size = group["kind"], float(group.get("size", 1.0))
        x, y, radius = float(group["x"]), float(group["y"]), max(float(group.get("radius", 0.3)), 0.02)
        if kind in flora.SPECIES:
            make, natural = flora.SPECIES[kind][:2]
            grown = size * p.flower_scale * _flower_size(kind, p)
            build, rate = (lambda r: make(r, grown, tone)), grass_wind.swing_rate(natural * grown)
        elif kind in geo.SEED_HEADS:
            tall = p.stalk_height * size
            build = lambda r: geo.stalk_clump(r, kind, tall, 1, 0.01, p.dryness, p.blade_width * 1.2e-3, tone)
            rate = grass_wind.swing_rate(tall, 0.95) * STALK_RATE[kind]
        else:
            raise ValueError(f"groups: unknown kind {kind!r}. Known: {sorted(flora.SPECIES) + sorted(geo.SEED_HEADS)}")
        level = GROUPS + i
        cells[level] = polar_cells((x, y), radius, 0.0, (x - radius, y - radius, x + radius, y + radius))
        count = max(1, int(group.get("count", 5)))
        layers.append(dict(name=f"group {i + 1} {kind}", models=_models(build, min(count, p.variants), seed, 200 + i), level=level, density=count / cell_area(cells[level]),
                           footprint=0.0, scale=(0.9, 1.1), drift=0.0, drift_size=3.0, clumped=False, start=None, end=None, rate=rate, give=STALK_GIVE.get(kind, 1.0)))
    return layers, cells


def _flower_size(name: str, p: GrassParams) -> float:
    """Low lawn flowers stretch in long grass and meadow flowers stay short in short grass. The tall plants of fields keep their own height."""
    natural = flora.SPECIES[name][1]
    if name in flora.TALL:
        return 1.0
    if natural < 0.2:
        return float(np.clip(1.6 * p.height / natural, 0.8, 2.4))
    return float(np.clip(max(p.height * 1.45, 0.62 * p.stalk_height if p.stalks > 0 else 0.0) / natural, 0.35, 1.35))


def _drift_share(patchiness: float) -> float:
    """Share of the ground a species occupies when it grows in drifts."""
    return 1.0 - 0.78 * patchiness


# --------------------------------------------------------------------------------- zones, ground
def _rounded(points: list) -> list:
    """Cut the corners of a polyline twice (Chaikin), since nobody walks a sharp turn."""
    for _ in range(2):
        if len(points) < 3:
            break
        cut = [points[0]]
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            a, b = np.array(a), np.array(b)
            if i > 0:
                cut.append(tuple(0.75 * a + 0.25 * b))
            if i < len(points) - 2:
                cut.append(tuple(0.25 * a + 0.75 * b))
        points = cut + [points[-1]]
    return points


def zone_table(place: dict, flowers: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Circles and path segments as capsules: start (n, 2), end (n, 2), shape (n, 3), is_path (n,).

    Circles that hold only for flowers are left out unless ``flowers`` is true.
    """
    start, end, shape, is_path = [], [], [], []
    for c in place.get("exclude") or []:
        if c.get("only") not in (None, "flowers"):
            raise ValueError(f"exclude: only={c['only']!r} is not known. Use 'flowers' or leave it out.")
        if c.get("only") and not flowers:
            continue
        xy = (float(c["x"]), float(c["y"]))
        start.append(xy)
        end.append(xy)
        shape.append((float(c.get("radius", 0.5)), float(c.get("falloff", 0.5)), float(c.get("strength", 1.0))))
        is_path.append(False)
    for path in place.get("paths") or []:
        points = _rounded([tuple(map(float, q[:2])) for q in path["points"]])
        half = 0.5 * float(path.get("width", 1.0))
        falloff = float(path.get("falloff", 0.6 * half + 0.1))
        for a, b in zip(points[:-1], points[1:]):
            start.append(a)
            end.append(b)
            shape.append((half * 0.75, falloff, float(path.get("wear", 1.0))))
            is_path.append(True)
    n = len(start)
    return (np.array(start, float).reshape(n, 2), np.array(end, float).reshape(n, 2),
            np.array(shape, float).reshape(n, 3), np.array(is_path, bool))


def wear_at(xy: np.ndarray, zones) -> np.ndarray:
    """How worn the soil is at points (n, 2): 1 on a bare path, half that inside a circle, 0 in open grass."""
    start, end, shape, is_path = zones
    wear = np.zeros(len(xy))
    for a, b, (radius, falloff, strength), path in zip(start, end, shape, is_path):
        ab = b - a
        t = np.clip((xy - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
        d = np.linalg.norm(xy - a - t[:, None] * ab, axis=1)
        inside = 1 - geo.smoothstep(radius, radius + max(falloff, 1e-3), d)
        wear = np.maximum(wear, inside * strength * (1.0 if path else 0.5))
    return wear


def relief(xy: np.ndarray, amplitude: float, seed: int) -> np.ndarray:
    """Gentle bumps: a sum of plane waves 2 to 14 m long with random headings."""
    rng = np.random.default_rng([seed, 7001])
    z = np.zeros(len(xy))
    waves = np.geomspace(2.0, 14.0, 14)
    for w in waves:
        a, phase = rng.uniform(0, 2 * np.pi, 2)
        z += w ** 0.8 * np.sin((xy @ [np.cos(a), np.sin(a)]) * 2 * np.pi / w + phase)
    return amplitude * z / np.sqrt(0.5 * np.sum(waves ** 1.6)) * 0.5


def hollow(xy: np.ndarray, center, rise: float = 5.0, distance: float = 50.0, dip: float = 0.4, seed: int = 0) -> np.ndarray:
    """Height of a shallow bowl around ``center``: a slight dip, then a slope up to a soft, uneven rim.

    Past the rim the ground falls away again, so the rim is the horizon for a low camera.
    """
    rng = np.random.default_rng([seed, 7013])
    off = xy - np.asarray(center[:2], float)
    d, a = np.linalg.norm(off, axis=1), np.arctan2(off[:, 1], off[:, 0])
    uneven = sum(rng.uniform(0.4, 1.0) / k * np.cos(k * a + rng.uniform(0, 2 * np.pi)) for k in range(1, 6))
    u = d / (distance * (1.0 + 0.10 * uneven))
    climb = np.where(u < 1.0, geo.smoothstep(0.08, 1.0, u) ** 1.15, 1.0 - 0.35 * np.clip(u - 1.0, 0.0, None) ** 1.5 / (1.0 + 0.2 * u))
    down = geo.smoothstep(0.02, 0.16, u) * (1.0 - geo.smoothstep(0.16, 0.6, u))
    return rise * (1.0 + 0.16 * uneven) * climb - dip * down


# --------------------------------------------------------------------------------------- carrier
def polar_cells(focus, outer: float, inner: float, bounds, visible=None) -> np.ndarray:
    """Quads (n, 4, 2) of a polar grid around ``focus`` from ``inner`` to ``outer`` meters.

    Cells grow with distance. Cells outside ``bounds`` (x0, y0, x1, y1) or not ``visible`` are left out.
    """
    if outer <= inner:
        return np.zeros((0, 4, 2))
    radii = [max(inner, 0.0)]
    while radii[-1] < outer:
        radii.append(min(outer, radii[-1] + max(0.6, 0.12 * radii[-1])))
    turns = np.linspace(0, 2 * np.pi, 97)
    r0, a0 = np.meshgrid(radii[:-1], turns[:-1], indexing="ij")
    r1, a1 = np.meshgrid(radii[1:], turns[1:], indexing="ij")
    corner = lambda r, a: np.stack([focus[0] + r * np.cos(a), focus[1] + r * np.sin(a)], axis=-1).reshape(-1, 2)
    cells = np.stack([corner(r0, a0), corner(r1, a0), corner(r1, a1), corner(r0, a1)], axis=1)
    x0, y0, x1, y1 = bounds
    keep = (cells[..., 0].max(1) >= x0) & (cells[..., 0].min(1) <= x1) & (cells[..., 1].max(1) >= y0) & (cells[..., 1].min(1) <= y1)
    cells = cells[keep]
    if visible is not None and len(cells):
        probe = np.concatenate([cells, cells.mean(axis=1, keepdims=True)], axis=1)
        cells = cells[visible(probe.reshape(-1, 2)).reshape(-1, 5).any(axis=1)]
    return cells


def cell_area(cells: np.ndarray) -> float:
    d1, d2 = cells[:, 2] - cells[:, 0], cells[:, 3] - cells[:, 1]
    return float(0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum())


def _visible_test(camera, scene, z_low: float, z_high: float, margin: float):
    """A function that tells which ground points the camera can see, with ``margin`` meters to spare."""
    frame = np.array([tuple(c) for c in camera.data.view_frame(scene=scene)])
    depth = -frame[:, 2].mean()
    left, right = frame[:, 0].min() / depth, frame[:, 0].max() / depth
    low, high = frame[:, 1].min() / depth, frame[:, 1].max() / depth
    inverse = np.array(camera.matrix_world.inverted())

    def visible(xy):
        seen, below_top, above_bottom = np.zeros(len(xy), bool), np.zeros(len(xy), bool), np.zeros(len(xy), bool)
        for z in (z_low, z_high):
            p = np.concatenate([xy, np.full((len(xy), 1), z), np.ones((len(xy), 1))], axis=1) @ inverse.T
            front = -p[:, 2] > -margin
            d = np.maximum(-p[:, 2], 0.0) * 1.04
            seen |= front & (p[:, 0] > left * d - margin) & (p[:, 0] < right * d + margin)
            above_bottom |= p[:, 1] > low * d - margin
            below_top |= p[:, 1] < high * d + margin
        return seen & above_bottom & below_top
    return visible


# ----------------------------------------------------------------------------------------- build
def _to_mesh(name: str, a: dict, materials):
    """Turn the arrays of a MeshData into a Blender mesh with its attributes."""
    import bpy
    quads, tris = a["quads"], a["tris"]
    loops = np.concatenate([quads.ravel(), tris.ravel()]).astype(np.int32)
    starts = np.concatenate([np.arange(len(quads)) * 4, len(quads) * 4 + np.arange(len(tris)) * 3]).astype(np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(a["verts"]))
    mesh.vertices.foreach_set("co", a["verts"].astype(np.float32).ravel())
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops)
    mesh.polygons.add(len(starts))
    mesh.polygons.foreach_set("loop_start", starts)
    for key, kind, field in (("blade", "FLOAT_VECTOR", "vector"), ("dry", "FLOAT", "value"), ("paint", "FLOAT_COLOR", "color"), ("gloss", "FLOAT", "value")):
        data = a["color" if key == "paint" else key]
        mesh.attributes.new(key, kind, "POINT").data.foreach_set(field, data.astype(np.float32).ravel())
    for m in materials:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", np.concatenate([a["quad_material"], a["tri_material"]]).astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(starts), bool))
    mesh.update(calc_edges=True)
    return mesh


def _grid_lines(low: float, high: float, cell: float, focus: float | None) -> np.ndarray:
    """Grid coordinates from ``low`` to ``high``: even, or spreading out with distance from ``focus``."""
    if focus is None:
        return np.linspace(low, high, int(math.ceil((high - low) / cell)) + 1)
    middle = min(max(focus, low), high)
    sides = []
    for end in (low, high):
        lines = [middle]
        while abs(lines[-1] - middle) < abs(end - middle) - 1e-6:
            gone = abs(lines[-1] - middle)
            lines.append(middle + math.copysign(min(gone + max(cell, 0.016 * gone), abs(end - middle)), end - middle))
        sides.append(lines)
    return np.array(sides[0][::-1] + sides[1][1:])


def _make_ground(name: str, area: dict, params: GrassParams, zones, seed: int, focus=None):
    """A ground mesh for ``area``, fine enough near ``focus`` to resolve paths and bumps."""
    import bpy
    center = [float(v) for v in area.get("center", (0.0, 0.0))]
    size = area.get("size", 10.0)
    sx, sy = (float(size), float(size)) if np.isscalar(size) else map(float, size)
    base = center[2] if len(center) > 2 else 0.0
    cell = 0.35 if not len(zones[0]) else float(np.clip(zones[2][:, 0].min() * 0.5, 0.08, 0.35))
    cell = max(cell, math.sqrt(sx * sy) / 420 if focus is None else 0.0)
    x = _grid_lines(center[0] - sx / 2, center[0] + sx / 2, cell, None if focus is None else focus[0])
    y = _grid_lines(center[1] - sy / 2, center[1] + sy / 2, cell, None if focus is None else focus[1])
    nx, ny = len(x), len(y)
    xy = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1).reshape(-1, 2)
    z = base + relief(xy, params.ground_relief, seed)
    if area.get("hollow"):
        z += hollow(xy, center if focus is None else focus, **area["hollow"], seed=seed)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(xy))
    mesh.vertices.foreach_set("co", np.column_stack([xy, z]).astype(np.float32).ravel())
    quads = geo.grid_quads(1, ny, nx).astype(np.int32)
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(len(quads), dtype=np.int32) * 4)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    mesh.update(calc_edges=True)
    return bpy.data.objects.new(name, mesh)


def _store_wear(ground, zones) -> None:
    mesh = ground.data
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    m = np.array(ground.matrix_world)
    world = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    attribute = mesh.attributes.get("wear") or mesh.attributes.new("wear", "FLOAT", "POINT")
    attribute.data.foreach_set("value", wear_at(world[:, :2], zones).astype(np.float32))


def _zone_object(name: str, zones):
    """Helper mesh that hands the zones to the node tree, one vertex per capsule."""
    import bpy
    start, end, shape, _ = zones
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(start))
    if len(start):
        flat = lambda v: np.column_stack([v, np.zeros(len(v))]).astype(np.float32).ravel()
        mesh.vertices.foreach_set("co", flat(start))
        mesh.attributes.new("end", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", flat(end))
        mesh.attributes.new("shape", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", shape.astype(np.float32).ravel())
    return bpy.data.objects.new(name, mesh)


def _clear_lens(zones, place: dict, params: GrassParams, viewpoint: Viewpoint | None):
    """Add a small clearing around a camera that stands inside the grass, as a photographer would tread one."""
    clearing = float(place.get("clearing", 0.45))
    if not place.get("view") or clearing <= 0 or viewpoint.above > 1.4 * _tallest(params):
        return zones
    start, end, shape, is_path = zones
    at = np.array([viewpoint.focus[:2]])
    return np.vstack([start, at]), np.vstack([end, at]), np.vstack([shape, [[clearing, 0.15, 1.0]]]), np.append(is_path, False)


def _viewpoint(place: dict):
    """World position that detail is measured from, or None when everything gets full detail."""
    import bpy
    view = place.get("view")
    if view:
        camera = bpy.context.scene.camera if view is True else bpy.data.objects.get(view)
        if camera is None or camera.type != "CAMERA":
            raise ValueError("view: no such camera. Create the camera first, for example with scene.look_at().")
        bpy.context.view_layer.update()
        return tuple(camera.matrix_world.translation)
    return tuple(map(float, place["focus"])) if place.get("focus") is not None else None


def ground_height(ground, x: float, y: float, fallback: float = 0.0) -> float:
    """Height of the ground under a point, or ``fallback`` beside the ground."""
    import bpy
    from mathutils import Vector
    inverse = ground.matrix_world.inverted()
    origin = inverse @ Vector((x, y, 1e5))
    direction = (inverse.to_3x3() @ Vector((0, 0, -1))).normalized()
    hit, location, _, _ = ground.evaluated_get(bpy.context.evaluated_depsgraph_get()).ray_cast(origin, direction)
    return (ground.matrix_world @ location).z if hit else fallback


def _tallest(params: GrassParams) -> float:
    return max(canopy_height(params), *(field.natural(one) for one in field.sown(params.plants)), 0.0)


def canopy_height(params: GrassParams) -> float:
    """Height of what covers the whole field: leaves, seed heads or a crop. Plants that stand here and there are left out."""
    crop = field.crop_of(params.crop)
    return max(params.height, params.stalk_height if params.stalks > 0 else 0.0, crop.height if crop else 0.0)


def _survey(place: dict, params: GrassParams, ground, bounds, z_low: float, z_high: float):
    """Decide which ground to sow at which level of detail.

    Returns (cells per level, viewpoint or None, facts for the report).
    """
    import bpy
    scene = bpy.context.scene
    x0, y0, x1, y1 = bounds
    view = place.get("view")
    limit = place.get("radius")
    if not view and place.get("focus") is None:
        whole = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], float)
        if limit:
            center = ((x0 + x1) / 2, (y0 + y1) / 2)
            whole = polar_cells(center, float(limit), 0.0, bounds)
        return {k: whole for k in (NEAR, NEAR_TO_MIDDLE, NEAR_TO_FAR)}, None, {"sown": "whole ground at full detail"}

    visible, zoom = None, 1.0
    if view:
        camera = scene.camera if view is True else bpy.data.objects[view]
        focus = _viewpoint(place)
        zoom = float(np.clip(camera.data.lens / 35.0, 0.5, 6.0))
        tall = _tallest(params)
        visible = _visible_test(camera, scene, z_low, z_high + tall, 1.0 + 2.5 * tall)
        limit = float(limit or 600.0)
        sown = f"what camera '{camera.name}' sees"
    else:
        point = _viewpoint(place)
        focus = (point[0], point[1], point[2] if len(point) > 2 else z_high + 1.6)
        corner = max(math.dist(focus[:2], c) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        limit = float(limit or corner)
        sown = "all around the focus"
    above = max(focus[2] - ground_height(ground, focus[0], focus[1], (z_low + z_high) / 2), 0.0)
    viewpoint = Viewpoint(focus, above, zoom, limit, params.detail_distance * zoom)
    breaks = viewpoint.breaks
    fade = lambda b: 0.22 * b
    near, middle, far, end = breaks
    spans = {
        NEAR: (0.0, near + fade(near)), MIDDLE: (near - fade(near), middle + fade(middle)), FAR: (middle - fade(middle), far + fade(far)),
        HORIZON: (far - fade(far), end), NEAR_TO_MIDDLE: (0.0, middle + fade(middle)), NEAR_TO_FAR: (0.0, far + fade(far)),
        PAST_NEAR: (near - fade(near), 1.22 * far),
    }
    cells = {}
    for level, (inner, outer) in spans.items():
        starts_past_limit = inner >= limit * 0.999 and inner > 0
        cells[level] = np.zeros((0, 4, 2)) if starts_past_limit or outer <= 0 else polar_cells(focus, min(outer, limit), inner, bounds, visible)
    facts = {"sown": sown, "detail_ends_at_m": [round(b, 1) for b in breaks]}
    return cells, viewpoint, facts


#: how much more than the leaves the seed stalks thin out and thicken with the stretches of a field
STALKS_FOLLOW = 1.8


def field_shift(seed: int) -> float:
    """Where in the endless pattern of stretches this field lies."""
    return 40.0 + (seed * 3.77) % 500.0


def field_of(params: GrassParams, seed: int):
    """(amount, size, shift) of the field's stretches for the shaders, or None for an even field."""
    amount = params.field_patches * (1.0 - 0.7 * params.mown)
    return (amount, params.field_patch_size, field_shift(seed)) if amount > 0 else None


def _sockets(params: GrassParams, place: dict, layer: dict, index: int, seed: int, viewpoint: Viewpoint | None) -> dict:
    """Socket values of one scatter node."""
    from .grass_nodes import FIELD_THINS, noise_threshold
    p = params
    focus = viewpoint.focus if viewpoint else (0.0, 0.0)
    bearing = lambda deg: (math.sin(math.radians(deg)), math.cos(math.radians(deg)), 0.0)
    shift = (seed * 7.13 + 0.37) % 1000.0
    share = _drift_share(layer["drift"])
    low, high = layer["scale"]
    end = layer["end"] if layer["end"] is not None else 1e6
    start = layer["start"] or 0.0
    last = viewpoint is not None and end >= viewpoint.limit * 0.999
    even = layer.get("even", False)                       # a crop stands evenly and is hardly touched by the stretches of the field
    stretches = 0.0 if layer["name"] == "thatch" else p.field_patches * (1.0 - 0.7 * p.mown) * (0.35 if even else 1.0)
    if layer["name"].startswith("stalks"):                # seed stalks follow the stretches most of all: a lush stretch is a haze of heads
        stretches *= STALKS_FOLLOW
    row = layer.get("row")
    rows = {} if row is None else {"Row Spacing": row["spacing"], "Row Heading": bearing(row["direction"]), "Row Scatter": 0.018, "Row Turn": row.get("turn", 0.0)}
    return {
        "Level": layer["level"], "Density": layer["density"] * (1 + p.clumpiness * layer["clumped"]) / share * (1.0 + FIELD_THINS * stretches),
        "Seed": (seed * 1009 + index * 101) % 2_000_000, "Focus": (focus[0], focus[1], 0.0),
        "Start": start, "Start Fade": 0.22 * start, "End": end, "End Fade": 1e-3 if last else 0.22 * end,
        "Clumping": p.clumpiness if layer["clumped"] else 0.0, "Clump Size": p.clump_size, "Clump Shift": shift,
        "Drift Threshold": -1.0 if share > 0.995 else noise_threshold(share), "Drift Size": layer["drift_size"], "Drift Shift": shift + 13.7 * (layer.get("drift_key", index) + 1),
        "Bare Threshold": -1.0 if p.bare <= 0 or layer["name"] == "thatch" else noise_threshold(1.0 - p.bare),
        "Footprint": layer["footprint"], "Width Min": low, "Width Max": high, "Height Min": low if p.mown < 0.5 else 0.94, "Height Max": high if p.mown < 0.5 else 1.06,
        "Height Patches": 0.0 if layer["name"] == "thatch" or even else 0.45 * p.clumpiness * (1.0 - 0.6 * p.mown),
        "Field": stretches, "Field Size": p.field_patch_size, "Field Shift": field_shift(seed),
        "Normal Align": p.normal_align, "Max Slope": math.radians(p.max_slope),
        "Lean Random": 0.05 if even else 0.10 if p.mown > 0 else 0.20,
        "Stripe Width": p.mow_stripe_width, "Stripe Heading": bearing(p.mow_direction), "Stripe Lean": p.mow_lean,
        "Dryness": p.dryness, "Use Map": bool(place.get("density_map")), "Map Name": place.get("density_map") or "", **rows,
    }


# ------------------------------------------------------------------------------------------ wind
# Plants closer than this many meters, for a 35 mm lens, are made real in wind so that they move without steps.
SMOOTH_WITHIN = 2.0
# Motion blur, when Blender's is switched on, is kept to plants closer than this, also for a 35 mm lens.
BLUR_WITHIN = 10.0


class Wind:
    """What the wind parameters mean for the models and the node tree of one field."""

    def __init__(self, params: GrassParams, layers: list[dict], seed: int, viewpoint: Viewpoint | None):
        p = params
        self.p = p
        self.steady, self.gust = p.wind_lean * grass_wind.LEAN_TO_BEND, p.gust_strength * grass_wind.LEAN_TO_BEND
        self.zoom = viewpoint.zoom if viewpoint else 0.0
        self.low = -0.10 * self.gust * (0.4 + p.wind_sway) - 0.02
        self.high = min(1.25 * self.steady * (1.0 + 0.3 * p.gust_turbulence) + 1.45 * self.gust * (1.0 + 0.6 * p.gust_turbulence) + 0.02, 1.7)
        self.rates = sorted({round(l["rate"], 2) for l in layers})
        table, start = grass_wind.response_table(self.rates, p.gust_length / p.gust_speed, p.gust_count, p.wind_sway, seed)
        self.table = table
        self.swings = {"samples": table.shape[1], "rows": len(grass_wind.TABLE_RATES), "start": start}

    def poses(self, layer: dict) -> np.ndarray:
        """Bends at which the models of a layer are made.

        The blades of a tuft bend each in their own way, which one map per pose cannot follow, so tufts get many
        poses; they are light. Seed heads and flowers move as one piece and make do with few.
        """
        weight = np.mean([m.triangle_count() for m in layer["models"]])
        step = 0.05 if weight < 1000 else 0.1 if weight < 2000 else 0.2
        if layer["name"] == "thatch":
            return np.array([0.0, 1.0])  # lies still
        return np.linspace(self.low, self.high, max(1, math.ceil((self.high - self.low) / step)) + 1)

    def turned(self, model: geo.MeshData, rng) -> dict:
        """Arrays of one model at rest, turned to a chance heading before it is posed along +X."""
        arrays = model.arrays()
        a = rng.uniform(0.0, 2.0 * np.pi)
        turn = np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        arrays["verts"], arrays["axis_points"] = arrays["verts"] @ turn, arrays["axis_points"] @ turn
        return arrays

    def sockets(self, layer: dict, table_object, drift_object) -> dict:
        p, bends = self.p, layer["bends"]
        a = math.radians(p.wind_direction)
        reach = SMOOTH_WITHIN * self.zoom if layer["level"] in (NEAR, NEAR_TO_MIDDLE, NEAR_TO_FAR) or layer["level"] >= GROUPS else 0.0
        return {
            "Wind Heading": (math.sin(a), math.cos(a), 0.0), "Gust Speed": p.gust_speed, "Gust Length": p.gust_length, "Turbulence": p.gust_turbulence,
            "Steady Bend": self.steady * layer["give"], "Gust Bend": self.gust * layer["give"], "Flutter": 0.16 * p.wind_sway,
            "Swings": table_object, "Swing Row": self.rates.index(round(layer["rate"], 2)) * self.swings["rows"], "Swing Rate": layer["rate"],
            "Shapes": len(layer["models"]), "Poses": len(bends), "Pose Low": float(bends[0]), "Pose Step": float(bends[1] - bends[0]),
            "Drifts": drift_object, "Drift Row": layer["drift_row"], "Smooth Within": reach,
            "Blur Within": BLUR_WITHIN * self.zoom if self.zoom else 1e6,
        }

    def drift_object(self, name: str, maps: np.ndarray):
        """Helper mesh with the motion of every pose (n, 4, 3), one vertex per pose."""
        import bpy
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(maps))
        for column, label in enumerate(("drift_x", "drift_y", "drift_z", "drift_o")):
            mesh.attributes.new(label, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", maps[:, column].astype(np.float32).ravel())
        return bpy.data.objects.new(name, mesh)

    def table_object(self, name: str):
        """Helper mesh that hands the response table to the node tree, one vertex per sample."""
        import bpy
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(self.table.size)
        mesh.attributes.new("swing", "FLOAT", "POINT").data.foreach_set("value", self.table.astype(np.float32).ravel())
        return bpy.data.objects.new(name, mesh)


def set_wind_time(grass, seconds: float) -> None:
    """Show another moment of the wind in a field that :func:`build` made. ``grass`` is its first object."""
    from . import grass_nodes
    modifier = grass.modifiers["geosky grass"]
    grass_nodes.set_input(modifier, grass_nodes.WIND_TIME, float(seconds))
    grass.update_tag()


def build(spec: dict, seed: int = 0, collection=None) -> dict:
    """Grow grass from ``spec`` (see the module docstring) and return the objects and a report."""
    import bpy
    from . import grass_materials, grass_nodes

    clock = time.perf_counter()
    params, place, notes = resolve(spec)
    name = place.get("name", "grass")
    link = (collection or bpy.context.scene.collection).objects.link
    zones = zone_table(place)
    objects = []

    # The ground.
    material_mode = place.get("ground_material", "auto")
    if place.get("on"):
        ground = bpy.data.objects.get(place["on"])
        if ground is None or ground.type != "MESH":
            raise ValueError(f"on: no mesh object named {place['on']!r} in the scene")
        dress = material_mode == "replace" or (material_mode == "auto" and not any(ground.data.materials))
    else:
        ground = _make_ground(f"{name}_ground", place.get("area") or {}, params, zones, seed, _viewpoint(place))
        link(ground)
        objects.append(ground)
        dress = material_mode != "keep"
    bpy.context.view_layer.update()
    evaluated = ground.evaluated_get(bpy.context.evaluated_depsgraph_get())
    corners = np.array([tuple(ground.matrix_world @ v) for v in map(_vector, evaluated.bound_box)])
    low, high = corners.min(axis=0), corners.max(axis=0)
    bounds = (low[0], low[1], high[0], high[1])

    # Where to sow, how fine, and what.
    cells, viewpoint, facts = _survey(place, params, ground, bounds, low[2], high[2])
    layers = [l for l in plan_layers(params, seed, viewpoint) if len(cells[l["level"]])]
    more, places = group_layers(params, seed, place.get("groups") or [])
    layers, cells = layers + more, {**cells, **places}
    for i, layer in enumerate(layers):
        # Far flowers share the drifts of the same species nearby.
        twin = next((k for k, l in enumerate(layers) if l["name"] == layer["name"].replace("far ", "flower ")), i)
        layer.setdefault("drift_key", twin)
    modeled = time.perf_counter()

    limit = int(place.get("max_plants", 900_000))
    expected = sum(l["density"] * cell_area(cells[l["level"]]) for l in layers)
    if expected > limit:
        cut = limit / expected
        for layer in layers:
            layer["density"] *= cut
        notes.append(f"Density lowered to {cut:.0%} to stay under max_plants={limit}. Use view, focus or radius to sow less ground at full density.")

    # Models, node tree and materials.
    p = params
    blade = grass_materials.blade_material(f"{name}_blade", p.hue_shift, p.dryness, p.lightness, p.color_variation, p.translucency, p.gloss, p.gust_sheen, p.natural_leaf_light,
                                           field=field_of(p, seed), grazing_sheen=p.grazing_sheen)
    paint = grass_materials.paint_material(f"{name}_plants", p.gust_sheen, p.natural_leaf_light, p.grazing_sheen)
    helper = _zone_object(f"{name}_zones", _clear_lens(zones, place, params, viewpoint))
    no_flowers = _zone_object(f"{name}_flower_zones", _clear_lens(zone_table(place, flowers=True), place, params, viewpoint))
    wind = Wind(p, layers, seed, viewpoint) if p.wind_lean > 0 or p.gust_strength > 0 else None
    swings = wind.table_object(f"{name}_swings") if wind else None
    group = grass_nodes.scatter_group(f"{name}_scatter", wind.swings if wind else None, rows=any(l.get("row") for l in layers))
    triangles, leaf_counts, owner = {}, {}, {}
    drifts: list[np.ndarray] = []
    for i, layer in enumerate(layers):
        library = bpy.data.collections.new(f"{name} {layer['name']}")
        layer["bends"], layer["drift_row"] = wind.poses(layer) if wind else np.zeros(1), sum(map(len, drifts))
        for k, model in enumerate(layer["models"]):
            arrays = wind.turned(model, np.random.default_rng([seed, i, k])) if wind else model.arrays()
            shapes = [grass_wind.bend_model(arrays, float(b)) for b in layer["bends"]]
            if wind:
                drifts.append(grass_wind.drift_between(shapes, float(layer["bends"][1] - layer["bends"][0])))
            for j, shape in enumerate(shapes):
                # Blender lists the members of a collection by name, which keeps the poses of a model in a row.
                label = f"{name}_{layer['name'].replace(' ', '_')}_{k:02d}" + (f"_{j:02d}" if wind else "")
                ob = bpy.data.objects.new(label, _to_mesh(label, {**arrays, "verts": shape}, (blade, paint)))
                library.objects.link(ob)
                triangles[ob.name], leaf_counts[ob.name], owner[ob.name] = model.triangle_count(), model.blades, layer["name"]
        layer["sockets"] = _sockets(p, place, layer, i, seed, viewpoint)
        flowering = layer.get("flowering", layer["name"].startswith(("flower ", "far ")) and layer["name"] != "far grass")
        layer["sockets"].update({"Ground": ground, "Zones": no_flowers if flowering else helper, "Variants": library})
    if wind:
        moves = wind.drift_object(f"{name}_drifts", np.concatenate(drifts))
        for layer in layers:
            layer["sockets"].update(wind.sockets(layer, swings, moves))
    tree = grass_nodes.grass_tree(name, group, layers, bool(wind), p.wind_play)

    used = {l["level"] for l in layers}
    quads = [cells[k] for k in sorted(used)] or [np.zeros((0, 4, 2))]
    flat = np.concatenate(quads)
    carrier = bpy.data.meshes.new(f"{name}_carrier")
    verts = np.column_stack([flat.reshape(-1, 2), np.full(len(flat) * 4, high[2] + 1.0)])
    carrier.from_pydata(verts.tolist(), [], np.arange(len(verts)).reshape(-1, 4).tolist())
    level = np.concatenate([np.full(len(cells[k]), k, np.int32) for k in sorted(used)]) if used else np.zeros(0, np.int32)
    carrier.attributes.new("level", "INT", "FACE").data.foreach_set("value", level)
    grass = bpy.data.objects.new(name, carrier)
    link(grass)
    objects.insert(0, grass)
    modifier = grass.modifiers.new("geosky grass", "NODES")
    modifier.node_group = tree
    if wind:
        set_wind_time(grass, p.wind_time)

    if dress:
        _store_wear(ground, zones)
        canopy = None
        if viewpoint:
            canopy = field_color(p, viewpoint.limit)
        wither = grass_materials.field_withers(p.dryness)
        stretches = [field_color(replace(p, dryness=float(np.clip(p.dryness + sign * wither, 0.0, 1.0))), viewpoint.limit) for sign in (1.0, -1.0)] if viewpoint else None
        soil = grass_materials.soil_material(f"{name}_soil", p.soil_color, p.thatch, 0.7 * (1 - p.dryness), canopy, *((viewpoint.focus[:2], viewpoint.limit) if viewpoint else ()),
                                             field=field_of(p, seed), canopy_range=stretches)
        ground.data.materials.clear()
        ground.data.materials.append(soil)
    asked = field.standing(place.get("stand"))
    placed = []
    if asked:
        standing, placed, said = field.stand(asked, p, seed, ground, (blade, paint), _tone(p), name, link)
        objects += standing
        notes += said
    linked = time.perf_counter()

    counts = _count_plants(grass)
    done = time.perf_counter()
    per_layer: dict[str, int] = {}
    for ref, n in counts.items():
        per_layer[owner.get(ref, ref)] = per_layer.get(owner.get(ref, ref), 0) + n
    sown_area = min(cell_area(cells[NEAR]) + cell_area(cells.get(MIDDLE, np.zeros((0, 4, 2)))) + cell_area(cells.get(FAR, np.zeros((0, 4, 2))))
                    + cell_area(cells.get(HORIZON, np.zeros((0, 4, 2)))), float((high[0] - low[0]) * (high[1] - low[1])))
    report = {
        "preset": spec.get("preset", "meadow"), "seed": seed, "ground": ground.name, **facts,
        "ground_size_m": [round(float(high[0] - low[0]), 2), round(float(high[1] - low[1]), 2)],
        "sown_area_m2": round(sown_area, 1),
        "instances": int(sum(counts.values())), "instances_per_layer": per_layer,
        "blades": int(sum(leaf_counts.get(k, 0) * n for k, n in counts.items())),
        "triangles_if_realized": int(sum(triangles.get(k, 0) * n for k, n in counts.items())),
        "triangles_stored": int(sum(triangles.values())), "models": len(triangles), **({"stand": placed} if placed else {}),
        **({"wind": {"time_s": p.wind_time, "poses_per_model": max(len(l["bends"]) for l in layers), "smooth_within_m": round(SMOOTH_WITHIN * wind.zoom, 1),
                     "note": "plants within smooth_within_m are real geometry and are not counted as instances"}} if wind else {}),
        "seconds": {"modeling": round(modeled - clock, 2), "blender_data": round(linked - modeled, 2), "scattering": round(done - linked, 2), "total": round(done - clock, 2)},
        "notes": notes,
    }
    return {"objects": objects, "report": report}


def field_color(params: GrassParams, limit: float = 600.0) -> np.ndarray:
    """Mean color of the field seen from the side, for the ground past the last blade, ``limit`` meters away.

    From far away stalks and flowers hide much of the green, so a meadow looks more olive than its leaves. The
    shares were fitted to renders of the presets with the sun in front, beside and behind.
    """
    p = params
    green = grass_colors.shift_green(0.5 * (grass_colors.FRESH + grass_colors.YELLOWISH), p.hue_shift, p.dryness, p.lightness) * 0.95
    dead = 0.92 * p.dryness ** 1.3
    green = green * (1.0 - dead) + grass_colors.STRAW * 0.60 * dead
    stalks = 0.6 * (1.0 - math.exp(-p.stalks / 40.0))
    heads = grass_colors.STRAW * (0.22 + 0.32 * p.dryness)
    heads = heads * (1.0 - p.rusty_heads) + geo.RUST * 0.62 * p.rusty_heads
    color = green * (1.0 - stalks) + heads * stalks
    mix = p.flower_mix or DEFAULT_FLOWERS
    total = sum(max(w, 0.0) for w in mix.values())
    for name, weight in mix.items() if total > 0 else ():
        cover = p.flower_density * max(weight, 0.0) / total * math.pi / 4.0 * (flora.SPECIES[name][3] * p.flower_scale) ** 2
        color = color + np.asarray(flora.SPECIES[name][2]) * min(2.0 * cover, 0.3)
    return field.tint(color, field.sown(p.plants), field.crop_of(p.crop), limit)


def _vector(corner):
    from mathutils import Vector
    return Vector(corner)


def _count_plants(obj) -> dict[str, int]:
    """Evaluate the scatter and count instances by model name."""
    import bpy
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    result = evaluated.evaluated_geometry()
    cloud = result.instances_pointcloud()
    if cloud is None or len(cloud.points) == 0:
        return {}
    index = np.empty(len(cloud.points), np.int32)
    cloud.attributes[".reference_index"].data.foreach_get("value", index)
    names = [getattr(r, "name", str(r)) for r in result.instance_references()]
    found = np.bincount(index, minlength=len(names))
    counts: dict[str, int] = {}
    for label, n in zip(names, found):
        counts[label] = counts.get(label, 0) + int(n)
    return counts
