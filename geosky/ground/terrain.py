"""Natural terrain: landforms, erosion, a mesh that reaches the horizon, materials and water.

``generate`` makes the land in pure numpy and returns a :class:`Terrain`, whose ``sampler``
gives the height and slope of the ground at any point. ``build`` does the same and puts the
mesh, its material and optional water into the current Blender scene.

Two conventions make placement simple. The land is centered on the origin, and heights are
shifted so that the ground at the stage center (the origin unless moved) is at z = 0, so a tree
or a person can stand at (0, 0, 0) on any terrain.

A river (``river_width`` above 0) follows the largest stream near the stage on hills and
mountains. The landform ``valley`` is made around its river, and :class:`History` steps through
the ages of one such valley. Look at it from above: a camera 100 to 200 m over the stage sees the
river wind up the valley toward the high peaks set by ``peaks``.

``world_radius`` bends any of this into a small world: the stage is the top of a ball of that radius, and the
land falls away from it on every side (:mod:`geosky.ground.terrain_ball`).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace

import numpy as np

from .. import cache, environments
from ..paramset import P, ParamSet
from . import geology
from . import terrain_ball as ball
from . import terrain_erosion as erosion
from . import terrain_layout as layouts
from . import terrain_river as rivers
from . import terrain_view as view
from .terrain_covers import layers as cover_layers
from .terrain_drawn import DRAWN, draw, wide_grids
from .terrain_mesh import Level, PointSampler, Sampler, grid_normals, mesh_arrays, plan_levels, weld_levels
from .terrain_noise import noise2
from .terrain_shape import (MESH_REACH, Grid, build_grids, cliff_layers, crag_mask, crag_relief, fractures, from_stage, ledge_height,
                            match_parent, peak_ledge, rim_rise, sample_axes, sample_points, smoothstep)
from .terrain_valley import ValleyRun, river_size

LANDFORMS = ("hills", "mountains", "valley", "dunes", "lake", "coast", "desert_plain", "sand_sea", "tundra")
COVERS = ("turf", "desert", "tundra")


@dataclass
class TerrainParams(ParamSet):
    # --------------------------------------------------------------- landform
    landform: str = P("hills", doc="Kind of land. hills: rounded high ground with valleys. mountains: the same with ridges and peaks (use a high ridge_sharpness). valley: a mountain valley cut by a main river, with side valleys; its history can be stepped through with age. dunes: wind-blown sand. lake: hills around a lake whose near shore lies to the north of the origin. coast: land to the south, open sea to the north. desert_plain: a stony plain below far mountains, cut by shallow dry washes. sand_sea: dunes that cross, with sharp crests and slip faces. tundra: low, even, frozen ground with a net of frost cracks and hummocks.", group="landform", choices=LANDFORMS)
    size: float = P(1600.0, 40.0, 8000.0, "Width in meters of the detailed square area around the origin. Land goes on outside it, more coarsely, to the horizon. Set it to about twice the distance over which you want to see fine shape.", "landform")
    relief: float = P(120.0, 0.0, 2500.0, "Height in meters from valley floor to hilltop. Together with feature_size this sets how steep the land is: relief divided by feature_size near 0.05 is gentle, 0.15 hilly, 0.4 alpine. For desert_plain the depth of the largest washes, 1 to 2.", "landform")
    feature_size: float = P(700.0, 10.0, 6000.0, "Distance in meters from one hill, ridge, dune or large dry wash to the next. Smaller gives busy, close ground; larger gives broad open shapes.", "landform")
    roughness: float = P(0.4, 0.0, 1.0, "Amount of small bumps and hollows on top of the main shapes. 0 is smooth like a golf course, 1 is broken ground. Lower it if the land looks lumpy.", "landform")
    ridge_sharpness: float = P(0.15, 0.0, 1.0, "0 gives rounded domes, 1 gives narrow ridges and peaks.", "landform")
    valley: float = P(0.6, 0.0, 1.0, "Depth of a broad winding valley that runs through the origin. Raise it to stand in open ground with high land on both sides; 0 leaves the hills where they fall.", "landform")
    view_direction: float = P(0.0, 0.0, 360.0, "Compass bearing in degrees of the main view. The valley runs this way, and the land is moved so that the origin is a good place to stand and look in this direction: even ground, open foreground, high land behind. Point the camera along it.", "landform")
    wind_direction: float = P(90.0, 0.0, 360.0, "Compass bearing the wind blows toward. The steep faces of dunes lie on that side, wind ripples lie across it, and cloud shadows drift that way.", "landform")
    shore_distance: float = P(25.0, 0.0, 2000.0, "For lake and coast: distance in meters from the origin north to the waterline. For valley: distance from the stage to the middle of the river, which passes on the left of someone looking up the valley; to see it, stand 100 m or more above the stage and aim 10 to 20 degrees to the left of view_direction.", "landform")
    peaks: float = P(0.0, 0.0, 1.5, "For valley: a group of high peaks that closes the view up the valley, 0 for none. 0.5 stands a little above the other mountains, 1 towers over them. The river comes around its foot.", "landform")
    peaks_distance: float = P(5500.0, 500.0, 12000.0, "Distance in meters from the stage to the high peaks, along view_direction. About three times feature_size looks natural. For desert_plain the distance to the foot of the nearest mountains, which horizon_relief makes.", "landform")
    layout: dict | None = P(None, doc="Land laid out by hand in place of land found by the seed: crests as lines or as the skyline the camera sees, lakes with islands, flats, and the edge somebody stands on. `geosky params layout` and `geosky params crests` list its keys. It takes the place of landform, relief, feature_size, valley and the stage; heights are kept as given. erosion, softness, talus_angle and crags work on it as on other land, size is the width of its finest part, and the land is kept in the cache.", group="landform")
    horizon_relief: float = P(0.0, 0.0, 2500.0, "Height in meters of extra distant hills a few kilometers out. Use 40 to 150 to close the view on flat ground, 0 for an open horizon.", "landform")
    horizon_distance: float | None = P(None, 200.0, 12000.0, "Meters from the stage to where the hills of horizon_relief stand at their full height; the land begins to rise at about a third of the way. Left empty they come 3.5 km behind the detailed area. 1000 to 1500 brings a low rise close behind a field: lower horizon_relief with it, to 20 or 40, or it becomes a mountain. 8000 leaves only a line in the haze. Not for desert_plain (peaks_distance) and tundra.", "landform")

    washes: float = P(0.5, 0.0, 1.0, "For desert_plain: width and number of the dry stream beds, floors of pale sand between low banks. 0 for none, 0.5 a few steps wide, 1 broad.", "landform")
    dune_crossing: float = P(0.5, 0.0, 1.0, "For sand_sea: 0 gives long ridges side by side, all across the wind. Toward 1 a second set crosses them, as winds that change with the seasons build, and where the two meet stand peaks with several arms.", "landform")
    polygons: float = P(0.6, 0.0, 1.0, "For tundra: strength of the net of frost cracks, which divides the ground into cells with a low wet middle inside a raised rim. Best seen from some height. 0 for none.", "landform")
    polygon_size: float = P(14.0, 3.0, 60.0, "For tundra: distance in meters across one cell of the net. 8 to 25 is common.", "landform")
    hummocks: float = P(0.6, 0.0, 1.5, "For tundra: height of the mounds of moss and earth a stride wide that cover the ground. 0.3 is a gentle swell underfoot, 1 stands knee high.", "landform")

    range_cell: float = P(0.0, 0.0, 60.0, "For desert_plain with horizon_relief: cell size in meters of the nearest mountains as a mesh of their own, eroded down to single gullies, with steps of hard rock and fans of gravel at the mouth of every valley. 9 for finals, 16 for drafts, 0 for the coarse ranges of the wide land. Takes half a minute to two minutes.", "landform")
    world_radius: float | None = P(None, 20.0, 5000.0, "Makes a small world: bends the land into a ball of this radius in meters, with the stage on top. Leave empty for level land. Seen from 1.6 m up, the skyline is the square root of 3.2 times the radius away: 28 m on a ball of 250 m, 57 m on one of 1000 m. Keep relief below a tenth of the radius, set horizon_relief to 0, and let plants grow square to the ground (normal_align 1 for grass).", "landform")

    # ---------------------------------------------------------------- erosion
    erosion: float = P(0.6, 0.0, 1.0, "How far rivers have cut into the land. 0 leaves smooth noise shapes, 0.5 gives clear valleys, 0.9 a dense net of gullies.", "erosion")
    softness: float = P(0.4, 0.0, 1.0, "How much soil creep has rounded the slopes. High gives smooth, wide hills with few gullies, low gives crisp spurs and gullies. Use 0.3 to 0.6 for hills, below 0.1 for mountains.", "erosion")
    talus_angle: float = P(40.0, 15.0, 70.0, "Steepest slope in degrees that stands without sliding. 33 for loose sand or scree, 40 for soil, 50 to 60 for solid rock faces.", "erosion")
    crags: float = P(0.5, 0.0, 1.0, "Broken rock on faces steeper than about rock_slope: buttresses, gullies and level bands. 0 leaves steep slopes smooth.", "erosion")
    geology: dict | None = P(None, doc="Rock with beds and joints, a name such as limestone or a dict of the keys that `geosky params geology` lists. Hard beds stand as cliffs, soft ones lie back as ledges, loose stone gathers below, and plants, brush and snow follow them; the color of the rock comes from the beds. For hills, mountains, lake and coast, and for land with a layout.", group="erosion")
    cliff_bands: bool = P(False, doc="Break the steep faces above a river into cliffs and ledges along tilted, folded beds of rock, and gather fans of loose blocks below the gullies. Toward the summits the beds fade into shattered rock. The height of the land changes with it, by tens of meters on a high face. Needs river_width and view_width.", group="erosion")
    snowfields: bool = P(False, doc="Lay the snow on the peaks at the head of a valley where wind and avalanches leave it: deep in gullies and basins and on ledges, in drifts that hang over behind the crests, and blown off the ribs between them. The rock there is worn smoother, so that only a few bands still cross the faces. Made for peaks of 1 to 2 km. Needs cliff_bands and snow_line; the wind blows along wind_direction.", group="erosion")
    rockfalls: list = P([], doc="Places on the sides of a valley where the rock has come down and lies in a fan of blocks below its scar. Four numbers in meters for each: how far to the right of the stage it is (to the left below 0) and how far ahead, as seen along view_direction, and its half width across the view and half length along it. [436, 1110, 96, 141] is a scar some 200 m wide. Needs cliff_bands.", group="erosion")
    split_rock: str = P("none", doc="The side of a valley, seen from the stage along view_direction, whose rock is split by slanting joints into large broken slabs, in place of even ledges. It begins some 200 m beside the stage and ends where the high peaks begin. Needs cliff_bands.", group="erosion", choices=("none", "left", "right", "both"))
    valley_fill: float = P(0.2, 0.0, 1.0, "Sediment laid on valley floors. Raise it for broad, level valley bottoms; 0 keeps them V-shaped.", "erosion")

    age: float = P(1.0, 0.0, 1.0, "For valley: how long the river has been at work. 0 is a smooth young upland with a shallow stream, 0.3 a gorge with fresh gullies, 1 a deep valley with sharp ridges and a wide floor. The same seed keeps every ridge and stream in place from age to age, so a series of ages shows the valley being cut.", "erosion")

    # ------------------------------------------------------------------ river
    river_width: float = P(0.0, 0.0, 400.0, "Width in meters of the main river's channel where it passes the stage, 0 for no river. It follows the largest stream the erosion has made and grows downstream as side streams join. 3 to 8 is a hill stream, 15 to 40 a mountain river, 100 a lowland river. For hills, mountains and valley.", "river")
    river_level: float = P(0.45, 0.0, 1.0, "How full the river is. 0.2 is low water with broad gravel bars, 0.5 an ordinary day, 0.8 high water that covers the bars, 1 the edge of a flood.", "river")
    river_meander: float = P(0.6, 0.0, 1.0, "How much the river swings from side to side of its valley floor. 0 runs down the middle, 1 swings as far as the floor allows. Bends need room: raise river_floor too.", "river")
    river_braiding: float = P(0.3, 0.0, 1.0, "How far the river is split into shallow side channels between gravel bars. 0 is one channel between grassy banks, 0.3 one main channel with a few side arms, 0.8 the wide gravel plain of a glacier river.", "river")
    river_floor: float = P(150.0, 0.0, 3000.0, "Width in meters of the level valley floor the river has laid out near the stage. It narrows upstream. 5 to 10 times river_width looks natural; more for a braided river.", "river")
    river_shift: float = P(0.0, -20.0, 20.0, "Moves the bends down the valley (negative) or up it (positive), counted in bends. Change it by a few hundredths from frame to frame and the river wanders over its floor as a real one does over centuries.", "river")
    gravel_bars: bool = P(False, doc="Lay the river out as long wide pools and narrow runs with uneven banks, and lead a side arm around islands of gravel where a bend leaves room; river_braiding sets how wide that arm is. Fresh gravel then lies on the islands and inside some of the bends, and elsewhere dark soil and plants come down to the water. Needs river_width.", group="river")
    lake_dam: float = P(0.0, 0.0, 300.0, "Height in meters of a natural dam (old glacier debris or a rockfall) across the river's valley, 0 for none. The valley behind it fills with a lake up to this depth, and the river runs out over the dam.", "river")
    lake_distance: float = P(800.0, -5000.0, 5000.0, "Distance in meters from the stage up the river to the dam. The lake lies beyond it.", "river")

    # ------------------------------------------------------------------ stage
    stage_x: float = P(0.0, -4000.0, 4000.0, "East position in meters of the stage, the spot where the main subject stands. The mesh is finest here and z = 0 is the ground at this point.", "stage")
    stage_y: float = P(0.0, -4000.0, 4000.0, "North position in meters of the stage.", "stage")
    stage_radius: float = P(0.0, 0.0, 500.0, "Radius in meters of an even area graded into the land at the stage, 0 for none. Use the crown radius of the tree or a little more.", "stage")
    stage_blend: float = P(20.0, 0.5, 500.0, "Width in meters over which the stage runs out into the natural land. Too small on a steep slope looks like a cut platform; use at least the stage radius.", "stage")
    stage_slope: float = P(0.0, 0.0, 30.0, "Tilt of the stage in degrees. 0 is level; 2 to 5 looks more natural.", "stage")
    stage_aspect: float = P(180.0, 0.0, 360.0, "Compass bearing the tilted stage faces, that is, its downhill direction.", "stage")

    # -------------------------------------------------------------------- rim
    rim: float = P(0.0, 0.0, 1000.0, "Height in meters by which the land climbs all around the stage, as the sides of a wide hollow. It closes the view behind a wood: in a level view between trunks the sky otherwise shows as a bright slit under the far crowns. 50 is enough where the trees are 50 m tall.", "rim")
    rim_start: float = P(170.0, 1.0, 20000.0, "Distance in meters from the stage at which it begins to climb. Leave the ground level as far as it is looked at closely.", "rim")
    rim_end: float = P(420.0, 2.0, 40000.0, "Distance in meters from the stage at which it has reached its height. The land stays up beyond.", "rim")

    # ------------------------------------------------------------------- mesh
    resolution: int = P(513, 129, 2049, "Grid points along each side of the detailed area. 257 for drafts, 513 for previews, 1025 for finals (about four times the time and memory of 513).", "mesh")
    fine_cell: float = P(0.15, 0.03, 50.0, "Cell size in meters of the finest mesh, around the stage. 0.1 to 0.2 for eye-level pictures; 1 or more is enough for views from the air.", "mesh")
    view_width: float = P(0.0, 0.0, 150.0, "0 lays the mesh out in squares around the stage, good for any camera. An angle in degrees fits it to one view instead: a camera that stands at the stage, high or low, and looks along view_direction with this field of view. Far slopes then get cells of 2 to 3 pixels, which a wide landscape needs. Give it 4 degrees more than the camera has, and set resolution to about two thirds of the picture's width in pixels.", "mesh")
    micro_relief: float = P(0.05, 0.0, 0.5, "Height in meters of small bumps about a stride wide. 0.02 is a mown lawn, 0.05 pasture, 0.15 tussocks and broken ground.", "mesh")

    # --------------------------------------------------------------- material
    cover: str = P("turf", doc="What lies on the ground. turf: grass, earth between it, heath and low bushes. desert: bare earth, gravel and stones, with real stones near the cameras. tundra: moss, lichen, sedge and dark peat where it is wet. Any landform takes any cover: hills with desert are bare desert hills.", group="material", choices=COVERS)
    dryness: float = P(0.45, 0.0, 1.0, "Color of the turf: 0 fresh green, 0.5 mixed green and straw, 1 straw-colored late summer grass.", "material")
    heath: float = P(0.5, 0.0, 1.0, "Strength of dark brown patches of low shrubs such as heather on well-drained ground. 0 for pasture.", "material")
    scrub: float = P(0.4, 0.0, 1.0, "Rushes and low bushes painted as dark clumps a few meters wide. They give open land its grain from about 100 m outward and fade out closer to the camera, where real plants belong; 0 for lawn and mown pasture.", "material")
    forest: float = P(0.0, 0.0, 1.0, "Conifer forest painted on slopes and valley sides below tree_line, as seen from half a kilometer and more: 0.3 for scattered stands, 0.7 for wooded slopes with clearings, 1 for closed forest. It leaves out rock, avalanche tracks and river gravel, and fades out closer to the camera, where real trees belong.", "material")
    tree_line: float = P(300.0, -2000.0, 3000.0, "Height in meters, measured from the stage, above which no forest grows. The upper edge is ragged by about a tenth of the relief.", "material")
    slope_belts: bool = P(False, doc="Paint the slopes above a river in belts: dense conifers up to about tree_line, open turf from there to the snow, and bare tracks where snow and rock come down. Takes the place of forest. Needs river_width.", group="material")
    floodplain: bool = P(False, doc="Paint the floor of a river valley as floods leave it: damp old channels, scrub, dry grass, and groups of conifers on the higher ground. Needs river_width.", group="material")
    near_trees: dict | None = P(None, doc="Stand single conifers with boughs in the nearest groves of a valley, where painted ones look flat, and let the painted ones take over farther out. It needs to know the camera, which stands at the stage and looks along view_direction: {\"height\": 190, \"pitch\": -2.2, \"lens\": 33} gives its height in meters, its tilt in degrees and its lens in mm, and \"pixels\" (2400) how wide the picture is. Only trees that this camera can see are made. Needs river_width, view_width, and slope_belts or floodplain.", group="material")
    bare_soil: float = P(0.2, 0.0, 1.0, "Share of the ground where bare earth shows between the plants. 0 for a closed sward, 1 for no turf at all.", "material")
    rock_slope: float = P(38.0, 5.0, 90.0, "Slope in degrees above which bedrock shows. Lower it for barren land, set 90 for no rock.", "material")
    scree: float = P(0.6, 0.0, 1.0, "Strength of loose stones below rock faces and in steep gullies.", "material")
    boulders: float = P(0.0, 0.0, 1.0, "Boulders one to three meters across, painted on open turf as seen from 60 m and more: 0.3 for a few, 1 for a block-strewn slope. Closer up, stand real ones on the ground with geosky.ground.rocks.", "material")
    sand: float = P(0.0, 0.0, 1.0, "Cover everything with sand: 1 for dunes and desert.", "material")
    beach: float = P(0.4, 0.0, 1.0, "For lake and coast: height of the sandy strip above the water, 0 for turf down to the water.", "material")
    shingle: float = P(0.2, 0.0, 1.0, "Share of pebbles on the beach: 0 for clean sand, 1 for a stony shore such as a mountain lake has.", "material")
    stones: float = P(0.5, 0.0, 1.0, "For the cover desert: share of the ground under loose stones, fewest in the washes. 0 is bare earth, 0.3 scattered, 0.7 a pavement with hardly a gap. Those large enough to be seen as stones are real ones.", "material")
    stone_size: float = P(0.22, 0.01, 2.0, "For the cover desert: longest side in meters of the largest loose stones, of which there are few. Most are gravel.", "material")
    varnish: float = P(0.35, 0.0, 1.0, "For the cover desert: how far old stones have gone dark, as the desert sun and dust do to them over thousands of years. 0 is fresh stone, 1 a nearly black plain.", "material")
    ripples: float = P(0.0, 0.0, 1.5, "Wind ripples on sand, about a hand apart, that fork and run together and leave the slip faces smooth: 1 is a fresh, wind-worked surface. 0 leaves only a faint, even pattern.", "material")
    lichen: float = P(0.5, 0.0, 1.0, "For the cover tundra: share of pale gray lichen on dry ground, that is on rims and the tops of hummocks.", "material")
    soil_color: list | None = P(None, doc="Color of bare earth as linear RGB. Leave it empty for the cover's own: brown loam under turf, gray-tan earth in the desert, dark peat in the tundra. Red desert [0.36, 0.15, 0.07].", group="material")
    stone_color: list | None = P(None, doc="Middle color of loose stones on the cover desert as linear RGB; single ones differ from it. Leave it empty for gray-brown.", group="material")
    rock_color: list | None = P(None, doc="Color of bedrock and scree as linear RGB. Leave it empty for gray rock, and for brown rock with the cover desert.", group="material")
    sand_color: list | None = P(None, doc="Color of dry sand as linear RGB. Leave it empty for yellow-brown [0.44, 0.31, 0.18]. White gypsum [0.72, 0.68, 0.60], red [0.45, 0.19, 0.08].", group="material")
    snow_line: float | None = P(None, -500.0, 3000.0, "Height in meters, measured from the stage, above which snow lies on all but the steepest slopes. Leave empty for no snow.", "material")
    surface_grain: float = P(0.6, 0.0, 1.5, "Strength of the fine surface texture in the shader. Lower it if the ground looks harsh in low sun.", "material")

    # ------------------------------------------------------------------ water
    water_level: float | None = P(None, -500.0, 500.0, "Height in meters of a water surface, measured from the ground at the stage. Lake and coast set their own water; give a value here to flood the low ground of any other landform.", "water")
    waves: float = P(0.4, 0.0, 1.5, "Roughness of the water. 0.1 is a calm pond that mirrors the hills, 0.5 a breezy lake, 1 a choppy sea.", "water")
    water_clarity: float = P(1.2, 0.1, 10.0, "Depth in meters at which the bottom fades from view. 0.3 is murky, 4 is a clear mountain lake.", "water")

    water_silt: float = P(0.0, 0.0, 1.0, "Rock flour in the water. 0 is clear, 0.4 the pale gray-green of a mountain river in summer, 1 milky glacier water.", "water")
    white_water: float = P(0.6, 0.0, 1.0, "How readily a river breaks into white water where its bed is steep. 0 for none.", "water")

    # -------------------------------------------------------------------- air
    visibility: float | None = P(45.0, 1.0, 300.0, "Distance in kilometers at which hills fade fully into the sky. 15 is hazy, 45 a normal clear day, 120 crisp mountain air. Leave empty for no haze. Set the sky before building, since the haze takes its color from it.", "air")
    mist: float = P(0.0, 0.0, 1.0, "Thin mist lying on the floor of a river valley, thickest over the water and gone about 60 m above it. 0.3 softens the far bends of the river, 1 hides them. Needs a river and visibility.", "air")
    drifting_mist: bool = P(False, doc="Break mist into patches that stretch along wind_direction and climb the lower slopes, in place of one even layer. Needs mist.", group="air")
    clear_slopes: bool = P(False, doc="Keep mist on the valley floor and off the nearest slopes, and take a part of the haze out of the first kilometer (near_haze sets how much), so that near slopes keep their contrast. Needs visibility.", group="air")
    near_haze: float = P(0.65, 0.0, 1.0, "With clear_slopes: the share of the haze that is left in the first half kilometer; it is whole again from 2.5 km. 1 takes only the mist off the near slopes and leaves the haze as it is, 0 makes near rock stand out hard.", "air")
    cloud_shadows: float = P(0.0, 0.0, 1.0, "Share of the land in the soft shadow of clouds that are themselves not seen. 0.2 to 0.3 gives a wide view depth and scale, 0.7 is a mostly cloudy day.", "air")
    cloud_shift: float = P(0.0, -100000.0, 100000.0, "How far the cloud shadows have drifted, in meters along the wind. Pick a value that leaves the subject in the sun; in a sequence add 20 to 40 m per frame.", "air")


PRESETS: dict[str, dict] = {
    "flat": {
        "description": "Nearly level grassland with gentle undulation and low hills on the horizon. The default stage for a single tree.",
        "environments": ["meadow", "forest", "wetland", "city"],
        "landform": "hills", "size": 400.0, "relief": 2.5, "feature_size": 160.0, "roughness": 0.35,
        "ridge_sharpness": 0.0, "valley": 0.0, "erosion": 0.0, "softness": 0.5, "valley_fill": 0.0,
        "horizon_relief": 70.0, "stage_radius": 6.0, "stage_blend": 25.0, "dryness": 0.4, "heath": 0.0, "scrub": 0.0,
        "bare_soil": 0.15, "micro_relief": 0.04,
    },
    "meadow": {
        "description": "Soft rolling pasture with shallow dips, green in the hollows.",
        "environments": ["meadow", "forest"],
        "landform": "hills", "size": 600.0, "relief": 16.0, "feature_size": 230.0, "roughness": 0.3,
        "ridge_sharpness": 0.0, "valley": 0.4, "erosion": 0.45, "softness": 0.8, "valley_fill": 0.3,
        "horizon_relief": 120.0, "dryness": 0.4, "heath": 0.0, "scrub": 0.2, "bare_soil": 0.12, "micro_relief": 0.05,
    },
    "hills": {
        "description": "Open upland: rounded hills with drainage cut into their sides and a broad valley to stand in.",
        "environments": ["mountain", "meadow"],
        "landform": "hills", "size": 1600.0, "relief": 165.0, "feature_size": 620.0, "roughness": 0.45,
        "ridge_sharpness": 0.25, "valley": 0.5, "erosion": 0.7, "softness": 0.3, "valley_fill": 0.25,
        "dryness": 0.5, "heath": 0.6, "bare_soil": 0.18, "rock_slope": 40.0, "scree": 0.4, "micro_relief": 0.08,
    },
    "mountains": {
        "description": "Alpine ridges and peaks with eroded gullies, rock faces, scree and snow on the heights.",
        "environments": ["mountain"],
        "landform": "mountains", "size": 4000.0, "relief": 1300.0, "feature_size": 2500.0, "roughness": 0.6,
        "ridge_sharpness": 0.65, "valley": 0.8, "erosion": 0.8, "softness": 0.05, "valley_fill": 0.3, "crags": 1.0,
        "talus_angle": 52.0, "dryness": 0.45, "heath": 0.5, "scrub": 0.5, "bare_soil": 0.25,
        "rock_slope": 36.0, "scree": 0.8, "snow_line": 500.0, "micro_relief": 0.10, "visibility": 60.0,
    },
    "layered_mountains": {
        "description": "Mountains of bedded limestone: the same tilted beds run through every wall as cliffs and ledges, with brush where soil lies and scree below.",
        "environments": ["mountain"],
        "landform": "mountains", "size": 4000.0, "relief": 1300.0, "feature_size": 2500.0, "roughness": 0.5,
        "ridge_sharpness": 0.6, "valley": 0.8, "erosion": 0.8, "softness": 0.06, "valley_fill": 0.3, "crags": 0.5,
        "talus_angle": 52.0, "geology": {"preset": "limestone", "soil_slope": 44.0}, "dryness": 0.45, "heath": 0.8, "scrub": 0.9, "bare_soil": 0.2,
        "rock_slope": 42.0, "scree": 0.8, "snow_line": 700.0, "micro_relief": 0.08, "visibility": 120.0,
    },
    "river_valley": {
        "description": "A mountain valley cut by a river, seen from a shoulder of its side: high peaks at its head, side gullies and scree, forest below, and a river winding between gravel bars. Step age from 0 to 1 to see it being cut.",
        "environments": ["mountain", "forest"],
        "landform": "valley", "size": 8000.0, "relief": 1800.0, "feature_size": 1700.0, "roughness": 0.5,
        "ridge_sharpness": 0.5, "erosion": 0.8, "softness": 0.35, "crags": 0.8, "talus_angle": 40.0,
        "shore_distance": 700.0, "peaks": 0.5, "peaks_distance": 5500.0,
        "river_width": 34.0, "river_floor": 420.0, "river_meander": 0.7, "river_braiding": 0.35,
        "dryness": 0.5, "heath": 0.35, "scrub": 0.3, "forest": 0.6, "tree_line": 200.0, "boulders": 0.4, "bare_soil": 0.18,
        "rock_slope": 45.0, "scree": 0.8, "snow_line": 900.0, "micro_relief": 0.10,
        "waves": 0.35, "water_silt": 0.3, "water_clarity": 0.8, "visibility": 120.0, "mist": 0.2,
    },
    "dunes": {
        "description": "Wind-blown sand dunes with long windward slopes, sharp crests and steep lee faces.",
        "environments": ["desert", "coast"],
        "landform": "dunes", "size": 800.0, "relief": 24.0, "feature_size": 170.0, "roughness": 0.0,
        "ridge_sharpness": 0.0, "valley": 0.0, "erosion": 0.0, "valley_fill": 0.0, "talus_angle": 33.0,
        "sand": 1.0, "rock_slope": 90.0, "scree": 0.0, "heath": 0.0, "micro_relief": 0.0, "visibility": 25.0,
    },
    "stony_desert": {
        "description": "A stony desert plain below far mountains: gravel and stones on pale earth, cut by shallow dry washes with sandy floors. The land of saguaros.",
        "environments": ["desert"],
        "landform": "desert_plain", "size": 500.0, "relief": 1.3, "feature_size": 95.0, "roughness": 0.6,
        "horizon_relief": 900.0, "peaks_distance": 4500.0, "erosion": 0.7, "talus_angle": 48.0, "crags": 0.0, "washes": 0.5,
        "cover": "desert", "stones": 0.5, "stone_size": 0.22, "varnish": 0.35, "heath": 0.0, "scrub": 0.6, "rock_slope": 24.0, "scree": 0.5,
        "rock_color": [0.150, 0.092, 0.062], "micro_relief": 0.0, "surface_grain": 0.8, "visibility": 110.0,
    },
    "desert_range": {
        "description": "The stony desert plain before a real desert range: ridges that branch into spurs, a gully every hundred meters, steps of hard rock, and fans of gravel at the foot.",
        "environments": ["desert", "mountain"],
        "landform": "desert_plain", "size": 500.0, "relief": 1.3, "feature_size": 95.0, "roughness": 0.6,
        "horizon_relief": 850.0, "peaks_distance": 4500.0, "erosion": 0.7, "talus_angle": 50.0, "crags": 0.0, "washes": 0.5, "range_cell": 9.0,
        "cover": "desert", "stones": 0.5, "stone_size": 0.22, "varnish": 0.35, "heath": 0.0, "scrub": 0.6, "rock_slope": 24.0, "scree": 0.5,
        "rock_color": [0.150, 0.092, 0.062], "micro_relief": 0.0, "surface_grain": 0.8, "visibility": 110.0,
    },
    "sand_sea": {
        "description": "A sea of sand: dunes that cross and run together, with sharp winding crests, smooth slip faces at the angle of rest, and wind ripples.",
        "environments": ["desert"],
        "landform": "sand_sea", "size": 700.0, "relief": 24.0, "feature_size": 190.0, "roughness": 0.5, "dune_crossing": 0.6,
        "talus_angle": 33.0, "erosion": 0.0, "crags": 0.0, "sand": 1.0, "ripples": 1.0, "rock_slope": 90.0, "scree": 0.0, "heath": 0.0, "scrub": 0.0,
        "bare_soil": 0.0, "micro_relief": 0.0, "visibility": 35.0,
    },
    "tundra": {
        "description": "Low, wet, treeless land over frozen ground: a net of frost cracks with raised rims, hummocks of moss, pale lichen where it is dry and dark peat where it is wet.",
        "environments": ["tundra"],
        "landform": "tundra", "size": 500.0, "relief": 2.2, "feature_size": 190.0, "roughness": 0.4, "horizon_relief": 160.0,
        "polygons": 0.8, "polygon_size": 14.0, "hummocks": 0.5, "erosion": 0.0, "crags": 0.0,
        "cover": "tundra", "lichen": 0.5, "dryness": 0.45, "heath": 0.65, "scrub": 0.0, "rock_slope": 60.0, "scree": 0.0,
        "micro_relief": 0.0, "visibility": 60.0,
    },
    "lakeside": {
        "description": "The shore of a hill lake: water to the north, hills on the far side.",
        "environments": ["forest", "mountain"],
        "landform": "lake", "size": 1600.0, "relief": 170.0, "feature_size": 700.0, "roughness": 0.4,
        "ridge_sharpness": 0.25, "valley": 0.0, "erosion": 0.65, "softness": 0.35, "valley_fill": 0.1,
        "shore_distance": 25.0, "dryness": 0.4, "heath": 0.45, "beach": 0.15, "shingle": 0.9, "waves": 0.25,
        "micro_relief": 0.06,
    },
    "coast": {
        "description": "Low grassy shore with a sandy beach and open sea to the north.",
        "environments": ["coast"],
        "landform": "coast", "size": 1200.0, "relief": 45.0, "feature_size": 600.0, "roughness": 0.4,
        "ridge_sharpness": 0.1, "valley": 0.0, "erosion": 0.55, "softness": 0.45, "valley_fill": 0.0,
        "shore_distance": 45.0, "dryness": 0.55, "heath": 0.3, "beach": 1.0, "shingle": 0.15, "waves": 0.6,
        "micro_relief": 0.06,
    },
}


@dataclass
class Terrain:
    """Finished land: its mesh, the sampler, and facts about it.

    ``surface`` holds the mesh as flat arrays: ``points``, ``sizes`` and ``corners`` of the faces,
    ``layers`` with one value per point for the shader, and ``water``, the height of the water
    at each point (minus infinity where there is none), or None. Land made for one view also has its ``fan``, the lie of the
    points around the stage. On a ball, ``flat`` holds the points as they were before
    the land was bent, and the water heights go with those.
    """

    params: TerrainParams
    surface: dict
    sampler: Sampler
    water_level: float | None
    river: rivers.River | None = None
    report: dict = field(default_factory=dict)
    range: dict = field(default_factory=dict)      # the mesh of the nearest desert mountains, see terrain_range
    shore: dict = field(default_factory=dict)      # shore of water laid into the land, see terrain_material.ground_material


def resolve(spec: dict) -> TerrainParams:
    """Parameters from a spec: a preset name plus overrides."""
    values = {k: v for k, v in spec.items() if k != "preset"}
    name = spec.get("preset", "flat")
    if name not in PRESETS:
        raise ValueError(f"Unknown terrain preset {name!r}. Known: {sorted(PRESETS)}")
    merged = environments.values(PRESETS[name])
    merged.update(values)
    if isinstance(merged.get("geology"), str):
        merged["geology"] = {"preset": merged["geology"]}
    p = TerrainParams.from_dict(merged)
    if p.geology is not None:
        geology.resolve(p.geology)                    # a wrong name or key stops here
    if any(len(place) != 4 for place in p.rockfalls):
        raise ValueError(f"Each place in rockfalls needs four numbers, got {p.rockfalls}")
    if p.near_trees is not None and (missing := {"height", "pitch", "lens"} - set(p.near_trees)):
        raise ValueError(f"near_trees needs the camera's {sorted(missing)}")
    if p.layout is not None:
        layouts.resolve(p.layout)                     # a wrong key stops here
        if p.world_radius is not None:
            raise ValueError("terrain.layout does not go with world_radius")
    return p


# ------------------------------------------------------------------------------ generation

#: What may differ between two pictures of one valley without the valley being worked out again.
PER_PICTURE = ("age", "tree_line", "cloud_shift")
_kept_history: dict = {}


def history_of(p: TerrainParams, seed: int = 0, until: float | None = None) -> "History":
    """The history a valley at ``p.age`` is taken from, kept for the next picture of the same valley.

    ``until`` is the greatest age that will be asked for. A sequence gives it, so that the erosion
    runs once and every picture measures its heights from the same zero."""
    from dataclasses import fields
    end = max(float(until) if until is not None else p.age, p.age)
    key = repr([(f.name, getattr(p, f.name)) for f in fields(p) if f.name not in PER_PICTURE] + [seed, end])
    if key not in _kept_history:
        _kept_history.clear()
        _kept_history[key] = History(p, seed, until=end)
    history = _kept_history[key]
    history.params = p
    return history


def generate(p: TerrainParams, seed: int = 0, until: float | None = None) -> Terrain:
    """Make the land in numpy. Needs no Blender. ``until`` is for the pictures of a sequence: see :func:`history_of`."""
    if p.layout is not None:
        return _laid_out(p, seed)
    if p.landform == "valley":
        return history_of(p, seed, until).terrain(p.age)
    start = time.perf_counter()
    grids = wide_grids(p, seed) if p.landform in DRAWN else build_grids(p, seed)
    if p.valley_fill > 0.0 and p.erosion > 0.0 and p.landform in ("hills", "mountains"):
        _fill_valley_floors(grids, p)
    if p.landform in ("hills", "mountains"):
        settle_relief(grids, p)
    for grid in grids:
        _flow_layer(grid, p)
    water = 0.0 if p.landform in ("lake", "coast") else None

    ground = float(_height_from(grids, np.array([p.stage_x]), np.array([p.stage_y]))[0, 0])
    for grid in grids:
        grid.z = grid.z - ground
    if water is not None:
        water -= ground
    elif p.water_level is not None:
        water = p.water_level
    beds = _beds_of(p, seed)
    if beds is not None:
        rng = np.random.default_rng([seed & 0xFFFFFFFF, 61])
        for n, grid in enumerate(grids):
            geology.cut(beds, grid, 0.0, rng, sea=water)
            if n:
                match_parent(grid, grids[n - 1])
                geology.steepness(grid)
            _flow_layer(grid, p)
    river = None
    if p.river_width > 0.0 and p.landform in ("hills", "mountains"):
        river = _find_river(grids, p, seed)
        ground = _with_river(river, *(np.array([v]) for v in (p.stage_x, p.stage_y, 0.0)), {})[0][0]
        for grid in grids:
            grid.z = grid.z - ground
        river.raise_by(-ground)
    carved = None
    if p.range_cell > 0.0 and p.horizon_relief > 0.0 and p.landform == "desert_plain" and p.world_radius is None:
        from . import terrain_range
        carved = terrain_range.carve(grids, p, seed)
    land = _finish(grids, p, seed, river, water)
    if carved is not None:
        datum = float(draw(np.array([p.stage_x]), np.array([p.stage_y]), 0.01, p, seed)[0][0])
        land.range = terrain_range.surface(carved, p, seed, datum)
        land.report["range"] = {"cell_m": round(carved["grid"].cell, 1), "points": len(land.range.get("points", ())), "top_m": round(float(carved["grid"].z.max()))}
    land.report["seconds"]["landform_and_erosion"] = round(time.perf_counter() - start - land.report["seconds"]["mesh"], 2)
    return land


def _beds_of(p: TerrainParams, seed: int) -> geology.Beds | None:
    """The beds of rock of this land, or None when it has none."""
    if not geology.applies(p):
        return None
    return geology.Beds(geology.resolve(p.geology), seed)


def _rock_cover(beds: geology.Beds, grids, x, y, z, layers: dict, cell) -> dict:
    """What the beds say of the ground at each point of the mesh."""
    rock, fallen = (view.sample_nested(grids, x, y, k) for k in ("rock", "fallen"))
    return geology.cover(beds, x, y, z, 90.0 * layers["slope"], np.clip(rock, 0.0, 1.0), fallen, layers["hollow"], cell)


#: Parameters that do not change the shape of a layout's land, by group or by name.
NOT_SHAPE = {"air", "dryness", "heath", "scrub", "forest", "tree_line", "bare_soil", "scree", "boulders", "sand", "beach", "shingle", "soil_color", "stone_color",
             "rock_color", "sand_color", "snow_line", "surface_grain", "waves", "water_clarity", "water_silt", "white_water"}


def land_code() -> bytes:
    """The code that decides the shape of land. What is kept of the land, or lies on it like mist, goes by it, so that a new version of it is not met by old files."""
    here, found = os.path.dirname(os.path.abspath(__file__)), b""
    for name in ("terrain_layout", "terrain_erosion", "terrain_noise", "terrain_shape", "terrain_view", "terrain_mesh", "terrain_covers", "geology"):
        with open(os.path.join(here, f"{name}.py"), "rb") as f:
            found += f.read().replace(b"\r\n", b"\n")
    return found


def _layout_file(p: TerrainParams, seed: int) -> str:
    """The file in which the land of a layout is kept. Its name is a hash of all that the shape depends on, with the code that makes it."""
    import hashlib
    import json
    from dataclasses import fields

    asked = {f.name: getattr(p, f.name) for f in fields(p) if f.name not in NOT_SHAPE and f.metadata.get("group") not in NOT_SHAPE}
    mark = hashlib.sha1(json.dumps([seed, asked], sort_keys=True, default=float).encode())
    mark.update(land_code())
    return os.path.join(cache.folder("land"), f"land_{mark.hexdigest()[:14]}.npz")


def _laid_out(p: TerrainParams, seed: int) -> Terrain:
    """The land of ``p.layout``, from the cache or worked out and kept there. Either way it is read back, so both are the same."""
    path, start = _layout_file(p, seed), time.perf_counter()
    plan = layouts.resolve(p.layout)
    tops = [q[2] for line in layouts.lines(plan) for q in line] or [plan.floor + 50.0]
    own = replace(p, landform="hills" if p.landform == "hills" else "mountains", stage_radius=0.0, river_width=0.0, cliff_bands=False, horizon_relief=0.0,
                  relief=float(np.clip(max(tops) - plan.floor, 1.0, 2500.0)), feature_size=float(np.clip(1100.0 * layouts.scale_of(plan), 10.0, 6000.0)))
    kept = cache.load(path)
    if kept is None:
        cache.before_work("the land of this layout")
        grids = layouts.grids(own, plan, seed, _beds_of(own, seed))
        for grid in grids:
            _flow_layer(grid, own)
        made = _finish(grids, own, seed, None, p.water_level, crag_height=lambda x, y: view.sample_nested(grids, x, y))
        arrays, facts = _packed(made)
        cache.save(path, arrays, {**facts, "report": {k: v for k, v in made.report.items() if k != "seconds"}})
        kept = cache.load(path)
    surface, sampler = _unpacked(*kept, own)
    report = {**kept[1]["report"], "laid_out": {"crests": len(plan.crests), "lakes": len(plan.lakes), "islands": len(plan.islands)},
              "cache_file": path, "seconds": {"mesh": 0.0, "landform_and_erosion": round(time.perf_counter() - start, 2)}}
    return Terrain(own, surface, sampler, p.water_level, None, report)


def _packed(land: Terrain) -> tuple[dict, dict]:
    """Finished land as plain arrays: heights and layers of its mesh."""
    def small(name, values):
        return values.astype(np.float32 if name in ("rest", "level") else np.float16)

    if "fan" in land.surface:
        count = land.surface["fan"].x.size
        z = land.surface["points"][:count, 2]
        return {"z": z, **{f"layer_{k}": small(k, v[:count]) for k, v in land.surface["layers"].items()}}, {"levels": 0}
    arrays, places = {}, []
    for n, level in enumerate(land.sampler.levels):
        arrays[f"z{n}"] = level.grid.z
        arrays.update({f"layer{n}_{k}": small(k, v) for k, v in level.grid.layers.items()})
        places.append([level.grid.x0, level.grid.y0, level.grid.cell, level.hole])
    return arrays, {"levels": len(places), "places": places}


def _unpacked(arrays: dict, facts: dict, p: TerrainParams) -> tuple[dict, Sampler]:
    if not facts["levels"]:
        fan = _fan_of(p)
        z = arrays["z"].reshape(fan.x.shape)
        layers = {k[6:]: v.reshape(fan.x.shape).astype(np.float32) for k, v in arrays.items() if k.startswith("layer_")}
        surface = {**view.fan_arrays(fan, z), "fan": fan, "layers": {k: np.append(v.ravel(), v[0].mean()).astype(np.float32) for k, v in layers.items()}}
        surface["water"] = _join_water(None, p.water_level, len(surface["points"]))
        return surface, PointSampler(lambda x, y: (view.read_fan(fan, z, x, y), None), p.water_level)
    levels = []
    for n, (x0, y0, cell, hole) in enumerate(facts["places"]):
        name = f"layer{n}_"
        grid = Grid(x0, y0, cell, arrays[f"z{n}"], {k[len(name):]: v.astype(np.float32) for k, v in arrays.items() if k.startswith(name)})
        levels.append(Level(grid, tuple(hole) if isinstance(hole, list) else hole))
    return _ring_arrays(levels, p.water_level), Sampler(levels, p.water_level)


def _finish(grids: list[Grid], p: TerrainParams, seed: int, river: rivers.River | None, water: float | None,
            crag_height=None, memo: dict | None = None) -> Terrain:
    """From eroded grids to a mesh with its layers and a sampler.

    ``crag_height`` gives the height that decides where rock bands run; with it, crags are added on the
    mesh and not on the grids. ``memo`` keeps what does not change between the ages of one valley.
    """
    start = time.perf_counter()
    if p.view_width > 0.0:
        surface, sampler, water = _fan_surface(grids, p, seed, river, water, crag_height, {} if memo is None else memo)
    else:
        surface, sampler, water = _ring_surface(grids, p, seed, river, water, crag_height)
    report = _facts(p, _near_land(p, sampler) if p.landform in DRAWN else grids[-1], sampler, water)
    if river is not None:
        report["river"] = river.facts()
    if p.world_radius is not None:
        stage = (p.stage_x, p.stage_y)
        surface, sampler = ball.wrap(surface, stage, p.world_radius), ball.BallSampler(sampler, stage, p.world_radius)
        report["world_radius_m"] = p.world_radius
        report["skyline_m"] = round(float(np.sqrt(3.2 * p.world_radius)), 1)
    report["seconds"] = {"mesh": round(time.perf_counter() - start, 2)}
    return Terrain(p, surface, sampler, water, river, report)


class History:
    """One valley at every age, for sequences.

    The erosion model runs once, from the young upland to ``until``; :meth:`terrain` and
    :meth:`build` then give the land at any age in between. All ages share one zero height, the
    ground at the stage at the end of the run, so a camera can stay where it is::

        valley = terrain.History({"preset": "river_valley", "view_width": 60}, seed=5)
        for age in (0.0, 0.5, 1.0):
            valley.build(age)

    The heights are those seen by someone who stands at the stage the whole time: the ground there
    stays near z = 0 while the river sinks away below and the mountains rise around. Give ``sink``
    to set by how many meters the river sinks instead (0 keeps it at one height). ``cache`` is a
    folder where the run is kept, so that the same valley is not worked out twice.
    """

    def __init__(self, spec, seed: int = 0, sink: float | None = None, until: float = 1.0,
                 cache: str | None = None):
        self.params = spec if isinstance(spec, TerrainParams) else resolve(spec)
        if self.params.landform != "valley":
            raise ValueError("Only the landform 'valley' has a history")
        start = time.perf_counter()
        self.seed, self.sink, self.until, self.memo = seed, sink, until, {}
        self.run = ValleyRun(self.params, seed, until=until, cache=cache)
        self._last, _, _ = self.run.land(until)
        self._datum = self._ground_at_stage()
        self.seconds = time.perf_counter() - start

    def _ground_at_stage(self) -> np.ndarray:
        """Coefficients of a smooth curve through the height of the stage at every kept age."""
        p = self.params
        x, y = np.array([p.stage_x]), np.array([p.stage_y])
        ages = np.array([s.age for s in self.run.stages])
        fine = self.run.grids[1]
        heights = [sample_points(Grid(fine.x0, fine.y0, fine.cell, erosion.blur(s.heights[1], 40.0 / fine.cell)), x, y)[0]
                   for s in self.run.stages]
        return np.polyfit(ages, heights, min(4, len(ages) - 1))

    def river(self, age: float) -> rivers.River | None:
        """The river at ``age``, without the land around it."""
        return self._river(age)

    def _river(self, age: float) -> rivers.River | None:
        if self.params.river_width <= 0.0:
            return None
        stage = self.run.stage(age)
        shift = self.params.river_shift - 0.35 * age
        return rivers.River(self.run.course, stage.level - self._zero(age), stage.floor, self.params, self.seed, shift,
                            size=river_size(age))

    def _zero(self, age: float) -> float:
        if self.sink is None:
            return float(np.polyval(self._datum, age))
        return float(np.polyval(self._datum, self.until)) - self.sink * (1.0 - age / self.until)

    def even_ages(self, count: int) -> list[float]:
        """``count`` ages from 0 to the end between which the view from the stage changes by equal amounts.

        Young land changes fast and old land slowly, so evenly spaced ages would rush the start.
        """
        p, run = self.params, self.run
        turn = np.radians(p.view_direction + np.linspace(-0.5, 0.5, 61) * (p.view_width or 60.0))
        r = np.geomspace(0.05 * p.size, 1.2 * p.size, 90)[:, None]
        x, y = p.stage_x + r * np.sin(turn), p.stage_y + r * np.cos(turn)
        rise = [(view.sample_nested([Grid(g.x0, g.y0, g.cell, z) for g, z in zip(run.grids, s.heights)], x, y)
                 - self._zero(s.age)) / r for s in run.stages]
        steps = [np.sqrt(np.mean((b - a) ** 2)) for a, b in zip(rise, rise[1:])]
        so_far = np.concatenate([[0.0], np.cumsum(steps)])
        return [float(a) for a in np.interp(np.linspace(0.0, so_far[-1], count), so_far, [s.age for s in run.stages])]

    def terrain(self, age: float) -> Terrain:
        """The land at ``age`` (0 to ``until``) in numpy."""
        p = self.params
        grids, _, _ = self.run.land(age)
        for grid in grids:
            grid.z = grid.z - self._zero(age)
        level = p.water_level
        land = _finish(grids, p, self.seed, self._river(age), level, lambda x, y: view.sample_nested(self._last, x, y),
                       self.memo)
        land.report["age"] = age
        land.report["seconds"]["landform_and_erosion"] = round(self.seconds, 2)
        return land

    def build(self, age: float, collection=None) -> dict:
        """Put the land at ``age`` into the current scene; returns what :func:`build` returns."""
        return _to_scene(self.terrain(age), self.seed, collection)


# ----------------------------------------------------------------------- rivers on finished land

def settle_relief(grids: list[Grid], p: TerrainParams) -> None:
    """Bring the height range around the origin to the relief that was asked for.

    Each round of erosion shifts it a little, so it is measured once more at the end.
    """
    half = max(p.size, 2.5 * p.feature_size) / 2
    axis = np.linspace(-half, half, 257)
    low, high = np.percentile(_height_from(grids, axis, axis), [0.5, 99.5])
    factor = float(np.clip(p.relief / max(high - low, 1e-6), 0.6, 1.6))
    for grid in grids:
        grid.z = grid.z * factor


def _find_river(grids: list[Grid], p: TerrainParams, seed: int) -> rivers.River:
    """Lay a river along the largest stream that passes near the stage."""
    outer = grids[-2]
    extent, n = 0.98 * outer.extent, 641
    lattice = Grid(-extent / 2, -extent / 2, extent / (n - 1), np.zeros((n, n), np.float32))
    lattice.z = _height_from(grids, *lattice.axes())
    smooth = float(np.clip(0.10 * p.feature_size, 1.5 * lattice.cell, 6.0 * p.river_width + 3.0 * lattice.cell))
    course = rivers.trace(lattice.z, lattice.x0, lattice.y0, lattice.cell, (p.stage_x, p.stage_y),
                          0.8 * p.feature_size, smooth, max(0.35 * p.river_width, 2.0))
    s = course.s / p.feature_size
    size = np.clip(course.area / np.interp(0.5, [0, 1], [course.area.min(), course.area.max()]), 0.03, 1.5) ** 0.35
    rows = [0.80 + 0.75 * noise2(s * 1.15, np.full_like(s, row), seed + 90) for row in (2.2, 8.8)]
    floor = 0.5 * np.maximum(p.river_floor * np.clip(np.array(rows), 0.35, 1.5) * size, 1.5 * p.river_width)
    # The lowest ground across the floor, since the smoothed line does not lie exactly in the stream bed.
    tx, ty = course.tangents()
    offsets = np.linspace(-1.5, 1.5, 7)[:, None] * lattice.cell
    ground = sample_points(lattice, course.x + offsets * ty, course.y - offsets * tx).min(axis=0)
    level = rivers.profile(ground.astype(np.float64), course.step, 0.10 * p.feature_size) - 0.5
    return rivers.River(course, level, floor, p, seed, p.river_shift)


def _with_river(river: rivers.River | None, x, y, z, memo: dict) -> tuple[np.ndarray, dict, np.ndarray | None]:
    """Heights with the river laid in, its layers for the shader, and the water height at each point."""
    if river is None:
        return z, {}, None
    if "river" not in memo or memo["river"][0] < river.reach():
        reach = 1.05 * river.reach()
        s, n = river.course.locate(x, y, reach)
        near = np.nonzero(np.isfinite(n).ravel())[0]
        memo["river"] = (reach, near, s.ravel()[near], n.ravel()[near])
    _, near, s, n = memo["river"]
    z = np.array(z, np.float32)
    water = np.full(z.size, -np.inf, np.float32)
    layers = {name: np.zeros(z.size, np.float32) for name in ("gravel", "damp", "foam", "along", "beside")}
    layers["above"] = np.full(z.size, 500.0, np.float32)
    made = river.shape(z.ravel()[near], s, n)
    z.ravel()[near], water[near] = made["z"], made["water"]
    for name in ("gravel", "damp", "foam", "above"):
        layers[name][near] = made[name]
    layers["along"][near], layers["beside"][near] = s, n
    return z, {k: v.reshape(z.shape) for k, v in layers.items()}, water.reshape(z.shape)


# ------------------------------------------------------------------------------------- meshes

def _ring_surface(grids, p, seed, river, water, crag_height):
    """Nested squares of mesh around the stage."""
    drawn = p.landform in DRAWN
    plans, holes = plan_levels(p.size, p.resolution, (p.stage_x, p.stage_y), p.fine_cell, MESH_REACH, (p.resolution - 1) // 3 if drawn else None)
    levels = []
    base_cell = p.size / (p.resolution - 1)
    masks = [crag_mask(g, p) for g in grids] if crag_height is not None and p.crags > 0.0 else None
    beds = _beds_of(p, seed)
    dips = [Grid(g.x0, g.y0, g.cell, _hollow(g)) for g in grids] if drawn else None
    for (x0, y0, cell, nx, ny), hole in zip(plans, holes):
        grid = Grid(x0, y0, cell, np.zeros((ny, nx), np.float32))
        xs, ys = grid.axes()
        grid.z = _height_from(grids, xs, ys)
        x, y = grid.mesh_axes()
        if masks is not None:
            mask = np.clip(_height_from([Grid(g.x0, g.y0, g.cell, m) for g, m in zip(grids, masks)], xs, ys), 0.0, None)
            grid.z = grid.z + mask * crag_relief(x, y, crag_height(x, y), p, seed, max(3.0 * cell, 1.0), 260.0)
        if beds is not None:
            grid.z = geology.refine(beds, x, y, grid.z, cell, *(view.sample_nested(grids, x, y, k) for k in ("rock", "fallen", "steep")))
        own = {}
        if drawn:
            add, own = draw(x, y, cell, p, seed)
            grid.z = (grid.z + add).astype(np.float32)
        grid.z, extra, wet = _with_river(river, x, y, grid.z, {})
        extra = {**own, **extra}
        _grade_stage(grid, p)
        if p.rim > 0.0:
            grid.z = grid.z + _rim(*grid.mesh_axes(), p)
        found = _surface_layers(grid, grids)
        if drawn:
            # Only the hollows of the wide land: the finest squares are too narrow to measure them, which would show where they end.
            found["hollow"] = np.clip(_height_from(dips, xs, ys), -1.0, 1.0).astype(np.float32)
        if beds is not None:
            extra = {**_rock_cover(beds, grids, x, y, grid.z, found, grid.cell), **extra}
        grid.layers = {**found, **cover_layers(p.cover, x, y, 90.0 * found["slope"], found["flow"], found["hollow"], seed), **extra}
        if wet is not None:
            grid.layers["wet"] = wet
        calm = water if wet is None else np.maximum(wet, -np.inf if water is None else water)
        _add_micro_relief(grid, p, seed, base_cell, calm)
        levels.append(Level(grid, hole))
    weld_levels(levels)
    if (p.stage_radius > 0.0 or p.micro_relief > 0.0 or drawn) and p.layout is None:       # the heights of a layout stay as given
        shift = float(sample_points(levels[0].grid, np.array([p.stage_x]), np.array([p.stage_y]))[0])
        for level in levels:
            level.grid.z -= shift
            if "wet" in level.grid.layers:
                level.grid.layers["wet"] -= shift
        water = water - shift if water is not None and p.landform in ("lake", "coast") else water
    return _ring_arrays(levels, water), Sampler(levels, water), water


def _ring_arrays(levels: list[Level], water: float | None) -> dict:
    """The mesh of nested squares as flat arrays, with its layers and the height of the water at each point."""
    surface = mesh_arrays(levels)
    which, where = surface.pop("origin").T
    values = {}
    for name in levels[0].grid.layers:
        values[name] = np.empty(len(which), np.float32)
        for n, level in enumerate(levels):
            values[name][which == n] = level.grid.layers[name].ravel()[where[which == n]]
    surface["water"] = _join_water(values.pop("wet", None), water, len(which))
    surface["layers"] = values
    return surface


def _cliffs(grids, x, y, cell, z, layers, seed, p):
    """Heights with ledges cut into the steep faces and loose rock below them. The river and its banks stay as they are."""
    above = layers["above"]
    faces = view.sample_nested(grids, x, y, "faces").clip(0.0, 1.0) * smoothstep(17.0, 85.0, above)
    talus = view.sample_nested(grids, x, y, "talus").clip(0.0, 1.0) * smoothstep(5.0, 35.0, above)
    layers["talus"] = talus
    layers["bedding"] = np.ones_like(z, np.float32)
    change = 6.0 * talus
    summit = max(float(grids[-1].z.max()), 1.0)
    snow = p.snowfields and p.snow_line is not None
    if snow:
        avalanche = view.sample_nested(grids, x, y, "avalanche").clip(0, 1)
        catch = layers["catch"] = view.sample_nested(grids, x, y, "catch")
        peaks = layers["peaks"] = smoothstep(0.52, 0.74, from_stage(x, y, p)[1] / p.peaks_distance).astype(np.float32)
        change -= 42.0 * peaks * avalanche * smoothstep(170.0, 530.0, z) * smoothstep(summit, 0.84 * summit, z)
        # Snow that hangs over a crest is part of the mesh, so that it throws a shadow.
        lying = smoothstep(p.snow_line + 320, p.snow_line + 530, z + change + catch)
        lip = view.sample_nested(grids, x, y, "cornice").clip(0, 1)
        change += 13.0 * peaks * lip * lying * smoothstep(p.snow_line, p.snow_line + 360, z)
    if p.rockfalls:
        scar = layers["scar"] = view.sample_nested(grids, x, y, "scar").clip(0, 1) * smoothstep(25.0, 110.0, above)
        apron = view.sample_nested(grids, x, y, "apron").clip(0, 1) * smoothstep(6.0, 53.0, above)
        layers["talus"] = np.maximum(talus, apron)
        change += 31.0 * apron - 52.0 * scar
    if p.split_rock != "none":
        layers["split"] = np.zeros_like(z, np.float32)
    at = np.flatnonzero((faces > 0.0) & (cell < 51.0))
    for i in range(0, at.size, 400000):
        k = at[i:i + 400000]
        u, v, height, width = x.flat[k], y.flat[k], z.flat[k], cell.flat[k]
        ledge = ledge_height(u, v, height, width, seed)
        # The rock changes up the valley: even steps along the gorge, thick and thin beds in the high peaks at its head.
        right, ahead = from_stage(u, v, p)
        head = smoothstep(0.52, 0.74, ahead / p.peaks_distance)
        high = head > 0
        if high.any():
            chute = view.sample_nested(grids, u[high], v[high], "chute").clip(0.0, 1.0)
            new, bed = peak_ledge(u[high], v[high], height[high], width[high], seed, chute, summit, avalanche.flat[k[high]] if snow else None)
            ledge[high] += head[high] * (new - ledge[high])
            layers["bedding"].flat[k[high]] = 1.0 - head[high] * (1.0 - bed)
        stays = 1.0
        if p.split_rock != "none":
            beside = {"right": right, "left": -right, "both": np.abs(right)}[p.split_rock]
            split = smoothstep(45.0, 310.0, beside) * (1.0 - head)
            layers["split"].flat[k] = split
            layers["bedding"].flat[k] *= 1.0 - 0.82 * split
            stays = 1.0 - 0.66 * split
        if p.rockfalls:
            stays = stays * (1.0 - scar.flat[k])
        ledge *= stays
        if p.split_rock != "none":
            ledge += split * fractures(u, v, height, width, seed)
        change.flat[k] += ledge * faces.flat[k]
    layers["above"] = above + change
    return z + change


def _fan_of(p: TerrainParams) -> view.Fan:
    return view.plan_fan((p.stage_x, p.stage_y), p.view_direction, p.view_width, p.resolution, 0.008 * p.size, 1.3 * p.size, MESH_REACH)


def _fan_surface(grids, p, seed, river, water, crag_height, memo):
    """A mesh fitted to one view; see :mod:`geosky.ground.terrain_view`."""
    if "fan" not in memo:
        memo["fan"] = _fan_of(p)
    fan = memo["fan"]
    if p.cliff_bands and river is not None:
        for grid in grids:
            cliff_layers(grid, p, seed)
    masks = [crag_mask(g, p) for g in grids] if crag_height is not None and p.crags > 0.0 else None
    if masks is not None:
        for grid, mask in zip(grids, masks):
            grid.layers["crags"] = mask

    # The near shapes of drawn land are measured from what they add at the stage, so that the stage stays at z = 0.
    stage = np.array([p.stage_x]), np.array([p.stage_y])
    datum = float(draw(*stage, 0.01, p, seed)[0][0]) if p.landform in DRAWN else 0.0

    beds = _beds_of(p, seed)

    def ground(x, y, cell, kept: dict):
        z = view.sample_nested(grids, x, y)
        if masks is not None:
            if "rest" not in kept:
                kept["rest"] = crag_height(x, y)
                kept["crags"] = crag_relief(x, y, kept["rest"], p, seed, np.maximum(3.0 * cell, 1.0), 260.0)
            z = z + np.clip(view.sample_nested(grids, x, y, "crags"), 0.0, None) * kept["crags"]
        if beds is not None:
            z = geology.refine(beds, x, y, z, cell, *(view.sample_nested(grids, x, y, k) for k in ("rock", "fallen", "steep")))
        own = {}
        if p.landform in DRAWN:
            add, own = draw(x, y, cell, p, seed)
            z = (z + add - datum).astype(np.float32)
        z, extra, wet = _with_river(river, x, y, z, kept)
        if p.cliff_bands and river is not None:
            z = _cliffs(grids, x, y, cell, z, extra, seed, p)
        if p.stage_radius > 0.0:
            z = _graded(z, x, y, p)
        if p.rim > 0.0:
            z = z + _rim(x, y, p)
        return z, {**own, **extra}, wet

    def bumps(x, y, cell, z, wet, kept: dict):
        if p.micro_relief <= 0.0:
            return z
        if "bumps" not in kept:
            kept["bumps"] = view.small_bumps(x, y, cell, 30.0, seed)
        strength = np.full(z.shape, p.micro_relief, np.float32)
        surface = wet if water is None else (water if wet is None else np.maximum(wet, water))
        if surface is not None:
            strength *= smoothstep(0.2, 1.6, np.abs(z - surface))
        if p.stage_radius > 0.0:
            strength *= 0.3 + 0.7 * _outside_stage(x, y, p)
        return z + strength * kept["bumps"]

    kept = memo.setdefault("mesh", {})
    z, extra, wet = ground(fan.x, fan.y, fan.cell, kept)
    for grid in grids:
        grid.layers["hollow"] = _hollow(grid)
    layers = {"slope": view.fan_slope(fan, z) / 90.0,
              "flow": np.clip(view.sample_nested(grids, fan.x, fan.y, "flow"), 0.0, 1.0),
              "hollow": view.sample_nested(grids, fan.x, fan.y, "hollow"), **extra}
    layers = {**cover_layers(p.cover, fan.x, fan.y, 90.0 * layers["slope"], layers["flow"], layers["hollow"], seed), **layers}
    if beds is not None:
        layers.update(_rock_cover(beds, grids, fan.x, fan.y, z, layers, fan.cell))
    if "rest" in kept:
        layers["rest"] = kept["rest"]
    z = bumps(fan.x, fan.y, fan.cell, z, wet, kept).astype(np.float32)
    surface = {**view.fan_arrays(fan, z), "fan": fan}
    middle = {k: np.append(v.ravel(), v[0].mean()).astype(np.float32) for k, v in layers.items()}
    surface["layers"] = middle
    wet = None if wet is None else np.append(wet.ravel(), -np.inf).astype(np.float32)
    surface["water"] = _join_water(wet, water, len(surface["points"]))

    def point_heights(x, y):
        own: dict = {}
        cell = fan.cell_at(np.hypot(x - p.stage_x, y - p.stage_y)).astype(np.float32)
        z, _, wet = ground(x, y, cell, own)
        return bumps(x, y, cell, z, wet, own), wet

    return surface, PointSampler(point_heights, water), water


def _join_water(wet, water: float | None, count: int):
    """Height of the water surface at every mesh point: the river's, the level water, or the higher of both."""
    if water is None:
        return wet
    flat = np.full(count, water, np.float32)
    return flat if wet is None else np.maximum(flat, wet)


def _height_from(grids: list[Grid], xs: np.ndarray, ys: np.ndarray, layer: str | None = None) -> np.ndarray:
    """Heights (or a layer) on the lattice ``ys`` by ``xs`` from the finest grid that covers each point."""
    out = None
    for grid in grids:
        values = grid.z if layer is None else grid.layers[layer]
        if out is None:
            out = sample_axes(grid, xs, ys, values)
            continue
        in_x = np.nonzero((xs >= grid.x0) & (xs <= grid.x0 + grid.extent))[0]
        in_y = np.nonzero((ys >= grid.y0) & (ys <= grid.y0 + grid.extent))[0]
        if in_x.size and in_y.size:
            window = np.ix_(in_y, in_x)
            out[window] = sample_axes(grid, xs[in_x], ys[in_y], values)
    return out.astype(np.float32)


def _fill_valley_floors(grids: list[Grid], p: TerrainParams) -> None:
    gentle = 0.9 * p.relief / p.feature_size
    for grid, parent in zip(grids[1:], grids):
        grid.z = erosion.fill_valleys(grid.z, grid.cell, p.valley_fill, 0.09 * p.feature_size, gentle)
        match_parent(grid, parent)


def _flow_layer(grid: Grid, p: TerrainParams) -> None:
    """Drainage as 0..1: 0 near divides, 1 along the main streams."""
    if p.landform in ("dunes", "sand_sea") or p.relief <= 0.0:
        grid.layers["flow"] = np.zeros_like(grid.z)
        return
    _, area = erosion.drainage(grid.z, grid.cell)
    reference = (3000.0 if p.landform in DRAWN else p.feature_size) ** 2       # drawn land has streams in its far ranges only
    flow = np.clip((np.log10(area / reference) + 3.2) / 3.2, 0.0, 1.0).astype(np.float32)
    grid.layers["flow"] = erosion.blur(flow, 0.8)


def _outside_stage(x: np.ndarray, y: np.ndarray, p: TerrainParams) -> np.ndarray:
    """0 on the stage, 1 in the natural land around it."""
    r = np.hypot(x - p.stage_x, y - p.stage_y)
    return smoothstep(p.stage_radius, p.stage_radius + p.stage_blend, r).astype(np.float32)


def _grade_stage(grid: Grid, p: TerrainParams) -> None:
    """Press an even, optionally tilted area into the land at the stage."""
    if p.stage_radius > 0.0:
        grid.z = _graded(grid.z, *grid.mesh_axes(), p)


def _rim(x: np.ndarray, y: np.ndarray, p: TerrainParams) -> np.ndarray:
    """What the land has gained by climbing all around the stage."""
    return (p.rim * smoothstep(p.rim_start, max(p.rim_end, p.rim_start + 1.0), np.hypot(x - p.stage_x, y - p.stage_y))).astype(np.float32)


def _graded(z: np.ndarray, x: np.ndarray, y: np.ndarray, p: TerrainParams) -> np.ndarray:
    dx, dy = x - p.stage_x, y - p.stage_y
    keep = _outside_stage(x, y, p)
    az = np.radians(p.stage_aspect)
    plane = -np.tan(np.radians(p.stage_slope)) * (dx * np.sin(az) + dy * np.cos(az))
    return (plane * (1.0 - keep) + z * keep).astype(np.float32)


def _surface_layers(grid: Grid, grids: list[Grid]) -> dict[str, np.ndarray]:
    """Slope, drainage and hollows for the shader, from the land before small bumps are added."""
    normals = grid_normals(grid)
    slope = np.degrees(np.arccos(np.clip(normals[..., 2], -1.0, 1.0))) / 90.0
    return {"slope": slope.astype(np.float32), "hollow": _hollow(grid),
            "flow": np.clip(_height_from(grids, *grid.axes(), "flow"), 0.0, 1.0)}


def _hollow(grid: Grid) -> np.ndarray:
    """1 in hollows, 0 on even ground, -1 on crests."""
    radius = max(2.5, 8.0 / grid.cell)
    if radius > 24.0:
        # Close to the stage the grid is narrower than the hollows being measured.
        return np.zeros_like(grid.z)
    lowness = erosion.blur(grid.z, radius) - grid.z
    return np.clip(lowness / (radius * grid.cell * 0.05), -1.0, 1.0).astype(np.float32)


def _add_micro_relief(grid: Grid, p: TerrainParams, seed: int, base_cell: float, water) -> None:
    """Bumps too small for the eroded grid, each added only where the mesh can carry it.

    Waves keep a shore even, so the bumps fade out toward the waterline; they are low on the stage.
    """
    if p.micro_relief <= 0.0:
        return
    x, y = grid.mesh_axes()
    edge = np.minimum.reduce([x - x[0, 0], x[0, -1] - x, y - y[0, 0], y[-1, 0] - y])
    fade = smoothstep(0.0, 0.3, edge / (edge.max() + 1e-9)) if grid.cell < base_cell else np.ones_like(x)
    strength = p.micro_relief
    if water is not None:
        strength = strength * smoothstep(0.2, 1.6, np.abs(grid.z - water))
    if p.stage_radius > 0.0:
        strength = strength * (0.3 + 0.7 * _outside_stage(x, y, p))
    wavelength, k = min(max(6.0 * base_cell, 8.0), 30.0), 0
    while wavelength > 0.25:
        if wavelength > 2.5 * grid.cell:
            amp = strength * min(wavelength, 6.0) ** 0.8 * 0.8
            c, s = np.cos(0.9 * k), np.sin(0.9 * k)
            n = noise2((c * x - s * y) / wavelength, (s * x + c * y) / wavelength + 7.7 * k, seed + 900 + k)
            blend = 1.0 if wavelength > 5.0 * grid.cell else fade
            grid.z += (amp * n * blend).astype(np.float32)
        wavelength *= 0.55
        k += 1


def _near_land(p: TerrainParams, sampler: Sampler, cells: int = 512) -> Grid:
    """The detailed area as one grid, read from the finished land."""
    grid = Grid(-p.size / 2, -p.size / 2, p.size / cells, np.zeros((cells + 1, cells + 1), np.float32))
    grid.z = sampler.height_at(*grid.mesh_axes()).astype(np.float32)
    return grid


def _facts(p: TerrainParams, base: Grid, sampler: Sampler, water: float | None) -> dict:
    slope = np.degrees(np.arccos(np.clip(grid_normals(base)[..., 2], -1.0, 1.0)))
    facts = {
        "size_m": p.size,
        "cell_m": round(base.cell, 3),
        "height_min_m": round(float(base.z.min()), 2),
        "height_max_m": round(float(base.z.max()), 2),
        "relief_m": round(float(base.z.max() - base.z.min()), 2),
        "slope_median_deg": round(float(np.median(slope)), 1),
        "slope_p95_deg": round(float(np.percentile(slope, 95)), 1),
        "slope_max_deg": round(float(slope.max()), 1),
        "view_direction_deg": p.view_direction,
        "stage_slope_deg": round(float(sampler.slope_at(p.stage_x, p.stage_y)), 1),
        "reach_m": round(MESH_REACH),
    }
    if water is not None:
        facts["water_level_m"] = round(float(water), 2)
        facts["water_share"] = round(float((base.z < water).mean()), 3)
    return facts


# --------------------------------------------------------------------------------- Blender

def build(spec: dict, seed: int = 0, collection=None, until: float | None = None, change=None) -> dict:
    """Make terrain in the current scene.

    ``spec`` is ``{"preset": name, ...overrides}``. Returns the objects, a report, and under
    ``"sampler"`` the :class:`~geosky.ground.terrain_mesh.Sampler` that other modules use to stand
    things on the ground. ``until`` is the greatest ``age`` of a valley that later pictures of the
    same sequence will ask for. ``change`` is called with the finished :class:`Terrain` before it
    becomes a mesh, which is how ponds are dug into it.
    """
    land = generate(resolve(spec), seed, until)
    if change is not None:
        change(land)
    return _to_scene(land, seed, collection)


def _to_scene(terrain: Terrain, seed: int, collection=None) -> dict:
    """Mesh, materials and water of finished land, linked into the current scene."""
    import bpy
    from . import terrain_air as air
    from . import terrain_material as materials
    from . import terrain_trees

    p, surface = terrain.params, terrain.surface
    start = time.perf_counter()
    haze = materials.haze_for(p, terrain.river is not None)
    target = collection or bpy.context.scene.collection
    mesh = _mesh("terrain", surface["points"], surface["sizes"], surface["corners"])
    layers = dict(surface["layers"])
    for name, values in layers.items():
        if name in materials.GROUND_LAYERS:
            _attribute(mesh, materials.GROUND_LAYERS[name], values)
    ground = bpy.data.objects.new("terrain", mesh)
    mesh.materials.append(materials.ground_material(p, "terrain", terrain.water_level, haze,
                                                    river=terrain.river is not None, rest="rest" in layers,
                                                    shore=terrain.shore if "shore" in layers else None))
    target.objects.link(ground)
    objects = [ground]
    if terrain.range:
        mesh = _mesh("terrain_range", terrain.range["points"], terrain.range["sizes"], terrain.range["corners"])
        for name, values in terrain.range["layers"].items():
            _attribute(mesh, materials.GROUND_LAYERS[name], values)
        mesh.materials.append(materials.ground_material(p, "terrain_range", terrain.water_level, haze, calm=0.7))
        objects.append(bpy.data.objects.new("terrain_range", mesh))
        target.objects.link(objects[-1])
    if surface["water"] is not None:
        water = _water_object(surface, terrain.river is not None, p)
        if water is not None:
            water.data.materials.append(materials.water_material(p, "water", haze, river=terrain.river is not None))
            target.objects.link(water)
            objects.append(water)
    if p.near_trees is not None and terrain.river is not None and "fan" in surface and p.world_radius is None:
        objects += terrain_trees.plant(terrain, seed, haze, target)
    if p.cloud_shadows > 0.0:
        sheet = air.cloud_shadows(p.cloud_shadows, p.relief + 1000.0, p.cloud_shift, p.wind_direction, seed=seed)
        target.objects.link(sheet)
        objects.append(sheet)
    report = dict(terrain.report)
    report["vertices"] = len(surface["points"])
    report["triangles"] = int((surface["sizes"] - 2).sum())
    report["seconds"]["blender_mesh"] = round(time.perf_counter() - start, 2)
    report["seconds"]["total"] = round(sum(report["seconds"].values()), 2)
    report["seed"] = seed
    report["notes"] = list(getattr(p, "notes", [])) + _advice(p, terrain, haze)
    return {"objects": objects, "report": report, "sampler": terrain.sampler, "river": terrain.river}


def _attribute(mesh, name: str, values: np.ndarray) -> None:
    mesh.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", np.ascontiguousarray(values, np.float32))


def _advice(p: TerrainParams, terrain: Terrain, haze) -> list[str]:
    notes = []
    if p.visibility is not None and haze is None:
        notes.append("No sky was set, so there is no haze. Call geosky.scene.set_sky before building terrain.")
    if p.stage_radius > 0 and terrain.report["stage_slope_deg"] > p.stage_slope + 6:
        notes.append("The stage is uneven. Raise stage_radius or lower micro_relief.")
    if p.river_width > 0.0 and terrain.river is None:
        notes.append("Rivers need the landform hills, mountains or valley, so river_width had no effect.")
    cliffs = p.cliff_bands and terrain.river is not None and p.view_width > 0.0
    for name, asked in (("snowfields", p.snowfields), ("rockfalls", p.rockfalls), ("split_rock", p.split_rock != "none")):
        if asked and not cliffs:
            notes.append(f"{name} needs cliff_bands, river_width and view_width, so it had no effect.")
    if p.geology is not None and not geology.applies(p):
        notes.append(f"geology needs hills, mountains, lake, coast or a layout, so it had no effect on the landform {p.landform}.")
    cell = p.size / max(p.resolution - 1, 1)
    if geology.applies(p) and p.view_width <= 0.0 and cell > 0.2 * geology.resolve(p.geology).thickness[0]:
        notes.append(f"Cells of {cell:.1f} m are too coarse for the ledges of this geology, so they are only painted. Set view_width, which makes the mesh fine before the camera, or raise resolution.")
    if p.snowfields and p.snow_line is None:
        notes.append("snowfields needs a snow_line, so it had no effect.")
    if p.near_trees is not None and (terrain.river is None or p.view_width <= 0.0 or p.world_radius is not None):
        notes.append("near_trees needs river_width and view_width and does not go with world_radius, so no trees were made.")
    if p.world_radius is not None and p.relief > 0.1 * p.world_radius:
        notes.append("The relief is more than a tenth of world_radius, so the ball will look like a lump. Lower relief.")
    if p.world_radius is not None and p.horizon_relief > 0.0:
        notes.append("horizon_relief raises hills on the far side of a small world. Set it to 0.")
    if p.horizon_distance is not None and (p.horizon_relief <= 0.0 or p.landform in ("desert_plain", "tundra")):
        notes.append("horizon_distance does nothing here: it moves the hills of horizon_relief" + (f", which the landform {p.landform} places by itself" if p.horizon_relief > 0.0 else ", and there are none"))
    if terrain.water_level is not None and terrain.report["water_share"] == 0.0:
        notes.append("No ground inside the detailed area lies under water_level.")
    return notes


def _mesh(name: str, points: np.ndarray, sizes: np.ndarray, corners: np.ndarray):
    """Mesh datablock from flat arrays, with smooth shading."""
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.astype(np.float32).ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners.astype(np.int32))
    mesh.polygons.add(len(sizes))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
    mesh.polygons.foreach_set("loop_start", starts)
    mesh.update(calc_edges=True)
    mesh.shade_smooth()
    return mesh


def _water_object(surface: dict, river: bool, p: TerrainParams):
    """The water surface over all ground that lies below it, with the depth stored per point."""
    import bpy
    from .terrain_material import ALONG, BESIDE, DEPTH, FOAM

    sizes, corners, height = (surface[k] for k in ("sizes", "corners", "water"))
    points = surface.get("flat", surface["points"])           # on a ball, water is level before the land is bent
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    face = np.repeat(np.arange(len(sizes)), sizes)
    low = np.minimum.reduceat((points[:, 2] - height)[corners], starts)
    dry = np.minimum.reduceat(height[corners], starts)
    keep = (low < 0.02) & np.isfinite(dry)
    if not keep.any():
        return None
    used, compact = np.unique(corners[keep[face]], return_inverse=True)
    flat = points[used].copy()
    depth = np.maximum(height[used] - flat[:, 2], 0.0)
    flat[:, 2] = height[used] + rim_rise(flat[:, 0], flat[:, 1], 0.003)
    if p.world_radius is not None:
        flat = ball.bend(flat, (p.stage_x, p.stage_y), p.world_radius)
    mesh = _mesh("water", flat, sizes[keep], compact.ravel())
    _attribute(mesh, DEPTH, depth)
    if river:
        for name, attribute in (("foam", FOAM), ("along", ALONG), ("beside", BESIDE)):
            _attribute(mesh, attribute, surface["layers"][name][used])
    return bpy.data.objects.new("water", mesh)
