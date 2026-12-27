"""Natural terrain: landforms, erosion, a mesh that reaches the horizon, materials and water.

``generate`` makes the land in pure numpy and returns a :class:`Terrain`, whose ``sampler``
gives the height and slope of the ground at any point. ``build`` does the same and puts the
mesh, its material and optional water into the current Blender scene.

Two conventions make placement simple. The land is centered on the origin, and heights are
shifted so that the ground at the stage center (the origin unless moved) is at z = 0, so a tree
or a person can stand at (0, 0, 0) on any terrain.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..paramset import P, ParamSet
from . import terrain_erosion as erosion
from .terrain_mesh import Level, Sampler, grid_normals, mesh_arrays, plan_levels, weld_levels
from .terrain_noise import noise2
from .terrain_shape import (MESH_REACH, Grid, build_grids, match_parent, rim_rise, sample_axes, sample_points,
                            smoothstep)

LANDFORMS = ("hills", "mountains", "dunes", "lake", "coast")



@dataclass
class TerrainParams(ParamSet):
    # --------------------------------------------------------------- landform
    landform: str = P("hills", doc="Kind of land. hills: rounded high ground with valleys. mountains: the same with ridges and peaks (use a high ridge_sharpness). dunes: wind-blown sand. lake: hills around a lake whose near shore lies to the north of the origin. coast: land to the south, open sea to the north.", group="landform", choices=LANDFORMS)
    size: float = P(1600.0, 40.0, 8000.0, "Width in meters of the detailed square area around the origin. Land goes on outside it, more coarsely, to the horizon. Set it to about twice the distance over which you want to see fine shape.", "landform")
    relief: float = P(120.0, 0.0, 2500.0, "Height in meters from valley floor to hilltop. Together with feature_size this sets how steep the land is: relief divided by feature_size near 0.05 is gentle, 0.15 hilly, 0.4 alpine.", "landform")
    feature_size: float = P(700.0, 10.0, 6000.0, "Distance in meters from one hill, ridge or dune to the next. Smaller gives busy, close ground; larger gives broad open shapes.", "landform")
    roughness: float = P(0.4, 0.0, 1.0, "Amount of small bumps and hollows on top of the main shapes. 0 is smooth like a golf course, 1 is broken ground. Lower it if the land looks lumpy.", "landform")
    ridge_sharpness: float = P(0.15, 0.0, 1.0, "0 gives rounded domes, 1 gives narrow ridges and peaks.", "landform")
    valley: float = P(0.6, 0.0, 1.0, "Depth of a broad winding valley that runs through the origin. Raise it to stand in open ground with high land on both sides; 0 leaves the hills where they fall.", "landform")
    view_direction: float = P(0.0, 0.0, 360.0, "Compass bearing in degrees of the main view. The valley runs this way, and the land is moved so that the origin is a good place to stand and look in this direction: even ground, open foreground, high land behind. Point the camera along it.", "landform")
    wind_direction: float = P(90.0, 0.0, 360.0, "For dunes and sand ripples: compass bearing the wind blows toward. The steep faces lie on that side.", "landform")
    shore_distance: float = P(25.0, 0.0, 2000.0, "For lake and coast: distance in meters from the origin north to the waterline.", "landform")
    horizon_relief: float = P(0.0, 0.0, 2500.0, "Height in meters of extra distant hills a few kilometers out. Use 40 to 150 to close the view on flat ground, 0 for an open horizon.", "landform")

    # ---------------------------------------------------------------- erosion
    erosion: float = P(0.6, 0.0, 1.0, "How far rivers have cut into the land. 0 leaves smooth noise shapes, 0.5 gives clear valleys, 0.9 a dense net of gullies.", "erosion")
    softness: float = P(0.4, 0.0, 1.0, "How much soil creep has rounded the slopes. High gives smooth, wide hills with few gullies, low gives crisp spurs and gullies. Use 0.3 to 0.6 for hills, below 0.1 for mountains.", "erosion")
    talus_angle: float = P(40.0, 15.0, 70.0, "Steepest slope in degrees that stands without sliding. 33 for loose sand or scree, 40 for soil, 50 to 60 for solid rock faces.", "erosion")
    crags: float = P(0.5, 0.0, 1.0, "Broken rock on faces steeper than about rock_slope: buttresses, gullies and level bands. 0 leaves steep slopes smooth.", "erosion")
    valley_fill: float = P(0.2, 0.0, 1.0, "Sediment laid on valley floors. Raise it for broad, level valley bottoms; 0 keeps them V-shaped.", "erosion")

    # ------------------------------------------------------------------ stage
    stage_x: float = P(0.0, -4000.0, 4000.0, "East position in meters of the stage, the spot where the main subject stands. The mesh is finest here and z = 0 is the ground at this point.", "stage")
    stage_y: float = P(0.0, -4000.0, 4000.0, "North position in meters of the stage.", "stage")
    stage_radius: float = P(0.0, 0.0, 500.0, "Radius in meters of an even area graded into the land at the stage, 0 for none. Use the crown radius of the tree or a little more.", "stage")
    stage_blend: float = P(20.0, 0.5, 500.0, "Width in meters over which the stage runs out into the natural land. Too small on a steep slope looks like a cut platform; use at least the stage radius.", "stage")
    stage_slope: float = P(0.0, 0.0, 30.0, "Tilt of the stage in degrees. 0 is level; 2 to 5 looks more natural.", "stage")
    stage_aspect: float = P(180.0, 0.0, 360.0, "Compass bearing the tilted stage faces, that is, its downhill direction.", "stage")

    # ------------------------------------------------------------------- mesh
    resolution: int = P(513, 129, 2049, "Grid points along each side of the detailed area. 257 for drafts, 513 for previews, 1025 for finals (about four times the time and memory of 513).", "mesh")
    fine_cell: float = P(0.15, 0.03, 50.0, "Cell size in meters of the finest mesh, around the stage. 0.1 to 0.2 for eye-level pictures; 1 or more is enough for views from the air.", "mesh")
    micro_relief: float = P(0.05, 0.0, 0.5, "Height in meters of small bumps about a stride wide. 0.02 is a mown lawn, 0.05 pasture, 0.15 tussocks and broken ground.", "mesh")

    # --------------------------------------------------------------- material
    dryness: float = P(0.45, 0.0, 1.0, "Color of the turf: 0 fresh green, 0.5 mixed green and straw, 1 straw-colored late summer grass.", "material")
    heath: float = P(0.5, 0.0, 1.0, "Strength of dark brown patches of low shrubs such as heather on well-drained ground. 0 for pasture.", "material")
    scrub: float = P(0.4, 0.0, 1.0, "Rushes and low bushes painted as dark clumps a few meters wide. They give open land its grain from about 100 m outward and fade out closer to the camera, where real plants belong; 0 for lawn and mown pasture.", "material")
    bare_soil: float = P(0.2, 0.0, 1.0, "Share of the ground where bare earth shows between the plants. 0 for a closed sward, 1 for no turf at all.", "material")
    rock_slope: float = P(38.0, 5.0, 90.0, "Slope in degrees above which bedrock shows. Lower it for barren land, set 90 for no rock.", "material")
    scree: float = P(0.6, 0.0, 1.0, "Strength of loose stones below rock faces and in steep gullies.", "material")
    sand: float = P(0.0, 0.0, 1.0, "Cover everything with sand: 1 for dunes and desert.", "material")
    beach: float = P(0.4, 0.0, 1.0, "For lake and coast: height of the sandy strip above the water, 0 for turf down to the water.", "material")
    shingle: float = P(0.2, 0.0, 1.0, "Share of pebbles on the beach: 0 for clean sand, 1 for a stony shore such as a mountain lake has.", "material")
    snow_line: float | None = P(None, -500.0, 3000.0, "Height in meters, measured from the stage, above which snow lies on all but the steepest slopes. Leave empty for no snow.", "material")
    surface_grain: float = P(0.6, 0.0, 1.5, "Strength of the fine surface texture in the shader. Lower it if the ground looks harsh in low sun.", "material")

    # ------------------------------------------------------------------ water
    water_level: float | None = P(None, -500.0, 500.0, "Height in meters of a water surface, measured from the ground at the stage. Lake and coast set their own water; give a value here to flood the low ground of any other landform.", "water")
    waves: float = P(0.4, 0.0, 1.5, "Roughness of the water. 0.1 is a calm pond that mirrors the hills, 0.5 a breezy lake, 1 a choppy sea.", "water")
    water_clarity: float = P(1.2, 0.1, 10.0, "Depth in meters at which the bottom fades from view. 0.3 is murky, 4 is a clear mountain lake.", "water")

    # -------------------------------------------------------------------- air
    visibility: float | None = P(45.0, 1.0, 300.0, "Distance in kilometers at which hills fade fully into the sky. 15 is hazy, 45 a normal clear day, 120 crisp mountain air. Leave empty for no haze. Set the sky before building, since the haze takes its color from it.", "air")


PRESETS: dict[str, dict] = {
    "flat": {
        "description": "Nearly level grassland with gentle undulation and low hills on the horizon. The default stage for a single tree.",
        "landform": "hills", "size": 400.0, "relief": 2.5, "feature_size": 160.0, "roughness": 0.35,
        "ridge_sharpness": 0.0, "valley": 0.0, "erosion": 0.0, "softness": 0.5, "valley_fill": 0.0,
        "horizon_relief": 70.0, "stage_radius": 6.0, "stage_blend": 25.0, "dryness": 0.4, "heath": 0.0, "scrub": 0.0,
        "bare_soil": 0.15, "micro_relief": 0.04,
    },
    "meadow": {
        "description": "Soft rolling pasture with shallow dips, green in the hollows.",
        "landform": "hills", "size": 600.0, "relief": 16.0, "feature_size": 230.0, "roughness": 0.3,
        "ridge_sharpness": 0.0, "valley": 0.4, "erosion": 0.45, "softness": 0.8, "valley_fill": 0.3,
        "horizon_relief": 120.0, "dryness": 0.4, "heath": 0.0, "scrub": 0.2, "bare_soil": 0.12, "micro_relief": 0.05,
    },
    "hills": {
        "description": "Open upland: rounded hills with drainage cut into their sides and a broad valley to stand in.",
        "landform": "hills", "size": 1600.0, "relief": 165.0, "feature_size": 620.0, "roughness": 0.45,
        "ridge_sharpness": 0.25, "valley": 0.5, "erosion": 0.7, "softness": 0.3, "valley_fill": 0.25,
        "dryness": 0.5, "heath": 0.6, "bare_soil": 0.18, "rock_slope": 40.0, "scree": 0.4, "micro_relief": 0.08,
    },
    "mountains": {
        "description": "Alpine ridges and peaks with eroded gullies, rock faces, scree and snow on the heights.",
        "landform": "mountains", "size": 4000.0, "relief": 1300.0, "feature_size": 2500.0, "roughness": 0.6,
        "ridge_sharpness": 0.65, "valley": 0.8, "erosion": 0.8, "softness": 0.05, "valley_fill": 0.3, "crags": 1.0,
        "talus_angle": 52.0, "dryness": 0.45, "heath": 0.5, "scrub": 0.5, "bare_soil": 0.25,
        "rock_slope": 36.0, "scree": 0.8, "snow_line": 500.0, "micro_relief": 0.10, "visibility": 60.0,
    },
    "dunes": {
        "description": "Wind-blown sand dunes with long windward slopes, sharp crests and steep lee faces.",
        "landform": "dunes", "size": 800.0, "relief": 24.0, "feature_size": 170.0, "roughness": 0.0,
        "ridge_sharpness": 0.0, "valley": 0.0, "erosion": 0.0, "valley_fill": 0.0, "talus_angle": 33.0,
        "sand": 1.0, "rock_slope": 90.0, "scree": 0.0, "heath": 0.0, "micro_relief": 0.0, "visibility": 25.0,
    },
    "lakeside": {
        "description": "The shore of a hill lake: water to the north, hills on the far side.",
        "landform": "lake", "size": 1600.0, "relief": 170.0, "feature_size": 700.0, "roughness": 0.4,
        "ridge_sharpness": 0.25, "valley": 0.0, "erosion": 0.65, "softness": 0.35, "valley_fill": 0.1,
        "shore_distance": 25.0, "dryness": 0.4, "heath": 0.45, "beach": 0.15, "shingle": 0.9, "waves": 0.25,
        "micro_relief": 0.06,
    },
    "coast": {
        "description": "Low grassy shore with a sandy beach and open sea to the north.",
        "landform": "coast", "size": 1200.0, "relief": 45.0, "feature_size": 600.0, "roughness": 0.4,
        "ridge_sharpness": 0.1, "valley": 0.0, "erosion": 0.55, "softness": 0.45, "valley_fill": 0.0,
        "shore_distance": 45.0, "dryness": 0.55, "heath": 0.3, "beach": 1.0, "shingle": 0.15, "waves": 0.6,
        "micro_relief": 0.06,
    },
}


@dataclass
class Terrain:
    """Finished land: mesh levels, the sampler, and facts about it."""

    params: TerrainParams
    levels: list[Level]
    sampler: Sampler
    water_level: float | None
    report: dict = field(default_factory=dict)


def resolve(spec: dict) -> TerrainParams:
    """Parameters from a spec: a preset name plus overrides."""
    values = {k: v for k, v in spec.items() if k != "preset"}
    name = spec.get("preset", "flat")
    if name not in PRESETS:
        raise ValueError(f"Unknown terrain preset {name!r}. Known: {sorted(PRESETS)}")
    merged = {k: v for k, v in PRESETS[name].items() if k != "description"}
    merged.update(values)
    return TerrainParams.from_dict(merged)


# ------------------------------------------------------------------------------ generation

def generate(p: TerrainParams, seed: int = 0) -> Terrain:
    """Make the land in numpy. Needs no Blender."""
    start = time.perf_counter()
    grids = build_grids(p, seed)
    if p.valley_fill > 0.0 and p.erosion > 0.0 and p.landform in ("hills", "mountains"):
        _fill_valley_floors(grids, p)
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
    eroded = time.perf_counter()

    plans, holes = plan_levels(p.size, p.resolution, (p.stage_x, p.stage_y), p.fine_cell, MESH_REACH)
    levels = []
    base_cell = p.size / (p.resolution - 1)
    for (x0, y0, cell, nx, ny), hole in zip(plans, holes):
        grid = Grid(x0, y0, cell, np.zeros((ny, nx), np.float32))
        xs, ys = grid.axes()
        grid.z = _height_from(grids, xs, ys)
        _grade_stage(grid, p)
        grid.layers = _surface_layers(grid, grids)
        _add_micro_relief(grid, p, seed, base_cell, water)
        levels.append(Level(grid, hole))
    weld_levels(levels)
    if p.stage_radius > 0.0 or p.micro_relief > 0.0:
        shift = float(sample_points(levels[0].grid, np.array([p.stage_x]), np.array([p.stage_y]))[0])
        for level in levels:
            level.grid.z -= shift
        water = water - shift if water is not None and p.landform in ("lake", "coast") else water
    sampler = Sampler(levels, water)
    done = time.perf_counter()
    report = _facts(p, sampler, water)
    report["seconds"] = {"landform_and_erosion": round(eroded - start, 2), "mesh_levels": round(done - eroded, 2)}
    return Terrain(p, levels, sampler, water, report)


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
    if p.landform == "dunes" or p.relief <= 0.0:
        grid.layers["flow"] = np.zeros_like(grid.z)
        return
    _, area = erosion.drainage(grid.z, grid.cell)
    reference = p.feature_size ** 2
    flow = np.clip((np.log10(area / reference) + 3.2) / 3.2, 0.0, 1.0).astype(np.float32)
    grid.layers["flow"] = erosion.blur(flow, 0.8)


def _outside_stage(x: np.ndarray, y: np.ndarray, p: TerrainParams) -> np.ndarray:
    """0 on the stage, 1 in the natural land around it."""
    r = np.hypot(x - p.stage_x, y - p.stage_y)
    return smoothstep(p.stage_radius, p.stage_radius + p.stage_blend, r).astype(np.float32)


def _grade_stage(grid: Grid, p: TerrainParams) -> None:
    """Press an even, optionally tilted area into the land at the stage."""
    if p.stage_radius <= 0.0:
        return
    x, y = grid.mesh_axes()
    dx, dy = x - p.stage_x, y - p.stage_y
    keep = _outside_stage(x, y, p)
    az = np.radians(p.stage_aspect)
    plane = -np.tan(np.radians(p.stage_slope)) * (dx * np.sin(az) + dy * np.cos(az))
    grid.z = (plane * (1.0 - keep) + grid.z * keep).astype(np.float32)


def _surface_layers(grid: Grid, grids: list[Grid]) -> dict[str, np.ndarray]:
    """Slope, drainage and hollows for the shader, from the land before small bumps are added."""
    normals = grid_normals(grid)
    slope = np.degrees(np.arccos(np.clip(normals[..., 2], -1.0, 1.0))) / 90.0
    radius = max(2.5, 8.0 / grid.cell)
    if radius > 24.0:
        # Close to the stage the grid is narrower than the hollows being measured.
        hollow = np.zeros_like(grid.z)
    else:
        lowness = erosion.blur(grid.z, radius) - grid.z
        hollow = np.clip(lowness / (radius * grid.cell * 0.05), -1.0, 1.0)
    return {"slope": slope.astype(np.float32), "hollow": hollow.astype(np.float32),
            "flow": np.clip(_height_from(grids, *grid.axes(), "flow"), 0.0, 1.0)}


def _add_micro_relief(grid: Grid, p: TerrainParams, seed: int, base_cell: float, water: float | None) -> None:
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


def _facts(p: TerrainParams, sampler: Sampler, water: float | None) -> dict:
    base = next(level.grid for level in sampler.levels if abs(level.grid.extent - p.size) < 1e-6 * p.size)
    slope = base.layers["slope"] * 90.0
    facts = {
        "size_m": p.size,
        "cell_m": round(base.cell, 3),
        "finest_cell_m": round(sampler.levels[0].grid.cell, 3),
        "height_min_m": round(float(base.z.min()), 2),
        "height_max_m": round(float(base.z.max()), 2),
        "relief_m": round(float(base.z.max() - base.z.min()), 2),
        "slope_median_deg": round(float(np.median(slope)), 1),
        "slope_p95_deg": round(float(np.percentile(slope, 95)), 1),
        "slope_max_deg": round(float(slope.max()), 1),
        "view_direction_deg": p.view_direction,
        "stage_slope_deg": round(float(sampler.slope_at(p.stage_x, p.stage_y)), 1),
        "reach_m": round(-sampler.levels[-1].grid.x0),
    }
    if water is not None:
        facts["water_level_m"] = round(float(water), 2)
        facts["water_share"] = round(float((base.z < water).mean()), 3)
    return facts


# --------------------------------------------------------------------------------- Blender

def build(spec: dict, seed: int = 0, collection=None) -> dict:
    """Make terrain in the current scene.

    ``spec`` is ``{"preset": name, ...overrides}``. Returns the objects, a report, and under
    ``"sampler"`` the :class:`~geosky.ground.terrain_mesh.Sampler` that other modules use to stand
    things on the ground.
    """
    import bpy
    from . import terrain_material

    p = resolve(spec)
    terrain = generate(p, seed)
    start = time.perf_counter()
    haze = None
    if p.visibility is not None:
        sky = terrain_material.sky_settings()
        if sky is not None:
            haze = {"sky": sky, "visibility": p.visibility}
    target = collection or bpy.context.scene.collection
    arrays = mesh_arrays(terrain.levels)
    mesh = _mesh("terrain", arrays["points"], arrays["sizes"], arrays["corners"])
    which, where = arrays["origin"].T
    for name, attribute in (("slope", terrain_material.SLOPE), ("flow", terrain_material.FLOW),
                            ("hollow", terrain_material.HOLLOW)):
        values = np.empty(len(which), np.float32)
        for n, level in enumerate(terrain.levels):
            values[which == n] = level.grid.layers[name].ravel()[where[which == n]]
        mesh.attributes.new(attribute, "FLOAT", "POINT").data.foreach_set("value", values)
    ground = bpy.data.objects.new("terrain", mesh)
    mesh.materials.append(terrain_material.ground_material(p, "terrain", terrain.water_level, haze))
    target.objects.link(ground)
    objects = [ground]
    if terrain.water_level is not None:
        water = _water_object(arrays, terrain.water_level)
        if water is not None:
            water.data.materials.append(terrain_material.water_material(p, "water", haze))
            target.objects.link(water)
            objects.append(water)
    report = dict(terrain.report)
    report["vertices"] = len(arrays["points"])
    report["triangles"] = int((arrays["sizes"] - 2).sum())
    report["seconds"]["blender_mesh"] = round(time.perf_counter() - start, 2)
    report["seconds"]["total"] = round(sum(report["seconds"].values()), 2)
    report["seed"] = seed
    report["notes"] = list(p.notes) + _advice(p, terrain, haze)
    return {"objects": objects, "report": report, "sampler": terrain.sampler}


def _advice(p: TerrainParams, terrain: Terrain, haze) -> list[str]:
    notes = []
    if p.visibility is not None and haze is None:
        notes.append("No sky was set, so there is no haze. Call geosky.scene.set_sky before building terrain.")
    if p.stage_radius > 0 and terrain.report["stage_slope_deg"] > p.stage_slope + 6:
        notes.append("The stage is uneven. Raise stage_radius or lower micro_relief.")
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


def _water_object(arrays: dict, level: float):
    """Level surface over all ground that lies below ``level``, with the depth stored per vertex."""
    import bpy
    from .terrain_material import DEPTH

    points, sizes, corners = arrays["points"], arrays["sizes"], arrays["corners"]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    face = np.repeat(np.arange(len(sizes)), sizes)
    low = np.minimum.reduceat(points[corners, 2], starts)
    keep = low < level + 0.02
    if not keep.any():
        return None
    kept_corners = corners[keep[face]]
    used, compact = np.unique(kept_corners, return_inverse=True)
    flat = points[used].copy()
    depth = np.maximum(level - flat[:, 2], 0.0)
    flat[:, 2] = level + rim_rise(flat[:, 0], flat[:, 1], 0.003)
    mesh = _mesh("water", flat, sizes[keep], compact.ravel())
    mesh.attributes.new(DEPTH, "FLOAT", "POINT").data.foreach_set("value", depth.astype(np.float32))
    return bpy.data.objects.new("water", mesh)
