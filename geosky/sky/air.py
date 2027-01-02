"""Air as a real medium: haze, mist and fog that the scene stands in.

The land's own ``visibility`` paints haze into its materials: far hills take the color of the sky. That costs nothing, but
the sky stays as blue as before, the light stays as hard, nothing casts a shadow into the air, and there is no mist
between trunks. Here the air is a volume that the renderer traces: slabs of even haze, thinner with height. Everything
in the scene is hazed by it according to its distance, the sky pales toward the horizon and whitens around the sun, and
where light comes through gaps (a crown, a cloud edge) it shows as shafts.

    "air": "haze"                                   a hazy summer day
    "air": {"visibility": 8, "scale_height": 400}   heavier, and lying lower
    "air": {"preset": "mist"}                       a damp morning: trees fade within a few hundred meters

It costs render time: a frame takes two to four times as long, more with clouds in it. Use it when the air is part of
the picture, and the land's ``visibility`` when it is only distance.

Mist that lies in a valley or hangs on a slope has a shape: ``banks``, from :mod:`geosky.sky.mist`. Alone they leave the
haze of the land painted, and wear the same haze themselves; together with a preset or a visibility they stand in the even air.

    "air": {"banks": ["slopes"]}                    low cloud hangs in shreds on the hillsides, the air is clear
    "air": {"preset": "haze", "banks": ["valley"]}  a hazy morning with mist on the valley floor
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import mist

NAME = "geosky_air"
WAVES = (0.61, 0.55, 0.465)          # micrometers: the middle of red, green and blue


@dataclass
class AirParams(ParamSet):
    visibility: float = P(14.0, 0.05, 300.0, "How far one sees at ground level, in kilometers: the distance at which a dark hill has all but gone (a twentieth of its contrast is left). 100 is crisp mountain air, 30 to 50 an ordinary clear day, 10 to 20 summer haze, 5 heavy haze, 1 to 2 mist, under 1 fog. Things at a tenth of this distance are already visibly softer.", "air")
    scale_height: float = P(1200.0, 1.0, 8000.0, "Meters of height over which the haze thins to about a third. 1200 for the haze of a day, which reaches well above the hills; 100 to 400 for a damp layer; 10 to 80 for mist in a valley or over a field, which a hilltop or a tall crown stands out of.", "air")
    top: float | None = P(None, 1.0, 20000.0, "Height in meters above the base where the haze ends. Left empty it is three scale heights.", "air")
    base: float | None = P(None, -2000.0, 9000.0, "Height in meters of the ground the haze lies on. Left empty it is the ground at the middle of the scene. Set it to the valley floor when the camera stands on a slope above a valley full of mist.", "air")
    forward: float = P(0.7, 0.0, 0.95, "How much the haze throws light onward rather than to all sides. This is what makes the air glow around the sun and stay dull away from it, and why haze shows most when you look toward the light. Dry haze 0.6, damp haze 0.7, mist and fog 0.8 to 0.85.", "light")
    fineness: float | None = P(None, 0.0, 2.0, "How much more the haze scatters blue light than red. 1.3 is the fine dust and smoke of a dry day: far things turn warmer and dimmer and the veil over them is bluish. 0 is the white of mist and fog, whose droplets are large. Left empty it follows the visibility.", "light")
    layers: int = P(6, 2, 12, "Slabs the haze is cut into by height. More follow the thinning with height more closely.", "quality")
    banks: list | None = P(None, doc="Mist with a shape: a list of banks, each a preset name or a dict of the keys that `geosky params banks` lists: valley, slopes, gullies, veil, field. With banks and none of the keys above there is no even haze: the haze of the land stays painted.", group="banks")
    reach: float = P(12000.0, 50.0, 15000.0, "How far from the cameras banks are worked out, in meters.", "banks")
    detail: float = P(1.0, 0.2, 3.0, "Fineness of the banks. At 1 a voxel is 0.3 percent of its distance from the camera, two or three pixels of a wide picture. Twice as fine takes eight times as long and as much memory.", "banks")


PRESETS: dict[str, dict] = {
    "clear": {
        "description": "An ordinary clear day: hills 20 km off are pale but there, the sky is a little whiter near the horizon.",
        "environments": ["meadow", "mountain", "coast", "ocean", "tundra", "desert", "city", "forest", "wetland"],
        "visibility": 40.0, "scale_height": 1500.0, "forward": 0.65,
    },
    "haze": {
        "description": "Summer haze: a wood 2 km away is already gray-blue, the horizon is gone, the sky is pale and the light soft.",
        "environments": ["meadow", "coast", "city", "wetland", "forest"],
        "visibility": 14.0, "scale_height": 1200.0, "forward": 0.7,
    },
    "heavy_haze": {
        "description": "A close, sultry day or distant smoke: the far side of a field is veiled and the sun has a wide white glow.",
        "environments": ["meadow", "city", "desert", "wetland"],
        "visibility": 6.0, "scale_height": 900.0, "forward": 0.7,
    },
    "mist": {
        "description": "A damp morning: trees fade within a few hundred meters, and the sun draws shafts through crowns and gaps.",
        "environments": ["forest", "meadow", "wetland", "mountain", "coast"],
        "visibility": 1.5, "scale_height": 90.0, "forward": 0.8,
    },
    "ground_mist": {
        "description": "Shallow mist over a field or water at dawn, knee to head high: trunks stand in it, crowns are clear above.",
        "environments": ["meadow", "wetland", "tundra"],
        "visibility": 0.35, "scale_height": 2.5, "top": 12.0, "forward": 0.8,
    },
    "fog": {
        "description": "Fog: the world ends at a few hundred meters and everything near is soft and gray.",
        "environments": ["forest", "coast", "ocean", "city", "mountain", "tundra"],
        "visibility": 0.3, "scale_height": 150.0, "forward": 0.82,
    },
}


def resolve(spec) -> AirParams:
    """Parameters from a spec: a preset name, or a dict with an optional preset plus overrides."""
    spec = {"preset": spec} if isinstance(spec, str) else dict(spec or {})
    name = spec.pop("preset", "haze")
    if name not in PRESETS:
        raise ValueError(f"Unknown air preset {name!r}. Known: {sorted(PRESETS)}")
    merged = {k: v for k, v in PRESETS[name].items() if k not in ("description", "environments")}
    merged.update(spec)
    banks = merged.pop("banks", None) or None
    mist.banks_of(banks)                                  # a wrong name or key stops here
    return AirParams.from_dict({**merged, "banks": [banks] if isinstance(banks, (str, dict)) else banks})


def even(spec) -> bool:
    """Whether a spec asks for the haze that lies evenly over everything, and not for banks of mist alone."""
    if spec in (None, False):
        return False
    return not isinstance(spec, dict) or not spec.get("banks") or bool(set(spec) - {"banks", "reach", "detail"})


def tint(visibility: float, fineness: float | None) -> tuple[tuple, float]:
    """What share of each color the haze scatters, and how much denser than its green the most scattered color is.

    Fine haze scatters by a power of the wavelength (about 1.3), so blue goes first; the droplets of mist and fog are
    large against every wavelength and scatter all colors alike. Between 8 km and 1 km of visibility one turns into the other."""
    if fineness is None:
        fineness = 1.3 if visibility >= 8.0 else 1.3 * max(visibility - 1.0, 0.0) / 7.0
    strength = [(wave / WAVES[1]) ** -fineness for wave in WAVES]
    return tuple(value / max(strength) for value in strength), max(strength)


def height(p: AirParams) -> float:
    """How far over its base this air reaches, in meters."""
    return p.top if p.top is not None else 3.0 * p.scale_height


def slabs(p: AirParams, base: float) -> list[dict]:
    """The haze as slabs by height, each of one density: ``{"low", "high", "density"}`` in meters and per meter.

    The slabs hold equal shares of the haze, so they are thin near the ground, where it changes fastest. The density is
    that of green light at the ground: 3 / visibility. The lowest slab starts 30 m under the base so that a hollow is full."""
    ground = 3.0 / (p.visibility * 1000.0)
    top = height(p)
    whole = 1.0 - math.exp(-top / p.scale_height)
    edges = [0.0] + [-p.scale_height * math.log(1.0 - (i / p.layers) * whole) for i in range(1, p.layers)] + [top]
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        mean = ground * p.scale_height * (math.exp(-low / p.scale_height) - math.exp(-high / p.scale_height)) / (high - low)
        out.append({"low": base + low, "high": base + high, "density": mean})
    out[0]["low"] = base - 30.0
    return out


def let_through(p: AirParams, elevation: float) -> float:
    """Share of the light of the sky at ``elevation`` degrees that comes through this air to an eye at its base."""
    depth = sum(slab["density"] * (slab["high"] - max(slab["low"], 0.0)) for slab in slabs(p, 0.0))
    return math.exp(-depth / math.sin(math.radians(max(elevation, 0.5))))


def build(spec, base: float = 0.0, collection=None, height_at=None, views=(), seed: int = 0, painted: float | None = None, land="") -> dict:
    """Stand the current scene in the air of ``spec``. ``base`` is the height of the ground at the middle of the scene.
    Returns a report. Call it once; a second call replaces the air.

    Banks of mist need ``height_at(x, y)``, the ground for arrays of places, and ``views``, what the cameras see (:class:`geosky.sky.mist.View`).
    ``painted`` is the visibility in kilometers of the haze in the land's materials, if it has any, and ``land`` is what the land was made from."""
    import bpy

    p = resolve(spec)
    scene = bpy.context.scene
    old = bpy.data.collections.get(NAME)
    if old is not None:
        for obj in list(old.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    where = collection or old or bpy.data.collections.new(NAME)
    if where.name not in scene.collection.children and where is not scene.collection:
        scene.collection.children.link(where)
    report = _even(p, base, where) if even(spec) else {}
    if p.banks:
        report["mist"] = mist.build(mist.banks_of(p.banks), height_at or (lambda x, y: np.zeros(np.shape(x))), list(views), where, seed=seed, reach=p.reach,
                                    detail=p.detail, haze_km=None if even(spec) else painted, mark=land)
    report["notes"] = list(getattr(p, "notes", [])) + (report["mist"].pop("notes") if p.banks else [])
    return report


def _even(p: AirParams, base: float, where) -> dict:
    color, densest = tint(p.visibility, p.fineness)
    reach = 1000.0 * min(max(3.0 * p.visibility, 6.0), 80.0)       # beyond three times the visibility nothing shows
    made = slabs(p, p.base if p.base is not None else base)
    for i, slab in enumerate(made):
        _slab(f"{NAME}_{i}", slab["low"], slab["high"], reach, slab["density"] * densest, p.forward, color, where)
    depth = sum(slab["density"] * (slab["high"] - slab["low"]) for slab in made)
    return {"visibility_km": p.visibility, "scale_height": p.scale_height, "top": round(made[-1]["high"], 1),
            "color": [round(c, 3) for c in color], "slabs": len(made), "reach_km": round(reach / 1000.0, 1),
            "sun_from_overhead": round(math.exp(-depth), 3)}


def _slab(name: str, low: float, high: float, reach: float, density: float, forward: float, color, collection):
    import bpy

    mesh = bpy.data.meshes.new(name)
    x = reach
    points = [(-x, -x, low), (x, -x, low), (x, x, low), (-x, x, low), (-x, -x, high), (x, -x, high), (x, x, high), (-x, x, high)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh.from_pydata(points, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    scatter = tree.nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Color"].default_value = (*color, 1.0)
    scatter.inputs["Density"].default_value = density
    scatter.inputs["Anisotropy"].default_value = forward
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(scatter.outputs["Volume"], out.inputs["Volume"])
    if hasattr(mat, "cycles") and hasattr(mat.cycles, "homogeneous_volume"):
        mat.cycles.homogeneous_volume = True           # even inside: no stepping through it, and no noise from that
    obj.data.materials.append(mat)
    obj.hide_select = True
    return obj


def sun_disc() -> bool:
    """Let the camera see the sun's disc in the sky. The scene is lit by a lamp and the sky is drawn without its disc, so a
    camera that looks toward the sun finds nothing there to flare or to glow through haze. This adds the disc for the
    camera alone: the light stays the lamp's. False when the world has no such sky."""
    import bpy

    world = bpy.context.scene.world
    if world is None or not world.use_nodes:
        return False
    tree = world.node_tree
    sky = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeTexSky"), None)
    out = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputWorld"), None)
    if sky is None or out is None or not hasattr(sky, "sun_disc"):
        return False
    surface = next((link.from_socket for link in tree.links if link.to_node == out and link.to_socket.name == "Surface"), None)
    background = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBackground"), None)
    if surface is None or background is None:
        return False
    with_disc = tree.nodes.new("ShaderNodeTexSky")
    for name in ("sky_type", "sun_elevation", "sun_rotation", "altitude", "air_density", "aerosol_density", "ozone_density", "sun_size", "sun_intensity"):
        if hasattr(sky, name):
            try:
                setattr(with_disc, name, getattr(sky, name))
            except (AttributeError, TypeError):
                pass
    with_disc.sun_disc = True
    # Whatever turns the first sky turns this one too. A socket that is not in use yet cannot be asked for by name.
    feeds = [(link.from_socket, link.to_socket.identifier) for link in tree.links if link.to_node == sky]
    for source, identifier in feeds:
        tree.links.new(source, next(socket for socket in with_disc.inputs if socket.identifier == identifier))
    # Only what the disc adds is added, and only for the camera: the sky keeps its thin cloud and the light its lamp.
    more = tree.nodes.new("ShaderNodeVectorMath")
    more.operation = "SUBTRACT"
    tree.links.new(with_disc.outputs["Color"], more.inputs[0])
    tree.links.new(sky.outputs["Color"], more.inputs[1])
    least = tree.nodes.new("ShaderNodeVectorMath")
    least.operation = "MAXIMUM"
    tree.links.new(more.outputs["Vector"], least.inputs[0])
    least.inputs[1].default_value = (0.0, 0.0, 0.0)
    path = tree.nodes.new("ShaderNodeLightPath")
    gain = tree.nodes.new("ShaderNodeMath")
    gain.operation = "MULTIPLY"
    gain.inputs[1].default_value = background.inputs["Strength"].default_value
    tree.links.new(path.outputs["Is Camera Ray"], gain.inputs[0])
    seen = tree.nodes.new("ShaderNodeBackground")
    tree.links.new(least.outputs["Vector"], seen.inputs["Color"])
    tree.links.new(gain.outputs["Value"], seen.inputs["Strength"])
    both = tree.nodes.new("ShaderNodeAddShader")
    tree.links.new(surface, both.inputs[0])
    tree.links.new(seen.outputs["Background"], both.inputs[1])
    tree.links.new(both.outputs["Shader"], out.inputs["Surface"])
    return True
