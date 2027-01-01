"""How water looks: the one material for ponds, lakes, the sea and rivers. Runs in Blender.

Light that meets the surface is mirrored or goes in, by the angle (Fresnel's law), and what goes in is bent. It dies away with
the length of its way to the bed and back, each color at its own rate, and the water sends a little of it back by itself
(:mod:`geosky.water.optics`). Trees, slopes and sky are mirrored because the renderer follows the light there; no picture is used. The images
in this material hold the slope of the waves, computed by :mod:`geosky.water.waves` for the moment that is shown.

Waves too small for a pixel are not drawn but widen the mirror image, by as much slope as they have, which is how the sun's glitter
spreads with distance and wind (E. Bruneton, F. Neyret and N. Holzschuch, "Real-time realistic ocean lighting using seamless transitions
from geometry to BRDF", Computer Graphics Forum 29, 2010). Their formula for the mirroring of rough water at flat angles is used here too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .optics import REFRACTION, Optics, slant
from .waves import CELLS, Waves

DEPTH = "geosky_depth"        # meters of water over the bed
REST = "geosky_still"         # where a point lies while the water is still
OPEN = "geosky_open"          # share of the open water's waves
SURF = "geosky_surf"          # foam of breaking waves, 0 to 1
TILT = "geosky_tilt"          # slope of the surf, east and north

FOAM = (0.80, 0.83, 0.84)


@dataclass
class Look:
    """Everything the material needs to know about one body of water."""

    optics: Optics
    waves: Waves
    foam: float = 1.0
    light_net: float = 0.7
    patchiness: float = 0.5
    lanes: float = 40.0              # length in meters of the smooth and ruffled patches
    time: float = 0.0
    pixel: float = 0.001             # radians of the view that one pixel takes
    sun_height: float = 0.5          # sine of the sun's elevation
    laid: bool = False               # the mesh carries the layers of geosky.water.body.surface
    seed: int = 0
    river: dict | None = None        # for a river: its "width", "white_water", and "bars" for one laid out in pools and runs


def mesh(name: str, points: np.ndarray, sizes: np.ndarray, corners: np.ndarray, layers: dict):
    """A water surface as a mesh with the layers its material reads."""
    from ..ground.terrain import _attribute, _mesh

    made = _mesh(name, points, sizes, corners)
    for key, attribute in (("depth", DEPTH), ("open", OPEN), ("foam", SURF)):
        _attribute(made, attribute, layers[key])
    for key, attribute in (("rest", REST), ("tilt", TILT)):
        flat = np.zeros((len(points), 3), np.float32)
        flat[:, :2] = layers[key]
        made.attributes.new(attribute, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", flat.ravel())
    return made


def _image(name: str, picture: np.ndarray):
    """Numbers on a grid as an image that lives in the file."""
    import bpy

    image = bpy.data.images.new(name, picture.shape[1], picture.shape[0], alpha=True, float_buffer=True, is_data=True)
    image.alpha_mode = "CHANNEL_PACKED"
    image.pixels.foreach_set(picture.astype(np.float32).ravel())
    image.pack()
    return image


def water_material(look: Look, name: str, haze: dict | None = None):
    """The material of one body of water. ``haze`` is that of the terrain, for water that belongs to it."""
    import bpy
    from ..ground.terrain_nodes import Graph

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    path = g.node("ShaderNodeLightPath").outputs
    toward = g.geometry("Incoming")
    where = g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=REST).outputs["Vector"] if look.laid else g.geometry("Position")
    x, y, _ = g.split(where)
    depth = g.math("MAXIMUM", g.attribute(DEPTH), 0.0)
    ruffled, broken = _wind_lanes(g, look, x, y)
    if look.river:
        ruffled, broken = _river_runs(g, look)
    sx, sy, curve, caps, unseen = _waves(g, look, name, x, y, ruffled)
    if look.laid:
        tx, ty, _ = g.split(g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=TILT).outputs["Vector"])
        sx, sy = g.add(sx, tx), g.add(sy, ty)

    # ------------------------------------------------------------------ which way the surface faces
    if look.laid:
        up = (0.0, 0.0, 1.0)
        facing = g.vector("NORMALIZE", g.combine(g.mul(sx, -1.0), g.mul(sy, -1.0), 1.0))
    else:
        up = g.geometry("Normal")
        push = g.combine(g.mul(sx, -1.0), g.mul(sy, -1.0), 0.0)
        level = g.vector("SUBTRACT", push, g.vector("SCALE", up, scale=g.vector("DOT_PRODUCT", push, up, output=1)))
        facing = g.vector("NORMALIZE", g.vector("ADD", up, level))
    # A slope that faces away is hidden behind its own crest: what is seen in its place just turns toward the eye.
    seen = g.vector("DOT_PRODUCT", facing, toward, output=1)
    facing = g.vector("NORMALIZE", g.vector("ADD", facing, g.vector("SCALE", toward, scale=g.math("MAXIMUM", g.sub(0.03, seen), 0.0))))
    seen = g.math("MAXIMUM", g.vector("DOT_PRODUCT", facing, toward, output=1), 0.0)
    rough = g.math("MINIMUM", g.math("POWER", g.math("MAXIMUM", unseen, 1e-8), 0.25), 0.75)       # the square root of a slope, and the renderer squares it
    mirrored = _mirroring(g, seen, unseen)

    # ------------------------------------------------------------------ light in the water
    sky = g.math("ABSOLUTE", g.vector("DOT_PRODUCT", up, toward, output=1))
    along = g.math("SQRT", g.sub(1.0, g.mul(g.sub(1.0, g.mul(sky, sky)), 1.0 / REFRACTION ** 2)))
    out_way = g.math("DIVIDE", depth, along)
    in_way = g.mul(depth, 1.0 / float(slant(look.sun_height)))
    fades = [float(v) for v in look.optics.fades]
    left = lambda way: g.combine(*(g.math("EXPONENT", g.mul(way, -f)) for f in fades))
    bent = g.node("ShaderNodeBsdfRefraction", distribution="BECKMANN")
    g.plug(bent.inputs["Color"], left(out_way))
    g.plug(bent.inputs["IOR"], REFRACTION)
    g.plug(bent.inputs["Roughness"], rough)
    g.plug(bent.inputs["Normal"], facing)
    body = g.node("ShaderNodeBsdfDiffuse")
    own = g.vector("SUBTRACT", (1.0, 1.0, 1.0), left(g.add(in_way, out_way)))
    g.plug(body.inputs["Color"], g.vector("MULTIPLY", own, tuple(float(v) for v in look.optics.deep)))
    g.plug(body.inputs["Normal"], up)
    below = g.node("ShaderNodeAddShader")
    g.tree.links.new(bent.outputs[0], below.inputs[0])
    g.tree.links.new(body.outputs[0], below.inputs[1])
    glass = g.node("ShaderNodeBsdfAnisotropic", distribution="BECKMANN")
    g.plug(glass.inputs["Color"], (1.0, 1.0, 1.0))
    g.plug(glass.inputs["Roughness"], rough)
    g.plug(glass.inputs["Normal"], facing)
    surface = g.mix_shader(mirrored, below.outputs[0], glass.outputs[0])

    # ------------------------------------------------------------------ foam
    white, froth = _foam(g, look, x, y, caps, broken, up)
    if froth is not None:
        surface = g.mix_shader(white, surface, froth)

    # Light on its way to the bed and from there back to the sky: straight through, less what the water keeps.
    down = left(in_way)
    if look.light_net > 0.0:
        down = g.vector("SCALE", down, scale=_light_net(g, look, depth, curve))
    if froth is not None:
        down = g.vector("SCALE", down, scale=g.sub(1.0, g.mul(white, 0.75)))
    through = g.node("ShaderNodeBsdfTransparent")
    g.plug(through.inputs["Color"], g.vector("SCALE", down, scale=0.96))
    from_below = g.mul(path["Is Diffuse Ray"], g.geometry("Backfacing"))
    surface = g.mix_shader(g.math("MAXIMUM", path["Is Shadow Ray"], from_below), surface, through.outputs[0])
    if haze:
        from ..ground.terrain_material import add_haze
        surface = add_haze(g, surface, haze)
    g.output(surface)
    return mat


def _wind_lanes(g, look: Look, x, y):
    """How ruffled the water is from place to place, around 1: smooth lanes and patches that drift with the wind."""
    if look.patchiness <= 0.0:
        return 1.0, None
    sea = look.waves.sea
    a = np.radians(sea.wind_toward)
    down = g.sub(g.add(g.mul(x, float(np.sin(a))), g.mul(y, float(np.cos(a)))), 0.35 * sea.wind * look.time)
    side = g.sub(g.mul(x, float(np.cos(a))), g.mul(y, float(np.sin(a))))
    lanes = g.noise(g.combine(g.mul(down, 1.0 / look.lanes), g.mul(side, 2.6 / look.lanes), 7.3 + 0.004 * look.time + look.seed % 97), 1.0, 4.0, 0.55, distortion=0.5)
    return g.mix_value(look.patchiness, 1.0, g.step(lanes, 0.40, 0.62, 0.10, 1.30)), None


def _river_runs(g, look: Look):
    """The same for a river: smooth pools and ruffled runs along its length. Also returns where it breaks into white water."""
    from ..ground.terrain_material import ALONG, BESIDE, FOAM as STEEP

    along, beside, steep = g.attribute(ALONG), g.attribute(BESIDE), g.attribute(STEEP)
    length = 1.0 / max(3.0 * look.river["width"], 6.0)
    runs = g.noise(g.combine(g.mul(along, length), g.mul(beside, 2.2 * length), 0.0), 1.0, 4.0, 0.62)
    riffle = g.step(g.add(runs, g.mul(steep, 0.4)), 0.46, 0.64, 0.25, 1.9)
    if look.river.get("bars"):
        # A deep pool mirrors the sky and the slopes, and the shallows between two pools are ruffled.
        shallow = g.step(g.attribute(DEPTH), 0.12, 0.80, 0.18, 0.0)
        riffle = g.step(g.add(runs, shallow, g.mul(steep, 0.30)), 0.49, 0.68, 0.12, 2.20)
    white = None
    if look.river["white_water"] > 0.0:
        # Streaks a few meters long, drawn out along the current.
        streaks = g.noise(g.combine(g.mul(along, 0.16), g.mul(beside, 0.55), 0.0), 1.0, 5.0, 0.68, distortion=0.4)
        white = g.step(g.add(streaks, g.mul(steep, 0.55 * look.river["white_water"])), 0.78, 0.98)
    return riffle, white


def _waves(g, look: Look, name: str, x, y, ruffled):
    """Slope of the surface east and north, how it gathers light, its whitecaps, and the mean square slope of what a pixel cannot show."""
    waves = look.waves
    pictures = waves.patch_images(foam=look.foam > 0.0)
    distance = g.node("ShaderNodeCameraData").outputs["View Distance"]
    far = g.math("LOGARITHM", g.math("MAXIMUM", distance, 0.05), float(np.e))
    left = g.attribute(OPEN) if look.laid else 1.0
    square = g.mul(ruffled, ruffled) if ruffled is not None and not isinstance(ruffled, float) else 1.0
    sx, sy, curve, caps = 0.0, 0.0, 0.0, None
    unseen = g.mul(square, waves.sea.slope_beyond(waves.finest))
    for number, (patch, picture) in enumerate(zip(waves.patches, pictures)):
        if patch.slope < 1e-7:
            continue
        c, s = float(np.cos(patch.turn)), float(np.sin(patch.turn))
        half = 0.5 / CELLS
        u = g.add(g.mul(x, c / patch.length), g.mul(y, s / patch.length), half)
        v = g.add(g.mul(y, c / patch.length), g.mul(x, -s / patch.length), half)
        tex = g.node("ShaderNodeTexImage", image=_image(f"{name}_waves_{number}", picture), interpolation="Cubic", extension="REPEAT")
        g.plug(tex.inputs["Vector"], g.combine(u, v, 0.0))
        along, beside, gather = g.split(tex.outputs["Color"])
        # Waves shorter than two pixels leave the picture, the shortest first, and their slope goes into the width of the mirror image.
        ends = [float(np.log(np.pi / (look.pixel * k))) for k in (patch.highest, patch.lowest)]
        share = g.step(far, ends[0], ends[1], 1.0, 0.0, smooth=False)
        strength = g.math("SQRT", share)
        long = patch.length > 30.0
        calm = left if long else (g.step(left, 0.0, 0.6, 0.35, 1.0) if look.laid else 1.0)
        lanes = ruffled if patch.length < 200.0 and not (long and waves.sea.fetch > 20000.0) else 1.0
        force = g.mul(calm, lanes) if not (isinstance(calm, float) and isinstance(lanes, float)) else 1.0
        amount = g.mul(strength, force)
        sx = g.add(g.mul(amount, g.add(g.mul(along, c), g.mul(beside, -s))), sx)
        sy = g.add(g.mul(amount, g.add(g.mul(along, s), g.mul(beside, c))), sy)
        unseen = g.add(unseen, g.mul(g.sub(1.0, share), patch.slope, g.mul(force, force)))
        if patch.length < 200.0:
            curve = g.add(g.mul(gather, force), curve)
        if look.foam > 0.0 and picture[..., 3].max() > 0.0:
            here = g.mul(tex.outputs["Alpha"], calm)
            caps = here if caps is None else g.math("MAXIMUM", caps, here)
    return sx, sy, curve, caps, unseen


def _mirroring(g, seen, unseen):
    """Share of the light that is mirrored, for a surface seen at the cosine ``seen`` whose small waves have the mean square slope ``unseen``."""
    slope = g.math("SQRT", g.mul(unseen, 0.5))
    power = g.mul(g.math("EXPONENT", g.mul(slope, -2.69)), 5.0)
    grazing = g.math("DIVIDE", g.math("POWER", g.math("MAXIMUM", g.sub(1.0, seen), 0.0), power), g.add(g.mul(g.math("POWER", slope, 1.5), 22.7), 1.0))
    straight = ((REFRACTION - 1.0) / (REFRACTION + 1.0)) ** 2
    return g.add(g.mul(grazing, 1.0 - straight), straight)


def _light_net(g, look: Look, depth, curve):
    """Factor on the sunlight that reaches the bed: a crest gathers light like a lens, a trough spreads it."""
    if isinstance(curve, float):
        return 1.0
    way = g.math("MINIMUM", depth, 2.0)
    focus = g.math("DIVIDE", 1.0, g.math("MAXIMUM", g.math("ABSOLUTE", g.add(g.mul(curve, way), 1.0)), 0.22))
    strength = g.mul(g.math("EXPONENT", g.mul(depth, -0.25)), look.light_net)
    return g.mix_value(strength, 1.0, g.mul(focus, 0.85))


def _foam(g, look: Look, x, y, caps, broken, up):
    """Foam: solid where it is thick, and a net of bubbles full of holes where it thins out. Returns its cover and its shader."""
    amount = None
    if look.foam > 0.0 and look.laid:
        amount = g.mul(g.attribute(SURF), look.foam)
    if caps is not None:
        amount = g.mul(caps, look.foam) if amount is None else g.math("MAXIMUM", amount, g.mul(caps, look.foam))
    if amount is None and broken is None:
        return 0.0, None
    slow = 0.06 * look.time
    flat = g.combine(x, y, slow)
    bend = g.vector("SCALE", g.vector("SUBTRACT", g.noise(flat, 1.3, 3.0, 0.6, color=True), (0.5, 0.5, 0.5)), scale=0.9)
    flat = g.vector("ADD", flat, bend)
    large = g.step(g.voronoi(flat, 1.5, feature="DISTANCE_TO_EDGE"), 0.02, 0.42)
    small = g.step(g.voronoi(flat, 6.5, feature="DISTANCE_TO_EDGE"), 0.02, 0.40)
    patches = g.noise(flat, 0.55, 5.0, 0.62)
    thins = g.add(g.mul(large, 0.36), g.mul(small, 0.26), g.mul(g.sub(patches, 0.5), 1.1), 0.22)
    white = 0.0
    if amount is not None:
        white = g.mul(g.step(g.sub(amount, thins), -0.10, 0.16), g.step(amount, 0.02, 0.14))
    if broken is not None:
        white = broken if isinstance(white, float) else g.math("MAXIMUM", white, broken)
    froth = g.node("ShaderNodeBsdfDiffuse")
    fine = g.noise(flat, 21.0, 3.0, 0.6)
    g.plug(froth.inputs["Color"], g.scale_color(FOAM, g.step(fine, 0.25, 0.7, 0.72, 1.08)))
    g.plug(froth.inputs["Normal"], g.bump(g.add(g.mul(patches, 0.12), g.mul(fine, 0.012), g.mul(small, -0.02)), 1.0, 0.7))
    return g.mul(white, 0.94), froth.outputs[0]
