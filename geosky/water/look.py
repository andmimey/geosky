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
FORMED = "geosky_formed"      # 1 where the mesh itself has the shape of the water, as in a breaking wave
MILK = "geosky_milk"          # share of fine bubbles in the water, which make it pale
FROTH = "geosky_froth"        # where the foam at a point came from: along the crests and across them, in meters
RING = "geosky_ring"          # way and strength of the ripples that a stone throws back, and how far away it is
LEE = "geosky_lee"            # share of the wind that reaches a point behind what stands in the water
DRIFT = "geosky_drift"        # for a river, like FROTH half a round later; the picture changes over from one to the other
SHARE = "geosky_share"        # how far it has changed over
RUFFLE = "geosky_ruffle"      # how strong the small ripples of a river are

FOAM = (0.80, 0.83, 0.84)
BUBBLES = (0.30, 0.46, 0.44)  # water full of fine bubbles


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
    formed: bool = False             # and those of geosky.water.breakers: crests that curl over, bubbles, foam that is carried along
    rings: bool = False              # the surface carries RING and LEE, for things that stand in still water
    runs: bool = False               # the surface is a river's from geosky.water.river: ripples and foam go along with the water
    seed: int = 0
    river: dict | None = None        # for a river: its "width", "white_water", and "bars" for one laid out in pools and runs


def mesh(name: str, points: np.ndarray, sizes: np.ndarray, corners: np.ndarray, layers: dict):
    """A water surface as a mesh with the layers its material reads."""
    from ..ground.terrain import _attribute, _mesh

    made = _mesh(name, points, sizes, corners)
    for key, attribute in (("depth", DEPTH), ("open", OPEN), ("foam", SURF), ("formed", FORMED), ("milk", MILK), ("lee", LEE), ("share", SHARE), ("ruffle", RUFFLE)):
        if key in layers:
            _attribute(made, attribute, layers[key])
    for key, attribute in (("rest", REST), ("tilt", TILT), ("froth", FROTH), ("drift", DRIFT), ("ring", RING)):
        if key not in layers:
            continue
        flat = np.zeros((len(points), 3), np.float32)
        flat[:, :layers[key].shape[1]] = layers[key]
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
    if look.rings:
        ruffled = g.mul(ruffled, g.attribute(LEE))
    if look.runs:
        sx, sy, curve, caps, unseen = _carried_waves(g, look, name, g.attribute(RUFFLE))
    else:
        sx, sy, curve, caps, unseen = _waves(g, look, name, x, y, ruffled)
    if look.rings:
        rx, ry = _thrown_back(g, look, x, y)
        sx, sy = g.add(sx, rx), g.add(sy, ry)
    if look.laid:
        tx, ty, _ = g.split(g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=TILT).outputs["Vector"])
        sx, sy = g.add(sx, tx), g.add(sy, ty)

    # ------------------------------------------------------------------ which way the surface faces
    if look.laid and not look.formed:
        up = (0.0, 0.0, 1.0)
        facing = g.vector("NORMALIZE", g.combine(g.mul(sx, -1.0), g.mul(sy, -1.0), 1.0))
    else:
        up = g.geometry("Normal")
        if look.formed:
            own = g.attribute(FORMED)
            up = g.vector("NORMALIZE", g.vector("ADD", g.vector("SCALE", up, scale=own), g.combine(0.0, 0.0, g.sub(1.0, own))))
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
    deep = g.vector("MULTIPLY", own, tuple(float(v) for v in look.optics.deep))
    if look.formed:
        milk = g.attribute(MILK)
        deep = g.mix(g.mul(milk, 0.62), deep, BUBBLES)
        g.plug(bent.inputs["Color"], g.vector("SCALE", left(out_way), scale=g.sub(1.0, g.mul(milk, 0.75))))
    g.plug(body.inputs["Color"], deep)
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
    white, froth = (_lace if look.formed else _foam)(g, look, x, y, caps, broken, up)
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


def _vector(g, name: str):
    return g.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=name).outputs["Vector"]


def _thrown_back(g, look: Look, x, y):
    """Slope of the ripples around things in still water: thrown back, close together at the edge and lost after a stride, never an even ring."""
    east, north, gap = g.split(_vector(g, RING))
    sea = look.waves.sea
    uneven = g.noise(g.combine(x, y, 0.35 * look.time), 2.1, 2.0, 0.5)
    broken = g.step(g.noise(g.combine(x, y, 0.9 * look.time + 9.0), 5.0, 2.0, 0.5), 0.36, 0.62, 0.15, 1.0)
    slope = 0.0
    for length, share, pace in ((0.17, 0.6, 0.52), (0.075, 0.5, 0.36)):
        k = 2.0 * np.pi / length
        phase = g.add(g.mul(gap, k), g.mul(uneven, 9.0), -k * pace * look.time)
        slope = g.add(g.mul(g.math("SINE", phase), g.math("EXPONENT", g.mul(gap, -0.36 / length)), share), slope)
    amount = g.mul(slope, broken, float(0.24 * np.clip(sea.wind / 3.0, 0.15, 1.3)))
    # Water climbs a little at the edge of a stone.
    foot = g.mul(g.math("EXPONENT", g.mul(gap, -1.0 / 0.012)), -0.45)
    amount = g.add(amount, foot)
    return g.mul(east, amount), g.mul(north, amount)


def _carried_waves(g, look: Look, name: str, ruffle):
    """Like :func:`_waves` for a river: the small waves lie twice where the water has carried them, and the picture changes over from one to the other before
    the differences in speed have torn it."""
    share = g.attribute(SHARE)
    other = g.sub(1.0, share)
    # Two patterns that have nothing to do with each other are flatter together than each alone.
    even = g.math("DIVIDE", 1.0, g.math("SQRT", g.add(g.mul(share, share), g.mul(other, other))))
    sums, square = [0.0, 0.0], 0.0
    for number, (place, part) in enumerate(((FROTH, other), (DRIFT, share))):
        x, y, _ = g.split(_vector(g, place))
        sx, sy, _, _, unseen = _waves(g, look, f"{name}_{number}", x, y, ruffle)
        weight = g.mul(part, even)
        sums = [g.add(g.mul(one, weight), total) for one, total in zip((sx, sy), sums)]
        square = g.add(g.mul(unseen, weight, weight), square)
    return sums[0], sums[1], 0.0, None, square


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
        calm = left if long else (g.step(left, 0.0, 0.6, 0.75 if look.formed else 0.35, 1.0) if look.laid else 1.0)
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


def _lace(g, look: Look, x, y, caps, broken, up):
    """Foam that is carried along. Fresh it is thick and lumpy. As it ages holes open in it, round ones first, until only a lace of threads is
    left, and that parts into shreds. Returns its cover and its shader."""
    amount = g.mul(g.attribute(SURF), look.foam)
    if caps is not None:
        amount = g.math("MAXIMUM", amount, g.mul(caps, look.foam))
    along, across, _ = g.split(_vector(g, FROTH))
    if look.runs:
        # Foam changes over where it is thin, so the two patterns are not seen to melt into each other.
        ax, ay, _ = g.split(_vector(g, DRIFT))
        turned = g.add(g.attribute(SHARE), g.mul(g.sub(g.noise(g.combine(x, y, 0.0), 2.3, 3.0, 0.6), 0.5), 0.8))
        amount = g.mul(amount, g.step(g.math("ABSOLUTE", g.sub(turned, 0.5)), 0.0, 0.11, 0.22, 1.0))
        turned = g.step(turned, 0.4999, 0.5001)
        along, across = g.mix_value(turned, along, ax), g.mix_value(turned, across, ay)
    flat = g.combine(along, g.mul(across, 0.72), 0.05 * look.time)
    half = (0.5, 0.5, 0.5)
    bend = lambda scale, size: g.vector("SCALE", g.vector("SUBTRACT", g.noise(flat, scale, 2.0, 0.5, color=True), half), scale=size)
    flat = g.vector("ADD", g.vector("ADD", flat, bend(0.55, 0.9)), bend(2.6, 0.16))
    # Threads between round holes of four sizes. Holes differ in size from place to place.
    wide = g.noise(flat, 0.42, 3.0, 0.55)
    solid = g.mul(g.sub(wide, 0.5), 0.95)
    for scale, thick, share in ((1.1, 0.30, 0.34), (2.9, 0.34, 0.30), (7.5, 0.36, 0.24), (19.0, 0.40, 0.16)):
        edge = g.voronoi(flat, scale, feature="DISTANCE_TO_EDGE")
        solid = g.add(solid, g.mul(g.step(edge, 0.0, thick, 1.0, 0.0), share))
    shreds = g.noise(flat, 2.1, 5.0, 0.62)
    solid = g.add(solid, g.mul(g.sub(shreds, 0.5), 0.34))
    # The share of the water that is white grows with the amount: threads first, holes last. Between threads lies a film of single bubbles.
    full = g.add(solid, g.mul(amount, 0.84), g.step(amount, 0.55, 0.95, 0.0, 0.32))
    film = g.mul(g.step(full, 0.62, 1.00), g.step(g.noise(flat, 42.0, 2.0, 0.6), 0.36, 0.66), 0.42)
    white = g.mul(g.math("MAXIMUM", g.step(full, 0.86, 1.14), film), g.step(amount, 0.015, 0.10))
    if broken is not None:
        white = g.math("MAXIMUM", white, broken)
    # Thick foam is a heap of bubbles and clots, in heads of every size.
    thick, own = g.step(amount, 0.50, 0.95), g.combine(along, across, 0.11 * look.time)
    clots = [g.voronoi(own, scale, feature="SMOOTH_F1") for scale in (3.4, 9.0, 24.0)]
    grain = g.noise(own, 60.0, 3.0, 0.65)
    shade = g.mul(g.step(clots[0], 0.15, 0.75, 1.04, 0.80), g.step(clots[1], 0.15, 0.75, 1.03, 0.80), g.step(clots[2], 0.15, 0.75, 1.02, 0.86))
    heads = g.add(g.mul(clots[0], -0.085), g.mul(clots[1], -0.042), g.mul(clots[2], -0.017), 0.065)
    relief = g.add(g.mul(heads, g.step(thick, 0.0, 1.0, 0.12, 1.0)), g.mul(shreds, 0.02), g.mul(grain, 0.004))
    froth = g.node("ShaderNodeBsdfDiffuse")
    g.plug(froth.inputs["Color"], g.scale_color(FOAM, g.mix_value(thick, 1.0, shade)))
    g.plug(froth.inputs["Normal"], g.bump(relief, 1.0, 0.9, up))
    # On a river foam is thin and wet, and some of the water shows through it.
    return g.mul(white, g.step(thick, 0.0, 1.0, *((0.66, 0.90) if look.runs else (0.86, 0.97)))), froth.outputs[0]


def spray_material(name: str):
    """Drops and shreds of foam in the air: white, with some of the light coming through."""
    import bpy
    from ..ground.terrain_nodes import Graph

    mat = bpy.data.materials.new(name)
    g = Graph(mat)
    front, back = g.node("ShaderNodeBsdfDiffuse"), g.node("ShaderNodeBsdfTranslucent")
    for one in (front, back):
        g.plug(one.inputs["Color"], FOAM)
    g.output(g.mix_shader(0.38, front.outputs[0], back.outputs[0]))
    return mat


def spray_object(name: str, points: np.ndarray, radii: np.ndarray):
    """Drops as a cloud of points."""
    import bpy

    cloud = bpy.data.pointclouds.new(name)
    cloud.resize(len(points))
    cloud.attributes["position"].data.foreach_set("vector", points.astype(np.float32).ravel())
    size = cloud.attributes.get("radius") or cloud.attributes.new("radius", "FLOAT", "POINT")
    size.data.foreach_set("value", radii.astype(np.float32))
    cloud.materials.append(spray_material(name))
    return bpy.data.objects.new(name, cloud)


def wet_stone(materials, plane, high: float, strength: float = 1.0) -> None:
    """Make rocks dark and shiny up to about ``high`` meters above a water level ``plane`` (height, and its rise per meter to the east and north), with an
    uneven edge, and green with algae right at the waterline."""
    from ..ground.terrain_nodes import Graph

    for mat in {m.name: m for m in materials}.values():
        g = Graph(mat, keep=True)
        faces = [n for n in g.tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"]
        if not faces:
            continue
        where = g.geometry("Position")
        x, y, z = g.split(where)
        above = g.sub(z, g.add(plane[0], g.mul(x, plane[1]), g.mul(y, plane[2])))
        uneven = g.sub(g.noise(where, 1.6 / max(high, 0.05) ** 0.5, 6.0, 0.68), 0.5)
        line = g.add(above, g.mul(uneven, 1.1 * high))
        wet = g.mul(g.step(line, 0.72 * high, 0.94 * high, 1.0, 0.0), min(strength, 1.0))
        green = g.mul(g.step(g.add(above, g.mul(uneven, 0.6 * high)), 0.12 * high, 0.45 * high, 0.55, 0.0), min(strength, 1.0))
        for face in faces:
            for name, change in (("Base Color", lambda v: g.mix(wet, v, g.vector("MULTIPLY", v, g.mix(green, (0.34, 0.34, 0.35), (0.19, 0.22, 0.12))))),
                                 ("Roughness", lambda v: g.mix_value(wet, v, 0.24))):
                socket = face.inputs[name]
                old = socket.links[0].from_socket if socket.links else (tuple(socket.default_value)[:3] if name == "Base Color" else float(socket.default_value))
                g.plug(socket, change(old))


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
