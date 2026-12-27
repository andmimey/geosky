"""The layers of the bark shader: skin, crust and weathering, and how they are put together.

Each layer function takes the shared :class:`Site` (where on the tree are we) and returns a
:class:`Layer`: a color, a height in meters and a roughness. Heights add up to one relief that
drives bump or true displacement. Distances are in meters throughout, so a noise lookup at
``site.at(0.03, 0.2)`` has features about 3 cm wide and 20 cm long on the tree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .bark_nodes import Graph, S

REFERENCE_RADIUS = 0.25   # sizes in BarkParams hold for a trunk of this radius (meters)


@dataclass
class Layer:
    color: S
    height: S | float
    rough: S | float


class Site:
    """Coordinates and local facts shared by all layers."""

    def __init__(self, g: Graph, p, seed: int):
        self.g = g
        rest = g.attribute("gs_rest", "v")
        self.radius = g.attribute("gs_radius").max(0.0005)
        self.order = g.attribute("gs_order")
        self.light = g.attribute("gs_light")
        self.branch = g.attribute("gs_branch")
        _, _, z = g.split(rest)
        around = g.normalize(rest * (1.0, 1.0, 0.0))
        if abs(p.twist) > 1e-3:
            around = g.rotate_z(around, z * p.twist)
        self.around = around
        # Height above the branch base. On the trunk the mesh starts a little below ground.
        uv = g.new("ShaderNodeUVMap", uv_map="UVMap")
        self.along = g.split(S(g, uv.outputs[0], "v"))[1]
        # Girth of the pattern space: grows slower than the branch, so ridges get wider on
        # thick wood, and a flared base stretches the pattern sideways as real growth does.
        self.size = (self.radius / REFERENCE_RADIUS) ** p.girth_scaling
        girth = (self.radius / REFERENCE_RADIUS) ** (1.0 - p.girth_scaling) * REFERENCE_RADIUS
        shift = (math.modf(seed * 0.7548)[0] * 40.0, math.modf(seed * 0.5698)[0] * 40.0, math.modf(seed * 0.3819)[0] * 60.0)
        self.point = around * girth + g.vec(0.0, 0.0, z) + shift
        self.lookups = 0

    def at(self, width: float, length: float | None = None, warp: S | None = None):
        """Pattern coordinates in which 1 unit is ``width`` around and ``length`` along the branch."""
        length = width if length is None else length
        # A different part of noise space for every lookup keeps the layers independent.
        self.lookups += 1
        k = self.lookups
        point = self.point if warp is None else self.point + warp
        return point * (1.0 / width, 1.0 / width, 1.0 / length) + (k * 3.17, k * 5.23, k * 1.71)

    def decal(self, cell: S, position: S, width: float, length: float):
        """Meters from the center of a Voronoi cell: (around the branch, along it, into it)."""
        g = self.g
        offset = (cell - position) * (width, width, length)
        dx, dy, _ = g.split(self.around)
        _, _, up = g.split(offset)
        side = g.dot(offset, g.vec(dy * -1.0, dx, 0.0))
        return side, up, g.dot(offset, self.around)


def _mean(v: S) -> S:
    x, y, z = v.g.split(v)
    return (x + y + z) / 3.0


def skin(site: Site, p) -> Layer:
    """The thin bark of limbs: soft blotches, wrinkles, stripes, lenticels, peeling, scars, patches."""
    g = site.g
    blotch = g.noise(site.at(0.07, 0.16), detail=5.0, rough=0.62)
    speck = g.noise(site.at(0.004, 0.005), detail=2.0, rough=0.6)
    color = g.lerp(p.skin_color, p.skin_color2, blotch.step(0.40, 0.62))
    color = color * speck.linear(0.25, 0.75, 0.80, 1.20)
    height = (speck - 0.5) * 0.0006
    rough = 0.9 - 0.55 * p.skin_gloss

    if p.patches > 0:
        color, height = _patches(site, p, color, height, speck)
    if p.stripes > 0:
        stripe = g.noise(site.at(0.022, 0.7), detail=3.0, rough=0.6).step(0.50, 0.66) * p.stripes
        color = g.lerp(color, g.color(p.stripe_color) * speck.linear(0.3, 0.7, 0.8, 1.2), stripe * 0.7)
        height = height + stripe * 0.0012
    if p.wrinkles > 0:
        line = g.noise(site.at(0.09, 0.006), detail=3.0, rough=0.6)
        color = color * line.linear(0.3, 0.7, 1.0 - 0.35 * p.wrinkles, 1.0 + 0.2 * p.wrinkles)
        height = height + (line - 0.5) * (0.0022 * p.wrinkles)
    if p.peel > 0:
        color, height = _peel(site, p, color, height)
    if p.lenticels > 0:
        color, height = _lenticels(site, p, color, height)
    if p.scars > 0:
        color, height = _scars(site, p, color, height)
    return Layer(color, height, rough)


def _lenticels(site: Site, p, color, height):
    """Breathing pores: small dashes or diamonds, one per cell of a stretched Voronoi pattern."""
    g = site.g
    w, h = p.lenticel_width, p.lenticel_height
    diamond = h > 0.5 * w
    fill = 0.30   # radius of a lenticel in units of its cell
    cw, ch = w / (2 * fill), h / (2 * fill)
    if diamond:
        cw, ch = cw * 1.6, ch * 2.2
    q = site.at(cw, ch)
    cell = g.voronoi(q)
    side, up, depth = site.decal(q, cell["Position"], cw, ch)
    rand, size, _ = g.split(cell["Color"])
    if diamond:
        far = side.abs() / (0.5 * w) + up.abs() / (0.5 * h)
    else:
        far = g.length(g.vec(side / (0.5 * w), up / (0.5 * h), depth / (0.5 * w)))
    keep = 0.15 + 0.85 * p.lenticels
    if p.lenticel_bands > 0:
        band = g.noise(g.vec(0.0, 0.0, g.split(site.at(1.0, 0.06))[2]) + site.at(0.5, 1.0) * (1.0, 1.0, 0.0), detail=1.0)
        rand = rand + (0.5 - band) * (2.6 * p.lenticel_bands)
    mask = far.step(1.0, 0.75) * size.linear(0.0, 1.0, 0.55, 1.0) * g.op("LESS_THAN", rand, keep)
    color = g.lerp(color, g.color(p.lenticel_color) * size.linear(0.0, 1.0, 0.7, 1.4), mask)
    return color, height + mask * p.lenticel_relief


def _peel(site: Site, p, color, height):
    """Level strips of paper with a thin lifted edge, and the fresh layer under them."""
    g = site.g
    t = g.noise(site.at(0.16, 0.03), detail=4.0, rough=0.55) * 9.0
    part = t.fract()
    edge = part.step(0.0, 0.10) * part.step(1.0, 0.90)
    fresh = g.random(t.floor()).step(1.0 - 0.45 * p.peel, 1.0 - 0.45 * p.peel + 0.02)
    color = g.lerp(color, p.peel_color, fresh * 0.55 * part.step(0.0, 0.3))
    color = color * edge.linear(0.0, 1.0, 1.0 - 0.45 * p.peel, 1.0)
    return color, height + (part.step(0.0, 0.12) - part) * (0.0014 * p.peel)


def _scars(site: Site, p, color, height):
    """Scars of shed branches: a lens with two drooping eyebrow lines."""
    g = site.g
    s = p.scar_size
    cw, ch = 2.2 * s, 2.6 * s
    q = site.at(cw, ch)
    cell = g.voronoi(q, randomness=0.8)
    side, up, depth = site.decal(q, cell["Position"], cw, ch)
    rand, size, _ = g.split(cell["Color"])
    ragged = g.noise(site.at(0.02, 0.012), detail=4.0, rough=0.65) - 0.5
    scale = size.linear(0.0, 1.0, 0.45, 1.0) * (0.5 * s)
    x = side.abs() / scale
    y = up / scale + ragged * 0.35
    # The brow falls away to both sides; its thickness runs out toward the ends.
    brow = (y + x * x * 0.35 + x * 0.25 - 0.12).abs() - (1.0 - x) * 0.30
    eye = g.length(g.vec(x * 1.5, y * 3.0 + 0.2)) - 0.55
    shape = brow.min(eye * 0.5) + ragged * 0.2
    near = depth.abs().step(0.75 * s, 0.55 * s) * g.op("LESS_THAN", rand, p.scars)
    mask = shape.step(0.06, -0.06) * near
    halo = shape.step(0.55, 0.0) * near
    color = color * halo.linear(0.0, 1.0, 1.0, 0.72)
    color = g.lerp(color, g.color(p.scar_color) * (ragged + 0.5).linear(0.3, 0.7, 0.5, 1.8), mask)
    rings = (g.length(g.vec(x, y * 1.4)) * 26.0)
    rings = g.op("SINE", rings) * 0.0008
    return color, height + halo * 0.004 + (rings + ragged * 0.006) * mask


def _patches(site: Site, p, color, height, speck):
    """Flaking skin: three fallen layers, each with its own outline, color and step in height."""
    g = site.g
    w = p.patch_size
    warp = (g.noise(site.at(w * 0.8, w * 0.8 * math.sqrt(p.patch_stretch)), detail=3.0, color=True) - (0.5, 0.5, 0.5)) * (w * 0.6)
    colors = p.patch_colors
    # Threshold for each layer: the freshest one covers least.
    for i, (share, tint) in enumerate(zip((1.0, 0.62, 0.40), colors)):
        n = g.noise(site.at(w * 1.6, w * 1.6 * p.patch_stretch, warp), detail=1.5, rough=0.45)
        cut = 0.70 - 0.32 * p.patches * share
        open_ = n.step(cut, cut + 0.010)
        rim = n.step(cut - 0.035, cut) * (1.0 - open_)
        color = color * rim.linear(0.0, 1.0, 1.0, 0.82)
        shade = g.lerp(0.62, 1.0, n.step(cut + 0.004, cut + 0.035))
        tone = g.color(tint) * speck.linear(0.25, 0.75, 0.85, 1.15) * shade
        color = g.lerp(color, tone, open_)
        height = height - open_ * p.patch_step + rim * (p.patch_step * 0.5)
    return color, height


def crust(site: Site, p, under: Layer) -> tuple[Layer, S]:
    """Old bark growing out of the skin ``under`` it. Returns the layer and how much of it shows."""
    g = site.g
    w, l = p.ridge_width, p.ridge_length
    fibrous = p.crust == "fibrous"
    plated = p.crust == "plated"

    warp = g.noise(site.at(2.4 * w, 0.9 * l), detail=2.0, color=True) - (0.5, 0.5, 0.5)
    warp = warp * (2.2 * w * p.wander, 2.2 * w * p.wander, 0.5 * l * p.wander)
    q = site.at(w, l, warp)
    edge = g.voronoi(q, "DISTANCE_TO_EDGE")["Distance"]
    cell = g.voronoi(q)
    rand, rand2, _ = g.split(cell["Color"])
    # Broken surface at two scales: chunks about a third of a ridge wide, and grain.
    chunk = g.noise(site.at(0.55 * w, 0.22 * l if not fibrous else 0.5 * l), detail=6.0, rough=0.62) - 0.5
    grain = g.noise(site.at(0.007, 0.07 if fibrous else 0.014), detail=4.0, rough=0.7) - 0.5
    patch = g.noise(site.at(5 * w, 1.3 * l), detail=3.0, rough=0.55)

    # How far the skin has turned into crust here. Whole plates turn at slightly different times.
    amount = site.radius * (1.0 + (patch - 0.5) * 0.9 + (rand - 0.5) * 0.25)
    amount = amount.linear(p.crust_start, p.crust_full)
    if p.crust_foot > 0:
        reach = site.along + (patch - 0.5) * (1.8 * p.crust_foot) + (rand - 0.5) * (0.5 * p.crust_foot)
        amount = amount * reach.step(1.35 * p.crust_foot, 0.45 * p.crust_foot) * site.order.step(0.6, 0.4)

    # Furrows between the cells, open in proportion to the amount.
    dist = edge + chunk * (0.22 if not plated else 0.14)
    gap = p.furrow_width * 0.5
    x = (dist / (amount * gap + 0.004)).clamp()
    profile = x.step(0.0, 1.0)
    if p.irregular > 0:
        # Some furrows close up and let neighboring ridges fuse.
        closed = g.noise(site.at(1.7 * w, 0.8 * l), detail=1.0).step(0.42, 0.62) * p.irregular
        profile = g.lerp(profile, 1.0, closed * 0.85)
    cracks = None
    if p.cross_cracks > 0:
        # Level lines of a noise field: ragged cracks that start and end anywhere.
        n = g.noise(site.at(1.1 * w, 0.16 * l if not plated else 0.6 * l, warp), detail=4.0, rough=0.6)
        cracks = (n - 0.5).abs().step(0.045 * p.cross_cracks, 0.0) * profile
    depth = site.size.min(1.5) * p.furrow_depth * amount
    height = (profile - 1.0) * depth + (rand2 - 0.5) * 0.3 * depth * profile
    height = height + chunk * (0.9 * depth) * profile + grain * (p.grain * 5.0) * amount
    if cracks is not None:
        height = height - cracks * (0.45 * p.cross_cracks) * depth
    if p.lift > 0:
        up = g.split(q - cell["Position"])[2]
        height = height - up * profile * (p.lift * 0.6) * depth

    color = g.lerp(p.crust_color, p.crust_color2, patch.step(0.38, 0.62) * 0.7 + (rand - 0.5) * p.plate_contrast)
    if p.flakes > 0:
        t = (g.noise(site.at(0.9 * w, 0.7 * l if not plated else 0.5 * l, warp), detail=2.5, rough=0.45) + rand * 0.5) * 11.0
        part, level = t.fract(), t.floor()
        height = height + (level + part.step(0.0, 0.14) - rand * 8.0) * (p.flake_height * p.flakes) * amount
        tone = g.random(level + rand2 * 3.0)
        color = g.lerp(color, p.inner_color, tone.step(0.62, 0.70) * (0.65 * p.flakes))
        color = color * part.step(0.0, 0.10).linear(0.0, 1.0, 1.0 - 0.45 * p.flakes, 1.0)
        color = color * tone.linear(0.0, 1.0, 1.0 - 0.25 * p.flakes, 1.0 + 0.2 * p.flakes)
    color = color * rand2.linear(0.0, 1.0, 1.0 - 0.5 * p.plate_contrast, 1.0 + 0.4 * p.plate_contrast)
    color = g.lerp(under.color, color, amount.step(0.05, 0.6))
    # Raised spots weather pale, hollows stay dark, at both scales.
    color = color * chunk.linear(-0.2, 0.2, 0.60, 1.40) * grain.linear(-0.2, 0.2, 0.65, 1.35)
    # Flanks show fresh inner bark, the bottom is dark.
    color = g.lerp(color, p.inner_color, profile.step(0.98, 0.5) * 0.6)
    color = g.lerp(p.furrow_color, color, profile.step(0.0, 0.65))
    if cracks is not None:
        color = g.lerp(color, p.furrow_color, cracks * (0.8 * p.cross_cracks))
    height = g.lerp(under.height, height, amount.step(0.0, 0.5))
    return Layer(color, height, g.lerp(under.rough, 0.92, amount)), amount


def weathering(site: Site, p, layer: Layer, cavity: S | None = None) -> Layer:
    """Lichen, algae, moss, damp and slow tone changes over the finished bark."""
    g = site.g
    normal = g.new("ShaderNodeNewGeometry")
    nx, ny, nz = g.split(S(g, normal.outputs["Normal"], "v"))
    color, height, rough = layer.color, layer.height, layer.rough
    broad = g.noise(site.at(0.35, 0.8), detail=4.0, rough=0.6)
    if p.tone_variation > 0:
        color = color * broad.linear(0.3, 0.7, 1.0 - 0.6 * p.tone_variation, 1.0 + 0.6 * p.tone_variation)
    shade = 1.0 - site.light.linear(0.1, 0.9)
    old = site.radius.step(0.004, 0.03)
    trunk = site.order.step(0.6, 0.4)
    foot = (site.along - 0.4).step(1.0, 0.0) * trunk
    if p.algae > 0:
        wet = ny * 0.35 + nz * 0.15 + shade * 0.35 + foot * 0.45 + (broad - 0.5) * 1.6
        film = wet.step(0.1, 0.9) * old * p.algae
        color = g.lerp(color, color * (0.80, 1.12, 0.42) + (0.004, 0.010, 0.0), film)
    if p.lichen > 0:
        spots = g.noise(site.at(0.035, 0.045), detail=6.0, rough=0.62)
        cut = 0.70 - 0.16 * p.lichen - (broad - 0.5) * 0.35
        crusted = g.op("SUBTRACT", spots, cut).step(0.0, 0.035) * old
        color = g.lerp(color, g.color(p.lichen_color) * spots.linear(0.5, 0.8, 1.15, 0.7), crusted * 0.75)
        height = height + crusted * 0.0006
    if p.damp_foot > 0:
        damp = (site.along - 0.4 + (broad - 0.5) * 0.9).step(0.7, 0.0) * trunk
        color = color * damp.linear(0.0, 1.0, 1.0, 1.0 - 0.55 * p.damp_foot)
    if p.moss > 0:
        tuft = g.noise(site.at(0.010), detail=3.0, rough=0.7)
        grow = foot * 0.5 + nz.max(0.0) * 0.5 + ny * 0.2 + shade * 0.15 + (broad - 0.5) * 2.0
        cover = (grow + (tuft - 0.5) * 0.5).step(1.05 - p.moss, 1.25 - p.moss) * old
        color = g.lerp(color, g.lerp((0.022, 0.035, 0.006), (0.075, 0.10, 0.018), tuft.linear(0.3, 0.7)), cover)
        height = height + cover * (tuft * 0.008 + 0.002)
        rough = g.lerp(rough, 1.0, cover)
    return Layer(color, height, rough)


def build_nodes(mat, p, seed: int = 0) -> None:
    """Fill ``mat`` with the bark shader for the parameters ``p``."""
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    g = Graph(tree)
    site = Site(g, p, seed)

    layer = skin(site, p)
    if p.crust != "none":
        layer, _ = crust(site, p, layer)
    layer = weathering(site, p, layer)

    young = site.radius.step(0.35 * p.shoot_radius, 1.3 * p.shoot_radius)
    color = g.lerp(p.shoot_color, layer.color, young)
    height = layer.height * young
    if p.lumps > 0:
        swell = g.noise(site.at(0.16, 0.35), detail=2.0, rough=0.4) - 0.5
        height = height + swell * (0.22 * p.lumps) * site.radius
    rough = g.lerp(0.85 - 0.5 * p.shoot_gloss, layer.rough, young)

    bsdf = g.new("ShaderNodeBsdfPrincipled")
    bsdf.hide = False
    g.put(bsdf.inputs["Base Color"], color)
    g.put(bsdf.inputs["Roughness"], rough)
    bsdf.inputs["Diffuse Roughness"].default_value = 0.6
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    out = g.new("ShaderNodeOutputMaterial")
    out.hide = False
    disp = g.new("ShaderNodeDisplacement")
    disp.inputs["Midlevel"].default_value = 0.0
    disp.inputs["Scale"].default_value = 1.0
    g.put(disp.inputs["Height"], height * p.relief)
    g.links.new(bsdf.outputs[0], out.inputs["Surface"])
    g.links.new(disp.outputs[0], out.inputs["Displacement"])
    mat.displacement_method = "BOTH" if p.displacement == "true" else "BUMP"
    g.layout()
