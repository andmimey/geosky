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
from .mesh import MeshParams

REFERENCE_RADIUS = 0.25   # sizes in BarkParams hold for a trunk of this radius (meters)
BURIED = MeshParams.bury  # the trunk mesh starts this far below ground (meters)
BUMP_GAIN = 1.5           # bump gives no parallax or cast shadow; steeper shading makes up for part of it


@dataclass
class Layer:
    color: S
    height: S | float
    rough: S | float
    top: S | float = 1.0   # 1 on the ridge tops and on open skin, 0 at the bottom of a furrow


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
        # Distance from the base of the branch, and what that means on the trunk: height.
        uv = g.new("ShaderNodeUVMap", uv_map="UVMap")
        self.along = g.split(S(g, uv.outputs[0], "v"))[1]
        self.height = self.along - BURIED
        # Girth of the pattern space: grows slower than the branch, so ridges get wider on
        # thick wood, and a flared base stretches the pattern sideways as real growth does.
        self.size = (self.radius / REFERENCE_RADIUS) ** p.girth_scaling
        self.girth = (self.radius / REFERENCE_RADIUS) ** (1.0 - p.girth_scaling) * REFERENCE_RADIUS
        shift = [math.modf(seed * k)[0] * 50.0 for k in (0.7548, 0.5698, 0.3819)]
        self.z = z + shift[2]
        self.point = around * self.girth + g.vec(0.0, 0.0, self.z) + (shift[0], shift[1], 0.0)
        self.lookups = 0

    def at(self, width: float, length: float | None = None, warp: S | None = None):
        """Noise coordinates in which 1 unit is ``width`` around and ``length`` along the branch."""
        length = width if length is None else length
        # A different part of noise space for every lookup keeps the layers independent.
        self.lookups += 1
        k = self.lookups
        point = self.point if warp is None else self.point + warp
        # Noise is built on a grid whose planes would show as fine level lines; turn it away.
        return self.g.turn(point * (1.0 / width, 1.0 / width, 1.0 / length)) + (k * 3.17, k * 5.23, k * 1.71)

    def cells(self, width: float, length: float, warp: S | None = None):
        """Flat coordinates for cell patterns, and the distance to their seam in cell widths.

        A cell pattern cut out of three-dimensional cells smears wherever a cell wall lies
        parallel to the surface, so cells are laid out on the unrolled surface instead. Two
        sheets, front and back, meet along two wavering lines up the branch. The caller hides
        those lines by letting a crack run there, or by leaving them empty.
        """
        g = self.g
        self.lookups += 1
        k = self.lookups
        x, y, _ = g.split(self.around)
        wave = g.noise(g.vec(k * 7.3, 0.0, self.z / (1.1 * length)), detail=3.0) - 0.5
        seam = x + y * wave * (4.0 * width) / self.girth
        front = g.op("GREATER_THAN", seam, 0.0)
        side = front * 2.0 - 1.0
        u = g.op("ARCTAN2", y * side, x * side) * self.girth
        v = self.z
        if warp is not None:
            wx, _, wz = g.split(warp)
            u, v = u + wx, v + wz
        return g.vec(u / width + front * 37.0, v / length + k * 11.0, 0.0), seam.abs() * self.girth / width


def skin(site: Site, p) -> Layer:
    """The thin bark of limbs: soft blotches, wrinkles, stripes, lenticels, peeling, scars, patches."""
    g = site.g
    blotch = g.noise(site.at(0.07, 0.13), detail=6.0, rough=0.66)
    speck = g.noise(site.at(0.0035, 0.0045), detail=2.0, rough=0.6)
    color = g.lerp(p.skin_color, p.skin_color2, blotch.step(0.36, 0.66))
    color = color * speck.linear(0.25, 0.75, 0.86, 1.14)
    height = (speck - 0.5) * 0.0003 + (blotch - 0.5) * 0.003
    rough = 0.9 - 0.55 * p.skin_gloss

    if p.patches > 0:
        color, height = _patches(site, p, color, height, speck)
    if p.stripes > 0:
        stripe = g.noise(site.at(0.022, 0.7), detail=3.0, rough=0.6).step(0.50, 0.66) * p.stripes
        color = g.lerp(color, g.color(p.stripe_color) * speck.linear(0.3, 0.7, 0.9, 1.1), stripe * 0.7)
        height = height + stripe * 0.0012
    if p.wrinkles > 0:
        line = g.noise(site.at(0.16, 0.009), detail=2.0, rough=0.55) - 0.5
        line = line * blotch.step(0.40, 0.62) * p.wrinkles
        color = color * line.linear(-0.25, 0.25, 0.55, 1.35)
        height = height + line * 0.004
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
    cw = (2.2 if diamond else 1.7) * w
    ch = cw * (1.0 if diamond else 0.7 * math.sqrt(h / w))
    q, seam = site.cells(cw, ch)
    cell = g.voronoi(q)
    dx, dy, _ = g.split(q - cell["Position"])
    rand, size, tone = g.split(cell["Color"])
    size = 0.2 + size * size * 0.8   # many short ones, a few long
    dx, dy = dx.abs() * (2.0 * cw / w) / size, dy.abs() * (2.0 * ch / h) / size ** 0.5
    # A diamond, or a dash with pointed ends.
    far = dx + dy if diamond else dx * dx + dy
    far = far + (g.noise(site.at(0.3 * w, 0.6 * h), detail=2.0) - 0.5) * 1.1
    if p.lenticel_bands > 0:
        band = g.noise(site.at(1.2, 0.07), detail=1.0) - 0.5
        rand = rand - band * (5.0 * p.lenticel_bands)
    mask = far.step(1.0, 0.55) * g.op("LESS_THAN", rand, p.lenticels) * seam.step(0.2, 0.3)
    color = g.lerp(color, g.color(p.lenticel_color) * tone.linear(0.0, 1.0, 0.7, 1.4), mask)
    return color, height + mask * p.lenticel_relief


def _peel(site: Site, p, color, height):
    """Level strips of paper with a thin lifted edge, and the fresh layer under them."""
    g = site.g
    t = g.noise(site.at(0.32, 0.028), detail=3.0, rough=0.5) * 7.0
    part = t.fract()
    # The paper has come loose only here and there.
    loose = g.noise(site.at(0.12, 0.09), detail=2.0).step(0.42, 0.60) * p.peel
    edge = part.step(0.0, 0.08) * part.step(1.0, 0.92)
    fresh = g.random(t.floor()).step(1.0 - 0.45 * p.peel, 1.0 - 0.45 * p.peel + 0.02)
    color = g.lerp(color, p.peel_color, fresh * loose.min(0.5) * 1.2 * part.step(0.0, 0.3))
    color = color * (1.0 - (1.0 - edge) * loose * 0.6)
    return color, height + (part.step(0.0, 0.10) - part) * loose * 0.0016


def _scars(site: Site, p, color, height):
    """Scars of shed branches: a low triangle with drooping ends, wrinkled inside."""
    g = site.g
    s = p.scar_size
    cw, ch = 3.0 * s, 2.0 * s
    q, seam = site.cells(cw, ch)
    cell = g.voronoi(q, randomness=0.5)
    dx, dy, _ = g.split(q - cell["Position"])
    rand, size, _ = g.split(cell["Color"])
    ragged = g.noise(site.at(0.022, 0.010), detail=5.0, rough=0.68) - 0.5
    scale = size.linear(0.0, 1.0, 0.35, 1.0) * (0.5 * s)
    x = dx.abs() * cw / scale + ragged * 0.25
    y = dy * ch / scale + ragged * 0.45
    top = y - (0.36 - 0.50 * x)
    bottom = -0.14 - 0.02 * x - y
    shape = top.max(bottom)
    keep = g.op("LESS_THAN", rand, p.scars) * seam.step(0.45, 0.55)
    mask = shape.step(0.05, -0.05) * keep
    halo = shape.step(0.7, 0.0) * keep
    color = color * halo.linear(0.0, 1.0, 1.0, 0.75)
    color = g.lerp(color, g.color(p.scar_color) * ragged.linear(-0.2, 0.2, 0.4, 2.2), mask)
    folds = g.op("SINE", (y - x * 0.3) * 30.0) * 0.0008
    height = height + halo * 0.004 + (folds + ragged * 0.008) * mask
    # The same dark, wrinkled bark rings the foot of every side branch.
    reach = 0.16 + site.radius * 4.0
    ring = (site.along + ragged * reach).step(1.3 * reach, 0.8 * reach) * site.order.step(0.4, 0.6)
    ring = ring * min(1.0, 2.0 * p.scars)
    return g.lerp(color, g.color(p.scar_color) * ragged.linear(-0.2, 0.2, 0.6, 1.8), ring), height


def _patches(site: Site, p, color, height, speck):
    """Flaking skin: three fallen layers, each with its own outline, color and step in height."""
    g = site.g
    w = p.patch_size
    warp = g.noise(site.at(w * 0.8, w * 0.8 * math.sqrt(p.patch_stretch)), detail=3.0, color=True)
    warp = (warp - (0.5, 0.5, 0.5)) * (w * 0.6)
    colors = p.patch_colors
    # Limbs outgrow their skin faster than the trunk and show more of the fresh layers.
    limb = site.radius.linear(0.14, 0.05, 0.0, 0.07)
    # Threshold for each layer: the freshest one covers least.
    for i, (share, tint) in enumerate(zip((1.0, 0.62, 0.40), colors)):
        n = g.noise(site.at(w * 1.6, w * 1.6 * p.patch_stretch, warp), detail=1.5, rough=0.45)
        n = n + limb * p.patches
        cut = 0.70 - 0.32 * p.patches * share
        open_ = n.step(cut, cut + 0.010)
        rim = n.step(cut - 0.035, cut) * (1.0 - open_)
        color = color * rim.linear(0.0, 1.0, 1.0, 0.82)
        shade = g.lerp(0.62, 1.0, n.step(cut + 0.004, cut + 0.035))
        tone = g.color(tint) * speck.linear(0.25, 0.75, 0.85, 1.15) * shade
        color = g.lerp(color, tone, open_)
        height = height - open_ * p.patch_step + rim * (p.patch_step * 0.5)
    return color, height


def crust(site: Site, p, under: Layer) -> Layer:
    """Old bark growing out of the skin ``under`` it."""
    g = site.g
    w, l = p.ridge_width, p.ridge_length
    fibrous = p.crust == "fibrous"
    plated = p.crust == "plated"

    warp = g.noise(site.at(2.4 * w, 0.8 * l), detail=5.0, rough=0.55, color=True) - (0.5, 0.5, 0.5)
    warp = warp * (3.0 * w * p.wander, 0.0, 0.6 * l * p.wander)
    q, seam = site.cells(w, l, warp)
    edge = g.voronoi(q, "DISTANCE_TO_EDGE")["Distance"].min(seam)
    cell = g.voronoi(q)
    rand, rand2, _ = g.split(cell["Color"])
    # Cells are stretched along the branch, which would make level cracks wider than upright
    # ones by the same factor. The direction to the neighbor cell tells which kind is near.
    across, _, _ = g.split(g.normalize(g.voronoi(q, "F2")["Position"] - cell["Position"]))
    narrow = across.abs().linear(0.0, 0.9, max(1.4 * w / l, 0.2), 1.0)
    # Broken surface at two scales: chunks about a third of a ridge wide, and grain.
    chunk = g.noise(site.at(0.55 * w, 0.22 * l if not fibrous else 0.5 * l), detail=6.0, rough=0.62) - 0.5
    grain = g.noise(site.at(0.007, 0.07 if fibrous else 0.014), detail=4.0, rough=0.7) - 0.5
    patch = g.noise(site.at(5 * w, 1.3 * l), detail=3.0, rough=0.55) - 0.5

    # How far the skin has turned into crust here. Whole plates turn at slightly different times.
    if p.crust_foot > 0:
        reach = site.height + patch * (2.4 * p.crust_foot) + (rand - 0.5) * (0.9 * p.crust_foot)
        amount = reach.step(1.10 * p.crust_foot, 0.75 * p.crust_foot) * site.order.step(0.6, 0.4)
        amount = amount * site.radius.linear(p.crust_start, p.crust_full)
    else:
        amount = site.radius * (1.0 + patch * 0.9 + (rand - 0.5) * 0.25)
        amount = amount.linear(p.crust_start, p.crust_full)
    # Where crust meets skin it breaks off along a ragged line.
    present = (amount + chunk * 0.7).step(0.18, 0.30) * amount.step(0.0, 0.08)

    # Furrows between the cells, open in proportion to the amount: a steep wall below a low dome.
    gap = p.furrow_width * 0.5 * amount.linear(0.0, 1.0, 0.25, 1.0)
    x = (edge + chunk * (0.18 if not plated else 0.10)) / (gap * narrow)
    profile = x.step(0.0, 1.0) * 0.8 + edge.linear(0.0, 0.5) * 0.2
    if p.irregular > 0:
        # Some furrows close up and let neighboring ridges fuse.
        closed = g.noise(site.at(1.7 * w, 0.8 * l), detail=1.0).step(0.42, 0.62) * p.irregular
        profile = g.lerp(profile, 1.0, closed * 0.85)
    profile = g.lerp(1.0, profile, present)
    cracks = None
    if p.cross_cracks > 0:
        # Level lines of a noise field: ragged cracks that start and end anywhere.
        n = g.noise(site.at(1.1 * w, 0.16 * l if not plated else 0.6 * l, warp), detail=4.0, rough=0.6)
        cracks = (n - 0.5).abs().step(0.045 * p.cross_cracks, 0.0) * profile
    depth = site.size.min(1.5) * p.furrow_depth * amount
    # Crust stands out from the skin around it by most of its thickness.
    height = (profile - 1.0) * depth * (1.0 - 0.6 * p.lift) + depth * 0.7
    # Plates sit at different heights; lifted plates also tilt, so one laps over the next.
    height = height + (rand2 - 0.5) * (0.3 + 1.6 * p.lift) * depth * present
    if p.lift > 0:
        dx, dy, _ = g.split(q - cell["Position"])
        height = height + ((rand - 0.5) * dx - dy) * (1.6 * p.lift) * depth
    height = height + chunk * (0.9 * depth) * profile + grain * (p.grain * 5.0) * amount
    if cracks is not None:
        height = height - cracks * (0.45 * p.cross_cracks) * depth

    color = g.lerp(p.crust_color, p.crust_color2, patch.step(-0.12, 0.12) * 0.7 + (rand - 0.5) * p.plate_contrast)
    if p.flakes > 0:
        # Contour lines of a noise field make the outlines of thin layers lying on each other.
        t = g.noise(site.at(0.9 * w, (0.5 if plated else 0.7) * l, warp), detail=2.5, rough=0.45)
        t = (t + rand * 0.5) * 11.0
        part, level = t.fract(), t.floor()
        height = height + (level + part.step(0.0, 0.14) - rand * 5.5) * (p.flake_height * p.flakes) * amount
        tone = g.random(level + rand2 * 3.0)
        color = g.lerp(color, p.inner_color, tone.step(0.62, 0.70) * (0.65 * p.flakes))
        color = color * part.step(0.0, 0.10).linear(0.0, 1.0, 1.0 - 0.45 * p.flakes, 1.0)
        color = color * tone.linear(0.0, 1.0, 1.0 - 0.25 * p.flakes, 1.0 + 0.2 * p.flakes)
    color = color * rand2.linear(0.0, 1.0, 1.0 - 0.5 * p.plate_contrast, 1.0 + 0.4 * p.plate_contrast)
    # Raised spots weather pale, hollows stay dark, at both scales.
    color = color * chunk.linear(-0.2, 0.2, 0.60, 1.40) * grain.linear(-0.2, 0.2, 0.65, 1.35)
    color = g.lerp(under.color, color, present)
    # Flanks show fresh inner bark, the bottom is dark.
    color = g.lerp(color, p.inner_color, profile.step(0.85, 0.4) * 0.6 * present)
    # With bump the furrows cast no shadow on themselves, so the darkening reaches further up.
    color = g.lerp(p.furrow_color, color, profile.step(0.0, 0.6 if p.displacement == "true" else 0.8))
    if cracks is not None:
        color = g.lerp(color, p.furrow_color, cracks * (0.8 * p.cross_cracks) * present)
    height = g.lerp(under.height, height, present)
    return Layer(color, height, g.lerp(under.rough, 0.92, amount))


def netted_crust(site: Site, p, under: Layer) -> Layer:
    """Old bark as a net of thick ridges that part and join, as on an old oak, growing out of the skin.

    A thickening trunk pulls its dead bark apart. Furrows open along upright lines, each for part
    of its way, and narrower cracks part the ridges into long pieces. The bark is a stack of cork
    layers, so a furrow is cut into it like a quarry: every layer breaks off along a ragged edge of
    its own, the outer ones furthest from the furrow, and flakes of the outermost are missing
    altogether. Color follows the same layers: gray where the old surface stands, brown where it fell.
    """
    g = site.g
    w, l = p.ridge_width, p.ridge_length
    true_depth = p.displacement == "true"

    warp = g.noise(site.at(2.2 * w, 0.8 * l), detail=2.0, rough=0.5, color=True) - (0.5, 0.5, 0.5)
    warp = warp * (3.4 * w * p.wander, 0.0, 0.7 * l * p.wander)
    patch = g.noise(site.at(4.0 * w, 1.1 * l), detail=4.0, rough=0.6) - 0.5
    amount = (site.radius * (1.0 + patch * 0.9)).linear(p.crust_start, p.crust_full)

    # Distance to the nearest furrow edge, in ridge widths: above 0 on the ridges, below 0 in a furrow.
    # Two sets of narrow furrows, unlike in spacing and leaning against each other, cut the bark into
    # long pieces with pointed ends; a few wide ones run between them.
    opens = 1.35 - 0.7 * p.irregular
    away = _furrows(site, w, 1.5, l, warp, 0.47, opens, 0.24 * p.furrow_width, 0.30)
    away = away.min(_furrows(site, w, 2.1, 1.4 * l, warp, 0.47, opens, 0.24 * p.furrow_width, -0.35))
    if p.open_furrows > 0:
        away = away.min(_furrows(site, w, 2.6, 1.4 * l, warp, 0.26, p.open_furrows, 0.80 * p.furrow_width, 0.0))
    away = away + (1.0 - amount) * 0.12   # young crust is only cracked

    # The layers, from the innermost out: share of the depth, how far back from the furrow the edge
    # lies, how ragged it is, and the size of its breaks. Thick layers break off at a slope.
    depth = site.size.min(1.6) * p.furrow_depth * amount
    edges = []
    for share, back, ragged, breaks, detail in ((0.42, 0.01, 0.20, 0.40, 1.5), (0.26, 0.045, 0.32, 0.40, 2.0),
                                                (0.19, 0.075, 0.62, 0.45, 3.0), (0.13, 0.11, 0.60 + 1.1 * p.flakes, 0.65, 4.0)):
        rough = g.noise(site.at(breaks * w, 1.5 * breaks * w), detail=detail, rough=0.55) - 0.5
        edges.append((share, rough * ragged - back))

    def broken(away):
        """The share of the depth that stands at this distance from the furrow, and what is left of the outermost layer."""
        profile, outer = 0.0, None
        for share, aside in edges:
            slope = 0.012 + 0.20 * share
            outer = (away + aside).step(-slope, slope)
            profile = outer * share + profile
        return profile, outer

    profile, outer = broken(away)
    if true_depth:
        # The walls are as rough as the ridges: torn fibers, crumbs and the ends of thin cork layers. A bump there cannot stand
        # out from the trunk, or it would become a spike, so the wall itself moves to and fro. The noise is read at the place
        # on the wall, further in the deeper it is, or it would be drawn out into streaks from the top of the wall to its foot.
        on_wall = site.around * ((profile - 1.0) * depth / site.size)
        lookups, site.lookups = site.lookups, 60     # leave the places of all other noise as they are with bump
        tear = g.noise(site.at(0.0030, 0.016, on_wall), detail=4.0, rough=0.62) - 0.5
        chip = g.noise(site.at(0.0085, 0.011, on_wall), detail=3.0, rough=0.60) - 0.5
        site.lookups = lookups
        profile, outer = broken(away + tear * (0.0042 / (w * site.size)) + chip * (0.0085 / (w * site.size)))
        # Cork layers of a few millimeters end in small ledges.
        steps = profile * 9.0 + chip * 1.6
        ledge = steps.floor() + (steps - steps.floor()).step(0.30, 0.70)
        wall = profile.step(0.02, 0.14) * profile.step(0.98, 0.86)
        profile = (profile + ((ledge - chip * 1.6) / 9.0 - profile) * (0.75 * wall)).max(0.0).min(1.0)
    fallen = 1.0 - outer                     # the outermost layer is gone here
    deep = away.linear(0.0, -0.12)           # 1 in the middle of an open furrow
    present = (amount + patch * 0.5).step(0.10, 0.22) * amount.step(0.0, 0.08)
    profile = g.lerp(1.0, profile, present)

    # Level cracks break the ridges into blocks that have settled and tilted a little, and hairlines
    # divide the blocks.
    fray = (g.noise(site.at(0.30 * w), detail=4.0, rough=0.60, color=True) - (0.5, 0.5, 0.5)) * (0.50 * w)
    q, seam = site.cells(2.1 * w, 1.25 * w, warp + fray)
    block = g.voronoi(q)
    rand, rand2, turn = g.split(block["Color"])
    dx, dy, _ = g.split(q - block["Position"])
    edge = g.voronoi(q, "DISTANCE_TO_EDGE")["Distance"].min(seam)
    open_ = g.noise(site.at(1.5 * w, 1.5 * w), detail=2.0)
    crack = edge.step(0.045, 0.008) * open_.step(0.58 - 0.30 * p.cross_cracks, 0.74 - 0.30 * p.cross_cracks)
    settle = ((rand - 0.5) * 0.7 + (turn - 0.5) * dx * 0.8 - (rand2 - 0.3) * dy * 0.8) * edge.step(0.0, 0.05)
    q, seam = site.cells(0.50 * w, 0.75 * w, warp + fray)
    hair = g.voronoi(q, "DISTANCE_TO_EDGE")["Distance"].min(seam).step(0.07, 0.0)
    hair = hair * open_.step(0.62, 0.42) * p.cross_cracks
    crack = crack.max(hair * 0.55) * profile.step(0.35, 0.7) * present

    # Thin flakes lie on the ridges like torn paper, longer than wide.
    scale1 = g.noise(site.at(0.30 * w, 1.05 * w, warp), detail=5.0, rough=0.62).step(0.485, 0.505)
    scale2 = g.noise(site.at(0.13 * w, 0.50 * w), detail=4.0, rough=0.60).step(0.50, 0.53)
    flake = scale1 * 0.6 + scale2 * 0.4

    # Crumbs and torn fibers. A wall covers little of the undisplaced surface, so noise read there is
    # drawn out into streaks; reading it where the wall really is, further in, keeps it even.
    inward = site.around * ((profile - 1.0) * depth / site.size) if true_depth else None
    lump = g.noise(site.at(0.45 * w, 0.80 * w, inward), detail=3.0, rough=0.55) - 0.5
    crumb = g.noise(site.at(0.0036, 0.0080, inward), detail=4.0, rough=0.70) - 0.5
    fiber = g.noise(site.at(0.0022, 0.026, inward), detail=3.0, rough=0.6) - 0.5

    height = (profile - 1.0) * depth + away.linear(0.0, 0.5) * (0.12 * depth) + depth * 0.7
    height = height + settle * (0.16 * p.cross_cracks + 0.04) * depth * profile
    height = height + lump * (0.16 * depth) - deep * (0.18 * depth) * present
    height = height + flake * (2.4 * p.flake_height * p.flakes) * profile * present
    grit = crumb * g.lerp(0.75, 0.40, fallen) + fiber * g.lerp(0.75, 1.0, fallen)
    # Grit on a steep wall would stand out from it as long spikes.
    height = height + grit * profile.linear(0.35, 1.0, 0.25, 1.0) * (p.grain * 2.2) * amount
    height = height - crack * (0.16 * depth).min(0.0055)

    # Weathered gray outside, second color from block to block, brown where a layer has just come off.
    tone = patch.linear(-0.14, 0.14, 0.0, 0.75) + (rand - 0.5) * (1.2 * p.plate_contrast)
    color = g.lerp(p.crust_color, p.crust_color2, tone)
    fresh = g.noise(site.at(0.8 * w, 1.5 * w), detail=4.0, rough=0.6).step(0.42, 0.60)
    bare = (fallen * 0.8).max((1.0 - flake) * (1.1 * p.flakes)) * fresh.linear(0.0, 1.0, 0.25, 1.0)
    color = g.lerp(color, p.inner_color, bare * present)
    color = color * rand2.linear(0.0, 1.0, 1.0 - 0.45 * p.plate_contrast, 1.0 + 0.45 * p.plate_contrast)
    color = color * flake.linear(0.0, 1.0, 1.0 - 0.45 * p.flakes, 1.0 + 0.30 * p.flakes)
    color = color * grit.linear(-0.22, 0.22, 0.60, 1.40) * lump.linear(-0.22, 0.22, 0.85, 1.15)
    # The cork shows its yearly layers on the walls, as thin bands of lighter and darker brown.
    band = g.random(((profile + lump * 0.25) * 13.0).floor() + (rand * 9.0).floor() * 17.0)
    color = color * g.lerp(band.linear(0.0, 1.0, 0.72, 1.30), 1.0, profile.step(0.70, 0.98))
    if true_depth:
        # A wall that has stood open for years is as gray as the ridge, and only fresh breaks are brown; torn fibers catch the light.
        lookups, site.lookups = site.lookups, 70
        stood = g.noise(site.at(0.022, 0.05, on_wall), detail=4.0, rough=0.62).step(0.38, 0.60) * (1.0 - profile.step(0.80, 1.0))
        site.lookups = lookups
        color = g.lerp(color, g.color(p.crust_color2) * chip.linear(-0.2, 0.2, 0.55, 1.45), stood * 0.75)
        color = color * g.lerp(tear.linear(-0.20, 0.20, 0.50, 1.50), 1.0, profile.step(0.70, 0.98))
    color = g.lerp(under.color, color, present)
    # The walls darken with depth. With bump they cast no shadow, so the dark reaches further up.
    color = g.lerp(p.furrow_color, color, profile.step(0.0, 0.55 if true_depth else 0.90))
    color = g.lerp(color, g.color(p.furrow_color) * 0.6, crack * 0.85)
    height = g.lerp(under.height, height, present)
    # Weathered cork is chalky. Where a flake has just come off it is smoother, and so are the fibers on a wall.
    rough = g.lerp(0.96, 0.74, bare.max((1.0 - profile) * 0.8)) + grit.linear(-0.22, 0.22, 0.06, -0.06)
    return Layer(color, height, g.lerp(under.rough, rough, amount), (profile - bare * 0.25) * crack.linear(0.0, 1.0, 1.0, 0.0))


def _furrows(site: Site, width: float, spacing: float, length: float, warp, sway: float, opens: float, half: float,
             lean: float):
    """Distance to the edge of a set of upright furrows, in ridge widths of ``width`` meters.

    The furrows run ``spacing`` ridge widths apart, climb aside by ``lean`` of that over ``length``
    meters, and sway to and fro by ``sway`` of it, each on its own, so that neighbors meet and part.
    Each is open for part of its way only (``opens``: 0 hardly anywhere, 1 nearly everywhere), where it
    widens to ``half`` ridge widths on either side; toward its ends it narrows to a point.
    """
    g = site.g
    q, seam = site.cells(spacing * width, length, warp)
    x, y, _ = g.split(q)
    x = x + (site.z / length) * lean if lean else x
    away = seam * spacing - 0.03
    for step in (0.0, 1.0):   # the furrow to the left and the one to the right
        line = x.floor() + step
        aside = (g.noise(g.vec(line * 3.71, y * 1.2, line * 5.13 + 40.0), detail=1.0) - 0.5) * (2.4 * sway)
        opening = g.noise(g.vec(line * 7.31, y * 1.2, line * 3.17), detail=1.5, rough=0.4)
        opening = opening.linear(0.70 - 0.40 * opens, 1.10 - 0.40 * opens)
        away = away.min((x - line - aside).abs() * spacing - opening * half + opening.step(0.10, 0.0) * 0.5)
    return away


def weathering(site: Site, p, layer: Layer) -> Layer:
    """Lichen, algae, moss, damp and slow tone changes over the finished bark."""
    g = site.g
    normal = g.new("ShaderNodeNewGeometry")
    _, ny, nz = g.split(S(g, normal.outputs["Normal"], "v"))
    color, height, rough = layer.color, layer.height, layer.rough
    broad = g.noise(site.at(0.35, 0.8), detail=4.0, rough=0.6)
    if p.tone_variation > 0:
        color = color * broad.linear(0.3, 0.7, 1.0 - 0.6 * p.tone_variation, 1.0 + 0.6 * p.tone_variation)
        color = color * site.branch.linear(0.0, 1.0, 1.0 - 0.3 * p.tone_variation, 1.0 + 0.3 * p.tone_variation)
    shade = 1.0 - site.light.linear(0.1, 0.9)
    old = site.radius.step(0.004, 0.03)
    trunk = site.order.step(0.6, 0.4)
    foot = site.height.step(1.0, 0.0) * trunk
    netted = isinstance(layer.top, S)        # only netted crust tells ridge tops from furrows
    if p.algae > 0:
        wet = ny * 0.35 + nz * 0.15 + shade * 0.35 + foot * 0.45 + (broad - 0.5) * 1.6
        film = wet.step(0.1, 0.9) * old * p.algae
        color = g.lerp(color, color * (0.80, 1.12, 0.42) + (0.004, 0.010, 0.0), film)
        rough = g.lerp(rough, 0.70, film) if netted else rough
    if p.lichen > 0:
        spots = g.noise(site.at(0.035, 0.045), detail=6.0, rough=0.62)
        cut = 0.70 - 0.16 * p.lichen - (broad - 0.5) * 0.35
        crusted = g.op("SUBTRACT", spots, cut).step(0.0, 0.035) * old
        if netted:
            crusted = crusted * layer.top.step(0.65, 0.95)
        color = g.lerp(color, g.color(p.lichen_color) * spots.linear(0.5, 0.8, 1.15, 0.7), crusted * 0.75)
        height = height + crusted * 0.0006
        rough = g.lerp(rough, 1.0, crusted) if netted else rough
    if p.lichen_coat > 0:
        patch = g.noise(site.at(0.10, 0.20), detail=7.0, rough=0.66)
        dust = g.noise(site.at(0.0028, 0.0028), detail=2.0, rough=0.6)
        # Dusty lichens need light and rain-dry bark: ridge tops, never the bottom of a furrow.
        cut = 0.74 - 0.42 * p.lichen_coat
        coat = (patch + (dust - 0.5) * 0.10).step(cut, cut + 0.13) * old
        if netted:
            coat = coat * layer.top.step(0.65, 0.95)
        tint = g.color(p.lichen_color) * dust.linear(0.3, 0.7, 0.82, 1.18) * patch.linear(0.4, 0.7, 0.9, 1.1)
        # A thin coat lets the tones of the bark show through.
        color = g.lerp(color, g.lerp(tint, color * 1.6, 0.25), coat * 0.8)
        height = height + coat * (dust - 0.2) * 0.0010
        rough = g.lerp(rough, 1.0, coat) if netted else rough
    if p.damp > 0:
        # Rain runs down the furrows in tracks, and the bark there is the last to dry.
        track = g.noise(site.at(0.07, 0.9), detail=3.0, rough=0.55).step(0.62 - 0.30 * p.damp, 0.80 - 0.30 * p.damp)
        low = 1.0 - layer.top.step(0.35, 0.95) if netted else 1.0
        moist = track * low * old * p.damp
        color = color * (1.0 - moist * 0.45)
        rough = g.lerp(rough, 0.42, moist)
    if p.damp_foot > 0:
        damp = (site.height + (broad - 0.5) * 0.9).step(0.7, 0.0) * trunk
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
    if p.crust == "netted":
        layer = netted_crust(site, p, layer)
    elif p.crust != "none":
        layer = crust(site, p, layer)
    layer = weathering(site, p, layer)

    young = site.radius.step(0.35 * p.shoot_radius, 1.3 * p.shoot_radius)
    color = g.lerp(p.shoot_color, layer.color, young)
    height = layer.height * young
    if p.lumps > 0:
        swell = g.noise(site.at(0.15, 0.6), detail=2.0, rough=0.4) - 0.5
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
    g.put(disp.inputs["Height"], height * (p.relief * (1.0 if p.displacement == "true" else BUMP_GAIN)))
    g.links.new(bsdf.outputs[0], out.inputs["Surface"])
    g.links.new(disp.outputs[0], out.inputs["Displacement"])
    mat.displacement_method = "BOTH" if p.displacement == "true" else "BUMP"
    g.layout()
