"""Landforms: from terrain parameters to a stack of eroded heightfields, in pure numpy.

The land is computed on nested square grids that share a center. The widest grid covers the
horizon coarsely; each narrower one starts from its parent, adds finer noise and is eroded
again at its own scale. Rivers and ridges therefore run on without a break from the detailed
area in the middle to the distant hills.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import terrain_erosion as erosion
from .terrain_noise import billow2, fbm2, noise2, ridged2, warp2


# The mesh ends this far out, in meters.
MESH_REACH = 42000.0


@dataclass
class Grid:
    """A square heightfield. ``z[j, i]`` is the height at ``(x0 + i * cell, y0 + j * cell)``."""

    x0: float
    y0: float
    cell: float
    z: np.ndarray
    layers: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def extent(self) -> float:
        return self.cell * (self.z.shape[0] - 1)

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = self.z.shape
        return self.x0 + np.arange(nx) * self.cell, self.y0 + np.arange(ny) * self.cell

    def mesh_axes(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(*self.axes())


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sample_axes(grid: Grid, xs: np.ndarray, ys: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
    """Cubic interpolation of ``values`` (heights by default) on the lattice ``ys`` by ``xs``.

    Points outside the grid take the value at its edge.
    """
    out = grid.z if values is None else values
    for axis, pos in ((0, (ys - grid.y0) / grid.cell), (1, (xs - grid.x0) / grid.cell)):
        m = out.shape[axis]
        pos = np.clip(pos, 0.0, m - 1.0)
        i = np.clip(np.floor(pos).astype(int), 0, m - 2)
        t = (pos - i).astype(np.float32).reshape((-1, 1) if axis == 0 else (1, -1))
        p = [np.take(out, np.clip(i + k, 0, m - 1), axis=axis) for k in (-1, 0, 1, 2)]
        out = 0.5 * (2.0 * p[1] + (p[2] - p[0]) * t + (2.0 * p[0] - 5.0 * p[1] + 4.0 * p[2] - p[3]) * t * t
                     + (3.0 * (p[1] - p[2]) + p[3] - p[0]) * t * t * t)
    return out


def sample_points(grid: Grid, x: np.ndarray, y: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
    """Bilinear interpolation of ``values`` (heights by default) at scattered points."""
    v = grid.z if values is None else values
    ny, nx = v.shape
    px = np.clip((x - grid.x0) / grid.cell, 0.0, nx - 1.000001)
    py = np.clip((y - grid.y0) / grid.cell, 0.0, ny - 1.000001)
    i, j = px.astype(np.int64), py.astype(np.int64)
    tx, ty = (px - i).astype(np.float32), (py - j).astype(np.float32)
    low = v[j, i] * (1.0 - tx) + v[j, i + 1] * tx
    high = v[j + 1, i] * (1.0 - tx) + v[j + 1, i + 1] * tx
    return low * (1.0 - ty) + high * ty


# ------------------------------------------------------------------------------- landforms

def _valley(x, y, p, seed: int) -> np.ndarray:
    """0 on the floor of a broad winding valley through the origin, 1 on the high ground."""
    az = np.radians(p.view_direction)
    along = (x * np.sin(az) + y * np.cos(az)) / p.feature_size
    across = (x * np.cos(az) - y * np.sin(az)) / p.feature_size
    bend = 0.55 * noise2(along * 0.55, np.full_like(along, 3.3), seed + 71)
    bend = bend - 0.55 * noise2(np.zeros(1), np.full(1, 3.3), seed + 71)
    width = 0.75 + 0.35 * noise2(along * 0.8, np.full_like(along, 9.7), seed + 72)
    return smoothstep(0.05, 1.0, np.abs(across + bend) / width)


def _highland(x, y, p, seed: int) -> np.ndarray:
    """Relative height, about 0..1, of hills or mountains before erosion."""
    u, v = warp2(x / p.feature_size, y / p.feature_size, seed + 11, amount=0.35)
    smooth = np.clip(0.52 + 0.85 * fbm2(u, v, seed + 21, 3, gain=0.42), 0.0, None)
    domes = 1.05 * billow2(u * 0.8, v * 0.8, seed + 41, 3, gain=0.4)
    sharp = 0.80 * ridged2(u * 0.75, v * 0.75, seed + 31, 4, gain=0.45)
    rounded = 0.65 * smooth + 0.35 * domes
    land = (1.0 - p.ridge_sharpness) * rounded + p.ridge_sharpness * sharp
    # Groups of high and low ground, several features across.
    broad = 0.5 + 0.9 * fbm2(x / p.feature_size * 0.31, y / p.feature_size * 0.31, seed + 51, 2)
    land = land * (0.55 + 0.75 * np.clip(broad, 0.0, 1.2))
    if p.valley > 0.0:
        land = land * (1.0 - p.valley * (1.0 - _valley(x, y, p, seed)))
    return land


def _dunes(x, y, p, seed: int) -> np.ndarray:
    """Relative height of wind-blown dunes: long windward slopes, short steep lee slopes."""
    az = np.radians(p.wind_direction)
    down = (x * np.sin(az) + y * np.cos(az)) / p.feature_size
    side = (x * np.cos(az) - y * np.sin(az)) / p.feature_size
    total = np.zeros_like(x)
    # Sand comes to rest at the talus angle, which fixes the length of the lee slope.
    lee = float(np.clip(p.relief / (np.tan(np.radians(0.97 * p.talus_angle)) * p.feature_size), 0.06, 0.42))
    for scale, amp, k in ((1.0, 1.0, 0), (0.37, 0.16, 1)):
        # Crests wander: they run ahead where the dune is low, as real barchan ridges do.
        wander = 0.62 * fbm2(side / scale * 0.50, down / scale * 0.20, seed + 13 * k, 3, gain=0.4)
        phase = down / scale + wander + 0.37 * k
        swell = fbm2(side / scale * 0.40 + 4.0, down / scale * 0.40, seed + 7 + 13 * k, 2)
        height = np.clip(0.66 + 0.95 * swell, 0.10, 1.25)
        frac = phase - np.floor(phase)
        crest = 1.0 - lee * np.clip(height, 0.3, 1.0)
        rise = np.clip(frac / crest, 0.0, 1.0)
        fall = np.clip((1.0 - frac) / (1.0 - crest), 0.0, 1.0)
        windward = 0.55 * (0.5 - 0.5 * np.cos(np.pi * rise)) + 0.45 * rise ** 1.6
        total = total + amp * np.where(frac < crest, windward, fall) * height
    broad = fbm2(side * 0.2, down * 0.2, seed + 91, 2)
    return 0.85 * total + 0.2 * broad


def _shore(x, y, p, seed: int) -> np.ndarray:
    """Signed distance to the waterline in units of feature size, positive on land."""
    fs = p.feature_size
    wander = 0.30 * fbm2(x / fs * 0.7 + 2.0, y / fs * 0.7, seed + 61, 4, gain=0.5)
    wander = wander - 0.30 * fbm2(np.full(1, 2.0), np.zeros(1), seed + 61, 4, gain=0.5)
    near = p.shore_distance / fs
    if p.landform == "coast":
        return near - y / fs + wander
    # A long lake whose near shore passes north of the origin.
    half_length, half_width = 2.6, 0.85
    cy = near + half_width
    r = np.sqrt((x / fs / half_length) ** 2 + ((y / fs - cy) / half_width) ** 2)
    return (r - 1.0) * half_width * 0.9 + wander


def _shoreland(x, y, p, seed: int) -> np.ndarray:
    """Relative height with the water level at zero: a gentle shore, higher ground behind."""
    s = _shore(x, y, p, seed)
    hills = _highland(x, y, p, seed)
    inland = smoothstep(0.02, 1.1, s)
    land = 0.16 * np.clip(s, 0.0, 1.0) + inland * hills
    bed = -0.30 * (1.0 - np.exp(-np.clip(-s, 0.0, None) * 1.8))
    return np.where(s > 0.0, land, bed)


def base_shape(x: np.ndarray, y: np.ndarray, p, seed: int) -> np.ndarray:
    """Relative height of the chosen landform before erosion, about 0..1."""
    if p.landform == "dunes":
        return _dunes(x, y, p, seed)
    if p.landform in ("lake", "coast"):
        return _shoreland(x, y, p, seed)
    return _highland(x, y, p, seed)


# --------------------------------------------------------------------------- erosion pyramid

def _fine_noise(x, y, p, seed: int, widest: float, narrowest: float) -> np.ndarray:
    """Noise with wavelengths between ``widest`` and ``narrowest`` meters, rougher with ``roughness``.

    Amplitude falls with wavelength as in natural terrain, whose spectrum is close to a power law.
    """
    total = np.zeros_like(x, dtype=np.float32)
    wavelength, k = min(widest, p.feature_size * 0.5), 0
    while wavelength > narrowest:
        amp = 0.10 * p.roughness * p.relief * (wavelength / p.feature_size) ** 0.95
        c, s = np.cos(1.1 * k), np.sin(1.1 * k)
        octave_seed = seed + 300 + int(17 * np.log2(wavelength + 1))
        total += amp * noise2((c * x - s * y) / wavelength + 3.1 * k, (s * x + c * y) / wavelength, octave_seed)
        wavelength *= 0.52
        k += 1
    return total


def _pyramid_extents(p) -> list[float]:
    """Widths of the nested grids, from the horizon in to the detailed area."""
    widest = float(np.clip(8.0 * p.size, 12000.0, 30000.0))
    count = max(1, int(np.ceil(np.log(widest / p.size) / np.log(4.2))))
    ratio = (widest / p.size) ** (1.0 / count)
    return [p.size * ratio ** (count - i) for i in range(count + 1)]


def build_grids(p, seed: int) -> list[Grid]:
    """Nested eroded heightfields, widest first. The last one spans ``p.size``.

    The widest grid is made first and searched for a good place to stand; the land is then moved
    so that this place is the origin, and the finer grids are worked out around it.
    """
    extents = _pyramid_extents(p)
    grids: list[Grid] = []
    scale, spot = 1.0, (0.0, 0.0)
    for level, extent in enumerate(extents):
        last = level == len(extents) - 1
        # The grid next to the middle one holds the hills seen at mid distance, so it is fine too.
        n = p.resolution if level >= len(extents) - 2 and level > 0 else min(p.resolution, 385)
        grid = Grid(-extent / 2, -extent / 2, extent / (n - 1), np.zeros((n, n), np.float32))
        x, y = grid.mesh_axes()
        land_x, land_y = x + spot[0], y + spot[1]
        shape = base_shape(land_x, land_y, p, seed).astype(np.float32)
        parent = grids[-1] if grids else None
        rng = np.random.default_rng([seed & 0xFFFFFFFF, 40 + level])
        if parent is None:
            z = shape * p.relief + _fine_noise(x, y, p, seed, p.feature_size, 3.0 * grid.cell)
            z = _add_horizon(z, x, y, p, seed)
        elif p.landform == "dunes":
            z = shape * p.relief
        else:
            water_side = p.landform in ("lake", "coast")
            # Keep the waterline where it was asked for: no bending there, and its own fine profile.
            inland = smoothstep(0.03, 0.16, shape) if water_side else 1.0
            z = _bent_parent(parent, x, y, seed + level, inland)
            if water_side:
                z = shape * p.relief * (1.0 - inland) + z * inland
            z = z + _fine_noise(land_x, land_y, p, seed, 3.0 * parent.cell, 2.5 * grid.cell)
        grid.z = z.astype(np.float32)
        if p.landform == "dunes":
            grid.z = erosion.slump(grid.z, grid.cell, np.tan(np.radians(p.talus_angle)), 40 if last else 12)
        elif p.erosion > 0.0:
            scale = _erode(grid, shape, p, rng, scale, first=parent is None)
            if parent is not None:
                _keep_range(grid, parent, p)
        if p.crags > 0.0 and p.landform != "dunes":
            _add_crags(grid, land_x, land_y, p, seed, None if parent is None else parent.cell)
        if parent is not None:
            match_parent(grid, parent)
        elif p.landform not in ("lake", "coast"):
            spot = find_viewpoint(grid, p)
            grid.x0 -= spot[0]
            grid.y0 -= spot[1]
            if p.erosion > 0.0:
                factor = _relief_factor(grid, p)
                grid.z, scale = grid.z * factor, scale * factor
        grids.append(grid)
    outskirts = _outskirts(p, seed, spot, scale)
    match_parent(grids[0], outskirts)
    return [outskirts, *grids]


def _outskirts(p, seed: int, spot: tuple[float, float], scale: float) -> Grid:
    """Land beyond the eroded grids, out to the edge of the mesh. Seen only as distant outlines."""
    extent, n = 2.1 * MESH_REACH, 321
    grid = Grid(-extent / 2, -extent / 2, extent / (n - 1), np.zeros((n, n), np.float32))
    x, y = grid.mesh_axes()
    if p.landform == "dunes":
        z = np.full_like(x, 0.4 * p.relief)
    else:
        shape = base_shape(x + spot[0], y + spot[1], p, seed)
        z = _add_horizon(shape * p.relief * min(scale, 1.2), x, y, p, seed)
    if p.landform != "coast":
        z = z + rim_rise(x, y, 0.012)
    grid.z = erosion.blur(z.astype(np.float32), 1.2)
    return grid


def find_viewpoint(grid: Grid, p) -> tuple[float, float]:
    """A place near the middle with even ground, open foreground and a layered view.

    Rays are sent out around ``p.view_direction`` and followed over the land. A place scores
    for every ridge that shows behind another one and for high ground on the skyline, and loses
    for ground that rises close in front of the viewer or falls away steeply under foot.
    """
    limit = min(0.9 * p.feature_size, 0.12 * grid.extent)
    axis = np.linspace(-limit, limit, 41)
    cx, cy = (a.ravel() for a in np.meshgrid(axis, axis))
    z0 = sample_points(grid, cx, cy)
    gy, gx = np.gradient(grid.z, grid.cell)
    slope = sample_points(grid, cx, cy, np.hypot(gx, gy))
    near, far = max(0.04 * p.feature_size, 0.7 * grid.cell), 0.35 * grid.extent
    dist = np.geomspace(near, far, 40)
    score = -6.0 * slope
    typical = max(p.relief, 0.01) / p.feature_size
    for turn in (-22.0, -11.0, 0.0, 11.0, 22.0):
        az = np.radians(p.view_direction + turn)
        z = sample_points(grid, cx[:, None] + dist * np.sin(az), cy[:, None] + dist * np.cos(az))
        rise = (z - z0[:, None]) / dist
        sky = np.maximum.accumulate(rise, axis=1)
        seen = np.concatenate([np.ones((cx.size, 1), bool), rise[:, 1:] >= sky[:, :-1]], axis=1)
        ridges = (seen[:, 1:] & ~seen[:, :-1]).sum(axis=1)
        # at least the nearest ring: with small features on a coarse grid nothing else lies in front of the next rise
        blocked = np.clip(sky[:, dist < max(0.55 * p.feature_size, 1.01 * near)].max(axis=1), 0.0, None)
        score = score + (0.35 * np.minimum(ridges, 4) + np.clip(sky[:, -1] / typical, 0.0, 0.8)
                         - 2.2 * blocked / typical) / 1.7
    score = score - 0.25 * np.hypot(cx, cy) / limit
    best = int(np.argmax(score))
    return float(cx[best]), float(cy[best])


def _add_crags(grid: Grid, x, y, p, seed: int, parent_cell: float | None) -> None:
    """Break up steep faces with buttresses, gullies and level rock bands.

    The bands come from adding a wavy function of height to the height itself: where it rises
    the face steepens into a cliff, where it falls the face eases into a ledge.
    """
    # Work only with sizes this grid can carry and its parent could not.
    widest = 260.0 if parent_cell is None else 3.0 * parent_cell
    grid.z = grid.z + crag_mask(grid, p) * crag_relief(x, y, grid.z, p, seed, 3.0 * grid.cell, widest)


def crag_mask(grid: Grid, p) -> np.ndarray:
    """Where rock faces stand: 0 on gentle ground, rising to ``p.crags`` on steep slopes."""
    gy, gx = np.gradient(erosion.blur(grid.z, 1.5), grid.cell)
    start = np.tan(np.radians(max(p.rock_slope - 12.0, 8.0)))
    mask = smoothstep(start, start * 1.8, np.hypot(gx, gy)).astype(np.float32) * p.crags
    return mask * grid.layers["bare"] if "bare" in grid.layers else mask


def cliff_layers(grid: Grid, p, seed: int) -> None:
    """Add layers for steep faces, for the chutes in them and for the fans of loose stone at their feet, and those that
    ``p.snowfields`` and ``p.rockfalls`` ask for."""
    z = erosion.blur(grid.z, max(0.7, 14.0 / grid.cell))
    gy, gx = np.gradient(z, grid.cell)
    grade = np.hypot(gx, gy)
    faces = smoothstep(0.42, 0.96, grade)
    grid.layers["faces"] = faces.astype(np.float32)
    # Gather rock from chutes uphill. The farther the fall, the wider the fan at its foot.
    hollow = erosion.blur(z, 44.0 / grid.cell) - z
    # The chutes are measured before the ledges are added, which have hollows of their own.
    stream = smoothstep(0.22, 0.62, grid.layers["flow"])
    grid.layers["chute"] = smoothstep(1.0, 9.0, hollow + 4.0 * stream).astype(np.float32)
    source = faces * (0.24 + 0.76 * smoothstep(-2.0, 6.0, hollow))
    feet = smoothstep(0.14, 0.40, grade) * (1.0 - smoothstep(0.63, 0.95, grade))
    at = np.nonzero(feet > 0)
    x, y = grid.x0 + at[1] * grid.cell, grid.y0 + at[0] * grid.cell
    dx, dy = gx[at] / grade[at], gy[at] / grade[at]
    fan = np.zeros_like(grade, np.float32)
    for length in (38.0, 84.0, 156.0):
        loose = erosion.blur(source, 0.24 * length / grid.cell)
        fall = sample_points(grid, x + dx * length, y + dy * length, loose)
        fan[at] = np.maximum(fan[at], fall * (1.2 - 0.003 * length))
    grid.layers["talus"] = feet * smoothstep(0.12, 0.50, fan)
    if p.snowfields and p.snow_line is not None:
        _snow_layers(grid, p, seed, z, gx, gy, hollow)
    if p.rockfalls:
        _rockfall_layers(grid, p, seed, z, faces)


def _snow_layers(grid: Grid, p, seed: int, z, gx, gy, hollow) -> None:
    """Add layers for snow on high peaks: ``avalanche``, 1 in the gullies that it comes down; ``catch``, how many meters
    lower the snow line lies where snow gathers, and below 0 how many higher where it does not stay; and ``cornice``, 1
    where it hangs over just behind a crest.

    ``z`` are the heights without small steps, ``gx`` and ``gy`` their slopes and ``hollow`` their depth below the land around.
    """
    u, v = grid.mesh_axes()
    # Gullies, drifts and steepness over a hundred meters and more, as one small shelf does not hold a field of snow.
    basin = erosion.blur(z, 115.0 / grid.cell)
    north, east = np.gradient(basin, grid.cell)
    steep = np.hypot(north, east)
    drainage = smoothstep(0.18, 0.58, grid.layers["flow"])
    run = smoothstep(2.0, 33.0, basin - z + 13.0 * drainage)
    grid.layers["avalanche"] = erosion.blur(run, 22.0 / grid.cell).astype(np.float32)
    drift = noise2(u / 520.0, v / 520.0, seed + 954)
    catch = 440.0 * run + 510.0 * drift - 225.0 * north / (1.0 + steep)
    catch = catch - 710.0 * smoothstep(0.63, 1.43, steep)
    # Snow hangs over where the wind has come up a slope and the ground then drops away. A long slope behind a crest is not enough.
    az = np.radians(p.wind_direction)
    dx, dy = np.sin(az), np.cos(az)
    climb = gx * dx + gy * dy
    before = sample_points(grid, u - 62 * dx, v - 62 * dy, z)
    after = sample_points(grid, u + 62 * dx, v + 62 * dy, z)
    crest = smoothstep(3, 32, z - before) * smoothstep(8, 40, z - after)
    lip = crest * smoothstep(0.35, -0.21, climb)
    grid.layers["cornice"] = lip.astype(np.float32)
    # It fills the small gullies too, and the wind strips the ribs between them, high up as well.
    pocket = smoothstep(0.5, 11.0, hollow)
    rib = smoothstep(0.5, 13.0, -hollow)
    exposed = smoothstep(-0.25, 0.85, climb)
    scour = rib * (340 + 470 * exposed) * (1 - lip)
    patch = noise2(u / 142.0, v / 142.0, seed + 955)
    catch = (0.53 * catch + 255 * pocket + 125 * drainage + 270 * patch + 270 * lip
             - scour - 230 * smoothstep(0.88, 1.55, np.hypot(gx, gy)) - 85 * exposed)
    grid.layers["catch"] = catch.astype(np.float32)


def from_stage(x, y, p) -> tuple[np.ndarray, np.ndarray]:
    """Meters to the right of the stage and ahead of it, for someone who looks along ``p.view_direction``."""
    az = np.radians(p.view_direction)
    dx, dy = x - p.stage_x, y - p.stage_y
    return dx * np.cos(az) - dy * np.sin(az), dx * np.sin(az) + dy * np.cos(az)


def _rockfall_layers(grid: Grid, p, seed: int, z, faces) -> None:
    """Add layers for the places in ``p.rockfalls``: ``scar``, 1 where the rock broke away, and ``apron``, 1 where it lies."""
    u, v = grid.mesh_axes()
    right, ahead = from_stage(u, v, p)
    cracks = noise2(u / 85.0, v / 85.0, seed + 955)
    scar = np.zeros_like(z, np.float32)
    for x, y, width, length in p.rockfalls:
        r = np.hypot((right - x + 0.32 * (ahead - y)) / width, (ahead - y) / length)
        scar = np.maximum(scar, smoothstep(1.08, 0.53, r + 0.18 * cracks))
    scar *= 0.22 + 0.78 * faces
    grid.layers["scar"] = scar.astype(np.float32)
    # What lies at a place came from straight uphill, by the lie of the whole slope and not by its small steps.
    gy, gx = np.gradient(erosion.blur(z, 72.0 / grid.cell), grid.cell)
    grade = np.hypot(gx, gy)
    at = np.nonzero((grade > 0.07) & (grade < 1.20))
    dx, dy = gx[at] / grade[at], gy[at] / grade[at]
    apron = np.zeros_like(z, np.float32)
    for reach in (84.0, 157.0, 235.0, 320.0):
        loose = erosion.blur(scar, 0.32 * reach / grid.cell)
        supply = sample_points(grid, u[at] + dx * reach, v[at] + dy * reach, loose)
        apron[at] = np.maximum(apron[at], supply * (1.7 - 0.003 * reach))
    grid.layers["apron"] = apron.clip(0, 1) * (1.0 - grid.layers["scar"]) * smoothstep(1.20, 0.53, grade)


def fractures(x, y, z, cell, seed: int) -> np.ndarray:
    """Height to add on a rock face that is split by two sets of slanting joints, the wide one through its beds."""
    bend = 28.0 * noise2(x / 180.0, y / 180.0, seed + 956)
    a = noise2((x - 0.50 * y + 0.78 * z + bend) / 105.0, y / 560.0, seed + 957)
    b = noise2((y - 0.66 * x + 0.43 * z - bend) / 61.0, x / 260.0, seed + 958)
    cut = 19.0 * smoothstep(0.23, 0.015, np.abs(a)) + 8.0 * smoothstep(0.18, 0.01, np.abs(b))
    return (6.0 - cut + 12.0 * a) * smoothstep(26.0, 8.0, cell)


def ledge_height(x, y, z, cell, seed: int) -> np.ndarray:
    """Height to add on a rock face so that it stands in steps.

    Folded beds weather back to cliffs and ledges on two scales, and joints break their edges. ``cell`` is the size of
    the mesh cells at each point; steps too small for them are left out.
    """
    fold = noise2(x / 520.0, y / 520.0, seed + 940)
    joint = noise2(x / 117.0, y / 117.0, seed + 941)
    bed = z + 0.13 * x - 0.065 * y + 86.0 * fold + 14.0 * joint
    result = 0.0
    for i, (span, rise) in enumerate(((114.0, 72.0), (41.0, 17.0))):
        # Soften the riser before it gets narrower than a pair of mesh cells.
        phase = (bed / span + 0.17 * i) % 1.0
        width = np.clip(1.25 * cell / span, 0.095, 0.42)
        step = smoothstep(0.5 - width, 0.5 + width, phase) - phase
        hardness = noise2(bed / (2.4 * span), x / 310.0 + y / 470.0, seed + 942 + i)
        result += rise * step * smoothstep(-0.58, 0.32, hardness) * smoothstep(0.44, 0.14, cell / span)
    blocks = 11.0 * (np.abs(joint) - 0.24) + 4.5 * noise2(x / 31.0, y / 31.0, seed + 944)
    return result + blocks * smoothstep(22.0, 6.0, cell)


def bed_contacts(seed: int) -> np.ndarray:
    """Heights in meters of the edges between beds of rock, lowest first. Runs of thick beds give way to thinner ones."""
    rng = np.random.default_rng([seed, 945])
    spans = np.concatenate([rng.permutation([44, 69, 96, 128, 176, 83]) for _ in range(64)])
    heights = np.cumsum(spans, dtype=np.float32)
    return heights - heights[len(heights) // 2] + 23.0


STRONG_BEDS = (0.275, 0.505, 0.68)         # how high up a peak the beds lie that still stand out between fields of snow


def peak_ledge(x, y, z, cell, seed: int, chute, summit: float, avalanche=None) -> tuple[np.ndarray, np.ndarray]:
    """Height to add on the faces of high peaks, and how clearly the beds still show there, 0 to 1.

    The beds dip by six degrees and buckle gently, and two faults throw them out of line. They are lost where a
    ``chute`` (0 to 1) cuts them and toward the ``summit``, a height in meters. With ``avalanche`` (0 to 1) the peaks are
    worn by snow: three beds stand out here and there, the others hardly at all, and none where avalanches come down.
    """
    fold = noise2(x / 860.0, y / 860.0, seed + 940)
    joint = noise2(x / 117.0, y / 117.0, seed + 941)
    strike = x - 0.27 * y + 58.0 * joint
    slip = 37.0 * smoothstep(-720.0, -675.0, strike) - 24.0 * smoothstep(140.0, 218.0, strike)
    level = z + 0.098 * x - 0.045 * y + 61.0 * fold + 9.0 * joint + slip
    # Measured from the nearest edge between two beds, and zero halfway to the next on either side.
    heights = bed_contacts(seed)
    i = np.searchsorted(0.5 * (heights[1:] + heights[:-1]), level).clip(1, len(heights) - 2)
    d = level - heights[i]
    below, above = heights[i] - heights[i - 1], heights[i + 1] - heights[i]
    thin = np.minimum(below, above)
    half = np.clip(1.2 * cell, 0.09 * thin, 0.42 * thin)
    step = smoothstep(-half, half, d) - 0.5 - np.clip(d / np.where(d < 0.0, below, above), -0.5, 0.5)
    hard = smoothstep(-0.62, 0.28, noise2(level / 235.0, x / 370.0 + y / 490.0, seed + 942))
    step *= (0.58 * thin + 8.0) * hard * smoothstep(0.44, 0.14, cell / thin)
    # Broken blocks stay even where the edges of the beds are lost.
    bed = (1.0 - chute) * smoothstep(0.94 * summit, 0.65 * summit, z + 40.0 * joint)
    if avalanche is not None:
        edge = heights[i]
        strong = np.isin(edge, heights[np.abs(heights[:, None] - np.multiply(STRONG_BEDS, summit)).argmin(axis=0)])
        outcrop = smoothstep(-0.24, 0.22, noise2(x / 590.0 + edge / 320.0, y / 760.0, seed + 959))
        bed *= (0.18 + 0.82 * strong * outcrop) * (1.0 - avalanche)
    blocks = 13.0 * (np.abs(joint) - 0.24) + 5.5 * noise2(x / 31.0, y / 31.0, seed + 944)
    return step * bed + blocks * smoothstep(24.0, 6.0, cell), bed


def crag_relief(x, y, z, p, seed: int, narrowest, widest: float) -> np.ndarray:
    """Height to add on a rock face at full strength.

    ``narrowest`` is the smallest size in meters to add, one number or one per point.
    """
    change = np.zeros(np.shape(z), np.float32)
    even = np.ndim(narrowest) == 0
    wavelength, k = min(260.0, 0.25 * p.feature_size), 0
    while wavelength > np.min(narrowest):
        if wavelength <= widest:
            at = slice(None) if even else np.nonzero(narrowest < wavelength)
            u, v, w = x[at], y[at], z[at]
            crest = 1.0 - 2.0 * np.abs(noise2(u / wavelength, v / wavelength, seed + 820 + k))
            wander = noise2(u / wavelength / 3.0, v / wavelength / 3.0, seed + 860 + k)
            tilt = 0.10 * u - 0.07 * v + 0.5 * wavelength * wander
            beds = noise2((w + tilt) / (0.55 * wavelength), np.full_like(w, 3.7 * k), seed + 840)
            add = 0.085 * wavelength * crest + 0.17 * wavelength * beds
            if not even:
                add = add * smoothstep(1.0, 1.7, wavelength / narrowest[at])
            change[at] += add.astype(np.float32)
        wavelength *= 0.55
        k += 1
    return change


def rim_rise(x: np.ndarray, y: np.ndarray, slope: float) -> np.ndarray:
    """Slow climb toward the rim of the mesh, so that a raised camera does not look over its edge."""
    r = np.hypot(x, y) / MESH_REACH
    return slope * MESH_REACH * np.clip((r - 0.45) / 0.55, 0.0, 1.5) ** 2


def _add_horizon(z, x, y, p, seed: int) -> np.ndarray:
    """Distant hills around the scene, so that level ground does not end in a ruled line."""
    if p.horizon_relief <= 0.0:
        return z
    r = np.hypot(x, y)
    begin, full = 0.9 * p.size, 0.9 * p.size + 3500.0
    near = 1.0                                      # hills that stand closer are smaller across as well
    if p.horizon_distance is not None:
        begin, near, full = 0.35 * p.horizon_distance, (p.horizon_distance / full) ** 0.5, p.horizon_distance
    mask = smoothstep(begin, full, r)
    ridge = ridged2(x / (5200.0 * near), y / (5200.0 * near), seed + 777, 4, gain=0.45)
    roll = 0.5 + 0.8 * fbm2(x / (7000.0 * near), y / (7000.0 * near), seed + 778, 2)
    far = np.clip(0.55 * ridge + 0.45 * roll, 0.0, None) * p.horizon_relief
    if p.landform == "coast":
        far = far * smoothstep(0.0, 1500.0, p.shore_distance - y)
    return z + mask * far


def _erode(grid: Grid, shape: np.ndarray, p, rng, scale: float, first: bool) -> float:
    """Erode one grid in place. Returns the factor that brings the land to the asked relief."""
    cell = grid.cell
    steps = 70 if first else (24 if grid.z.shape[0] <= 385 else 14)
    rise_per_step = p.relief / 45.0
    uplift = np.clip(shape, 0.0, None) * rise_per_step
    # Rivers draining a third of a feature settle at about the mean slope of the landform.
    reference_area = (p.feature_size / 3.0) ** 2
    reference_slope = 0.55 * p.relief / p.feature_size
    strength = 1.1 * p.erosion ** 1.5 * rise_per_step / (reference_slope * reference_area ** 0.45)
    creep = p.softness * 0.022 * p.feature_size
    # Bands of strong and weak rock: strong rock stands steeper, so faces are not all alike.
    x, y = grid.mesh_axes()
    strength_noise = fbm2(x / (0.12 * p.feature_size), y / (0.12 * p.feature_size), 4021, 3, gain=0.6)
    tangent = np.tan(np.radians(p.talus_angle)) * np.clip(1.0 + 0.75 * strength_noise, 0.6, 1.7).astype(np.float32)
    kwargs = {"strength": strength, "creep": creep, "rng": rng}
    if p.landform in ("lake", "coast"):
        kwargs["sea"] = 0.0
    if first:
        grid.z = erosion.incise(grid.z, cell, uplift, steps, tangent=10.0, **kwargs)
        scale = _relief_factor(grid, p)
        z = grid.z * scale
        z = erosion.incise(z, cell, uplift * scale, 8, tangent=tangent, **kwargs)
    else:
        z = erosion.incise(grid.z, cell, uplift * scale, steps, tangent=tangent, **kwargs)
    grid.z = z
    return scale


def _bent_parent(parent: Grid, x: np.ndarray, y: np.ndarray, seed: int, strength=1.0) -> np.ndarray:
    """The parent surface, bent sideways by a few of its cells.

    On a coarse grid water can only run in eight directions, which leaves straight channels.
    Bending them before the finer erosion starts gives rivers and spurs their natural curves.
    """
    wave = 11.0 * parent.cell
    dx = fbm2(x / wave, y / wave, seed + 601, 2) * 2.6 * parent.cell
    dy = fbm2(x / wave + 40.0, y / wave, seed + 602, 2) * 2.6 * parent.cell
    return sample_points(parent, x + strength * dx, y + strength * dy)


def _core_range(values: np.ndarray, p) -> tuple[float, float]:
    """Lowest and highest ground, leaving out the extreme half percent. Water counts from its surface."""
    low, high = np.percentile(values, [0.5, 99.5])
    return (0.0 if p.landform in ("lake", "coast") else float(low)), float(high)


def _relief_factor(grid: Grid, p) -> float:
    """Factor that brings the height range around the origin to the asked relief.

    The model is linear in height, so uplift can be scaled by the same number afterwards.
    """
    x, y = grid.mesh_axes()
    middle = max(p.size, 2.5 * p.feature_size) / 2
    low, high = _core_range(grid.z[(np.abs(x) < middle) & (np.abs(y) < middle)], p)
    return p.relief / max(high - low, 1e-6)


def _keep_range(grid: Grid, parent: Grid, p) -> None:
    """Give a finer grid the height range its parent has over the same area.

    Every round of erosion also lifts the land a little; without this the finest grid would end
    up higher than asked and stand above its surroundings.
    """
    low, high = _core_range(grid.z, p)
    low_before, high_before = _core_range(sample_axes(parent, *grid.axes()), p)
    grid.z = (grid.z - low) * ((high_before - low_before) / max(high - low, 1e-6)) + low_before


def match_parent(grid: Grid, parent: Grid) -> None:
    """Fade the child into its parent over the outer part, so that no seam shows."""
    xs, ys = grid.axes()
    half = grid.extent / 2
    edge_x = 1.0 - np.abs(xs - xs[0] - half) / half
    edge_y = 1.0 - np.abs(ys - ys[0] - half) / half
    keep = smoothstep(0.0, 0.16, np.minimum(edge_x, edge_y[:, None])).astype(np.float32)
    grid.z = sample_axes(parent, xs, ys) * (1.0 - keep) + grid.z * keep
