"""Desert mountains in detail: ridges that branch down to spurs, a gully every hundred meters, beds of hard rock that stand out as
steps, and fans of gravel at the mouth of every valley. Pure numpy.

The wide grids of :mod:`geosky.ground.terrain_drawn` carry the far ranges in cells of fifty meters, and the squares of mesh round the stage
are no finer at that distance. Rain keeps cutting a slope into gullies down to about a hectare each, which takes cells of ten meters. So the
ranges in view are eroded once more on a fine grid of their own, starting from the coarse ones, and come as a mesh of their own. The land
below them is taken down out of the way.
"""

from __future__ import annotations

import numpy as np

from . import terrain_erosion as erosion
from .terrain_drawn import _ranges, draw
from .terrain_noise import fbm2, noise2
from .terrain_shape import Grid, sample_axes, sample_points, smoothstep

STEPS = 48
EDGE = 900.0               # meters in from the edge of the fine grid over which it turns into the coarse one
LEAST = 2.0                # height in meters above the plain from which on the fine mesh takes over


def carve(grids: list[Grid], p, seed: int) -> dict:
    """The ranges before the viewer: ``z`` above the plain and layers on a fine :class:`Grid`. Lowers the coarse ``grids`` below them."""
    wide = min(3.4 * p.peaks_distance, 16500.0)
    n = 2 * int(0.5 * wide / p.range_cell) + 1
    az = np.radians(p.view_direction)
    middle = np.array([np.sin(az), np.cos(az)]) * 1.72 * p.peaks_distance + [p.stage_x, p.stage_y]
    grid = Grid(float(middle[0] - wide / 2), float(middle[1] - wide / 2), float(wide / (n - 1)), np.zeros((n, n), np.float32))
    x, y = grid.mesh_axes()
    inside = _ranges(x, y, p, seed)
    coarse = sample_axes(grids[-1], *grid.axes()).astype(np.float32)
    height = max(p.horizon_relief, 1.0)
    rng = np.random.default_rng([seed & 0xFFFFFFFF, 1641])

    # The same rain and the same rise as on the coarse grid, so that the slopes come out as steep, but with room for every gully.
    lift = (smoothstep(0.02, 0.45, inside) * (0.45 + 0.75 * np.clip(0.5 + fbm2(x / 1900.0, y / 1900.0, seed + 1522, 3), 0.0, 1.2))).astype(np.float32)
    strength = 1.7 * max(p.erosion, 0.05) * height / 30.0 / (0.17 * 1.0e6 ** 0.45)
    # It begins as a swell that is highest along the middle of each range, so that the rivers run out to both sides and not into basins.
    swell = erosion.blur((inside > 0.05).astype(np.float32), 800.0 / grid.cell)
    z = (height * lift * (0.45 * swell ** 2 + 0.05 * fbm2(x / 260.0, y / 260.0, seed + 1642, 3))).astype(np.float32)
    fold = (90.0 * fbm2(x / 1700.0, y / 1700.0, seed + 1644, 2) + 0.11 * x - 0.07 * y).astype(np.float32)
    steep = np.float32(np.tan(np.radians(p.talus_angle)))
    # The main valleys on every other point first, then the gullies on all of them.
    for every, steps in ((2, 2 * STEPS // 3), (1, STEPS // 3)):
        cell, some = grid.cell * every, (slice(None, None, every),) * 2
        part = (z if every > 1 else erosion.resample(part, z.shape))[some]  # noqa: F821
        land = inside[some] > 0.02
        if every == 1:
            # Small rills to begin with, which the rain then makes into gullies.
            part = part + 9.0 * smoothstep(20.0, 120.0, part) * (fbm2(x / 68.0, y / 68.0, seed + 1647, 3) + 0.6 * noise2(x / 31.0, y / 31.0, seed + 1648)).astype(np.float32)
        part = np.where(land, np.maximum(part, 0.5), -1.0).astype(np.float32)
        for _ in range(0, steps, 2):
            # No valley may end in a hollow: water that fills one runs over its lowest rim and cuts it open.
            part = np.where(land, erosion.fill_pits(part, 0.01 * cell, 300), part).astype(np.float32)
            # Hard beds wear slowly and come to stand out as steps and ribs, soft ones between them as benches.
            bed = part + fold[some]
            hard = noise2(bed / 62.0, np.full(part.shape, 3.3), seed + 1645) + 0.55 * noise2(bed / 21.0, np.full(part.shape, 8.1), seed + 1646)
            part = erosion.incise(part, cell, lift[some] * np.float32(height / 30.0), 2, strength=strength * np.exp(-0.9 * hard).ravel(), creep=0.03 * cell,
                                  tangent=steep, rng=rng, sea=0.0)
    z = part
    z = np.clip(z, 0.0, None)
    top = float(np.percentile(z[inside > 0.3], 99.7)) if (inside > 0.3).any() else height
    z = erosion.slump(z * min(height / max(top, 1.0), 1.4), grid.cell, steep, 30)

    z = _rills(z, fold, grid, x, y, seed)

    _, area = erosion.drainage(z, grid.cell)
    flow = np.clip((np.log10(np.maximum(area, 1.0) / 3000.0 ** 2) + 3.2) / 3.2, 0.0, 1.0).astype(np.float32)
    fans, channel, old = _fans(grid, x, y, z, inside, area, p, seed)
    apron = 0.05 * erosion.blur(z.astype(np.float32), 420.0 / grid.cell) + 0.10 * erosion.blur(z.astype(np.float32), 1100.0 / grid.cell)
    foot = 1.0 - smoothstep(0.0, 0.16 * height, z)
    gravel = np.maximum(apron * foot, 0.0) + fans
    filled = np.maximum(gravel - z, 0.0)
    soft = 5.0
    z = 0.5 * (z + gravel + np.sqrt((z - gravel) ** 2 + soft * soft)) - 0.5 * soft
    z = np.maximum(z, 0.0)
    # Toward its edge the fine grid turns into the coarse one.
    rim = np.minimum(np.minimum(x - grid.x0, grid.x0 + grid.extent - x), np.minimum(y - grid.y0, grid.y0 + grid.extent - y))
    own = smoothstep(0.0, EDGE, rim)
    z = (z * own + coarse * (1.0 - own)).astype(np.float32)
    grid.z = z
    grid.layers = {"flow": flow, "fan": smoothstep(0.0, 4.0, filled).astype(np.float32), "channel": channel.astype(np.float32), "old": old.astype(np.float32), "own": own.astype(np.float32)}

    # The land below it: well under the fine ranges, and as it was outside them.
    for land in grids:
        lx, ly = land.mesh_axes()
        within = (lx > grid.x0) & (lx < grid.x0 + grid.extent) & (ly > grid.y0) & (ly < grid.y0 + grid.extent)
        if not within.any():
            continue
        at = np.nonzero(within)
        low = erosion.blur(z, max(0.5 * land.cell / grid.cell, 0.3))
        here = sample_points(grid, lx[at], ly[at], low)
        keep = sample_points(grid, lx[at], ly[at], own.astype(np.float32))
        # It goes down only where the fine mesh has begun, so that no ditch opens between the two.
        sunk = -12.0 * smoothstep(LEAST, 4.0 * LEAST, here) - np.minimum(0.35 * here, 120.0)
        land.z[at] = (1.0 - keep) * (land.z[at]) + keep * (np.minimum(here, 3.0 * LEAST) + sunk)
    return {"grid": grid}


def _rills(z, fold, grid: Grid, x, y, seed: int) -> np.ndarray:
    """Cut the steep slopes by what the landslides left smooth: gullies some fifty meters apart, which run down the fall line and join, and between
    them the ribs of hard beds and crags."""
    rough = z + 6.0 * fbm2(x / 46.0, y / 46.0, seed + 1651, 2).astype(np.float32)
    _, area = erosion.drainage(erosion.fill_pits(rough.astype(np.float32), 0.05, 60), grid.cell)
    gy, gx = np.gradient(erosion.blur(z.astype(np.float32), 2.0), grid.cell)
    steep = smoothstep(0.22, 0.60, np.hypot(gx, gy))
    gather = np.clip(np.log10(np.maximum(np.asarray(area).reshape(z.shape), 1.0) / 500.0) / 1.7, 0.0, 1.0)
    wear = 0.55 + 0.9 * np.clip(0.5 + fbm2(x / 520.0, y / 520.0, seed + 1652, 2), 0.0, 1.0)
    cut = erosion.blur((gather * steep * wear).astype(np.float32), 0.55)
    bed = z + 1.6 * fold + 14.0 * fbm2(x / 190.0, y / 190.0, seed + 1653, 2)
    ribs = 10.0 * noise2(bed / 41.0, np.full(z.shape, 5.7), seed + 1654) + 4.5 * noise2(bed / 15.0, np.full(z.shape, 2.9), seed + 1655)
    crags = 10.0 * fbm2(x / 75.0, y / 75.0, seed + 1656, 3)
    broken = smoothstep(-0.25, 0.35, fbm2(x / 700.0, y / 700.0, seed + 1657, 2))        # some faces are rock, others rubble
    return (z - 30.0 * cut + 9.0 * steep * wear + steep * (0.35 + 0.65 * broken) * (ribs + crags)).astype(np.float32)


def _fans(grid: Grid, x, y, z, inside, area, p, seed: int):
    """Cones of gravel at the mouths of the valleys: height, the bed of today's channels on them (0 to 1), and the share of old dark ground."""
    shape = z.shape
    fans, channel, old = np.zeros(shape), np.zeros(shape), np.full(shape, 0.5)
    near = erosion.blur((z > 2.0).astype(np.float32), 1.5)
    mouth = np.flatnonzero(((near > 0.1) & (near < 0.7) & (area > 6.0e4)).ravel())
    if not mouth.size:
        return fans, channel, old
    drains = area.ravel() if area.ndim > 1 else area
    mouth = mouth[np.argsort(-drains[mouth])][:6000]
    mx, my, kept = x.ravel()[mouth], y.ravel()[mouth], []
    taken = np.zeros(mouth.size, bool)
    for k in range(mouth.size):
        if not taken[k]:
            kept.append(k)
            taken |= np.hypot(mx - mx[k], my - my[k]) < 130.0 + 190.0 * (drains[mouth[k]] / 1.0e6) ** 0.4
        if len(kept) >= 260:
            break
    for n, k in enumerate(kept):
        size = drains[mouth[k]] / 1.0e6                  # square kilometers
        reach = float(np.clip(330.0 + 1250.0 * size ** 0.45, 350.0, 3200.0))
        apex = reach * 0.052 * (1.0 + 0.25 * np.sin(7.0 * n))
        i0, i1 = (int(np.clip((my[k] + s * reach - grid.y0) / grid.cell, 0, shape[0])) for s in (-1, 1))
        j0, j1 = (int(np.clip((mx[k] + s * reach - grid.x0) / grid.cell, 0, shape[1])) for s in (-1, 1))
        if i1 - i0 < 2 or j1 - j0 < 2:
            continue
        dx, dy = x[i0:i1, j0:j1] - mx[k], y[i0:i1, j0:j1] - my[k]
        away = np.hypot(dx, dy)
        turn = np.arctan2(dy, dx)
        cone = apex * np.clip(1.0 - away / reach, 0.0, 1.0) ** 1.55
        # Channels leave the mouth like the fingers of a hand, and split farther down.
        bent = turn + 0.22 * noise2(away / 700.0, np.full(away.shape, 1.7 * n), seed + 1661)
        split = np.abs(noise2(np.cos(bent) * 2.6 + 11.0 * n, np.sin(bent) * 2.6, seed + 1662) + 0.5 * noise2(np.cos(bent) * 8.0 + 5.0 * n, np.sin(bent) * 8.0 + away / 900.0, seed + 1663))
        bed = smoothstep(0.07, 0.015, split) * smoothstep(1.0, 0.55, away / reach)
        cone = cone - np.minimum(2.6 * bed, 0.6 * cone)
        age = np.clip(0.5 + 1.3 * noise2(np.cos(bent) * 2.3 + 3.0 * n, np.sin(bent) * 2.3, seed + 1664), 0.0, 1.0)
        higher = cone > fans[i0:i1, j0:j1]
        for field, value in ((fans, cone), (channel, bed), (old, age)):
            part = field[i0:i1, j0:j1]
            part[higher] = value[higher]
    return fans, channel, old


def surface(made: dict, p, seed: int, datum: float) -> dict:
    """The mesh of the ranges with the layers that the ground's shader reads."""
    grid = made["grid"]
    z = grid.z
    x, y = grid.mesh_axes()
    there = z > 0.5 * LEAST
    quads_there = there[:-1, :-1] | there[1:, :-1] | there[:-1, 1:] | there[1:, 1:]
    rim = grid.layers["own"] > 0.02
    quads_there &= rim[:-1, :-1] & rim[1:, 1:]
    i, j = np.nonzero(quads_there)
    n = z.shape[1]
    corners = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], axis=1)
    used, index = np.unique(corners, return_inverse=True)
    if not used.size:
        return {}
    px, py, pz = x.ravel()[used], y.ravel()[used], z.ravel()[used].astype(np.float64)
    add, own = draw(px, py, np.full(px.shape, grid.cell), p, seed)
    gy, gx = np.gradient(z, grid.cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).ravel()[used]
    radius = 4.0
    hollow = np.clip((erosion.blur(z, radius) - z) / (radius * grid.cell * 0.05), -1.0, 1.0).ravel()[used]
    fan, channel, old = (grid.layers[k].ravel()[used] for k in ("fan", "channel", "old"))
    gentle = smoothstep(16.0, 8.0, slope)
    fade = smoothstep(0.5 * LEAST, 4.0 * LEAST, pz)
    wash = own["wash"] * (1.0 - fade) + np.maximum(0.95 * channel * fan, 0.0) * gentle * fade
    stony = own["stony"] * (1.0 - fade) + np.clip(0.25 + 0.75 * old, 0.0, 1.0) * (1.0 - wash) * fade
    # Near the plain the mesh dips under the land, so that the two meet in a natural line and not in a step.
    dip = 4.0 * smoothstep(LEAST, 0.4 * LEAST, pz)
    relief = add - datum
    points = np.column_stack([px, py, pz - dip + relief]).astype(np.float32)
    layers = {"slope": (slope / 90.0).astype(np.float32), "flow": np.clip(grid.layers["flow"].ravel()[used], 0.0, 1.0), "hollow": hollow.astype(np.float32),
              "wash": wash.astype(np.float32), "stony": stony.astype(np.float32)}
    return {"points": points, "sizes": np.full(len(i), 4, np.int32), "corners": index.reshape(-1).astype(np.int32), "layers": layers}
