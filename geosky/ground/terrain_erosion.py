"""Erosion of heightfields: river incision, soil creep, slumping and valley fill.

River incision solves the stream power law, dh/dt = uplift - K * A^m * slope, where A is the
area that drains through a cell. The implicit scheme of Braun and Willett, "A very efficient
O(n), implicit and parallel method to solve the stream power equation" (Geomorphology, 2013)
is stable for any time step, but visits cells one by one from the river mouths upstream. Here
the same equations are solved for all cells at once by pointer doubling: every cell
repeatedly takes over the partial solution of the cell it points to, which halves the distance
to the river mouth each time, so a 1025 grid needs about a dozen array passes per step.

Soil creep is diffusion, and the ratio of creep to incision sets the spacing of valleys (Perron,
Kirchner and Dietrich, "Formation of evenly spaced ridges and valleys", Nature, 2009): much
creep gives broad rounded hills, little creep gives sharp dissected ridges.
"""

from __future__ import annotations

import numpy as np

from .. import native

_NEIGHBORS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def _compiled(h: np.ndarray, cell: float) -> bool:
    """True where the compiled core stands in: it knows single precision heights and a plain number as cell size."""
    return native.core is not None and h.dtype == np.float32 and type(cell) in (float, int)


def edge_mask(shape: tuple[int, int]) -> np.ndarray:
    """True on the outermost cells of the grid."""
    mask = np.zeros(shape, bool)
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True
    return mask


def receivers(h: np.ndarray, cell: float, rng: np.random.Generator | None = None, jitter: float = 0.0,
              bias: np.ndarray | None = None):
    """For every cell, the flat index of the neighbor its water runs to, and the distance.

    Water takes the steepest of eight directions. ``jitter`` perturbs the comparison at
    random (after Fairfield and Leymarie, "Drainage networks from grid digital elevation models",
    Water Resources Research, 1991), so that over many steps channels are not locked to the
    grid directions. ``bias`` (one layer per direction) does the same with factors that stay the
    same from step to step, for runs whose stages have to follow on from each other. A cell with no
    lower neighbor points to itself.
    """
    ny, nx = h.shape
    if _compiled(h, cell) and (bias is None or bias.dtype == np.float32):
        noise = rng.random((8, ny, nx), np.float32) if rng is not None and jitter > 0.0 else None
        return native.core.receivers(h, cell, cell * np.sqrt(2.0), jitter, noise, bias)
    padded = np.full((ny + 2, nx + 2), np.inf, h.dtype)
    padded[1:-1, 1:-1] = h
    best = np.zeros((ny, nx), h.dtype)
    step = np.zeros((ny, nx), np.int64)
    dist = np.ones((ny, nx), np.float32) * cell
    for k, (dy, dx) in enumerate(_NEIGHBORS):
        d = cell * (np.sqrt(2.0) if dy and dx else 1.0)
        slope = (h - padded[1 + dy:ny + 1 + dy, 1 + dx:nx + 1 + dx]) / d
        if rng is not None and jitter > 0.0:
            slope *= 1.0 - jitter * rng.random((ny, nx), np.float32)
        if bias is not None:
            slope *= bias[k]
        better = slope > best
        np.copyto(best, slope, where=better)
        np.copyto(step, dy * nx + dx, where=better)
        np.copyto(dist, d, where=better)
    index = np.arange(ny * nx, dtype=np.int64)
    return index + step.ravel(), dist.ravel()


def accumulate(rcv: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Sum of ``weight`` over every cell upstream of each cell, itself included.

    After k passes each cell holds the sum over upstream cells less than 2^k steps away.
    """
    if native.core:
        return native.core.accumulate(rcv, weight.astype(np.float64))
    n = rcv.size
    total = weight.astype(np.float64).copy()
    ptr = rcv.copy()
    live = ptr != np.arange(n)
    index = np.nonzero(live)[0]
    while index.size:
        target = ptr[index]
        total += np.bincount(target, weights=total[index], minlength=n)
        # Go on only with cells whose target still has somewhere to send water: the others
        # have already reached the end of their river.
        onward = live[target]
        live[index[~onward]] = False
        index = index[onward]
        ptr[index] = ptr[target[onward]]
    return total


def solve_upstream(rcv: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve ``h = a + b * h[rcv]`` for all cells at once, with ``b`` zero at the roots."""
    if native.core:
        return native.core.solve_upstream(rcv, a, b)
    a, b, ptr = a.copy(), b.copy(), rcv.copy()
    index = np.nonzero(b > 0.0)[0]
    while index.size:
        p = ptr[index]
        a_new = a[index] + b[index] * a[p]
        b_new = b[index] * b[p]
        ptr_new = ptr[p]
        a[index], b[index], ptr[index] = a_new, b_new, ptr_new
        index = index[b_new > 1e-12]
    return a


def cut_down(h: np.ndarray, uplift: np.ndarray, ratio: np.ndarray, rcv: np.ndarray, fixed: np.ndarray,
             target: np.ndarray) -> np.ndarray:
    """One implicit step of the stream power law: the heights after ``uplift`` and incision.

    ``ratio`` is K * A^m / distance for every cell. Cells that are ``fixed`` take the height ``target``.
    """
    if _compiled(h, 1.0) and uplift.dtype == target.dtype == np.float32 and ratio.dtype == np.float64:
        return native.core.cut_down(h, uplift, ratio, rcv, fixed, target)
    free = ~fixed & (rcv != np.arange(h.size))
    a = (h + uplift).ravel().astype(np.float64)
    a[fixed] = target[fixed]
    b = np.zeros(h.size, np.float64)
    b[free] = ratio[free] / (1.0 + ratio[free])
    a[free] /= 1.0 + ratio[free]
    return solve_upstream(rcv, a, b).reshape(h.shape).astype(np.float32)


def blur(h: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with ``sigma`` in cells. Slopes are carried on past the edges."""
    if sigma < 0.05:
        return h
    if sigma > 6.0 and min(h.shape) > 96:
        # A wide blur loses nothing on a half-resolution copy.
        return resample(blur(h[::2, ::2], sigma / 2.0), h.shape)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    if sigma < 0.5:
        # Below half a cell a sampled Gaussian is too narrow; use the diffusion stencil.
        side = 0.5 * sigma * sigma
        offsets, weights = np.arange(-1, 2), np.array([side, 1.0 - 2.0 * side, side])
        radius = 1
    else:
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        weights /= weights.sum()
    if _compiled(h, 1.0) and radius < min(h.shape):
        return native.core.blur(h, weights.astype(np.float32))
    out = h
    for axis in (0, 1):
        n = out.shape[axis]
        src = np.pad(out, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode="reflect",
                     reflect_type="odd")
        acc = np.zeros_like(out)
        for w, o in zip(weights, offsets):
            window = slice(radius + o, radius + o + n)
            acc += np.asarray(w, out.dtype) * (src[window] if axis == 0 else src[:, window])
        out = acc
    return out


def resample(h: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Cubic (Catmull-Rom) resampling to a new grid that spans the same area."""
    out = h
    for axis, n in enumerate(shape):
        m = out.shape[axis]
        pos = np.linspace(0.0, m - 1.0, n)
        i = np.clip(np.floor(pos).astype(int), 0, m - 2)
        t = (pos - i).astype(h.dtype)
        src = np.pad(out, [(1, 1) if a == axis else (0, 0) for a in (0, 1)], mode="reflect", reflect_type="odd")
        t = t.reshape((-1, 1) if axis == 0 else (1, -1))
        take = [np.take(src, i + k, axis=axis) for k in range(4)]
        out = 0.5 * (2.0 * take[1] + (take[2] - take[0]) * t
                     + (2.0 * take[0] - 5.0 * take[1] + 4.0 * take[2] - take[3]) * t * t
                     + (3.0 * (take[1] - take[2]) + take[3] - take[0]) * t * t * t)
    return out


def fill_pits(h: np.ndarray, slope_step: float = 1e-3, max_passes: int = 400) -> np.ndarray:
    """Raise closed hollows until water can run out over the edge of the grid.

    Relaxation after Planchon and Darboux, "A fast, simple and versatile algorithm to fill the
    depressions of digital elevation models" (Catena, 2002): start from a flooded surface and
    let it drop until each cell either touches the ground or stands just above a neighbor. The
    flooded start comes from a solution on a coarser grid, so few passes are needed.
    """
    ny, nx = h.shape
    if min(ny, nx) > 100:
        py, px = ny % 2, nx % 2
        even = np.pad(h, ((0, py), (0, px)), mode="edge")
        blocks = even.reshape(even.shape[0] // 2, 2, even.shape[1] // 2, 2)
        coarse = fill_pits(blocks.max(axis=(1, 3)), 2.0 * slope_step, max_passes)
        water = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)[:ny, :nx] + 4.0 * slope_step
        water = np.maximum(water, h)
        border = edge_mask(h.shape)
        water[border] = h[border]
    else:
        water = np.where(edge_mask(h.shape), h, h.max() + 1.0).astype(h.dtype)
    if _compiled(h, 1.0):
        return native.core.fill_pits(h, water, slope_step, max_passes)
    for _ in range(max_passes):
        p = np.pad(water, 1, mode="edge")
        low = np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:]))
        low = np.minimum(low, np.minimum(np.minimum(p[:-2, :-2], p[2:, 2:]), np.minimum(p[:-2, 2:], p[2:, :-2])))
        new = np.minimum(water, np.maximum(h, low + slope_step))
        if np.array_equal(new, water):
            break
        water = new
    return water


def incise(h: np.ndarray, cell: float, uplift: np.ndarray, steps: int, strength: float, creep: float,
           tangent: np.ndarray | float, rng: np.random.Generator, slides: int = 6, sea: float | None = None,
           exponent: float = 0.45) -> np.ndarray:
    """Raise the land by ``uplift`` (meters per step) while rivers, creep and landslides cut it.

    ``strength`` is K of the stream power law per step, ``creep`` the diffusion length in
    meters per step, ``tangent`` the steepest stable slope,
    and ``slides`` the passes of slumping per step. The edge of the grid keeps its height
    and acts as the river mouth, and so does everything below the height ``sea``.
    """
    fixed = edge_mask(h.shape)
    if sea is not None:
        fixed |= h < sea
    rain = np.full(h.size, cell * cell, np.float64)
    border = h.copy()
    for _ in range(steps):
        rcv, dist = receivers(h, cell, rng, jitter=0.6)
        area = accumulate(rcv, rain)
        h = cut_down(h, uplift, strength * area ** exponent / dist, rcv, fixed.ravel(), border.ravel())
        h = blur(slump(h, cell, tangent, slides), creep / cell)
        h[fixed] = border[fixed]
    return h


def slump(h: np.ndarray, cell: float, tangent: np.ndarray | float, passes: int, rate: float = 0.5) -> np.ndarray:
    """Thermal erosion: material on slopes steeper than ``tangent`` slides to the lower neighbors.

    Mass is conserved, so the foot of a cliff collects a scree slope at the angle of repose.
    """
    h = h.astype(np.float32).copy()
    tan = np.broadcast_to(np.asarray(tangent, np.float32), h.shape)
    if _compiled(h, cell) and min(h.shape) > 1:
        return native.core.slump(h, cell, cell * np.sqrt(2.0), tan, passes, rate * 0.25)
    ny, nx = h.shape
    for _ in range(passes):
        change = np.zeros_like(h)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            d = cell * (np.sqrt(2.0) if dy and dx else 1.0)
            ys_a, ys_b = slice(0, ny - dy), slice(dy, ny)
            if dx >= 0:
                xs_a, xs_b = slice(0, nx - dx), slice(dx, nx)
            else:
                xs_a, xs_b = slice(-dx, nx), slice(0, nx + dx)
            diff = h[ys_a, xs_a] - h[ys_b, xs_b]
            limit = 0.5 * (tan[ys_a, xs_a] + tan[ys_b, xs_b]) * d
            move = np.sign(diff) * np.maximum(np.abs(diff) - limit, 0.0) * (rate * 0.25)
            change[ys_a, xs_a] -= move
            change[ys_b, xs_b] += move
        h += change
    return h


def settle(h: np.ndarray, cell: float, tangent: np.ndarray, passes: int, reach: float) -> np.ndarray:
    """Slumping that works over whole slopes, up to ``reach`` meters long, whatever the cell size.

    One pass of :func:`slump` moves material by one cell, so on a fine grid a long slope would stay too
    steep. Here the slope settles first on coarser copies of the land, and only the change is
    carried back to the fine grid, which keeps the small shapes.
    """
    factor = 1
    while 8 * factor * cell < reach and min(h.shape) // (2 * factor) >= 32:
        factor *= 2
    while factor > 1:
        coarse, limit = _block_means(h, factor), _block_means(tangent, factor)
        change = slump(coarse, factor * cell, limit, passes) - coarse
        h = h + _spread(change, factor, h.shape)
        factor //= 2
    return slump(h, cell, tangent, passes)


def _block_means(h: np.ndarray, factor: int) -> np.ndarray:
    """The mean of each block of ``factor`` by ``factor`` cells."""
    if _compiled(h, 1.0) and h.flags.c_contiguous and factor <= 128:     # another layout adds up in another order
        return native.core.block_means(h, factor)
    ny, nx = (n // factor * factor for n in h.shape)
    return h[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


def _spread(change: np.ndarray, factor: int, shape: tuple[int, int]) -> np.ndarray:
    """Linear interpolation of block values, given at block centers, to every cell."""
    out, places = change, []
    for axis, n in enumerate(shape):
        pos = np.clip((np.arange(n) + 0.5) / factor - 0.5, 0.0, change.shape[axis] - 1.0)
        i = np.minimum(pos.astype(np.int64), change.shape[axis] - 2)
        places += [i, (pos - i).astype(np.float32)]
    if _compiled(change, 1.0):
        return native.core.interpolate(change, *places)
    for axis, (i, t) in enumerate((places[:2], places[2:])):
        t = t.reshape((-1, 1) if axis == 0 else (1, -1))
        out = np.take(out, i, axis=axis) * (1.0 - t) + np.take(out, i + 1, axis=axis) * t
    return out


def drainage(h: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Receiver index and drained area (square meters) of each cell, with hollows bridged."""
    rcv, _ = receivers(fill_pits(h, max_passes=60), cell)
    return rcv, accumulate(rcv, np.full(h.size, cell * cell)).reshape(h.shape)


def fill_valleys(h: np.ndarray, cell: float, amount: float, width: float, gentle: float) -> np.ndarray:
    """Lay sediment on valley floors so that they become broad and level.

    Ground that is gentler than the slope ``gentle`` and lies below the average of its
    surroundings, ``width`` meters around, is raised toward that average. Stream channels on the
    valley floor silt up while spurs and faces keep their shape.
    """
    for scale in (1.0, 0.4):
        sigma = scale * width / cell
        if sigma < 0.5:
            break
        around = blur(h, sigma)
        gy, gx = np.gradient(around, cell)
        t = np.clip((np.hypot(gx, gy) / gentle - 0.35) / 0.65, 0.0, 1.0)
        level = 1.0 - t * t * (3.0 - 2.0 * t)
        h = h + amount * level * np.maximum(around - h, 0.0)
        # What is left of the channels is softened too, since floods shift them about.
        h = h + 0.5 * amount * level * (blur(h, 0.3 * sigma) - h)
    return h.astype(np.float32)
