"""One tileable patch of skin relief, computed with NumPy alone: pores, and furrows as edges of the graph between them.

    a, b = skin_tile.load(cache_dir)              # computed once (some seconds), then read from cache_dir
    a, b = skin_tile.tile(size=3072, seed=3)      # two float32 arrays (size, size, 4), row 0 = v 0

The patch is TILE metres wide and wraps in both directions. Channels:
  a: primary furrows in four direction bands (0, 45, 90, 135 degrees from u). 1 = full depth. An edge is shared between its two
     nearest bands by angle, so a shader that weights the bands by a flow direction turns the network without moving a pore.
  b: 0 distance to the nearest pore (mm, up to 0.5), 1 that pore's random number, 2 secondary lines,
     3 how far the soft surface sinks near furrows and pores (0..1: this makes the plateaus between them bulge), with a fine grain
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TILE = 0.048
PORES_PER_CM2 = 250.0
SIZE = 3072
VERSION = 2


def _blur(x, sigma):
    """Gaussian blur on a torus."""
    n = x.shape[0]
    k = np.exp(-2 * (np.pi * sigma * np.fft.fftfreq(n)) ** 2).astype(np.float32)
    kr = np.exp(-2 * (np.pi * sigma * np.fft.rfftfreq(n)) ** 2).astype(np.float32)
    return np.fft.irfft2(np.fft.rfft2(x) * k[:, None] * kr[None, :], s=x.shape).astype(np.float32)


def _wave(size, wavelength_px, rng):
    x = _blur(rng.standard_normal((size, size), np.float32), wavelength_px / 4.0)
    return x / x.std()


def _gap(p, q, width, skip_self=False):
    """Distance from every p to its nearest q on the torus, looked up in the 3 x 3 cells around it (farther than a cell: inf)."""
    n = int(width / 1.2); at = lambda x: (x / width * n).astype(int) % n
    code = at(q[:, 0]) * n + at(q[:, 1])
    order = np.argsort(code, kind="stable"); count = np.bincount(code, minlength=n * n); start = np.cumsum(count) - count
    table = np.full((n * n, count.max()), -1); table[code[order], np.arange(len(q)) - start[code[order]]] = order
    best = np.full(len(p), np.inf); cx, cy = at(p[:, 0]), at(p[:, 1])
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            k = table[(cx + i) % n * n + (cy + j) % n]
            d = np.abs(p[:, None] - q[k]); d = np.minimum(d, width - d); d = (d * d).sum(-1)
            d[k < 0] = np.inf
            if skip_self:
                d[k == np.arange(len(p))[:, None]] = np.inf
            best = np.minimum(best, d.min(1))
    return np.sqrt(best)


def _points(n, width, rng, tries=8):
    """n points on a torus: irregular but without clumps. One jittered point per grid cell, then the crowded ones move."""
    k = int(np.ceil(np.sqrt(n))); cell = width / k
    ij = np.stack(np.meshgrid(np.arange(k), np.arange(k), indexing="ij"), -1).reshape(-1, 2)
    p = (ij + rng.random((k * k, 2))) * cell
    p = p[rng.permutation(k * k)[:n]]
    if n > 8000:                                                              # fine points: jitter alone is even enough
        return p
    for _ in range(tries):
        bad = np.where(_gap(p, p, width, True) < 0.60 * width / np.sqrt(n))[0]
        if len(bad) < n * 0.01:
            break
        bad = bad[rng.random(len(bad)) < 0.6]
        cand = rng.random((len(bad), 10, 2)) * width
        keep = np.ones(n, bool); keep[bad] = False
        p[bad] = cand[np.arange(len(bad)), _gap(cand.reshape(-1, 2), p[keep], width).reshape(-1, 10).argmax(1)]
    return p


def _nearest(p, X, Y, width, reach):
    """For every pixel the nearest point: (index, squared distance). X, Y are pixel positions in mm."""
    size = len(X); px = width / size
    best = np.full((size, size), 1e9, np.float32); label = np.full((size, size), -1, np.int32)
    r = int(reach / px); off = np.arange(-r, r + 1)
    half = width / 2
    for i, (x, y) in enumerate(p.astype(np.float32)):
        ix, iy = (off + int(x / px)) % size, (off + int(y / px)) % size
        # a window that wraps is cut into pieces so that every piece is a plain view
        for cy in _runs(iy):
            for cx in _runs(ix):
                dx, dy = X[cy, cx] - x, Y[cy, cx] - y
                if x < reach + 0.5 or x > width - reach - 0.5:
                    dx = (dx + half) % width - half
                if y < reach + 0.5 or y > width - reach - 0.5:
                    dy = (dy + half) % width - half
                d = dx * dx + dy * dy
                b = best[cy, cx]; m = d < b
                b[m] = d[m]; label[cy, cx][m] = i
    return label, best


def _runs(i):
    cut = np.where(np.diff(i) != 1)[0]
    if len(cut) == 0:
        return [slice(int(i[0]), int(i[-1]) + 1)]
    c = int(cut[0]) + 1
    return [slice(int(i[0]), int(i[c - 1]) + 1), slice(int(i[c]), int(i[-1]) + 1)]


def _graph(label, n):
    """Neighbouring cells of the label picture: the edges (i < j) of the graph between the points, and for every point
    the edges near it: its own and those between two of its neighbours."""
    pairs = [np.stack([label.ravel(), np.roll(label, s, axis=ax).ravel()], 1) for ax in (0, 1) for s in (1,)]
    q = np.concatenate(pairs); q = q[q[:, 0] != q[:, 1]]; q.sort(axis=1)
    code, count = np.unique(q[:, 0].astype(np.int64) * n + q[:, 1], return_counts=True)
    code = code[count > 2]                                                    # cells that only touch in a corner are no neighbours
    e = np.stack([code // n, code % n], 1).astype(np.int64)
    nb = [[] for _ in range(n)]; own = [[] for _ in range(n)]
    index = {}
    for k, (i, j) in enumerate(e.tolist()):
        nb[i].append(j); nb[j].append(i); own[i].append(k); own[j].append(k); index[(i, j)] = k
    most = 0; near = []
    for i in range(n):
        s = own[i][:]
        a = sorted(nb[i])
        for u in range(len(a)):
            for v in range(u + 1, len(a)):
                k = index.get((a[u], a[v]))
                if k is not None:
                    s.append(k)
        near.append(s); most = max(most, len(s))
    most = min(most, 18)
    table = np.full((n, most), -1, np.int32)
    for i, s in enumerate(near):
        s = s[:most]; table[i, :len(s)] = s
    return e, table


def _draw(label, table, X, Y, width, start, vec, halfwidth, strength, bands, taper):
    """Soft grooves along the edges, the deepest wins. bands: (edges, k) share of each edge in each of k layers."""
    size = len(label); k = bands.shape[1]
    dead = (table < 0) | (np.asarray(strength)[table] <= 0.02)                # edges that are no furrow go to the end of every row
    order = np.argsort(dead, axis=1, kind="stable")
    table = np.where(np.take_along_axis(dead, order, 1), -1, np.take_along_axis(table, order, 1))
    table = table[:, (table >= 0).any(0)]
    out = np.zeros((k, size, size), np.float32)
    start, vec, w, st, bands = (np.asarray(x, np.float32) for x in (start, vec, halfwidth, strength, bands))
    L2 = (vec * vec).sum(1); half = np.float32(width / 2)

    def rows(r):
        lab, x0, y0 = label[r].ravel(), X[r].ravel(), Y[r].ravel()
        o = np.zeros((k, len(lab)), np.float32)
        for c in range(table.shape[1]):
            e = table[lab, c]
            ok = np.where(e >= 0)[0]
            if len(ok) == 0:
                continue
            e = e[ok]
            x, y = x0[ok] - start[e, 0], y0[ok] - start[e, 1]
            x -= width * np.round(x / width); y -= width * np.round(y / width)
            vx, vy = vec[e, 0], vec[e, 1]
            t = np.clip((x * vx + y * vy) / L2[e], 0, 1)
            d2 = ((x - t * vx) ** 2 + (y - t * vy) ** 2) / (w[e] * w[e])
            prof = (0.68 * np.exp(-1.4 * d2) + 0.32 / (1 + 0.3164 * d2 * d2)) * st[e] * (1 - taper * 4 * t * (1 - t))
            prof *= np.clip(4.4 - np.sqrt(d2), 0, 1)
            for j in range(k):
                o[j, ok] = np.maximum(o[j, ok], prof * bands[e, j])
        out[:, r] = o.reshape(k, -1, size)

    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as pool:
        list(pool.map(rows, [slice(i, min(i + 64, size)) for i in range(0, size, 64)]))
    return out


def tile(size=SIZE, seed=3):
    rng = np.random.default_rng(seed)
    width = TILE * 1000.0; px = width / size
    warp = [_wave(size, 0.55 / px, rng) * 0.028 + _wave(size, 0.16 / px, rng) * 0.007 for _ in range(2)]
    line = np.arange(size, dtype=np.float32) * px
    X, Y = (line[None, :] + warp[0]).astype(np.float32), (line[:, None] + warp[1]).astype(np.float32)
    wrap = lambda v: v - width * np.round(v / width)

    def network(n, reach):
        p = _points(n, width, rng)
        label, d2 = _nearest(p, X, Y, width, reach)
        assert (label >= 0).all(), "a hole between the points is wider than the reach"
        e, table = _graph(label, n)
        return p, label, d2, e, table, wrap(p[e[:, 1]] - p[e[:, 0]])

    n1 = int(PORES_PER_CM2 * (width / 10) ** 2)
    p, label, d2, e, table, v = network(n1, 1.5)
    L = np.hypot(*v.T); ang = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180
    bands = np.stack([np.clip(1 - np.abs((ang - c + 90) % 180 - 90) / 45.0, 0, 1) for c in (0, 45, 90, 135)], 1)
    m = len(e); r = rng.random(m); pore_s = rng.random(n1)
    st = np.clip(0.25 + 0.75 * rng.random(m) + 0.35 * (pore_s[e[:, 0]] + pore_s[e[:, 1]] - 1), 0.1, 1)
    st *= np.clip((r - 0.22) / 0.12, 0, 1)                                    # about a quarter of the edges is no furrow
    st *= np.clip((1.35 - L) / 0.3, 0, 1)
    A = _draw(label, table, X, Y, width, p[e[:, 0]], v, 0.030 + 0.038 * rng.random(m) * (0.4 + 0.6 * st), st, bands, 0.35)
    pore_id = rng.random(n1).astype(np.float32)[label]
    dist = np.minimum(np.sqrt(d2), 0.5)
    # secondary lines: a finer graph of its own
    p, label, _, e, table, v = network(int(n1 * 4.6), 0.75)
    m = len(e); L = np.hypot(*v.T)
    s2 = np.clip(rng.random(m) * 1.4 - 0.4, 0, 1) * np.clip((0.7 - L) / 0.15, 0, 1)
    B2 = _draw(label, table, X, Y, width, p[e[:, 0]], v, 0.013 + 0.010 * rng.random(m), s2, np.ones((m, 1)), 0.3)[0]
    grain = np.clip(_wave(size, 0.07 / px, rng) * 0.3 + _wave(size, 0.19 / px, rng) * 0.25, -1, 1)
    sink = np.minimum(A.sum(0), 1.0) + 0.45 * B2 + 0.8 * np.exp(-(dist / 0.09) ** 2)
    sink = 0.6 * _blur(sink, 0.075 / px) + 0.4 * _blur(sink, 0.15 / px)
    sink = np.clip(sink / np.percentile(sink[::4, ::4], 99.5), 0, 1) + 0.05 * grain
    return np.moveaxis(A, 0, -1), np.stack([dist, pore_id, B2, sink], -1).astype(np.float32)


def load(cache, size=SIZE, seed=3):
    path = os.path.join(cache, "skin_tile_v%d_%d_%d.npz" % (VERSION, size, seed))
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                return z["a"].astype(np.float32), z["b"].astype(np.float32)
        except Exception:                                                     # a file cut off half-way: make it again
            pass
    a, b = tile(size, seed)
    os.makedirs(cache, exist_ok=True)
    part = "%s.%d.part.npz" % (path[:-4], os.getpid())                         # written aside, then renamed: safe with two processes
    np.savez(part, a=a.astype(np.float16), b=b.astype(np.float16))
    os.replace(part, path)
    return a, b
