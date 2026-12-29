"""Which twigs of a stand come within reach of another tree's twigs.

Trees that stand together knock against each other in the wind, and what happens to a twig then depends on
how far it is from the nearest twig of another tree (``Stand._keep_apart`` in sim.py). A stand holds some
hundred thousand twigs, so the search looks only into the cells of a grid around each of them.
"""

from __future__ import annotations

import numpy as np

from .. import native

#: pairs of points measured at once by the NumPy version, which sets how much memory it takes
PAIRS = 4_000_000


def within_reach(points: np.ndarray, owner: np.ndarray, reach: np.ndarray, twig: np.ndarray) -> np.ndarray:
    """True for every point that has a twig of another tree closer to it than its own ``reach`` in meters.

    ``owner`` is the number of the tree each point belongs to, and ``twig`` is true for the points that others
    can run into. A point with a reach of 0 is never touched.
    """
    found = np.zeros(len(points), dtype=bool)
    cell = float(reach.max()) if len(reach) else 0.0
    if cell <= 0.0 or not twig.any():
        return found
    # Cells as wide as the longest reach, so that whatever is in reach is in the cell of a point or in one of the
    # 26 around it. They are numbered row by row: three neighbors in a row are three numbers in a row.
    lo = points.min(axis=0) - 1.5 * cell
    at = ((points - lo) / cell).astype(np.int64)
    ny, nx = int(at[:, 1].max()) + 2, int(at[:, 0].max()) + 2
    key = (at[:, 2] * ny + at[:, 1]) * nx + at[:, 0]
    order = np.nonzero(twig)[0]
    order = order[np.argsort(key[order], kind="stable")]
    if native.core:
        return native.core.within_reach(points, owner, reach, key, order, nx, ny)
    keys, p, own = key[order], points[order], owner[order]
    # Most cells hold the twigs of one tree and lie among cells of the same tree: runs of one owner are skipped whole.
    run = np.concatenate([[0], np.cumsum(own[1:] != own[:-1])])
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            ask = np.nonzero((reach > 0.0) & ~found)[0]
            row = key[ask] + (dz * ny + dy) * nx
            first, last = np.searchsorted(keys, row - 1), np.searchsorted(keys, row + 1, side="right")
            some = last > first
            ask, first, last = ask[some], first[some], last[some]
            mixed = (run[first] != run[last - 1]) | (own[first] != owner[ask])
            ask, first, count = ask[mixed], first[mixed], (last - first)[mixed]
            for part in _parts(count):
                a = np.repeat(ask[part], count[part])
                start = np.cumsum(count[part]) - count[part]
                b = np.arange(len(a)) - np.repeat(start - first[part], count[part])
                other = own[b] != owner[a]
                a, b = a[other], b[other]
                d = p[b] - points[a]
                near = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2] < reach[a] * reach[a]
                found[a[near]] = True
    return found


def _parts(count: np.ndarray):
    """Slices of ``count`` whose sums stay near PAIRS."""
    total = np.cumsum(count)
    edges = np.searchsorted(total, np.arange(PAIRS, total[-1] if len(total) else 0, PAIRS)) + 1
    edges = np.unique(np.concatenate([[0], edges, [len(count)]]))
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
