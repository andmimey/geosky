"""Plane geometry for drafting, in NumPy alone: hull, smooth curve through points, triangulation, connected parts."""
import numpy as np


def hull(p):
    """Indices of the convex hull of points (N, 2), counter-clockwise."""
    p = np.asarray(p, float)
    order = np.lexsort((p[:, 1], p[:, 0]))

    def half(ids):
        out = []
        for i in ids:
            while len(out) > 1:
                (ax, ay), (bx, by) = p[out[-2]], p[out[-1]]
                if (bx - ax) * (p[i, 1] - ay) - (by - ay) * (p[i, 0] - ax) > 0:
                    break
                out.pop()
            out.append(i)
        return out[:-1]
    return np.array(half(order) + half(order[::-1]))


def monotone(x, y, at):
    """Cubic through (x, y), x rising, that never overshoots (Fritsch-Carlson, the ends as in Moler's pchip)."""
    x, y, at = np.asarray(x, float), np.asarray(y, float), np.asarray(at, float)
    h = np.diff(x)
    d = (np.diff(y, axis=0).T / h).T
    if len(x) == 2:
        return y[0] + (at - x[0]) * d[0]
    m = np.zeros_like(y)
    a, b = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    same = d[:-1] * d[1:] > 0
    m[1:-1][same] = ((a + b) / (a / np.where(same, d[:-1], 1) + b / np.where(same, d[1:], 1)))[same]
    for i, h0, h1, d0, d1 in ((0, h[0], h[1], d[0], d[1]), (-1, h[-1], h[-2], d[-1], d[-2])):
        e = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        m[i] = 0.0 if e * d0 <= 0 else 3 * d0 if d0 * d1 <= 0 and abs(e) > 3 * abs(d0) else e
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(h) - 1)
    t = (at - x[k]) / h[k]
    return y[k] * (1 + 2 * t) * (1 - t) ** 2 + m[k] * h[k] * t * (1 - t) ** 2 + y[k + 1] * t * t * (3 - 2 * t) + m[k + 1] * h[k] * t * t * (t - 1)


def delaunay(p):
    """Triangles (M, 3) of a Delaunay triangulation of points (N, 2), counter-clockwise."""
    p = np.asarray(p, float)
    size = np.ptp(p, axis=0).max()
    for k in range(6):                                                 # rounding can swallow a point: then all are moved by a hair
        out = _delaunay(p if k == 0 else p + np.random.default_rng(k).uniform(-1e-7, 1e-7, p.shape) * size)
        if len(np.unique(out)) == len(p):
            return out
    raise ValueError("no triangulation that holds every point; are two of them the same?")


def _delaunay(p):
    """The same, but a point can be missing. Points are put in one by one."""
    n = len(p)
    size, mid = np.ptp(p, axis=0).max(), p.mean(axis=0)
    q = [tuple(x) for x in np.vstack([(p - mid) / size, [(-40.0, -30.0), (40.0, -30.0), (0.0, 50.0)]])]
    tris, near = {0: (n, n + 1, n + 2)}, {}                            # near: directed edge -> the triangle on its left
    for a, b in ((n, n + 1), (n + 1, n + 2), (n + 2, n)):
        near[a, b] = 0
    side = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def within(t, x):
        (ax, ay), (bx, by), (cx, cy) = (q[i] for i in tris[t])
        ax -= x[0]; ay -= x[1]; bx -= x[0]; by -= x[1]; cx -= x[0]; cy -= x[1]
        return (ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay) + (cx * cx + cy * cy) * (ax * by - bx * ay) > 1e-14

    cell = np.floor((p - p.min(axis=0)) / (size / max(1, int(np.sqrt(n / 4))))).astype(int)      # in rows, there and back: the next point is near
    order = np.lexsort((np.where(cell[:, 1] % 2, -cell[:, 0], cell[:, 0]), cell[:, 1]))
    last, new = 0, 1
    for i in order.tolist():
        x, t = q[i], last
        for _ in range(4 * n + 100):                                    # walk to the triangle that holds the point
            a, b, c = tris[t]
            step = next(((v, u) for u, v in ((a, b), (b, c), (c, a)) if side(q[u], q[v], x) < 0 and (v, u) in near), None)
            if step is None:
                break
            t = near[step]
        gone, todo = {t}, [t]
        while todo:
            a, b, c = tris[todo.pop()]
            for u, v in ((a, b), (b, c), (c, a)):
                o = near.get((v, u))
                if o is not None and o not in gone and (within(o, x) or side(q[u], q[v], x) <= 0):
                    gone.add(o)
                    todo.append(o)
        rim = []
        for o in gone:
            a, b, c = tris[o]
            rim += [e for e in ((a, b), (b, c), (c, a)) if near.get(e[::-1]) not in gone]
        for o in gone:
            a, b, c = tris.pop(o)
            for e in ((a, b), (b, c), (c, a)):
                near.pop(e, None)
        for u, v in rim:
            tris[new] = (u, v, i)
            near[u, v] = near[v, i] = near[i, u] = new
            last, new = new, new + 1
    out = np.array(list(tris.values()))
    return out[(out < n).all(axis=1)]


def parts(edges, n):
    """A number for each of ``n`` nodes, the same for nodes joined by ``edges`` (M, 2)."""
    mark = np.arange(n)
    a, b = np.asarray(edges, int).reshape(-1, 2).T
    while True:
        low = np.minimum(mark[a], mark[b])
        new = mark.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if (new == mark).all():
            return np.unique(mark, return_inverse=True)[1]
        mark = new


class Points:
    """Points to ask for the nearest of: ``Points(p).query(q, k, distance_upper_bound)`` gives distances and indices."""

    def __init__(self, p):
        try:                                                          # the same answer, some 12 times faster
            from scipy.spatial import cKDTree
            self.query = cKDTree(p).query
        except ImportError:
            from geosky.people.surface import Nearest
            self.near = Nearest(self._deep(p))

    @staticmethod
    def _deep(p):                                                     # points of a plane get a third coordinate
        p = np.asarray(p, float)
        return p if p.shape[1] == 3 else np.c_[p, np.zeros(len(p))]

    def query(self, q, k=1, distance_upper_bound=np.inf):
        d, i = self.near(self._deep(q), k, within=distance_upper_bound)
        return (d[:, 0], i[:, 0]) if k == 1 else (d, i)
