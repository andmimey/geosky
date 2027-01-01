"""Lay grown locks over the finished clothes. All distances in meters."""
import numpy as np

from ..haircut import Field
from ..surface import unit, step


def _distance(mask, reach):
    """Distance to a set of cells, one axis at a time (squared distances add)."""
    d = np.where(mask, 0, reach**2).astype(np.float32)
    for axis in range(3):
        a = d.swapaxes(0, axis)
        old = a.copy()
        for k in range(1, min(reach, len(a))):
            np.minimum(a[k:], old[:-k] + k * k, out=a[k:])
            np.minimum(a[:-k], old[k:] + k * k, out=a[:-k])
    return np.sqrt(d)


class Cloth(Field):
    """The outer surface. Close the space between the front and back and under turned edges."""
    def __init__(self, pieces, low, high, size=.003):
        self.low, self.size = low, size
        self.shape = np.ceil((high - low) / size).astype(int) + 1
        inside = np.zeros(self.shape, bool)
        for v, tri, thick in pieces:
            t = v[tri]
            t = t[((t.max(1) >= low) & (t.min(1) <= high)).all(1)]
            if not len(t):
                continue
            # Sample both faces of the solidified cloth, even on the long triangles of a collar.
            normal = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
            n = np.ceil(np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1) / (.46 * size)).astype(int).clip(1)
            for k in np.unique(n):
                i, j = np.tril_indices(k + 1)
                p = (np.stack([k - i, i - j, j], 1) / k) @ t[n == k]
                offset = (.5 * thick * normal[n == k])[:, None]
                for q in (p + offset, p - offset):
                    cell = np.rint((q.reshape(-1, 3) - low) / size).astype(int)
                    inside[tuple(np.clip(cell, 0, self.shape - 1).T)] = True
        self.top = low[2] + size * (np.where(inside)[2].max(initial=0) + 2)
        fill = np.maximum.accumulate
        # A raised collar can have just one face at this height. Fill toward the neck.
        middle = self.shape[1] // 2
        inside[:, :middle] = fill(inside[:, :middle], 1)
        inside[:, middle:] = fill(inside[:, middle:][:, ::-1], 1)[:, ::-1]
        inside |= fill(inside[:, :, ::-1], 2)[:, :, ::-1]
        gap = size * (_distance(inside, 5) - _distance(~inside, 18) + inside - .5)
        for axis in range(3):
            a = gap.swapaxes(0, axis)
            a[1:-1] = .5 * a[1:-1] + .25 * (a[:-2] + a[2:])
        self.values = np.stack([gap, *np.gradient(gap)], -1).reshape(-1, 4)

    def lay(self, points, middle, pieces):
        """Lead the deepest contact out, spreading the bend over the preceding 85 mm."""
        if len(points) > 4096:
            changed = False
            for start in range(0, len(points), 4096):
                changed |= self.lay(points[start:start + 4096], middle, pieces)
            return changed
        take = np.flatnonzero(points[..., 2].min(1) < self.top)
        for turn in range(96):
            if not len(take):
                return False
            path = points[take]
            i, j = np.nonzero(np.minimum(path[:, 1:, 2], path[:, :-1, 2]) < self.top)
            j += 1
            at = path[i, j]
            gap, out = self(at)
            # A long step can span the rim of a lapel.
            near = np.flatnonzero((gap < .009) & (np.linalg.norm(at - path[i, j - 1], axis=1) > .006))
            mid = (at[near] + path[i[near], j[near] - 1]) * .5
            half, way = self(mid)
            use = half < gap[near]
            change = near[use]
            gap[change], out[change], at[change] = half[use], way[use], mid[use]
            depth = np.full(path.shape[:2], .1)
            depth[i, j] = gap
            pick = np.flatnonzero((j == depth.argmin(1)[i]) & (gap < .00085))
            row, hit = i[pick], j[pick]
            take = take[row]
            if not len(take):
                return turn > 0
            p, gap, out = path[row], gap[pick], out[pick]
            if not turn and len(p) <= 8 and not _reaches(p, pieces):
                return False
            d = np.diff(p, axis=1)
            length = np.linalg.norm(d, axis=2)
            arc = np.c_[np.zeros(len(p)), length.cumsum(1)]
            # Let the ends fall back against the chest or back below the collar.
            along = arc - arc[np.arange(len(p)), hit, None]
            weight = step(along, -.085, 0) * (1 - .8 * step(along, .012, .145))
            y = at[pick, 1] - middle
            # Where gravity would take a lock straight into a shoulder, give it a way down.
            side = np.where(y < 0, -1, 1)
            out[:, 1] += side * (.65 * step(out[:, 2], .3, .95) + .38 * step(abs(y), .015, .05) * step(gap, .001, -.007))
            if turn >= 36:                        # a fold has held the lock between two faces
                out[:, 1] += side
            delta = np.minimum(.014, .0011 - gap)[:, None] * unit(out)
            # Change only directions. Even a ringlet keeps each segment of its length.
            new = unit(d + np.diff(weight, axis=1)[..., None] * delta[:, None]) * length[..., None]
            points[take, 1:] = p[:, :1] + new.cumsum(1)
        return True


def _reaches(points, pieces):
    """A few wisps may hang lower than the neckline and still miss every triangle."""
    bottom = points[..., 2].min()
    for v, tri, thick in pieces:
        margin = thick * .5
        top = v[tri, 2].max(1) + margin
        near = tri[top >= bottom]
        if not len(near):
            continue
        z = points[..., 2]
        i, j = np.nonzero(np.minimum(z[:, :-1], z[:, 1:]) <= top.max())
        a, b = points[i, j, None], points[i, j + 1, None]
        if len(i) * len(near) > 500_000:
            if len(points) > 8:                          # cheaper to use the field
                return True
            box = v[near]
            near = near[((box.max(1) >= points.min((0, 1)) - margin) & (box.min(1) <= points.max((0, 1)) + margin)).all(1)]
        t = v[near]
        r, k = np.nonzero(((np.minimum(a, b) <= t.max(1) + margin) & (np.maximum(a, b) >= t.min(1) - margin)).all(2))
        x, y, z = t[k].transpose(1, 0, 2)
        normal = unit(np.cross(y - x, z - x))
        u = ((a[r, 0] - x) * normal).sum(1)
        w = ((b[r, 0] - x) * normal).sum(1)
        if ((np.minimum(u, w) <= margin) & (np.maximum(u, w) >= -margin)).any():
            return True
    return False


def settle(points, params, ear, pieces):
    """Only the free ends of a grown cut can meet clothes. Leave the fashion cuts as drawn."""
    if not pieces or not len(points) or params.classic or params.style not in ("bob", "lob", "layers", "long", "curls", "shag", "tousled", "ponytail"):
        return None
    from ..hair import TAIL_STEPS
    free = points[:, -TAIL_STEPS - 1:] if params.style == "ponytail" else points
    if not _reaches(free, pieces):
        return None
    low = np.r_[ear[:2] - .235, free[..., 2].min() - .04]
    high = ear + [.235, .235, .015]
    cloth = Cloth(pieces, low, high)
    return cloth if cloth.lay(free, ear[1] + .012, pieces) else None
