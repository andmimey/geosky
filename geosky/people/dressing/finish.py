"""From solved pieces to a garment to look at: seams closed, distances to seams and hems, stitching threads."""
import numpy as np


def _edges(tri):
    return np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)


def _smooth(c, closed, passes):
    """A curve without its small bends (Taubin: it does not shrink); an open one keeps its ends."""
    for _ in range(passes):
        for k in (0.50, -0.52):
            way = 0.5 * (np.roll(c, 1, 0) + np.roll(c, -1, 0)) - c
            if not closed:
                way[[0, -1]] = 0
            c = c + k * way
    return c


class Finished:
    def __init__(self, d, g, body=None, clearance=0.0022, rounds=0):
        """``rounds``: how often every triangle is cut into four, with the surface and its seams made round on the way."""
        v, tri, uv, ties = (d[f"{g}_{k}"] for k in ("v", "tri", "uv", "ties"))
        self.d, self.g = d, g
        n = len(v)
        root = np.arange(n)
        for _ in range(8):                                            # vertices sewn together become one
            for a, b in (ties.T, ties.T[::-1]):
                np.minimum.at(root, a, root[b])
            root = root[root]
        keep, new = np.unique(root, return_inverse=True)
        count = np.bincount(new)
        self.v = np.stack([np.bincount(new, v[:, k]) / count for k in range(3)], axis=1)
        self.new = new
        self.moved = np.zeros(len(keep))
        self.curves = []
        self._even(new, ties, d[f"{g}_seam"], [str(x) for x in d[f"{g}_seam_names"]], new[tri])      # the collar's seam buckles from vertex to vertex in the solver
        t = new[tri]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        self.tri, self.flat_tri = t[ok], tri[ok]
        self.uv = uv[self.flat_tri]
        piece = d[f"{g}_piece"]
        border = d[f"{g}_border"]
        sewn = np.zeros(n, bool); sewn[ties.ravel()] = True
        self.piece, self.flat, self.names = piece, uv, [str(x) for x in d[f"{g}_piece_names"]]
        seam_d, hem_d = np.full(n, 1.0), np.full(n, 1.0)
        for k in range(len(self.names)):
            at = np.flatnonzero(piece == k)
            s = at[sewn[at]]
            h = at[border[at] & ~sewn[at]]
            for src, out in ((s, seam_d), (h, hem_d)):
                if len(src):
                    out[at] = np.minimum(out[at], np.linalg.norm(uv[at][:, None] - uv[src][None], axis=2).min(axis=1))
        self.seam_flat, self.hem_flat = seam_d, hem_d
        self.rounds = 0
        self.seam_d = np.full(len(keep), 9.0); np.minimum.at(self.seam_d, new, seam_d)
        self.hem_d = np.full(len(keep), 9.0); np.minimum.at(self.hem_d, new, hem_d)
        self.buttoned = str(d.get(g + "_style", "")) == "shirt"
        self.corners = self.uv.copy()                                 # of the triangles before they are cut
        if self.buttoned:
            self.neck = _neckline(d)
            self._tails()
            self._cuffs()
        for _ in range(rounds):
            self._cut()
        if rounds:                                                    # cutting an uneven mesh pulls a seam to and fro
            edges = _edges(self.tri)
            for at, closed in self.curves:
                self.v = self.v + self._along(at, _smooth(self.v[at], closed, 12 * 4 ** rounds) - self.v[at], edges, 2 ** (rounds + 1), 0.85)
            self._distances(sewn)
        self.info = dict(vertices=len(self.v), triangles=len(self.tri), merged=n - len(keep))
        nrm = np.zeros_like(self.v)
        fn = np.cross(self.v[self.tri[:, 1]] - self.v[self.tri[:, 0]], self.v[self.tri[:, 2]] - self.v[self.tri[:, 0]])
        for k in range(3):
            np.add.at(nrm, self.tri[:, k], fn)
        self.n = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)

    def _tails(self):
        """Turn the sides up along the draped surface so they stay between trousers and hands."""
        turned = self.v.copy()
        for name in ("tee front", "tee back"):
            k = self.names.index(name)
            at = np.flatnonzero(self.piece == k)
            # Both outlines begin with the hem, then the left side up to the dart or armhole.
            corner = at[1:][self.seam_flat[at[1:]] == 0][0]
            centre = 0.5 * (self.flat[at[0], 0] + self.flat[corner, 0])
            low = self.flat[corner, 1]
            side = at[(at >= corner) & self.d["tee_border"][at]]
            side = side[:np.argmax(self.flat[side, 1] > low + 0.13) + 1]
            x, y = self.flat[side].T
            width = lambda z: np.interp(z, y, x - centre)
            ids = at[self.flat[at, 1] < low + 0.110]
            u, v = self.flat[ids].T
            across = (u - centre) / width(v)
            z = v + 0.023 * across ** 2 * np.clip((low + 0.110 - v) / 0.080, 0, 1)
            points, ok = self.onto(k, np.c_[centre + across * width(z), z], 0)
            turned[self.new[ids[ok]]] = points[ok]
        self.v = turned

    def _cuffs(self):
        """Slide a cuff off the heel of the hand. Gather the spare length in two shallow folds above it."""
        skin = self.d["body_v"][self.d["body_skin"]]
        for name in ("sleeve L", "sleeve R"):
            k = self.names.index(name)
            rim = self.new[(self.piece == k) & (self.hem_flat == 0)]
            centre = self.v[rim].mean(0)
            axis = np.linalg.svd(self.v[rim] - centre, full_matrices=False)[2][-1]
            q = skin - centre
            q = q[np.linalg.norm(q, axis=1) < 0.085]
            ids = self.new[self.piece == k]
            axis *= np.sign((self.v[ids].mean(0) - centre) @ axis)
            z = q @ axis
            r = np.linalg.norm(q - z[:, None] * axis, axis=1)
            # Narrowest slice of the wrist, within reach of the hem.
            levels = np.arange(0, 0.036, 0.005)
            lift = min(levels, key=lambda s: np.median(r[abs(z - s) < 0.009]) if np.any(abs(z - s) < 0.009) else np.inf)
            q = self.v[ids] - centre
            z = q @ axis
            out = _unit(q - z[:, None] * axis)
            take = np.clip((0.150 - z) / 0.100, 0, 1) * lift
            folds = np.exp(-((z - 0.078 + 0.010 * out[:, 1]) / 0.014) ** 2)
            folds += 0.7 * np.exp(-((z - 0.125 - 0.016 * out[:, 0]) / 0.019) ** 2)
            self.v[ids] += take[:, None] * (axis + 0.10 * out) + 0.006 * folds[:, None] * out

    def _cut(self):
        """Every triangle into four, and the points moved as Loop has it: the surface becomes round and so do the seams in it.
        Triangle t becomes 4 t ... 4 t + 3."""
        v, t = self.v, self.tri
        n = len(v)
        e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        edge, at, count = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        at = at.ravel()
        across = np.zeros_like(v[edge[:, 0]])
        np.add.at(across, at, v[np.concatenate([t[:, 2], t[:, 0], t[:, 1]])])
        half = 0.5 * (v[edge[:, 0]] + v[edge[:, 1]])
        inner = count == 2
        half[inner] = 0.75 * half[inner] + 0.125 * across[inner]
        near, many = np.zeros_like(v), np.zeros(n)
        rim, open_ = np.zeros_like(v), np.zeros(n)
        for a, b in (edge.T, edge.T[::-1]):
            np.add.at(near, a, v[b]); np.add.at(many, a, 1)
            np.add.at(rim, a[~inner], v[b[~inner]]); np.add.at(open_, a[~inner], 1)
        many = np.maximum(many, 1)
        beta = np.where(many == 3, 3 / 16, 3 / (8 * many))[:, None]
        out = (1 - many[:, None] * beta) * v + beta * near
        out[open_ > 0] = v[open_ > 0]
        two = open_ == 2
        out[two] = 0.75 * v[two] + 0.125 * rim[two]
        m = n + at.reshape(3, -1).T                                   # the middles of 01, 12, 20
        self.v = np.vstack([out, half])
        number = edge[:, 0] * n + edge[:, 1]                          # ascending, as edge is
        longer = []
        for line, closed in self.curves:
            after = np.roll(line, -1) if closed else line[1:]
            here = line if closed else line[:-1]
            want = np.minimum(here, after) * n + np.maximum(here, after)
            k = np.minimum(np.searchsorted(number, want), len(number) - 1)
            if (number[k] == want).all():
                line = np.r_[np.c_[here, n + k].ravel(), line[-1:] if not closed else []].astype(int)
                longer.append((line, closed))
        self.curves = longer
        self.tri = np.stack([np.c_[t[:, 0], m[:, 0], m[:, 2]], np.c_[m[:, 0], t[:, 1], m[:, 1]], np.c_[m[:, 2], m[:, 1], t[:, 2]], m], axis=1).reshape(-1, 3)
        u = self.uv
        a, b, c = u[:, 0], u[:, 1], u[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        self.uv = np.stack([np.stack(x, axis=1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))], axis=1).reshape(-1, 3, 2)
        self.rounds += 1

    def _distances(self, sewn):
        """From every point of the fine mesh to the nearest seam and hem, measured in the flat piece to the lines themselves."""
        whole = self.d[f"{self.g}_tri"]
        e = np.sort(np.vstack([whole[:, [0, 1]], whole[:, [1, 2]], whole[:, [2, 0]]]), axis=1)
        edge, count = np.unique(e, axis=0, return_counts=True)
        edge = edge[count == 1]
        closed = sewn[edge].all(axis=1)
        of = np.repeat(self.piece[self.flat_tri[:, 0]], 4 ** self.rounds)
        self.seam_d, self.hem_d = np.full(len(self.v), 9.0), np.full(len(self.v), 9.0)
        for k in range(len(self.names)):
            mine = of == k
            ids, first = np.unique(self.tri[mine], return_index=True)
            for some, out in ((edge[closed], self.seam_d), (edge[~closed], self.hem_d)):
                some = some[self.piece[some[:, 0]] == k]
                if not len(some) or not len(ids):
                    continue
                a, way = self.flat[some[:, 0]], self.flat[some[:, 1]] - self.flat[some[:, 0]]
                long = np.maximum((way ** 2).sum(axis=1), 1e-18)
                for part in np.array_split(np.arange(len(ids)), len(ids) // 4000 + 1):
                    p = self.uv[mine].reshape(-1, 2)[first[part]][:, None] - a[None]
                    s = np.clip((p * way).sum(axis=2) / long, 0, 1)
                    far = np.linalg.norm(p - s[..., None] * way, axis=2).min(axis=1)
                    out[ids[part]] = np.minimum(out[ids[part]], far)

    def _even(self, new, ties, seam, names, tri, reach=2):
        """Draw the closed seams smooth (Taubin: they keep their length), and take the cloth beside them along, less and less.
        The solver leaves them wandering from vertex to vertex. The collar's is one ring; the others keep their ends."""
        curves = []
        if "neck front" in names:
            ring = [new[ties[seam == names.index(f"neck {w}"), 0]] for w in ("front", "back")]
            p = self.v
            if np.linalg.norm(p[ring[0][-1]] - p[ring[1][0]]) > np.linalg.norm(p[ring[0][-1]] - p[ring[1][-1]]):
                ring[1] = ring[1][::-1]
            curves.append((np.concatenate(ring), True, 30))
        curves += [(new[ties[seam == k, 0]], False, 8) for k, name in enumerate(names) if not name.startswith("neck")]
        edges = _edges(tri)
        before, self.curves = self.v, []
        for at, closed, passes in curves:
            at = at[np.r_[True, at[1:] != at[:-1]]] if len(at) else at
            if closed and at[0] == at[-1]:
                at = at[:-1]
            if len(at) < 5:
                continue
            step = np.linalg.norm(np.diff(self.v[at], axis=0), axis=1)
            if not closed and step.max() > 4 * np.median(step):       # a list that jumps is no curve
                continue
            self.v = self.v + self._along(at, _smooth(self.v[at], closed, passes) - self.v[at], edges, reach)
            self.curves.append((at, closed))
        self.moved = np.linalg.norm(self.v - before, axis=1)

    def _along(self, at, way, edges, reach, share=0.6):
        """How far every point goes when those at ``at`` go ``way``: each row further out takes a part of its neighbors'."""
        n = len(self.v)
        move, known = np.zeros((n, 3)), np.zeros(n, bool)
        move[at], known[at] = way, True
        for _ in range(reach):
            total, count = np.zeros((n, 3)), np.zeros(n)
            for i, j in (edges.T, edges.T[::-1]):
                ok = known[i] & ~known[j]
                np.add.at(total, j[ok], move[i[ok]]); np.add.at(count, j[ok], 1)
            row = count > 0
            move[row] = share * total[row] / count[row, None]
            known |= row
        return move

    def onto(self, k, pts, lift):
        """Points of the flat piece k on the draped cloth, ``lift`` meters above it; False where a point is off the piece."""
        sel = np.flatnonzero(self.piece[self.flat_tri[:, 0]] == k)
        a, b, c = (self.corners[sel, i] for i in range(3))
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        out, good = np.zeros((len(pts), 3)), np.zeros(len(pts), bool)
        for i, p in enumerate(pts):
            w0 = ((b[:, 1] - c[:, 1]) * (p[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[1] - c[:, 1])) / den
            w1 = ((c[:, 1] - a[:, 1]) * (p[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[1] - c[:, 1])) / den
            m = np.minimum(np.minimum(w0, w1), 1 - w0 - w1)
            j = int(m.argmax())
            if m[j] < -0.02:
                continue
            w, at = np.array([w0[j], w1[j], 1 - w0[j] - w1[j]]), sel[j]
            for _ in range(self.rounds):                              # on into the quarter where the point lies
                q = int(w.argmax()) if w.max() > 0.5 else 3
                w = np.array([1 - 2 * w[2], 1 - 2 * w[0], 1 - 2 * w[1]]) if q == 3 else np.where(np.arange(3) == q, 2 * w - 1, 2 * w)
                at = 4 * at + q
            t = self.tri[at]
            out[i], good[i] = w @ self.v[t], True
            if lift:
                q = w @ self.n[t]
                out[i] += lift * q / np.linalg.norm(q)
        return out, good

    def lines(self):
        """Where topstitching runs, as (piece, curve in the flat): along each hem, and beside the band and rib seams."""
        out = []
        for k, name in enumerate(self.names):
            at = np.flatnonzero(self.piece == k)
            uv = self.flat[at]
            lo, hi = uv.min(0), uv.max(0)
            if name.startswith(("front", "back", "tee", "sleeve")):
                rows = (0.017, 0.0225) if name.startswith(("tee", "sleeve")) else (0.020,)
                if self.buttoned:
                    rows = (0.003, 0.052) if name.startswith("sleeve") else (0.006,)
                low = uv[(self.hem_flat[at] < 1e-9) & (uv[:, 1] < lo[1] + 0.06)]            # the hem itself, straight or curved
                low = low[np.argsort(low[:, 0])]
                for up in rows:
                    out.append((k, low + (0, up)))
            if name.startswith("band"):
                for up in (0.002, hi[1] - lo[1] - 0.002):
                    out.append((k, np.array([(lo[0], lo[1] + up), (hi[0], lo[1] + up)])))
        return out

    def stitches(self, long=0.0026, space=0.0009, lift=0.00085):
        out = []
        lines = self.lines()
        hems = len(lines)
        if self.buttoned:
            k = self.names.index("tee front")
            x, top = self.flat[self.neck[0][len(self.neck[0]) // 2]]
            hem = self.flat[self.piece == k, 1].min()
            for side in (-1, 1):
                lines.append((k, np.array([[x + side * 0.012, y] for y in (hem + 0.003, top)])))
        for row, (k, c) in enumerate(lines):
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; total = along[-1]
            starts = np.arange(0, total, long + space)
            s = (starts[:, None] + long * np.array([0.0, 0.15, 0.5, 0.85, 1.0])).ravel()
            pts = np.c_[np.interp(s, along, c[:, 0]), np.interp(s, along, c[:, 1])]
            p, ok = self.onto(k, pts, lift + (0.0012 if row >= hems else 0))
            up = np.tile([-0.2, 0.9, 1.0, 0.9, -0.2], len(starts))
            flat, _ = self.onto(k, pts, 0.0)
            p = flat + (p - flat) * up[:, None]
            for i in range(len(starts)):
                if ok[5 * i:5 * i + 5].all():
                    out.append(p[5 * i:5 * i + 5])
        return out

    def shirt(self):
        """The closed front is one piece in the solve. Lay the overlap and buttons on its finished surface."""
        front, back = self.names.index("tee front"), self.names.index("tee back")
        neck = self.neck
        x, top = self.flat[neck[0][len(neck[0]) // 2]]
        hem = self.flat[self.piece == front, 1].min()
        y = np.linspace(hem + 0.001, top, round((top - hem) / 0.004))
        across = np.linspace(-0.015, 0.015, 9)
        uv = np.stack(np.meshgrid(x + across, y), axis=-1)
        rim = self.flat[neck[0][::-1]]
        uv[-1, :, 1] = np.interp(uv[-1, :, 0], rim[:, 0], rim[:, 1])
        strip, _ = self.onto(front, uv.reshape(-1, 2), 0.0015)
        yield _sheet("placket", strip.reshape(*uv.shape[:2], 3))
        for side in (0, -1):
            yield self._welt(front, uv[:, side], 0.0016)
        for at in np.linspace(hem + 0.066, top - 0.046, 6):
            yield self._button(front, x, at, 0.0015)
        for k in (back, self.names.index("sleeve L"), self.names.index("sleeve R")):
            lo, hi = self.flat[self.piece == k].min(0), self.flat[self.piece == k].max(0)
            x = np.arange(lo[0], hi[0], 0.003)
            y = hi[1] - 0.125 + 0.012 * ((x - x.mean()) / 0.18) ** 2 if k == back else x * 0 + lo[1] + 0.055
            yield self._welt(k, np.c_[x, y], 0.001)
            if k != back:
                yield self._button(k, (lo[0] + hi[0]) / 2, lo[1] + 0.028, 0.0005)
        ring = self.v[self.new[np.r_[neck[0], neck[1][-2:0:-1]]]]
        yield from self._collar(np.roll(ring, -(len(neck[0]) // 2), axis=0))

    def _welt(self, k, uv, lift):
        """A narrow turned edge at the seam."""
        p, ok = self.onto(k, uv, lift)
        a, _ = self.onto(k, uv, 0)
        p, a = p[ok], a[ok]
        side = _unit(np.cross(np.gradient(p, axis=0), p - a)) * 0.00085
        return _sheet("edge", np.stack([a - side, p, a + side], axis=1))

    def _button(self, k, x, y, lift):
        uv = np.array([[x, y], [x + 0.003, y]])
        p, _ = self.onto(k, uv, lift)
        q, _ = self.onto(k, uv[:1], lift + 0.001)
        return _button(p[0], q[0] - p[0], p[1] - p[0])

    def _collar(self, ring):
        """Roll the collar over a 30 mm stand. Find the outer edge on the shoulders by distance from the roll."""
        up = np.array([0., 0., 1.])
        centre = ring.mean(0)
        way = _unit((ring - centre) * (1, 1, 0))
        roll = _smooth(ring, True, 7) + 0.030 * up - 0.005 * way
        # The shoulder drops away sharply at the sides. Follow the neck there, leaving room for a finger.
        skin = self.d["body_v"][self.d["body_skin"]]
        skin = skin[np.linalg.norm(skin - centre, axis=1) < 0.16]
        for i, (p, out) in enumerate(zip(roll, way)):
            q = skin - p
            radius = q @ out
            room = 0.011 ** 2 - np.sum(q * q, axis=1) + radius ** 2
            near = room > 0
            shift = (radius[near] + np.sqrt(room[near])).max(initial=-0.015)
            roll[i] += min(shift, 0.010) * out
        roll = _smooth(roll, True, 8)
        roll = ring + 0.030 * _unit(roll - ring)
        yield _sheet("stand", np.stack([ring, roll])[:, np.r_[0:len(ring), 0]][:, ::-1])
        yield _button(0.5 * (ring[0] + roll[0]), way[0], ring[-1] - ring[1])

        # Leave the stand showing at centre front. Swing the two points out over the chest.
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([roll, roll[0]]), axis=0), axis=1))]
        at = np.linspace(0.012, s[-1] - 0.012, 121)

        def along(curve):
            return np.stack([np.interp(at, s, np.r_[q, q[0]]) for q in curve.T], axis=1)

        fold, out = along(roll), _unit(along(way))
        point = np.clip(1 - np.minimum(at - at[0], at[-1] - at) / 0.085, 0, 1)
        top = np.flatnonzero((self.v[:, 2] > ring[:, 2].min() - 0.08) & (np.linalg.norm(self.v - centre, axis=1) < 0.20))
        edge = []
        for p, u, tip in zip(fold, out, point):
            q = self.v[top] - p
            side = np.cross(u, up)
            swing = np.sign(at.mean() - at[len(edge)]) * 0.029 * tip
            cost = (np.linalg.norm(q, axis=1) - 0.043 - 0.027 * tip) ** 2 + (q @ side - swing) ** 2
            cost += np.maximum(0.004 - q @ u, 0) ** 2
            i = top[cost.argmin()]
            edge.append(self.v[i] + 0.002 * self.n[i])
        edge = _smooth(np.array(edge), False, 40)
        rows = [fold, fold + 0.002 * (out + up), fold + 0.004 * out]
        for t in np.linspace(0.1, 1, 10):
            rows.append((1 - t) * rows[2] + t * edge + 0.004 * np.sin(np.pi * t) * (out + up))
        yield _sheet("fall", np.array(rows))


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _sheet(name, grid):
    """Rows of a strip, joined with triangles."""
    n, m = grid.shape[:2]
    i = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    return name, grid.reshape(-1, 3), np.vstack([np.c_[i, i + 1, i + m], np.c_[i + 1, i + m + 1, i + m]])


def _button(p, normal, across):
    """A shallow rim and a dished face, 11 mm across."""
    n = _unit(normal)
    b = _unit(np.cross(n, across))
    t = np.linspace(0, 2 * np.pi, 25)[:, None]
    radial = np.cos(t) * np.cross(b, n) + np.sin(t) * b
    profile = [(0.0, -0.4), (5, -0.2), (5.5, 0.4), (5.5, 2), (5, 2.6), (4, 2.6), (3.5, 2), (0, 1.8)]
    _, v, tri = _sheet("button", np.array([p + 0.001 * (r * radial + z * n) for r, z in profile]))
    # Close each ring and make both centres single vertices.
    ids = np.arange(len(v)).reshape(len(profile), -1)
    ids[:, -1] = ids[:, 0]
    ids[[0, -1]] = ids[[0, -1], :1]
    keep, index = np.unique(ids.ravel(), return_inverse=True)
    tri = index[tri]
    return "button", v[keep], tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2])]


def _neckline(d):
    """Each outline runs from the left shoulder to the right around the neck."""
    names = list(d["tee_seam_names"])
    ties, seam = d["tee_ties"], d["tee_seam"]
    left = ties[seam == names.index("shoulder L")][-1]
    right = ties[seam == names.index("shoulder R")][0]
    return [np.arange(a, b + 1) for a, b in zip(left, right)]


def above_collar(worn, fade=0.012):
    """How much of each skin vertex may still be moved once the clothes are on: 1 above the collar, 0 from its edge down.
    Bones of the neck and collar that are sculpted afterwards would otherwise come through the cloth."""
    ribs = [i for i, n in enumerate(worn["tee_piece_names"]) if str(n).startswith("rib")] if "tee_piece_names" in worn else []
    skin = np.asarray(worn["body_v"], float)
    if str(worn.get("tee_style", "")) == "shirt":
        ring = np.asarray(worn["tee_v"], float)[np.concatenate(_neckline(worn))] + (0, 0, 0.030)
    elif ribs:
        ring = np.asarray(worn["tee_v"], float)[np.isin(worn["tee_piece"], ribs)]
    else:
        return np.ones(len(skin))
    away = np.arctan2(*(ring[:, :2] - ring[:, :2].mean(axis=0)).T)
    here = np.arctan2(*(skin[:, :2] - ring[:, :2].mean(axis=0)).T)
    edges = np.linspace(-np.pi, np.pi, 25)                              # the height of the edge, by direction from the middle of the neck
    middle = 0.5 * (edges[1:] + edges[:-1])
    top = np.array([ring[np.abs((away - a + np.pi) % (2 * np.pi) - np.pi) < 0.3, 2].max(initial=ring[:, 2].min()) for a in middle])
    return np.clip((skin[:, 2] - np.interp(here, middle, top, period=2 * np.pi)) / fade, 0.0, 1.0)
