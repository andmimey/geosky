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
        self.corners = self.uv.copy()                                 # of the triangles before they are cut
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
            q = w @ self.n[t]
            out[i], good[i] = w @ self.v[t] + lift * q / np.linalg.norm(q), True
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
        for k, c in self.lines():
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; total = along[-1]
            starts = np.arange(0, total, long + space)
            s = (starts[:, None] + long * np.array([0.0, 0.15, 0.5, 0.85, 1.0])).ravel()
            pts = np.c_[np.interp(s, along, c[:, 0]), np.interp(s, along, c[:, 1])]
            p, ok = self.onto(k, pts, lift)
            up = np.tile([-0.2, 0.9, 1.0, 0.9, -0.2], len(starts))
            flat, _ = self.onto(k, pts, 0.0)
            p = flat + (p - flat) * up[:, None]
            for i in range(len(starts)):
                if ok[5 * i:5 * i + 5].all():
                    out.append(p[5 * i:5 * i + 5])
        return out


def above_collar(worn, fade=0.012):
    """How much of each skin vertex may still be moved once the clothes are on: 1 above the collar, 0 from its edge down.
    Bones of the neck and collar that are sculpted afterwards would otherwise come through the cloth."""
    ribs = [i for i, n in enumerate(worn["tee_piece_names"]) if str(n).startswith("rib")] if "tee_piece_names" in worn else []
    skin = np.asarray(worn["body_v"], float)
    if not ribs:
        return np.ones(len(skin))
    ring = np.asarray(worn["tee_v"], float)[np.isin(worn["tee_piece"], ribs)]
    away = np.arctan2(*(ring[:, :2] - ring[:, :2].mean(axis=0)).T)
    here = np.arctan2(*(skin[:, :2] - ring[:, :2].mean(axis=0)).T)
    edges = np.linspace(-np.pi, np.pi, 25)                              # the height of the edge, by direction from the middle of the neck
    middle = 0.5 * (edges[1:] + edges[:-1])
    top = np.array([ring[np.abs((away - a + np.pi) % (2 * np.pi) - np.pi) < 0.3, 2].max(initial=ring[:, 2].min()) for a in middle])
    return np.clip((skin[:, 2] - np.interp(here, middle, top, period=2 * np.pi)) / fade, 0.0, 1.0)
