"""The skin unrolled at true scale (metres), so a pore is as big and as round on the nose as on the arm. NumPy alone.

    corner, uv = skin_flat.load(data, cache_dir)     # corner: (n, 4) index into uv for every skin quad; uv: (m, 2) metres

As-rigid-as-possible flattening that starts from the model's own UVs. It depends on the mesh topology and only weakly on the
person, so one result per topology is kept in cache_dir and serves every body made from the same template. The result for our
template is shipped as a file beside this module; without it the first person of a new topology takes some 40 s.
"""
import hashlib
import os

import numpy as np

SKIN_TILE = 1001
VERSION = 2


def _solver(rows, cols, vals, m):
    """A function that solves L x = b for a symmetric positive L (conjugate gradients, diagonal scaling, two columns)."""
    code = rows.astype(np.int64) * m + cols
    code, inv = np.unique(code, return_inverse=True)
    v = np.bincount(inv, vals); r, c = code // m, code % m
    diag = np.zeros(m); on = r == c; diag[r[on]] = v[on]; diag += 1e-7
    r, c, v = r[~on], c[~on], v[~on]
    deg = np.bincount(r, minlength=m); w = deg.max()                          # rows of equal length: a product is one fancy index
    start = np.concatenate([[0], np.cumsum(deg)[:-1]])
    J = np.repeat(np.arange(m), w).reshape(m, w); V = np.zeros((m, w))
    k = np.arange(len(r)) - start[r]; J[r, k] = c; V[r, k] = v

    def times(x):
        return diag[:, None] * x + np.einsum("ij,ijk->ik", V, x[J])

    def solve(b, x, steps, tol=1e-5):
        res = b - times(x); z = res / diag[:, None]; p = z; rz = (res * z).sum(0); stop = tol ** 2 * (b * b / diag[:, None]).sum(0)
        for _ in range(steps):
            Ap = times(p); a = rz / np.maximum((p * Ap).sum(0), 1e-300)
            x = x + a * p; res = res - a * Ap; z = res / diag[:, None]; new = (res * z).sum(0)
            if (new < stop).all():
                break
            p = z + new / np.maximum(rz, 1e-300) * p; rz = new
        return x
    return solve


def unroll(rest, quads, uvs, weight, steps=40):
    """Returns (uv vertex of every quad corner (n, 4), positions (m, 2) in metres, triangles' vertices, their two stretches)."""
    key = np.round(uvs.reshape(-1, 2) * 1e6).astype(np.int64)
    trip = np.concatenate([quads.reshape(-1, 1).astype(np.int64), key], 1)
    _, first, corner = np.unique(trip, axis=0, return_index=True, return_inverse=True)
    corner = corner.reshape(-1, 4); p = uvs.reshape(-1, 2)[first].astype(np.float64); m = len(p)
    split = ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])
    tri = np.concatenate([corner[:, k] for k in split]); tv = np.concatenate([quads[:, k] for k in split])
    a, b, c = (rest[tv[:, k]].astype(np.float64) for k in range(3))
    l1 = np.linalg.norm(b - a, axis=1); ex = (b - a) / np.maximum(l1, 1e-12)[:, None]
    cx = ((c - a) * ex).sum(1); cy = np.linalg.norm((c - a) - cx[:, None] * ex, axis=1)
    ok = (l1 > 1e-7) & (cy > 1e-7)
    tri, tv, l1, cx, cy = tri[ok], tv[ok], l1[ok], cx[ok], cy[ok]
    X = np.stack([np.zeros((len(l1), 2)), np.stack([l1, 0 * l1], 1), np.stack([cx, cy], 1)], 1)
    d1, d2 = p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]
    neg = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) < 0                     # mirrored islands get mirrored rest triangles
    X[neg, :, 1] *= -1
    w3 = weight[tv].mean(1)
    rows, cols, vals, E = [], [], [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        u, v = X[:, i] - X[:, k], X[:, j] - X[:, k]
        cot = np.clip((u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-14), 0.05, 8.0) * w3
        E.append((i, j, cot, X[:, i] - X[:, j]))
        rows += [tri[:, i], tri[:, j], tri[:, i], tri[:, j]]; cols += [tri[:, j], tri[:, i], tri[:, i], tri[:, j]]; vals += [-cot, -cot, cot, cot]
    solve = _solver(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), m)
    for step in range(steps):
        s = np.zeros((4, len(tri)))
        for i, j, cot, e in E:
            q = p[tri[:, i]] - p[tri[:, j]]
            s[0] += cot * (q * e).sum(1); s[1] += cot * (q[:, 1] * e[:, 0] - q[:, 0] * e[:, 1])
        n = np.maximum(np.hypot(s[0], s[1]), 1e-30); co, si = s[0] / n, s[1] / n
        rhs = 1e-7 * p
        for i, j, cot, e in E:
            r = np.stack([co * e[:, 0] - si * e[:, 1], si * e[:, 0] + co * e[:, 1]], 1) * cot[:, None]
            for k in range(2):
                rhs[:, k] += np.bincount(tri[:, i], r[:, k], m) - np.bincount(tri[:, j], r[:, k], m)
        p = solve(rhs, p, 400 if step == 0 else 60)
    J = np.linalg.solve(np.stack([X[:, 1], X[:, 2]], 1), np.stack([p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]], 1))
    return corner, p, tv, np.linalg.svd(J, compute_uv=False)


def compute(data):
    sel = data["tiles"] == SKIN_TILE
    w = 1.0 + 5 * data["g_hockey_mask"] + 12 * data["g_nose_region"] + 6 * data["g_left_orbital_region"] + 6 * data["g_right_orbital_region"] + 4 * data["g_ears"]
    return unroll(data["rest"], data["quads"][sel], data["uvs"][sel], np.asarray(w, np.float64))


def load(data, cache):
    sel = data["tiles"] == SKIN_TILE
    h = hashlib.sha1(np.ascontiguousarray(data["quads"][sel], np.int32).tobytes())
    h.update(np.round(np.ascontiguousarray(data["uvs"][sel], np.float64) * 1e5).astype(np.int32).tobytes())
    name = "skin_flat_v%d_%s.npz" % (VERSION, h.hexdigest()[:16])
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)     # shipped beside this module for our own template
    if not os.path.exists(path):
        path = os.path.join(cache, name)
    if os.path.exists(path):
        try:
            with np.load(path) as z:
                return z["corner"], z["uv"]
        except Exception:
            pass
    corner, uv = compute(data)[:2]
    os.makedirs(cache, exist_ok=True)
    part = "%s.%d.part.npz" % (path[:-4], os.getpid())
    np.savez_compressed(part, corner=corner.astype(np.int32), uv=uv.astype(np.float32))
    os.replace(part, path)
    return corner, uv
