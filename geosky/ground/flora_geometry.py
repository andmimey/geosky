"""Small flowering plants in plain numpy, with real petal and leaf surfaces.

Each species is a function ``species(rng, size, tone) -> MeshData`` that returns one plant with its
root at the origin. ``size`` scales the natural height (1 is typical for the species) and ``tone``
shifts the greens so that leaves follow the hue and dryness of the grass around them.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np

from .grass_geometry import (
    MeshData, add_blades, add_spindles, add_tubes, along_path, disc, frame_of, grid_quads, normalize, rgba, smoothstep, stem_path,
)

LEAF = np.array([0.114, 0.174, 0.041])
STEM = np.array([0.120, 0.170, 0.055])
GOLD = np.array([0.84, 0.66, 0.030])


def _same(color):
    return color


def orient(points: np.ndarray, center, axis, roll: float = 0.0) -> np.ndarray:
    """Turn local points (z up) so that z follows ``axis``, then move them to ``center``."""
    side, other, axis = frame_of(axis)
    x = side * np.cos(roll) + other * np.sin(roll)
    y = np.cross(axis, x)
    return points[..., 0:1] * x + points[..., 1:2] * y + points[..., 2:3] * axis + np.asarray(center, float)


def ring_petals(mesh: MeshData, rng, center, axis, count: int, length, width, outline, color, base_radius: float = 0.001,
                tilt=0.1, curve=0.0, cup: float = 0.2, height=0.0, rows: int = 5, cols: int = 3, jitter: float = 0.08,
                ruffle: float = 0.0, notch: float = 0.0, translucency: float = 0.55, gloss: float = 0.0, start=None) -> None:
    """A ring of petals (or ray florets, or leaflets) around ``axis``.

    ``outline(s)`` gives the relative width along the petal, 0 at the base to 1 at the tip.
    ``tilt`` is the angle in radians above the plane square to the axis at the base and ``curve`` how
    much it changes by the tip. ``cup`` lifts the edges, ``notch`` cuts the tip back in the middle,
    ``ruffle`` crumples the outer edge. ``color`` is RGB or a function of (s, v) returning (..., 3).
    """
    s = np.linspace(0, 1, rows)
    v = np.linspace(-1, 1, cols)
    ln = np.broadcast_to(np.asarray(length, float), (count,)) * rng.normal(1, 0.06, count)
    wd = np.broadcast_to(np.asarray(width, float), (count,)) * rng.normal(1, 0.06, count)
    tl = np.broadcast_to(np.asarray(tilt, float), (count,)) + rng.normal(0, jitter, count)
    cv = np.broadcast_to(np.asarray(curve, float), (count,)) + rng.normal(0, jitter * 1.5, count)
    az = (np.arange(count) + rng.normal(0, 0.10, count)) * 2 * np.pi / count + (rng.uniform(0, 6.28) if start is None else start)
    mid = (s[1:] + s[:-1]) / 2
    ang = tl[:, None] + cv[:, None] * mid[None]
    ds = np.diff(s)[None] * ln[:, None]
    x = base_radius + np.concatenate([np.zeros((count, 1)), np.cumsum(np.cos(ang) * ds, axis=1)], axis=1)
    z = height + np.concatenate([np.zeros((count, 1)), np.cumsum(np.sin(ang) * ds, axis=1)], axis=1)
    half = 0.5 * wd[:, None] * outline(s)[None]
    slope = tl[:, None] + cv[:, None] * s[None]
    X = x[:, :, None] - notch * ln[:, None, None] * (1 - np.abs(v))[None, None] * smoothstep(0.6, 1.0, s)[None, :, None]
    Y = half[:, :, None] * v[None, None]
    lift = cup * half[:, :, None] * v[None, None] ** 2
    if ruffle:
        phase = rng.uniform(0, 6.28, (count, 1, 1))
        lift = lift + ruffle * ln[:, None, None] * s[None, :, None] ** 1.5 * np.sin(v[None, None] * 5.5 + phase + 2.5 * s[None, :, None])
    X = X - np.sin(slope)[:, :, None] * lift
    Z = z[:, :, None] + np.cos(slope)[:, :, None] * lift
    ca, sa = np.cos(az)[:, None, None], np.sin(az)[:, None, None]
    local = np.stack([X * ca - Y * sa, X * sa + Y * ca, Z], axis=-1)
    S, V = np.broadcast_to(s[None, :, None], X.shape), np.broadcast_to(v[None, None], X.shape)
    rgb = color(S, V) if callable(color) else np.broadcast_to(np.asarray(color, float), (*X.shape, 3))
    rgb = rgb * rng.uniform(0.92, 1.06, count)[:, None, None, None]
    col = np.concatenate([rgb, np.full((*X.shape, 1), translucency)], axis=-1)
    mesh.add(orient(local, center, axis), quads=grid_quads(count, rows, cols), color=col.reshape(-1, 4), gloss=gloss)


def dome(mesh: MeshData, center, axis, radius: float, height: float, color, rim_color=None, rings: int = 4, sides: int = 10,
         translucency: float = 0.05, below: bool = False) -> None:
    """A low dome: flower centers, and (with ``below``) the green cup under a flower head."""
    t = np.linspace(0, 1, rings)
    a = np.arange(sides + 1) * 2 * np.pi / sides
    r = radius * np.sin(t * np.pi / 2)
    z = height * np.cos(t * np.pi / 2) * (-1 if below else 1)
    pts = np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(z[:, None], sides + 1, axis=1)], axis=-1)
    c0, c1 = np.asarray(color, float), np.asarray(color if rim_color is None else rim_color, float)
    col = c0 * (1 - t[:, None]) + c1 * t[:, None]
    col = np.concatenate([np.repeat(col[:, None], sides + 1, axis=1), np.full((rings, sides + 1, 1), translucency)], axis=-1)
    mesh.add(orient(pts, center, axis), quads=grid_quads(1, rings, sides + 1), color=col.reshape(-1, 4))


def floret_dome(mesh: MeshData, rng, center, axis, radius: float, height: float, count: int, size: float, color, tip=None) -> None:
    """Tiny florets in the golden-angle spiral of a composite flower, over a dome."""
    k = np.arange(count) + 0.5
    r = np.sqrt(k / count)
    a = k * 2.399963
    pos = np.stack([radius * r * np.cos(a), radius * r * np.sin(a), height * (1 - r ** 2)], axis=1)
    out = np.stack([0.5 * r * np.cos(a), 0.5 * r * np.sin(a), np.ones(count)], axis=1)
    side, other, ax = frame_of(axis)
    turn = np.stack([side, other, ax])
    shade = np.append(np.ones(3), 1) * np.concatenate([np.repeat(rng.uniform(0.8, 1.15, (count, 1)), 3, axis=1), np.ones((count, 1))], axis=1)
    add_spindles(mesh, np.asarray(center) + pos @ turn, out @ turn, size * rng.uniform(0.8, 1.2, count), size * 0.75,
                 rgba(color, 0.1) * shade, None if tip is None else rgba(tip, 0.1) * shade, belly=0.7)


def leaf_strip(mesh: MeshData, rng, root, azimuth: float, length: float, width: float, outline, tone=_same, lean=0.9, bend=0.7,
               rows: int = 14, cols: int = 5, fold=0.25, color=LEAF, gloss=0.35, rib=1.7, stalk: float = 0.0, translucency=0.35, flex: float = 0.45) -> None:
    """One herb leaf: a strip along an arching midrib with any outline, lobed or plain.

    ``flex`` is how far it bends in the wind; leaves near the ground stand in still air.
    """
    s = np.linspace(0, 1, rows)
    path = stem_path(root, azimuth, lean, bend, length, rows, 1.0)
    path[:, 2] = np.maximum(path[:, 2], np.asarray(root)[2] * 0 + 0.003)
    tan = normalize(np.gradient(path, axis=0))
    side = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    normal = np.cross(tan, side)
    v = np.linspace(-1, 1, cols)
    blade_s = np.clip((s - stalk) / (1 - stalk), 0, 1)
    half = 0.5 * width * np.where(s < stalk, 0.06, outline(blade_s))
    wave = 0.06 * width * np.sin(9 * s + rng.uniform(0, 6.28))
    pts = path[:, None] + side[None, None] * (half[:, None] * v)[..., None] + normal[:, None] * (fold * half[:, None] * np.abs(v) + wave[:, None] * v)[..., None]
    base = tone(np.asarray(color) * rng.uniform(0.8, 1.25))
    vein = np.where(np.abs(v) < 0.01, rib, 1.0)[None, :, None]
    col = np.concatenate([np.broadcast_to(base * vein, (rows, cols, 3)), np.full((rows, cols, 1), translucency)], axis=-1)
    axis = mesh.add_axes(path[None], flex * min(1.0, length / 0.12))[0]
    mesh.add(pts, quads=grid_quads(1, rows, cols), color=col.reshape(-1, 4), gloss=gloss, axis=axis, along=np.repeat(s, cols))


def stem(mesh: MeshData, path: np.ndarray, r0: float, r1: float, color, sides: int = 4) -> None:
    k = len(path)
    add_tubes(mesh, path[None], np.linspace(r0, r1, k)[None], rgba(color, 0.15), sides=sides)


def nod(rng, axis, spread: float = 0.35) -> np.ndarray:
    """Tip a flower head off its stem axis; heads rarely face straight up."""
    return normalize(np.asarray(axis, float) + rng.normal(0, spread, 3))


def _heading(rng, lean: float) -> np.ndarray:
    a = rng.uniform(0, 2 * np.pi)
    return normalize(np.array([np.sin(lean) * np.cos(a), np.sin(lean) * np.sin(a), np.cos(lean)]))


# ------------------------------------------------------------------------------------ species
def daisy(rng, size=1.0, tone=_same) -> MeshData:
    """Lawn daisy: a flat rosette of spoon leaves and one to three heads 2 cm across, 4 to 9 cm up."""
    mesh = MeshData()
    for a in rng.uniform(0, 2 * np.pi) + np.arange(rng.integers(7, 12)) * 2.4:
        leaf_strip(mesh, rng, (0, 0, 0.002), a, rng.uniform(0.022, 0.04) * size, 0.013 * size,
                   lambda s: np.sin(np.pi * np.clip(s, 0, 1) ** 1.6) ** 0.7 + 0.08, tone, lean=1.25, bend=0.3, rows=7, cols=3, stalk=0.2)
    for _ in range(rng.integers(1, 4)):
        path = stem_path(rng.normal(0, 0.006, 3) * [1, 1, 0], rng.uniform(0, 6.28), rng.uniform(0, 0.35), rng.uniform(-0.2, 0.5), rng.uniform(0.045, 0.095) * size, 6)
        with mesh.on_stem(path, 0.5):
            stem(mesh, path, 0.0009, 0.0007, tone(STEM))
            _daisy_head(mesh, rng, path, 0.0100 * rng.uniform(0.85, 1.15), 0.0036, 34, tone, pink=rng.random() < 0.5, open_angle=rng.choice([0.05, 0.15, 0.55], p=[0.5, 0.35, 0.15]))
    return mesh


def _daisy_head(mesh, rng, path, reach, disc_radius, petals, tone, pink=False, open_angle=0.1):
    """White ray florets in two overlapping rows around a yellow, spirally packed disc."""
    axis, top = nod(rng, normalize(path[-1] - path[-2]), 0.34), path[-1]
    tips = np.array([0.80, 0.42, 0.50]) if pink else np.array([0.86, 0.86, 0.84])
    white = np.array([0.86, 0.86, 0.83])
    shade = lambda s, v: white + (tips - white) * smoothstep(0.75, 1.0, s)[..., None]
    outline = lambda s: 0.55 + 0.45 * np.sin(np.pi * np.clip(s * 0.85 + 0.1, 0, 1)) - 0.45 * smoothstep(0.85, 1.0, s)
    ln = reach - disc_radius * 0.75
    for k, n in enumerate((petals // 2, petals - petals // 2)):
        ring_petals(mesh, rng, top, axis, n, ln * (1 - 0.05 * k), ln * 0.29, outline, shade, base_radius=disc_radius * 0.75,
                    tilt=open_angle + 0.10 * k, curve=-0.25, cup=0.35, height=0.0004 * k, rows=4, cols=3, jitter=0.09, translucency=0.45)
    dome(mesh, top, axis, disc_radius * 0.95, disc_radius * 0.55, GOLD * 0.75)
    floret_dome(mesh, rng, top, axis, disc_radius, disc_radius * 0.6, 55, disc_radius * 0.30, GOLD * 0.9, GOLD * 1.15)
    dome(mesh, top, axis, disc_radius * 1.15, disc_radius * 0.8, tone(STEM), tone(LEAF), below=True)


def oxeye(rng, size=1.0, tone=_same) -> MeshData:
    """Oxeye daisy: a meadow plant 35 to 60 cm tall with heads 4 to 5 cm across."""
    mesh = MeshData()
    for _ in range(rng.integers(1, 4)):
        root = rng.normal(0, 0.02, 3) * [1, 1, 0]
        h = rng.uniform(0.34, 0.60) * size
        path = stem_path(root, rng.uniform(0, 6.28), rng.uniform(0, 0.2), rng.uniform(-0.1, 0.5), h, 9)
        with mesh.on_stem(path, 0.68):
            stem(mesh, path, 0.0016, 0.0011, tone(STEM))
            _daisy_head(mesh, rng, path, 0.0235 * rng.uniform(0.85, 1.12), 0.0078, 26, tone, open_angle=rng.choice([-0.12, 0.08, 0.35], p=[0.35, 0.5, 0.15]))
            for f in np.linspace(0.05, 0.75, 8):
                at, _ = along_path(path, [f])
                leaf_strip(mesh, rng, at[0], rng.uniform(0, 6.28), (0.055 - 0.04 * f) * size, 0.011, lambda s: 0.45 + 0.5 * s + 0.16 * np.sin(s * 38), tone,
                           lean=0.7, bend=0.6, rows=12, cols=3)
    return mesh


def dandelion(rng, size=1.0, tone=_same) -> MeshData:
    """Dandelion: toothed rosette, yellow heads 3 to 4 cm across, and now and then a seed clock."""
    mesh = MeshData()
    tooth = lambda s: (0.20 + 0.80 * smoothstep(0.0, 0.8, s)) * (0.42 + 0.58 * (1 - np.mod(s * 5.5, 1.0))) * (1 - smoothstep(0.86, 1.0, s)) + 0.03
    for a in rng.uniform(0, 6.28) + np.arange(rng.integers(8, 13)) * 2.4:
        leaf_strip(mesh, rng, (0, 0, 0.002), a + rng.normal(0, 0.15), rng.uniform(0.09, 0.17) * size, 0.036 * size, tooth, tone,
                   lean=rng.uniform(0.7, 1.25), bend=rng.uniform(0.2, 0.7), rows=34, cols=3, color=LEAF * [1.0, 1.02, 0.9])
    for _ in range(rng.integers(1, 4)):
        h = rng.uniform(0.07, 0.17) * size
        path = stem_path(rng.normal(0, 0.006, 3) * [1, 1, 0], rng.uniform(0, 6.28), rng.uniform(0.05, 0.4), rng.uniform(-0.4, 0.2), h, 7)
        with mesh.on_stem(path, 0.45):
            stem(mesh, path, 0.0022, 0.0018, tone(np.array([0.15, 0.14, 0.06])), sides=6)
            axis, top = nod(rng, normalize(path[-1] - path[-2]), 0.22), path[-1]
            if rng.random() < 0.18:
                _seed_clock(mesh, rng, top, axis)
                continue
            opening = rng.uniform(0.85, 1.1)
            strap = lambda s: 0.7 + 0.3 * s
            gold = lambda s, v: GOLD * np.array([0.98, 0.90, 1.0]) + np.array([0.04, 0.09, 0.01]) * s[..., None]
            for k, (n, ln, tilt) in enumerate(((40, 0.0190, 0.05), (38, 0.0175, 0.32), (32, 0.0150, 0.62), (24, 0.0118, 0.92), (14, 0.0080, 1.25))):
                ring_petals(mesh, rng, top, axis, n, ln * opening, 0.0029, strap, gold, base_radius=0.0035 - 0.0006 * k, tilt=tilt, curve=-0.15,
                            cup=0.3, height=0.001 * k, rows=3, cols=2, jitter=0.10, translucency=0.4)
            floret_dome(mesh, rng, top + axis * 0.003, axis, 0.0055, 0.0035, 40, 0.0055, GOLD * 0.85, GOLD * [1.0, 0.95, 1.0])
            dome(mesh, top, axis, 0.0055, 0.010, tone(LEAF), tone(LEAF * 1.1), below=True)
            ring_petals(mesh, rng, top - axis * 0.004, axis, 10, 0.009, 0.0026, lambda s: 1 - 0.8 * s, tone(LEAF), base_radius=0.0045, tilt=-0.5, curve=-1.1, rows=4, cols=2)
    return mesh


def _seed_clock(mesh, rng, top, axis):
    """The white globe of a ripe dandelion: seeds on fine stalks, each with a parasol of hairs."""
    n = 90
    k = np.arange(n) + 0.5
    z = 1 - 1.75 * k / n
    r = np.sqrt(np.clip(1 - z ** 2, 0, 1))
    d = orient(np.stack([r * np.cos(k * 2.39996), r * np.sin(k * 2.39996), z], axis=1), (0, 0, 0), axis)
    core = top + d * 0.0035
    white = np.array([0.72, 0.70, 0.66])
    dome(mesh, top, axis, 0.0035, 0.0035, (0.30, 0.24, 0.13))
    add_spindles(mesh, core, d, 0.0038, 0.0009, rgba((0.17, 0.11, 0.05)))
    add_tubes(mesh, np.stack([core + d * 0.003, core + d * 0.0125], axis=1), 0.00008, rgba(white, 0.5))
    hairs = 9
    owner = np.repeat(np.arange(n), hairs)
    spread = normalize(d[owner] + 1.15 * normalize(np.cross(d[owner], rng.normal(0, 1, (n * hairs, 3)))))
    base = core[owner] + d[owner] * 0.0125
    add_tubes(mesh, np.stack([base, base + spread * 0.0062], axis=1), [[0.00009, 0.00004]], rgba(white, 0.7))


def _trefoil(mesh, rng, at, size, tone, pale=True):
    """A clover leaf: three notched leaflets, each with a pale chevron."""
    base = tone(np.array([0.120, 0.180, 0.041]) * rng.uniform(0.8, 1.25))
    def color(s, v):
        mark = np.exp(-((s - 0.42 - 0.16 * np.abs(v)) / 0.09) ** 2) * (0.60 if pale else 0.25)
        return base * (1 + mark[..., None] * np.array([0.7, 0.5, 0.7]))
    ring_petals(mesh, rng, at, _heading(rng, rng.uniform(0, 0.45)), 3, size, size * 1.0, lambda s: np.sin(np.pi * np.clip(0.06 + 0.72 * s, 0, 1)) ** 0.9 * (1 - 0.25 * smoothstep(0.85, 1, s)),
                color, base_radius=0.0004, tilt=0.12, curve=-0.2, cup=0.28, rows=6, cols=5, notch=0.10, jitter=0.1, translucency=0.4, gloss=0.15)


def _clover(rng, size, tone, leaves, reach, leaf_height, leaf_size, heads, head_height, head_radius, pink):
    mesh = MeshData()
    roots, _, bearing = disc(rng, leaves, reach * 0.6)
    for root, b in zip(roots, bearing):
        path = stem_path(root, b + rng.normal(0, 0.6), rng.uniform(0.1, 0.5), rng.uniform(-0.3, 0.3), leaf_height * rng.uniform(0.45, 1.15) * size, 4)
        with mesh.on_stem(path, 0.5):
            stem(mesh, path, 0.0006, 0.0005, tone(STEM), sides=3)
            _trefoil(mesh, rng, path[-1], leaf_size * rng.uniform(0.7, 1.2) * size, tone)
    for _ in range(heads):
        root = np.append(rng.normal(0, reach * 0.35, 2), 0)
        path = stem_path(root, rng.uniform(0, 6.28), rng.uniform(0, 0.25), rng.uniform(-0.2, 0.3), head_height * rng.uniform(0.75, 1.2) * size, 6)
        with mesh.on_stem(path, 0.62):
            stem(mesh, path, 0.0009, 0.0008, tone(STEM), sides=3)
            n = 90
            k = np.arange(n) + 0.5
            z = 1 - 1.72 * k / n
            r = np.sqrt(np.clip(1 - z ** 2, 0, 1))
            axis = normalize(path[-1] - path[-2])
            d = orient(np.stack([r * np.cos(k * 2.39996), r * np.sin(k * 2.39996), z], axis=1), (0, 0, 0), axis)
            up = normalize(d + axis * (0.62 * smoothstep(-0.75, 0.2, z) - 0.12)[:, None] + rng.normal(0, 0.10, (n, 3)))
            old = smoothstep(0.62, 1.0, k / n)[:, None] * rng.uniform(0.0, 0.9)
            fresh = np.array([0.52, 0.10, 0.26]) if pink else np.array([0.74, 0.73, 0.62])
            tip = np.array([0.66, 0.22, 0.42]) if pink else np.array([0.84, 0.82, 0.78])
            brown = np.array([0.24, 0.13, 0.07])
            lo = np.concatenate([(fresh * 0.75) * (1 - old) + brown * old, np.full((n, 1), 0.3)], axis=1)
            hi = np.concatenate([tip * (1 - old) + brown * 1.3 * old, np.full((n, 1), 0.4)], axis=1)
            center = path[-1] + axis * head_radius * 0.6
            add_spindles(mesh, center + d * head_radius * 0.25, up, head_radius * rng.uniform(0.72, 0.95, n), head_radius * 0.27, lo, hi, belly=0.6, flatten=0.7)
    return mesh


def clover(rng, size=1.0, tone=_same) -> MeshData:
    """White clover: a low mat of three-part leaves with a few round white heads just above it."""
    return _clover(rng, size, tone, rng.integers(16, 30), 0.13, 0.055, 0.0125, rng.integers(0, 4), 0.095, 0.0095, False)


def red_clover(rng, size=1.0, tone=_same) -> MeshData:
    """Red clover: taller than white clover, 20 to 40 cm, with purple-pink heads."""
    return _clover(rng, size, tone, rng.integers(12, 20), 0.10, 0.20, 0.022, rng.integers(2, 5), 0.30, 0.0135, True)


def _divided_leaf(mesh, rng, root, azimuth, length, tone, lobes=5):
    """A hand-shaped leaf cut into narrow lobes, on its own stalk (buttercup)."""
    path = stem_path(root, azimuth, rng.uniform(0.3, 0.7), 0.4, length, 5)
    with mesh.on_stem(path, 0.5):
        stem(mesh, path, 0.0008, 0.0006, tone(STEM), sides=3)
        for a in np.linspace(-1.5, 1.5, lobes):
            leaf_strip(mesh, rng, path[-1], azimuth + a, length * 0.42 * (1 - 0.18 * abs(a)), length * 0.15, lambda s: 0.25 + np.sin(np.pi * s ** 0.8) * (0.8 + 0.35 * np.sin(s * 17)), tone,
                       lean=1.2, bend=0.4, rows=8, cols=3)


def buttercup(rng, size=1.0, tone=_same) -> MeshData:
    """Meadow buttercup: thin branching stems 25 to 55 cm tall with glossy yellow cups 2 cm across."""
    mesh = MeshData()
    h = rng.uniform(0.27, 0.52) * size
    for a in rng.uniform(0, 6.28) + np.arange(4) * 1.7:
        _divided_leaf(mesh, rng, (0, 0, 0), a, h * rng.uniform(0.22, 0.38), tone)
    path = stem_path((0, 0, 0), rng.uniform(0, 6.28), rng.uniform(0, 0.15), rng.uniform(0, 0.3), h, 8)
    main = mesh.add_axes(path[None], 0.85, 1.4)[0]
    with mesh.follow(main):
        stem(mesh, path, 0.0013, 0.0008, tone(STEM), sides=3)
    ends = [(path, main)]
    for f in rng.uniform(0.4, 0.75, rng.integers(1, 4)):
        at, _ = along_path(path, [f])
        side = stem_path(at[0], rng.uniform(0, 6.28), rng.uniform(0.4, 0.7), -0.45, h * (1.02 - f) * rng.uniform(0.75, 1.1), 6, 1.0)
        with mesh.follow(main):
            branch = mesh.add_axes(side[None], 0.45)[0]
        with mesh.follow(branch):
            stem(mesh, side, 0.0008, 0.0006, tone(STEM), sides=3)
        ends.append((side, branch))
    yellow = np.array([0.86, 0.69, 0.015])
    for p, axis_of in ends:
        mesh.current = axis_of
        axis, top = nod(rng, normalize(p[-1] - p[-2]), 0.30), p[-1]
        if rng.random() < 0.15:
            dome(mesh, top, axis, 0.0032, 0.0035, tone(LEAF * 1.5))
            dome(mesh, top, axis, 0.0032, 0.0035, tone(LEAF * 1.5), below=True)
            continue
        cupped = lambda s: np.sin(np.pi * np.clip(0.10 + 0.70 * s, 0, 1)) ** 0.8
        shade = lambda s, v: yellow * (0.86 + 0.18 * s[..., None])
        ring_petals(mesh, rng, top, axis, 5, 0.0138, 0.0140, cupped, shade, base_radius=0.0010, tilt=rng.uniform(0.25, 0.8), curve=0.35, cup=0.35,
                    rows=6, cols=5, jitter=0.07, translucency=0.4, gloss=1.0)
        floret_dome(mesh, rng, top, axis, 0.0036, 0.0022, 34, 0.0024, GOLD * 0.8, GOLD * 1.1)
        dome(mesh, top + axis * 0.0015, axis, 0.0016, 0.0022, (0.20, 0.24, 0.04))
    mesh.current = -1
    return mesh


def poppy(rng, size=1.0, tone=_same) -> MeshData:
    """Field poppy: wiry hairy stems 35 to 60 cm tall, four crumpled red petals, nodding buds, seed pods."""
    mesh = MeshData()
    green = np.array([0.108, 0.160, 0.068])
    feather = lambda s: (0.25 + 0.75 * np.sin(np.pi * s ** 0.8)) * (0.35 + 0.65 * np.abs(np.sin(s * 14)))
    for a in rng.uniform(0, 6.28) + np.arange(rng.integers(6, 10)) * 2.4:
        leaf_strip(mesh, rng, (0, 0, 0.002), a, rng.uniform(0.10, 0.19) * size, 0.05 * size, feather, tone, lean=rng.uniform(0.4, 1.0), bend=0.6, rows=28, cols=3, color=green, gloss=0.1)
    for i in range(rng.integers(2, 5)):
        h = rng.uniform(0.33, 0.60) * size
        kind = "flower" if i == 0 else rng.choice(["flower", "bud", "pod"], p=[0.55, 0.22, 0.23])
        nod = 2.6 if kind == "bud" else rng.uniform(-0.2, 0.5)
        path = stem_path(rng.normal(0, 0.012, 3) * [1, 1, 0], rng.uniform(0, 6.28), rng.uniform(0.02, 0.25), nod, h, 16, 7.0 if kind == "bud" else 2.0)
        mesh.current = -1
        mesh.current = int(mesh.add_axes(path[None], 0.9, 1.5)[0])
        stem(mesh, path, 0.0011, 0.0008, tone(green * 1.25), sides=3)
        hairs = 70
        at, tan = along_path(path, rng.uniform(0.05, 0.98, hairs))
        out = normalize(np.cross(tan, rng.normal(0, 1, (hairs, 3))))
        add_tubes(mesh, np.stack([at, at + out * 0.0035], axis=1), [[0.00008, 0.00003]], rgba((0.35, 0.34, 0.26), 0.5))
        for f in rng.uniform(0.2, 0.6, 2):
            leaf_at, _ = along_path(path, [f])
            leaf_strip(mesh, rng, leaf_at[0], rng.uniform(0, 6.28), 0.07 * size, 0.026, feather, tone, lean=0.7, bend=0.7, rows=20, cols=3, color=green, gloss=0.1)
        axis, top = normalize(path[-1] - path[-2]), path[-1]
        if kind == "flower":
            _poppy_head(mesh, rng, top, normalize(axis + rng.normal(0, 0.22, 3)))
        elif kind == "bud":
            for below in (False, True):
                dome(mesh, top + axis * 0.009, axis, 0.0052, 0.0095, tone(green * 1.3), below=below)
        else:
            dome(mesh, top + axis * 0.012, axis, 0.0050, 0.0015, (0.22, 0.19, 0.10), (0.16, 0.12, 0.07))
            dome(mesh, top + axis * 0.012, axis, 0.0046, 0.0125, tone(green * 1.7), tone(green * 1.9), below=True)
    mesh.current = -1
    return mesh


def _poppy_head(mesh, rng, top, axis):
    red, deep, blotch = np.array([0.72, 0.040, 0.012]), np.array([0.50, 0.014, 0.008]), np.array([0.030, 0.008, 0.012])
    marked = rng.random() < 0.6
    def color(s, v):
        c = deep + (red - deep) * smoothstep(0.1, 0.9, s)[..., None]
        spot = (1 - smoothstep(0.16, 0.26, s + 0.10 * np.abs(v)))[..., None] * (1.0 if marked else 0.35)
        return c * (1 - spot) + blotch * spot
    fan = lambda s: 0.18 + 0.95 * smoothstep(0.0, 0.62, s) - 0.34 * smoothstep(0.80, 1.0, s)
    size = rng.uniform(0.030, 0.038)
    cup = rng.uniform(0.35, 1.0)
    for k in range(2):
        ring_petals(mesh, rng, top, axis, 2, size * (1 - 0.06 * k), size * 1.55, fan, color, base_radius=0.0015, tilt=cup + 0.12 * k, curve=-0.45, cup=0.35, height=0.0006 * k,
                    rows=8, cols=11, ruffle=0.055, jitter=0.10, translucency=0.75, start=k * np.pi / 2 + 0.2, gloss=0.2)
    dome(mesh, top + axis * 0.0085, axis, 0.0036, 0.0010, (0.16, 0.20, 0.10), (0.05, 0.05, 0.03))
    dome(mesh, top + axis * 0.0085, axis, 0.0034, 0.0085, (0.11, 0.15, 0.07), below=True)
    n = 60
    a = rng.uniform(0, 6.28, n)
    out = orient(np.stack([np.cos(a), np.sin(a), rng.uniform(0.7, 2.0, n)], axis=1), (0, 0, 0), axis)
    tip = top + normalize(out) * rng.uniform(0.007, 0.0115, n)[:, None]
    dark = rgba((0.018, 0.012, 0.022))
    add_tubes(mesh, np.stack([np.repeat(top[None], n, axis=0), tip], axis=1), 0.00012, dark)
    add_spindles(mesh, tip, normalize(out), 0.0016, 0.0010, dark)


def cornflower(rng, size=1.0, tone=_same) -> MeshData:
    """Cornflower: slim gray-green branching stems 40 to 70 cm tall, blue heads with lobed trumpets."""
    mesh = MeshData()
    gray = np.array([0.130, 0.172, 0.090])
    h = rng.uniform(0.40, 0.68) * size
    path = stem_path((0, 0, 0), rng.uniform(0, 6.28), rng.uniform(0, 0.15), rng.uniform(0, 0.3), h, 9)
    main = mesh.add_axes(path[None], 0.72, 1.4)[0]
    with mesh.follow(main):
        stem(mesh, path, 0.0018, 0.0012, tone(gray), sides=3)
    ends = [(path, main)]
    for f in rng.uniform(0.35, 0.75, rng.integers(1, 5)):
        at, _ = along_path(path, [f])
        side = stem_path(at[0], rng.uniform(0, 6.28), rng.uniform(0.45, 0.7), -0.5, h * (1.03 - f) * rng.uniform(0.7, 1.1), 6, 1.0)
        with mesh.follow(main):
            branch = mesh.add_axes(side[None], 0.4)[0]
        with mesh.follow(branch):
            stem(mesh, side, 0.0012, 0.0010, tone(gray), sides=3)
        ends.append((side, branch))
    for p, axis_of in ends:
        mesh.current = axis_of
        for f in rng.uniform(0.05, 0.85, 6):
            at, _ = along_path(p, [f])
            leaf_strip(mesh, rng, at[0], rng.uniform(0, 6.28), rng.uniform(0.05, 0.10) * size, 0.005, lambda s: 1 - 0.85 * s ** 1.5, tone, lean=0.45, bend=0.8, rows=7, cols=3, color=gray, gloss=0.05)
    for p, axis_of in ends:
        mesh.current = axis_of
        axis, top = nod(rng, normalize(p[-1] - p[-2]), 0.25), p[-1]
        for below in (False, True):
            dome(mesh, top + axis * 0.006, axis, 0.0050, 0.0075, tone(np.array([0.13, 0.12, 0.05])), tone(np.array([0.10, 0.12, 0.045])), below=below)
        if rng.random() < 0.15:
            ring_petals(mesh, rng, top + axis * 0.011, axis, 8, 0.008, 0.003, lambda s: 1 - 0.6 * s, (0.06, 0.09, 0.50), base_radius=0.001, tilt=1.35, rows=3, cols=2)
            continue
        blue = lambda s, v: np.array([0.055, 0.095, 0.62]) * (0.70 + 0.45 * s[..., None])
        head = top + axis * 0.0115
        for a in rng.uniform(0, 6.28) + np.arange(9) * 2 * np.pi / 9 + rng.normal(0, 0.12, 9):
            # Each outer floret is a narrow tube that flares into five or six pointed lobes.
            out = orient(np.array([[np.cos(a), np.sin(a), rng.uniform(0.55, 0.95)]]), (0, 0, 0), axis)[0]
            out = normalize(out)
            throat = head + out * 0.011
            add_tubes(mesh, np.stack([head, throat])[None], [[0.0005, 0.0013]], rgba((0.07, 0.09, 0.50), 0.4))
            ring_petals(mesh, rng, throat, out, 6, 0.0098, 0.0040, lambda s: 0.75 + 0.45 * np.sin(np.pi * s) - 0.72 * s ** 2, blue, base_radius=0.0008, tilt=0.85, curve=-0.5, rows=4, cols=3, translucency=0.5)
        n = 26
        a, r = rng.uniform(0, 6.28, n), np.sqrt(rng.random(n))
        d = normalize(orient(np.stack([0.5 * r * np.cos(a), 0.5 * r * np.sin(a), np.ones(n)], axis=1), (0, 0, 0), axis))
        add_spindles(mesh, head, d, rng.uniform(0.008, 0.013, n), 0.0016, rgba((0.17, 0.05, 0.42), 0.3), rgba((0.10, 0.02, 0.22), 0.3), belly=0.75)
    mesh.current = -1
    return mesh


def yarrow(rng, size=1.0, tone=_same) -> MeshData:
    """Yarrow: stiff stems 30 to 55 cm tall that carry flat plates of tiny off-white flowers."""
    mesh = MeshData()
    h = rng.uniform(0.32, 0.55) * size
    fern = lambda s: (0.3 + 0.7 * np.sin(np.pi * s)) * (0.25 + 0.75 * np.abs(np.sin(s * 40)))
    for a in rng.uniform(0, 6.28) + np.arange(7) * 2.4:
        leaf_strip(mesh, rng, (0, 0, 0.002), a, rng.uniform(0.08, 0.15) * size, 0.020, fern, tone, lean=0.6, bend=0.7, rows=36, cols=3, color=np.array([0.095, 0.150, 0.058]))
    path = stem_path((0, 0, 0), rng.uniform(0, 6.28), rng.uniform(0, 0.12), rng.uniform(0, 0.2), h, 8)
    mesh.current = int(mesh.add_axes(path[None], 0.5, 1.4)[0])
    stem(mesh, path, 0.0016, 0.0013, tone(STEM), sides=4)
    for f in rng.uniform(0.15, 0.8, 6):
        at, _ = along_path(path, [f])
        leaf_strip(mesh, rng, at[0], rng.uniform(0, 6.28), 0.05 * size, 0.012, fern, tone, lean=0.6, bend=0.6, rows=24, cols=3, color=np.array([0.095, 0.150, 0.058]))
    axis, top = normalize(path[-1] - path[-2]), path[-1]
    rays = 15
    k = np.arange(rays) + 0.5
    r, a = np.sqrt(k / rays), k * 2.39996
    plate = 0.032 * rng.uniform(0.8, 1.2)
    crown = orient(np.stack([plate * r * np.cos(a), plate * r * np.sin(a), 0.034 - 0.007 * r ** 2 + rng.normal(0, 0.001, rays)], axis=1), top, axis)
    add_tubes(mesh, np.stack([np.repeat((top - axis * 0.004)[None], rays, axis=0), (top + crown) / 2 - axis * 0.004, crown], axis=1), 0.00055, rgba(tone(STEM), 0.1))
    n = rays * 9
    owner = np.repeat(np.arange(rays), 9)
    off = rng.normal(0, 0.0042, (n, 3)) * [1, 1, 0.12]
    side, other, ax = frame_of(axis)
    at = crown[owner] + off @ np.stack([side, other, ax])
    ang = np.arange(6) * np.pi / 3
    star = np.concatenate([np.zeros((1, 3)), np.stack([np.cos(ang), np.sin(ang), np.full(6, 0.15)], axis=1)]) * 0.0024
    verts = at[:, None] + (star @ np.stack([side, other, ax]))[None]
    fan = np.array([[0, i + 1, (i + 1) % 6 + 1] for i in range(6)])
    white = np.concatenate([np.full((1, 3), 0.55) * [1, 0.92, 0.6], np.full((6, 3), 0.78) * [1, 0.99, 0.94]])
    col = np.concatenate([np.broadcast_to(white, (n, 7, 3)) * rng.uniform(0.85, 1.05, (n, 1, 1)), np.full((n, 7, 1), 0.35)], axis=-1)
    mesh.add(verts, tris=(fan[None] + (np.arange(n) * 7)[:, None, None]).reshape(-1, 3), color=col.reshape(-1, 4))
    add_spindles(mesh, at - axis * 0.0032, axis, 0.0034, 0.0022, rgba(tone(STEM * 1.3), 0.1))
    mesh.current = -1
    return mesh


def plantain(rng, size=1.0, tone=_same) -> MeshData:
    """Ribwort plantain: a rosette of ribbed lance leaves, with a few dark heads on bare stems."""
    mesh = MeshData()
    for a in rng.uniform(0, 6.28) + np.arange(rng.integers(7, 13)) * 2.4:
        leaf_strip(mesh, rng, (0, 0, 0.002), a, rng.uniform(0.09, 0.19) * size, 0.020 * size, lambda s: np.sin(np.pi * np.clip(s, 0, 1) ** 0.85) ** 0.9 + 0.05, tone,
                   lean=rng.uniform(0.35, 1.1), bend=rng.uniform(0.3, 1.0), rows=11, cols=5, stalk=0.15, rib=1.45)
    for _ in range(rng.integers(0, 4)):
        path = stem_path(rng.normal(0, 0.005, 3) * [1, 1, 0], rng.uniform(0, 6.28), rng.uniform(0.02, 0.3), 0.15, rng.uniform(0.16, 0.34) * size, 7)
        with mesh.on_stem(path, 0.6):
            stem(mesh, path, 0.0009, 0.0007, tone(STEM), sides=3)
            n = 60
            f = np.linspace(0, 1, n)
            axis = normalize(path[-1] - path[-2])
            side, other, _ = frame_of(axis)
            a = np.arange(n) * 2.39996
            out = side * np.cos(a)[:, None] + other * np.sin(a)[:, None]
            girth = 0.0028 * np.sqrt(np.clip(np.sin(np.pi * (0.08 + 0.88 * f)), 0, 1))[:, None]
            add_spindles(mesh, path[-1] + axis * 0.018 * f[:, None] + out * girth, normalize(axis * 0.7 + out), 0.0028, 0.0018, rgba((0.070, 0.050, 0.025)), rgba((0.16, 0.12, 0.06)))
            ring = path[-1] + axis * 0.007
            stamens = normalize(out[::3] + axis * 0.25)
            add_tubes(mesh, np.stack([np.repeat(ring[None], len(stamens), axis=0), ring + stamens * 0.0065], axis=1), 0.0001, rgba((0.62, 0.58, 0.42), 0.4))
    return mesh


def _tall(name: str):
    """A plant of :mod:`geosky.ground.field_plants`, which is built from the parts above and so is loaded when it is first grown."""
    def make(rng, size=1.0, tone=_same, **shape) -> MeshData:
        return getattr(import_module(f"{__package__}.field_plants"), name)(rng, size, tone, **shape)
    return make


SPECIES = {
    # name: (builder, natural height in meters, far-view head color, far-view head width in meters)
    "daisy": (daisy, 0.07, (0.80, 0.79, 0.70), 0.020),
    "oxeye": (oxeye, 0.47, (0.80, 0.78, 0.66), 0.045),
    "dandelion": (dandelion, 0.13, tuple(GOLD * 0.95), 0.036),
    "clover": (clover, 0.09, (0.70, 0.68, 0.60), 0.019),
    "red_clover": (red_clover, 0.30, (0.52, 0.12, 0.28), 0.026),
    "buttercup": (buttercup, 0.40, (0.82, 0.64, 0.015), 0.024),
    "poppy": (poppy, 0.47, (0.68, 0.032, 0.010), 0.062),
    "cornflower": (cornflower, 0.54, (0.065, 0.10, 0.55), 0.040),
    "yarrow": (yarrow, 0.44, (0.74, 0.72, 0.64), 0.065),
    "plantain": (plantain, 0.20, (0.09, 0.07, 0.035), 0.008),
    "cow_parsley": (_tall("cow_parsley"), 0.97, (0.66, 0.66, 0.53), 0.055),
    "charlock": (_tall("charlock"), 0.63, (0.70, 0.52, 0.015), 0.042),
    "hedge_mustard": (_tall("hedge_mustard"), 1.45, (0.14, 0.17, 0.05), 0.012),
    "dock": (_tall("dock"), 0.75, (0.12, 0.07, 0.04), 0.018),
    "goosefoot": (_tall("goosefoot"), 0.62, (0.085, 0.135, 0.062), 0.090),
}
#: Plants that stand above the grass at their own height. The others stretch to be seen in tall grass and stay low in short grass.
TALL = ("cow_parsley", "charlock", "hedge_mustard", "dock", "goosefoot")


def far_flowers(rng, species: str, size: float, radius: float, heads: int, enlarge: float, tone=_same, colors=None) -> MeshData:
    """Many simplified flowers in one disc for the distance: a stem and a shallow cone per head. ``colors`` (heads, 3) are their own."""
    mesh = MeshData()
    _, height, color, width = SPECIES[species]
    root, _, _ = disc(rng, heads, radius)
    h = height * size * rng.uniform(0.75, 1.2, heads)
    lean, a = np.abs(rng.normal(0, 0.15, heads)), rng.uniform(0, 6.28, heads)
    d = np.stack([np.sin(lean) * np.cos(a), np.sin(lean) * np.sin(a), np.cos(lean)], axis=1)
    top = root + d * h[:, None]
    lines = mesh.add_axes(np.stack([root, top], axis=1), 0.7, 1.5)
    add_tubes(mesh, np.stack([root, top], axis=1), 0.0009 * enlarge ** 0.5, rgba(tone(STEM), 0.1), axis=lines)
    ang = np.arange(6) * np.pi / 3
    colors = np.broadcast_to(np.asarray(color if colors is None else colors, float), (heads, 3))
    for line, center, axis, w, shade in zip(lines, top, d, width * enlarge ** 0.5 * rng.uniform(0.8, 1.15, heads), colors):
        rim = np.stack([np.cos(ang), np.sin(ang), np.full(6, 0.45)], axis=1) * w / 2
        pts = np.concatenate([np.zeros((1, 3)), rim])
        tris = [[0, i + 1, (i + 1) % 6 + 1] for i in range(6)]
        col = rgba(shade * rng.uniform(0.8, 1.1), 0.4)
        mesh.add(orient(pts, center, normalize(axis + rng.normal(0, 0.25, 3))), tris=tris, color=col, axis=line, along=np.ones(7))
    return mesh
