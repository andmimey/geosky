"""The tall plants of meadows and field edges in plain numpy: what stands above the grass and is seen one by one.

    cow_parsley     a white umbellifer, about a meter tall: forking ribbed stems, umbels of umbels, leaves cut like a fern
    charlock        a yellow crucifer, knee-high: loose heads of four-petaled flowers, buds above them and pods below
    hedge_mustard   a crucifer that has shot up, 1.2 to 1.7 m: a thin crooked stem with few leaves, side shoots and buds
    dock            the stiff brown stem of a ripe dock, with whorls of dry fruit: a dark stroke in a green field
    goosefoot       leafy ground cover: broad, toothed, bluish leaves on stalks all the way up a ribbed stem

Each is a function like those of :mod:`geosky.ground.flora_geometry`, ``species(rng, size, tone) -> MeshData``, and is listed in
the table there. They take a few words more: ``fine`` models every petal, for a plant that stands at the lens, and the keys
of :data:`SHAPES` change the plant. Distances are in meters. Two plants of one kind from the same ``rng`` branch alike with and without ``fine``.
"""

from __future__ import annotations

import numpy as np

from .flora_geometry import LEAF, STEM, _same, leaf_strip, ring_petals
from .grass_geometry import MeshData, add_spindles, add_tubes, along_path, frame_of, normalize, rgba, smoothstep, stem_path

WHITE = np.array([0.74, 0.80, 0.63])
YELLOW = np.array([0.76, 0.63, 0.030])
MUSTARD_LEAF = np.array([0.100, 0.160, 0.055])
MEALY = np.array([0.098, 0.168, 0.080])

#: what can be asked of each plant beside its size
SHAPES = {
    "cow_parsley": ("seeding", "fullness", "head_size"),
    "charlock": ("seeding", "fullness"),
    "hedge_mustard": ("stoutness",),
    "dock": ("stoutness", "fullness"),
    "goosefoot": ("fullness",),
}
#: heads that stand for one plant in the distance, where a head is one plain disc
FAR_HEADS = {"cow_parsley": 6.0, "charlock": 4.0, "hedge_mustard": 3.0, "dock": 2.0, "goosefoot": 5.0}
#: color of a head, stalks and all, once it has set seed
SEEDED = {"cow_parsley": (0.100, 0.165, 0.065), "charlock": (0.095, 0.150, 0.050)}


def gone(rng, species: str, seeding=None, count=None):
    """How far flowering has gone in one plant, or in ``count`` of them, where the spec does not say."""
    if seeding is not None:
        return seeding
    if species == "charlock":
        return rng.uniform(0.0, 0.45, count)
    return rng.choice([0.0, 0.12, 0.45, 0.9], count, p=[0.45, 0.30, 0.17, 0.08])


def far_color(rng, species: str, color, seeding, count: int) -> np.ndarray:
    """Colors (count, 3) of heads seen from far off: from the color in bloom toward that of seed. Other kinds keep theirs."""
    color = np.broadcast_to(np.asarray(color, float), (count, 3))
    if species not in SEEDED:
        return color
    share = np.broadcast_to(gone(rng, species, seeding, count), count)[:, None] ** 0.8          # fruit hides the petals behind it
    return color * (1 - share) + np.asarray(SEEDED[species]) * share


# ------------------------------------------------------------------------------------------ parts
def crooked(rng, root, azimuth, lean, bend, length, points=10, wobble=0.06, power=1.5) -> np.ndarray:
    """A stem that leans and bends and is never quite straight: its heading wanders from node to node."""
    path = stem_path(root, azimuth, lean, bend, length, points, power)
    step = np.diff(path, axis=0)
    size = np.linalg.norm(step, axis=1, keepdims=True)
    turn = np.cumsum(rng.normal(0, wobble, (points - 1, 3)), axis=0) * np.linspace(0.4, 1.0, points - 1)[:, None]
    turn -= turn.mean(axis=0) * 0.7
    step = normalize(step / size + turn * [1, 1, 0.3]) * size
    return path[0] + np.concatenate([np.zeros((1, 3)), np.cumsum(step, axis=0)])


def _length(path) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _stem(mesh, path, r0, r1, color, sides=6, foot=None):
    """A stem that tapers from ``r0`` to ``r1``, with the color ``foot`` at its root."""
    k = len(path)
    t = np.linspace(0, 1, k)[:, None]
    low = np.asarray(color if foot is None else foot, float)
    col = np.concatenate([low * (1 - t) + np.asarray(color) * t, np.full((k, 1), 0.15)], axis=1)
    add_tubes(mesh, path[None], np.linspace(r0, r1, k)[None], col[None], sides=sides, gloss=0.25)


def _mark(mesh, name, points):
    """Remember places of the model under a name, for whoever sets the plant into a picture."""
    mesh.places.setdefault(name, []).append(np.asarray(points, float).reshape(-1, 3))


def fern_leaf(mesh, rng, root, azimuth, length, tone, lean=0.9, bend=0.6, pairs=7, color=LEAF):
    """A leaf cut two times over, as umbellifers have: a midrib, side ribs, and small toothed leaflets along them."""
    path = stem_path(root, azimuth, lean, bend, length, 9, 1.2)
    flat = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    with mesh.on_stem(path, 0.5):
        add_tubes(mesh, path[None], np.linspace(0.0014, 0.0005, 9)[None], rgba(tone(STEM), 0.2), sides=4)
        places = np.linspace(0.28, 0.99, pairs)
        pos, tan = along_path(path, places)
        base = tone(np.asarray(color) * rng.uniform(0.85, 1.2))
        for p, t, at in zip(pos, tan, places):
            reach = length * 0.42 * (1.02 - at) ** 0.75 + 0.008
            up = normalize(np.cross(t, flat))
            for side in (-1, 1):
                out = normalize(flat * side * 0.9 + t * 0.55 + up * rng.normal(0.05, 0.15))
                s = np.linspace(0, 1, 6)[:, None]
                rib = p + out * reach * s + t * reach * 0.12 * s ** 2 - np.array([0, 0, 1.0]) * reach * 0.18 * s ** 2
                add_tubes(mesh, rib[None], 0.0003, rgba(base, 0.3), sides=3)
                _leaflets(mesh, rng, rib, up, reach, base)


def _leaflets(mesh, rng, rib, up, reach, color):
    """Small leaves with two teeth on both sides of a rib: seven corners in three quads each."""
    n = max(4, int(reach / 0.0065))
    g = np.linspace(0.12, 1.0, n)
    q, d = along_path(rib, g)
    across = normalize(np.cross(d, up))
    for hand in (-1, 1):
        ln = ((0.25 * reach * (1.05 - g) ** 0.7 + 0.004) * rng.uniform(0.8, 1.2, n))[:, None]
        aim = normalize(across * hand * 0.85 + d * 0.65 + up * rng.normal(0, 0.22, (n, 1)))
        wide = normalize(np.cross(aim, up)) * ln * 0.21
        corners = np.stack([q, q + aim * ln * 0.38 + wide, q + aim * ln * 0.45, q + aim * ln * 0.38 - wide,
                            q + aim * ln * 0.78 + wide * 0.8, q + aim * ln, q + aim * ln * 0.78 - wide * 0.8], axis=1)
        faces = np.array([[0, 1, 2, 3], [2, 1, 4, 5], [2, 5, 6, 3]])
        quads = (faces[None] + (np.arange(n) * 7)[:, None, None]).reshape(-1, 4)
        shade = np.concatenate([np.repeat(rng.uniform(0.85, 1.15, (n, 1)), 3, axis=1), np.ones((n, 1))], axis=1)
        mesh.add(corners, quads=quads, color=np.repeat(shade * rgba(color, 0.4), 7, axis=0), gloss=0.1)


def umbel(mesh, rng, top, axis, rays, reach, tone, seeding=0.0, fine=True):
    """An umbel of umbels: ``rays`` stalks from one point, each with a little umbel of 6 to 11 flowers 3 mm across.

    ``seeding`` is the share of the flowers that have set seed: two-pronged green fruit in place of white petals."""
    top, axis = np.asarray(top, float), normalize(np.asarray(axis, float))
    _mark(mesh, "heads", top + axis * reach * 0.7)
    side, other, _ = frame_of(axis)
    k = np.arange(rays) + 0.5
    theta = 1.02 * np.sqrt(k / rays) * rng.uniform(0.85, 1.1, rays)
    phi = k * 2.39996 + rng.uniform(0, 6.28) + rng.normal(0, 0.12, rays)
    d = (np.sin(theta) * np.cos(phi))[:, None] * side + (np.sin(theta) * np.sin(phi))[:, None] * other + np.cos(theta)[:, None] * axis
    ln = reach * rng.uniform(0.8, 1.12, rays) * (1 - 0.18 * np.sqrt(k / rays))
    end = top + d * ln[:, None] + axis * 0.10 * reach
    mid = top + d * ln[:, None] * 0.5 - axis * 0.02 * reach
    green = tone(STEM * [1.0, 1.0, 1.1])
    add_tubes(mesh, np.stack([np.repeat(top[None], rays, axis=0), mid, end], axis=1), [[0.00042, 0.00034, 0.00030]], rgba(green, 0.2), sides=4 if fine else 3)
    add_spindles(mesh, top - axis * 0.001, axis, 0.003, 0.0022, rgba(green))

    n = rng.integers(6, 12, rays)
    owner = np.repeat(np.arange(rays), n)
    m = len(owner)
    order = np.concatenate([np.arange(c) for c in n]) + 0.5
    ray_dir = normalize(end - mid)[owner]
    ref = normalize(np.cross(ray_dir, np.array([0.31, 0.77, 0.55])))
    ref2 = np.cross(ray_dir, ref)
    t2, p2 = 1.15 * np.sqrt(order / n[owner]) * rng.uniform(0.8, 1.15, m), order * 2.39996 + owner * 1.7
    out = np.sin(t2)[:, None] * (np.cos(p2)[:, None] * ref + np.sin(p2)[:, None] * ref2) + np.cos(t2)[:, None] * ray_dir
    head = end[owner] + out * (0.0072 * rng.uniform(0.7, 1.2, m))[:, None]
    add_tubes(mesh, np.stack([end[owner], head], axis=1), 0.00015, rgba(green * 1.25, 0.3), sides=3)

    fruit = rng.random(m) < seeding
    s = np.flatnonzero(fruit)
    for hand in (-1, 1) if len(s) else ():
        add_spindles(mesh, head[s], normalize(out[s] + hand * 0.16 * ref[s]), rng.uniform(0.0055, 0.0085, len(s)), 0.0016,
                     rgba(tone(np.array([0.055, 0.115, 0.050])), 0.3), rgba((0.08, 0.12, 0.05), 0.2))
    s = np.flatnonzero(~fruit)
    if len(s):
        # Flowers face outward and up, and those at the edge of the umbel have larger petals.
        face = normalize(out[s] * 0.75 + axis * 0.55 + rng.normal(0, 0.18, (len(s), 3)))
        size = 0.0030 * rng.uniform(0.85, 1.2, len(s)) * (1 + 0.30 * np.clip(theta[owner[s]], 0, 1))
        _small_flowers(mesh, head[s], face, size, rng.uniform(0, 6.28, len(s)), rng.uniform(0.88, 1.04, len(s)), fine)


def _small_flowers(mesh, at, face, size, spin, tint, fine):
    """White flowers of five petals: with ``fine`` each petal is notched and folded, otherwise the flower is one star."""
    n, petals = len(at), 5
    u = normalize(np.cross(face, np.array([0.53, 0.21, 0.82])))
    v = np.cross(face, u)

    def corner(radius, turn, lift):
        b = (spin[:, None] + turn)[..., None]
        return at[:, None] + (u[:, None] * np.cos(b) + v[:, None] * np.sin(b)) * (size * radius)[:, None, None] + face[:, None] * (size * lift)[:, None, None]

    around = np.arange(petals) * 2 * np.pi / petals
    if fine:
        places = ((0.06, 0.0, 0.0), (0.72, 0.55, 0.20), (0.86, 0.0, 0.10), (0.72, -0.55, 0.20), (1.08, 0.30, 0.16), (1.08, -0.30, 0.16))
        verts = np.stack([corner(r, around + turn, lift) for r, turn, lift in places], axis=2).reshape(n, -1, 3)
        first = (np.arange(petals) * 6)[:, None]
        quads = np.array([[0, 1, 2, 3]]) + first
        tris = np.concatenate([np.array([[2, 1, 4]]) + first, np.array([[2, 5, 3]]) + first])
    else:
        verts = np.concatenate([at[:, None], corner(1.0, around, 0.15)], axis=1)
        quads, tris = None, np.array([[0, i + 1, (i + 1) % petals + 1] for i in range(petals)])
    count = verts.shape[1]
    offset = (np.arange(n) * count)[:, None, None]
    col = np.concatenate([np.broadcast_to(WHITE, (n, count, 3)) * tint[:, None, None], np.full((n, count, 1), 0.5)], axis=-1)
    mesh.add(verts, quads=None if quads is None else (quads[None] + offset).reshape(-1, 4), tris=(tris[None] + offset).reshape(-1, 3), color=col.reshape(-1, 4))
    if fine:
        add_spindles(mesh, at - face * 0.0006, face, 0.0011, 0.0010, rgba((0.42, 0.44, 0.24), 0.1))


# ------------------------------------------------------------------------------------------ plants
def cow_parsley(rng, size=1.0, tone=_same, fine=False, seeding=None, fullness=1.0, head_size=1.0) -> MeshData:
    """Cow parsley: hollow furrowed stems 0.8 to 1.15 m tall that fork again and again, white umbels 4 to 7 cm across, fern-like leaves.

    The umbels of the side branches overtop the one in the middle, and no two stand at one height. ``seeding`` is the share of
    flowers that have set seed (None draws one), ``fullness`` scales how many umbels there are and ``head_size`` how wide and closed they are."""
    mesh = MeshData()
    h = rng.uniform(0.80, 1.15) * size
    seeding = gone(rng, "cow_parsley", seeding)
    green = tone(STEM * np.array([1.05, 1.0, 1.0]) * rng.uniform(0.8, 1.15))
    red = np.array([0.13, 0.085, 0.060]) * rng.uniform(0.8, 1.1)
    foot = green * 0.45 + red * 0.55 if rng.random() < 0.5 else green
    thick, wide = size ** 0.5, head_size ** 0.5

    def crown(path, rays, reach, share):
        umbel(mesh, rng, path[-1], path[-1] - path[-3], max(3, int(rays * head_size)), wide * reach, tone, share, fine)

    for a in rng.uniform(0, 6.28) + np.arange(rng.integers(2, 5)) * 2.3:
        fern_leaf(mesh, rng, (0, 0, 0.01), a, rng.uniform(0.22, 0.36) * size, tone, lean=rng.uniform(0.35, 0.8), bend=0.9)
    main = crooked(rng, (0, 0, 0), rng.uniform(0, 6.28), rng.uniform(0, 0.10), rng.uniform(0, 0.25), h * 0.84, 12, 0.035)
    trunk = mesh.add_axes(main[None], 0.8, 1.5)[0]
    with mesh.follow(trunk):
        _stem(mesh, main, 0.0032 * thick, 0.0013, green, 7 if fine else 5, foot)
        crown(main, rng.integers(7, 12), 0.036 * rng.uniform(0.85, 1.2), min(1.0, seeding + 0.35 * (rng.random() < 0.4)))
    nodes = np.sort(rng.uniform(0.36, 0.90, max(1, int(round(rng.integers(3, 6) * fullness)))))
    heading = rng.uniform(0, 6.28)
    for i, f in enumerate(nodes):
        at, _ = along_path(main, [f])
        for twin in range(1 if f < 0.7 or rng.random() < 0.5 else 2):
            az = heading + i * 2.3 + twin * np.pi + rng.normal(0, 0.35)
            reach = h * (1.06 - f * 0.84) * rng.uniform(0.62, 1.0)
            arm = crooked(rng, at[0], az, rng.uniform(0.45, 0.75), rng.uniform(-0.55, -0.25), reach, 9, 0.05, 0.9)
            with mesh.follow(trunk):
                branch = mesh.add_axes(arm[None], 0.6)[0]
            with mesh.follow(branch):
                _stem(mesh, arm, 0.0019 * thick, 0.0009, green, 5 if fine else 4)
                crown(arm, rng.integers(7, 13), 0.035 * rng.uniform(0.80, 1.25), seeding)
                for g in np.sort(rng.uniform(0.35, 0.80, rng.integers(1, 4))):
                    q, _ = along_path(arm, [g])
                    for hand in range(rng.integers(1, 3)):
                        twig = crooked(rng, q[0], az + rng.choice([-1, 1]) * rng.uniform(0.6, 1.4) + hand * np.pi, rng.uniform(0.35, 0.8), rng.uniform(-0.5, -0.2),
                                       reach * (1.08 - g) * rng.uniform(0.6, 1.05), 7, 0.05, 0.9)
                        with mesh.on_stem(twig, 0.5):
                            _stem(mesh, twig, 0.0011, 0.0007, green, 4 if fine else 3)
                            crown(twig, rng.integers(5, 11), 0.029 * rng.uniform(0.75, 1.25), float(np.clip(seeding + rng.normal(0, 0.15), 0, 1)))
                fern_leaf(mesh, rng, at[0], az + rng.normal(0, 0.3), rng.uniform(0.07, 0.17) * size * (1.2 - f), tone, lean=0.8, bend=0.6, pairs=5)
    return mesh


def _raceme(mesh, rng, path, tone, flowers, pods, fine=True):
    """The head of a crucifer: buds in a dome, open flowers of four petals in a loose spike below it, and pods farther down."""
    length = _length(path)
    top, axis = path[-1], normalize(path[-1] - path[-2])
    side, other, _ = frame_of(axis)
    _mark(mesh, "heads", top - axis * 0.01)
    buds = 16
    k = np.arange(buds) + 0.5
    r = np.sqrt(k / buds)
    d = normalize((0.9 * r * np.cos(k * 2.4))[:, None] * side + (0.9 * r * np.sin(k * 2.4))[:, None] * other + axis)
    add_spindles(mesh, top + d * 0.0025, d, 0.0050 * rng.uniform(0.8, 1.2, buds), 0.0026, rgba(tone(np.array([0.22, 0.25, 0.05])), 0.3), rgba((0.55, 0.47, 0.04), 0.3), belly=0.6)
    # The spike opens from below: the lowest flowers are the oldest, stand farthest apart and hang most.
    spike = 0.0017 * flowers
    for i in range(flowers):
        age = i / max(flowers, 1)
        down = (0.002 + spike * age ** 1.25) * rng.uniform(0.85, 1.15)
        base, up = (v[0] for v in along_path(path, [max(1.0 - down / length, 0.05)]))
        a = i * 2.39996 + rng.normal(0, 0.25)
        d = normalize(side * np.cos(a) + other * np.sin(a) + up * (0.95 - 0.80 * age))
        tip = base + d * rng.uniform(0.009, 0.016)
        add_tubes(mesh, np.stack([base, tip])[None], 0.0003, rgba(tone(STEM * 1.2), 0.2), sides=3)
        ring_petals(mesh, rng, tip, normalize(d + up * 0.25), 4, 0.0085 * rng.uniform(0.85, 1.15), 0.0070,
                    lambda s: 0.30 + 0.72 * smoothstep(0.15, 0.7, s) - 0.28 * smoothstep(0.85, 1.0, s), lambda s, v: YELLOW * (0.84 + 0.2 * s[..., None]),
                    base_radius=0.0006, tilt=rng.uniform(0.15, 0.6), curve=-0.35, cup=0.15, rows=4 if fine else 3, cols=3, translucency=0.5)
        add_spindles(mesh, tip, normalize(d + rng.normal(0, 0.25, (4, 3))), 0.0042, 0.0009, rgba((0.60, 0.48, 0.03), 0.2))
    if pods:
        f = np.linspace(0.40, max(0.45, 1 - (spike + 0.010) / max(length, 0.05)), pods)
        pos, tan = along_path(path, f)
        a = np.arange(pods) * 2.39996 + rng.normal(0, 0.3, pods)
        d = normalize(side * np.cos(a)[:, None] + other * np.sin(a)[:, None] + tan * rng.uniform(0.9, 1.6, (pods, 1)))
        end = pos + d * 0.010
        add_tubes(mesh, np.stack([pos, end], axis=1), 0.0003, rgba(tone(STEM), 0.2), sides=3)
        add_spindles(mesh, end, normalize(d + tan * 0.5), rng.uniform(0.014, 0.034, pods) * np.linspace(1.0, 0.5, pods), 0.0021, rgba(tone(np.array([0.13, 0.19, 0.06])), 0.2))


def _toothed(s):
    return (0.22 + 0.9 * np.sin(np.pi * np.clip(s, 0, 1) ** 0.75)) * (0.78 + 0.22 * np.abs(np.sin(s * 21)))


def _lobed(s):
    """Small lobes along the stalk and one large one at the end, as leaves of charlock and rape have."""
    return 0.10 + 0.34 * np.abs(np.sin(s * 9.5)) * (1 - smoothstep(0.45, 0.6, s)) + 1.0 * smoothstep(0.42, 0.62, s) * np.sqrt(np.clip(1 - ((s - 0.72) / 0.29) ** 2, 0, 1))


def _diamond(s):
    """Broadest a third of the way out, with blunt teeth: the leaf of a goosefoot."""
    return np.minimum(smoothstep(-0.05, 0.36, s), 1.0 - smoothstep(0.30, 1.04, s) * 0.97) * (0.84 + 0.16 * np.abs(np.sin(s * 15.0)))


def charlock(rng, size=1.0, tone=_same, fine=False, seeding=None, fullness=1.0) -> MeshData:
    """Charlock or rape: a leafy branching stem 0.5 to 0.75 m tall, with a loose yellow spike 4 to 7 cm long on every branch.

    ``seeding`` is how far flowering has gone: 0 is all flowers, 1 pods with a few flowers on top. None draws one."""
    mesh = MeshData()
    h = rng.uniform(0.50, 0.76) * size
    seeding = gone(rng, "charlock", seeding)
    for a in rng.uniform(0, 6.28) + np.arange(rng.integers(3, 6)) * 2.4:
        leaf_strip(mesh, rng, (0, 0, 0.01), a, rng.uniform(0.14, 0.24) * size, 0.062 * size, _lobed, tone, lean=rng.uniform(0.4, 0.9), bend=rng.uniform(0.6, 1.2),
                   rows=18, cols=5, color=MUSTARD_LEAF, gloss=0.15)
    main = crooked(rng, (0, 0, 0), rng.uniform(0, 6.28), rng.uniform(0, 0.12), rng.uniform(0, 0.2), h, 11, 0.04)
    trunk = mesh.add_axes(main[None], 0.75, 1.5)[0]
    green = tone(STEM * [1.0, 1.05, 0.95])
    with mesh.follow(trunk):
        _stem(mesh, main, 0.0030, 0.0013, green, 6 if fine else 5)
        _raceme(mesh, rng, main, tone, max(3, int(rng.integers(30, 44) * (1 - 0.8 * seeding))), int(rng.integers(4, 12) * (0.5 + 1.8 * seeding)), fine)
    for i, f in enumerate(np.sort(rng.uniform(0.30, 0.88, max(1, int(round(rng.integers(2, 6) * fullness)))))):
        at, _ = along_path(main, [f])
        az = i * 2.4 + rng.uniform(0, 1.0)
        arm = crooked(rng, at[0], az, rng.uniform(0.40, 0.70), rng.uniform(-0.45, -0.2), h * (1.02 - f) * rng.uniform(0.65, 1.0), 8, 0.05, 1.0)
        with mesh.follow(trunk):
            branch = mesh.add_axes(arm[None], 0.5)[0]
        with mesh.follow(branch):
            _stem(mesh, arm, 0.0017, 0.0010, green, 4)
            _raceme(mesh, rng, arm, tone, max(3, int(rng.integers(20, 36) * (1 - 0.8 * seeding))), int(rng.integers(0, 7) * (0.5 + 1.8 * seeding)), fine)
            leaf_strip(mesh, rng, at[0], az, rng.uniform(0.05, 0.12) * size, 0.024, _toothed, tone, lean=0.8, bend=0.7, rows=14, cols=3, color=MUSTARD_LEAF, gloss=0.15)
    return mesh


def _bud_head(mesh, rng, path, tone):
    """A small cluster of buds and withered flowers at the tip of a shoot."""
    top, axis = path[-1], normalize(path[-1] - path[-2])
    _mark(mesh, "heads", top)
    n = int(rng.integers(5, 12))
    d = normalize(axis + rng.normal(0, 0.55, (n, 3)))
    at = top - axis * (rng.random(n) ** 1.5 * 0.014)[:, None]
    end = at + d * rng.uniform(0.003, 0.008, n)[:, None]
    add_tubes(mesh, np.stack([at, end], axis=1), 0.0003, rgba(tone(STEM), 0.2), sides=3)
    old = rng.random(n)[:, None]
    c = np.where(old < 0.62, tone(np.array([0.16, 0.20, 0.05]))[None], np.where(old < 0.84, np.array([[0.30, 0.21, 0.07]]), YELLOW[None]))
    add_spindles(mesh, end, d, rng.uniform(0.004, 0.0075, n), 0.0030, np.concatenate([c, np.full((n, 1), 0.3)], axis=1))


def hedge_mustard(rng, size=1.0, tone=_same, fine=False, stoutness=1.0) -> MeshData:
    """A tall crucifer near the end of its flowering, 1.2 to 1.7 m: one or two thin stems that change direction a little at every
    node, with small narrow leaves, short side shoots and a few buds. It stands out above a field and is seen against the sky."""
    mesh = MeshData()
    color = np.array([0.125, 0.205, 0.070])
    stout = stoutness
    for k in range(1 if rng.random() < 0.65 else 2):
        h = rng.uniform(1.20, 1.70) * size * (1 - 0.15 * k)
        main = crooked(rng, rng.normal(0, 0.012, 3) * [1, 1, 0], rng.uniform(0, 6.28), rng.uniform(0, 0.10), rng.uniform(-0.05, 0.20), h, 20, 0.05)
        green = tone(STEM * np.array([1.05, 1.22, 1.05]) * rng.uniform(0.9, 1.1))
        trunk = mesh.add_axes(main[None], 0.9, 1.5)[0]
        with mesh.follow(trunk):
            _stem(mesh, main, 0.0062 * stout, 0.0019 * stout, green, 7 if fine else 5, green * 0.85 + np.array([0.16, 0.12, 0.06]) * 0.15)
            _bud_head(mesh, rng, main, tone)
        nodes = max(6, int(h / 0.055))
        for i, f in enumerate(np.linspace(0.14, 0.97, nodes) + rng.normal(0, 0.008, nodes)):
            at, _ = along_path(main, [np.clip(f, 0.05, 0.985)])
            az = i * 2.39996 + rng.normal(0, 0.4)
            pick = rng.random()
            with mesh.follow(trunk):
                if pick < (0.60 if f > 0.3 else 0.85):
                    ln = (0.120 * max(1 - f, 0.0) ** 0.7 + 0.026 * stout) * rng.uniform(0.6, 1.35) * size
                    leaf_strip(mesh, rng, at[0], az, ln, ln * rng.uniform(0.26, 0.42), _toothed, tone, lean=rng.uniform(0.5, 1.1), bend=rng.uniform(0.2, 1.1),
                               rows=12, cols=3, color=color, gloss=0.15)
                if 0.45 < pick and f > 0.35:
                    ln = (0.30 * (1.05 - f) + 0.018) * rng.uniform(0.35, 1.1) * size
                    arm = crooked(rng, at[0], az, rng.uniform(0.5, 1.0), rng.uniform(-0.6, -0.1), ln, 7, 0.09, 0.9)
                    with mesh.on_stem(arm, 0.5):
                        _stem(mesh, arm, 0.0022 * stout, 0.0012 * stout, green, 4)
                        for g in rng.uniform(0.35, 0.95, rng.integers(1, 4)):
                            q, _ = along_path(arm, [g])
                            lf = rng.uniform(0.018, 0.042) * size * stout
                            leaf_strip(mesh, rng, q[0], rng.uniform(0, 6.28), lf, lf * 0.36, _toothed, tone, lean=rng.uniform(0.4, 1.1), bend=0.5, rows=7, cols=3, color=color, gloss=0.15)
                        _bud_head(mesh, rng, arm, tone)
    return mesh


def dock(rng, size=1.0, tone=_same, fine=False, stoutness=1.0, fullness=1.0) -> MeshData:
    """The stiff brown stem of a dock that has ripened, 0.55 to 0.95 m, with whorls of dry fruit: the dark strokes in a meadow."""
    mesh = MeshData()
    brown = np.array([0.115, 0.062, 0.036]) * rng.uniform(0.7, 1.3)
    for _ in range(rng.integers(1, 3)):
        h = rng.uniform(0.55, 0.95) * size
        main = crooked(rng, rng.normal(0, 0.01, 3) * [1, 1, 0], rng.uniform(0, 6.28), rng.uniform(0, 0.16), rng.uniform(0, 0.2), h, 10, 0.03)
        arms = [(main, 0.45)]
        for f in np.sort(rng.uniform(0.5, 0.85, max(0, int(round(rng.integers(1, 5) * fullness))))):
            at, _ = along_path(main, [f])
            arms.append((crooked(rng, at[0], rng.uniform(0, 6.28), rng.uniform(0.3, 0.5), -0.25, h * (1 - f) * rng.uniform(0.5, 0.95), 6, 0.04, 1.0), 0.1))
        with mesh.on_stem(main, 0.35):
            _mark(mesh, "heads", main[-1])
            for j, (path, low) in enumerate(arms):
                _stem(mesh, path, (0.0026 if j == 0 else 0.0013) * stoutness, 0.0008 * stoutness, brown * 1.3, 5)
                for f in np.linspace(low, 1.0, max(5, int((1 - low) * _length(path) / 0.0125))):
                    at, _ = along_path(path, [f])
                    n = int(rng.integers(7, 15) * (1.15 - 0.6 * f))
                    d = normalize(rng.normal(0, 1, (n, 3)) * [1, 1, 0.5] - [0, 0, 0.45])
                    shade = np.append(np.full(3, rng.uniform(0.75, 1.3)), 1)
                    add_spindles(mesh, at[0] + d * 0.003, d, rng.uniform(0.004, 0.0065, n), 0.0044, rgba(brown, 0.25) * shade, rgba(brown * 1.5, 0.3), belly=0.6, flatten=0.35)
    return mesh


def goosefoot(rng, size=1.0, tone=_same, fine=False, fullness=1.0) -> MeshData:
    """Goosefoot: a ribbed upright stem 0.45 to 0.8 m tall with broad, blunt-toothed leaves all the way up, bluish and a little mealy.

    Sown thickly it closes to a leafy cover, which grass blades alone never make. ``fullness`` scales the number of leaves."""
    mesh = MeshData()
    h = rng.uniform(0.45, 0.80) * size
    main = crooked(rng, (0, 0, 0), rng.uniform(0, 6.28), rng.uniform(0, 0.10), rng.uniform(0, 0.15), h, 10, 0.03)
    green = tone(STEM * np.array([0.95, 1.05, 1.05]))
    leaf = MEALY * rng.uniform(0.9, 1.12)

    def leafy(path, count, largest):
        """Leaves on long stalks along ``path``, largest in the lower half and small and steep at the tip."""
        for i, f in enumerate(np.linspace(0.10, 1.0, count)):
            at, _ = along_path(path, [min(f, 0.995)])
            ln = largest * (0.28 + 1.05 * np.sin(np.pi * np.clip(0.18 + 0.74 * f, 0, 1)) ** 0.9) * rng.uniform(0.8, 1.15)
            leaf_strip(mesh, rng, at[0], i * 2.39996 + rng.normal(0, 0.35), ln, ln * rng.uniform(0.50, 0.66), _diamond, tone,
                       lean=rng.uniform(0.55, 0.95) * (1.1 - 0.55 * f), bend=rng.uniform(0.5, 1.2), rows=13 if fine else 9, cols=5, fold=0.20,
                       color=leaf, gloss=0.45, rib=1.5, stalk=0.30, translucency=0.30)
        top, axis = path[-1], normalize(path[-1] - path[-2])
        n = 14
        d = normalize(axis + rng.normal(0, 0.5, (n, 3)))
        add_spindles(mesh, top - axis * 0.012 + d * 0.004, d, rng.uniform(0.004, 0.008, n), 0.0040, rgba(tone(MEALY * 1.35), 0.3), belly=0.5)

    trunk = mesh.add_axes(main[None], 0.65, 1.5)[0]
    with mesh.follow(trunk):
        _stem(mesh, main, 0.0036 * size ** 0.5, 0.0014, green, 7 if fine else 4, green * 0.8 + np.array([0.13, 0.06, 0.06]) * 0.2)
        _mark(mesh, "heads", main[-1])
        leafy(main, max(6, int(rng.integers(15, 21) * fullness)), 0.105 * size ** 0.7)
    for i, f in enumerate(np.sort(rng.uniform(0.12, 0.55, max(1, int(round(rng.integers(2, 5) * fullness)))))):
        at, _ = along_path(main, [f])
        arm = crooked(rng, at[0], i * 2.4 + rng.uniform(0, 1.2), rng.uniform(0.5, 0.9), rng.uniform(-0.5, -0.2), h * (0.85 - f) * rng.uniform(0.6, 0.95), 7, 0.04, 1.0)
        with mesh.follow(trunk):
            branch = mesh.add_axes(arm[None], 0.5)[0]
        with mesh.follow(branch):
            _stem(mesh, arm, 0.0018, 0.0010, green, 4)
            leafy(arm, max(5, int(rng.integers(7, 11) * fullness)), 0.070 * size ** 0.7)
    return mesh
