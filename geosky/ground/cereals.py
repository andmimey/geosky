"""A cereal crop in plain numpy: wheat with its ears, awns, joints and dry leaves, and the same field from farther away.

What makes wheat read as wheat is the hook: a stem stands straight and turns over within a hand's width under the ear, and every ear
hangs by another amount. Then the awns, which catch the light; then two rows of spikelets; then how evenly the
crop stands, which no meadow does. :func:`wheat` models one plant of a few stems with all of that, :func:`far_crop` a round patch of
many stems with a plain ear each. Angles are in radians from upright, lengths in meters.
"""

from __future__ import annotations

import numpy as np

from .field_plants import _length, _mark
from .flora_geometry import STEM, _same
from .grass_geometry import MeshData, add_spindles, add_tubes, along_path, disc, frame_of, grid_quads, normalize, rgba, smoothstep, stem_path

GRAIN = np.array([0.50, 0.385, 0.205])                # a ripe ear
TURNING = np.array([0.42, 0.41, 0.15])                # the yellow-green between
MILKY = np.array([0.155, 0.225, 0.080])               # an ear in June
DOWN = np.array([0.0, 0.0, -1.0])


def ripened(ripeness: float) -> np.ndarray:
    """Color of ears and straw between green (0), yellow-green (0.5) and ripe (1)."""
    t = float(np.clip(ripeness, 0.0, 1.0)) * 2.0
    return MILKY * (1 - t) + TURNING * t if t < 1.0 else TURNING * (2.0 - t) + GRAIN * (t - 1.0)


def droops(rng, n: int, droop: float) -> np.ndarray:
    """How far each of ``n`` ears has turned over: from 17 degrees, standing, to 155, hanging.

    A field holds all of them at once. ``droop`` moves the mix: at 0 most stand, at 0.5 all are as frequent, at 1 most hang."""
    return 0.30 + 2.40 * rng.random(n) ** (3.2 ** (1.0 - 2.0 * float(np.clip(droop, 0.0, 1.0))))


def hooked(rng, height, ear, lean, neck, droop, crook, heading, points) -> tuple[np.ndarray, int]:
    """Center line of a stem and its ear, and the number of the point where the ear begins.

    The stem keeps its ``lean`` and turns over to ``neck`` within about ``crook`` meters of the ear; the ear goes on turning to ``droop``."""
    whole = height + ear
    at = (np.arange(points - 1) + 0.5) / (points - 1) * whole
    below = np.maximum(height - at, 0.0)
    theta = np.where(at < height, lean + (neck - lean) * np.exp(-below / crook), neck + (droop - neck) * np.clip((at - height) / ear, 0, 1) ** 0.8)
    swing = heading + np.cumsum(rng.normal(0, 0.03, points - 1))
    step = np.stack([np.sin(theta) * np.cos(swing), np.sin(theta) * np.sin(swing), np.cos(theta)], axis=1)
    path = np.concatenate([np.zeros((1, 3)), np.cumsum(step, axis=0)]) * whole / (points - 1)
    return path, int(round(height / whole * (points - 1)))


def _husks(mesh, base, aim, face, length, width, thick, color, tip_color, rows=7, sides=8, translucency=0.34):
    """Glumes and husks: boat-shaped scales with a keel, closed at both ends. All arrays are per scale."""
    n = len(base)
    s = np.linspace(0, 1, rows)
    a = np.arange(sides) * 2 * np.pi / sides
    profile = np.sin(np.pi * np.clip(0.07 + 0.92 * s ** 0.72, 0, 1)) ** 0.9
    profile[-1] = 0.04
    aim = normalize(aim)
    face = normalize(face - (face * aim).sum(-1, keepdims=True) * aim)
    side = np.cross(aim, face)
    keel = np.cos(a) * (1.0 + 0.30 * np.maximum(np.cos(a), 0) ** 6)
    ring = 0.5 * (face[:, None, None] * keel[None, None, :, None] * (thick[:, None] * profile)[:, :, None, None]
                  + side[:, None, None] * np.sin(a)[None, None, :, None] * (width[:, None] * profile)[:, :, None, None])
    swell = 0.056 * np.sin(np.pi * s)
    middle = base[:, None] + (aim[:, None] * s[None, :, None] + face[:, None] * swell[None, :, None]) * length[:, None, None]
    i, j = (v.ravel() for v in np.meshgrid(np.arange(rows - 1), np.arange(sides), indexing="ij"))
    k = (j + 1) % sides
    one = np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j], axis=-1)
    quads = (one[None] + (np.arange(n) * rows * sides)[:, None, None]).reshape(-1, 4)
    t = s[None, :, None, None]
    col = (color[:, None, None] * (1 - t) + tip_color[:, None, None] * t) * (1.0 - 0.13 * (np.arange(sides) % 2))[None, None, :, None]
    col = np.concatenate([np.broadcast_to(col, (n, rows, sides, 3)), np.full((n, rows, sides, 1), translucency)], axis=-1)
    mesh.add(middle[:, :, None] + ring, quads=quads, color=col.reshape(-1, 4), gloss=0.15)


#: The scales of one spikelet: how far each points along the spine, out to its row's side and across the ear; length, width and
#: thickness in meters; the share that carry an awn. Two empty glumes outside, then three husks.
SPIKELET = ((0.95, 0.62, -0.60, 0.0108, 0.0052, 0.0042, 0.0), (0.95, 0.62, 0.60, 0.0108, 0.0052, 0.0042, 0.0),
            (1.00, 0.86, -0.48, 0.0140, 0.0058, 0.0052, 1.0), (1.00, 0.86, 0.48, 0.0140, 0.0058, 0.0052, 1.0), (1.00, 0.50, 0.00, 0.0130, 0.0054, 0.0048, 0.7))


def wheat_ear(mesh, rng, path, color, awns=0.062, fine=True):
    """An ear along ``path``: spikelets in two rows on a zigzag spine, each with two glumes and three husks that overlap the next
    ones, and an awn on most husks. The rows wind a little around the spine, and some spikelets stay small."""
    n = int(np.clip(_length(path) / 0.0043, 14, 26))
    f = np.clip(np.linspace(0.0, 0.955, n) + rng.normal(0, 0.005, n), 0.0, 1.0)
    pos, tan = along_path(path, f)
    first, _, _ = frame_of(tan[0])
    roll, ref, side = rng.uniform(0, 6.28), first, np.zeros_like(tan)
    wind = rng.uniform(-0.7, 0.7)
    for i in range(n):
        ref = normalize(ref - (ref @ tan[i]) * tan[i])                 # the rows keep their sides though the ear bends
        turn = roll + wind * f[i]
        side[i] = ref * np.cos(turn) + np.cross(tan[i], ref) * np.sin(turn)
    broad = np.cross(tan, side)
    hand = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]
    grow = np.clip(np.minimum(0.62 + f * 3.2, 1.0) * np.minimum(1.0, 0.62 + (1 - f) * 2.2), 0.5, 1.0) * rng.uniform(0.86, 1.06, n)
    k = len(path)
    add_tubes(mesh, path[None], (np.linspace(0.0024, 0.0012, k) * np.clip(np.linspace(0.45, 8.0, k), 0, 1))[None], rgba(color * 0.8), sides=7 if fine else 4)
    pale = np.minimum(color * 1.15, 0.8)
    close = np.clip(0.3 + f * 7.0, 0.0, 1.0)[:, None]                 # the lowest spikelets are poor and lie against the stem
    # The kernels fill the middle of a spikelet. Small gaps stay at the edge of the ear, where husks of neighboring spikelets cross.
    add_spindles(mesh, pos + side * hand * 0.0010, normalize(tan + side * hand * 0.34 * close), 0.0105 * grow, 0.0046 * grow, rgba(color * 0.72), belly=0.5)
    for j, (up, out, over, ln, wd, th, bristle) in enumerate(SPIKELET):
        aim = normalize(tan * up + side * hand * close * out * 0.62 + broad * close * over * 0.55 + rng.normal(0, 0.14, (n, 3)))
        base = pos + side * hand * 0.0018 + broad * over * 0.0045 + tan * (0.0012 * (j > 1) + 0.0030 * (j == 4))
        size = grow * rng.uniform(0.9, 1.1, n)
        shade = color * rng.uniform(0.78, 1.18, (n, 1))
        _husks(mesh, base, aim, normalize(side * hand + broad * over * 1.3), ln * size, wd * size, th * size, shade * (0.92 if j < 2 else 1.0), np.minimum(shade * 1.25, 0.8),
               rows=7 if fine else 4, sides=8 if fine else 4)
        tip = base + aim * (ln * size)[:, None] * 0.95
        keep = rng.random(n) < bristle * 0.95 if awns > 0 else np.zeros(n, bool)
        short = ~keep
        if short.any() and fine:
            d = normalize(aim + tan * 0.6)[short]
            add_tubes(mesh, np.stack([tip[short], tip[short] + d * (0.0035 * rng.uniform(0.6, 1.6, len(d)))[:, None]], axis=1), [[0.00026, 0.00007]], rgba(pale, 0.3), sides=3)
        if keep.any():
            _mark(mesh, "husks", tip[keep])
            _awns(mesh, rng, tip[keep], normalize(aim[keep] + tan[keep] * 0.7), side[keep] * hand[keep] * 0.7 + broad[keep] * over,
                  awns * (0.75 + 0.45 * np.sin(np.pi * np.clip(f[keep] * 0.9 + 0.1, 0, 1))), pale, fine)


def _awns(mesh, rng, start, aim, away, length, color, fine):
    """Bristles that leave the ear in a loose fan, bow outward and sink a little: 0.6 mm thick at the foot and a hair at the tip."""
    m = len(start)
    points = 9 if fine else 4
    s = np.linspace(0, 1, points)[None, :, None]
    ln = (length * rng.uniform(0.60, 1.14, m))[:, None, None]
    d = normalize(aim + rng.normal(0, 0.14, (m, 3)))
    bow = normalize(away + rng.normal(0, 0.45, (m, 3))) * rng.uniform(0.3, 1.7, (m, 1))
    line = start[:, None] + ln * (d[:, None] * s + bow[:, None] * 0.13 * s ** 2 + DOWN * 0.05 * s ** 2)
    add_tubes(mesh, line, np.linspace(0.00030, 0.00007, points)[None] * (1.0 if fine else 1.35), rgba(color, 0.4), sides=4 if fine else 3, gloss=0.5)


def straw(mesh, rng, path, color, leaves=2, leaf_color=None, fine=True, r0=0.0019, r1=0.0010):
    """The stem of a cereal: smooth, with swollen joints, and leaves that wrap it and hang."""
    k = len(path)
    t = np.linspace(0, 1, k)
    col = np.concatenate([color[None] * (0.72 + 0.28 * t[:, None]), np.full((k, 1), 0.15)], axis=1)
    add_tubes(mesh, path[None], np.linspace(r0, r1, k)[None], col[None], sides=9 if fine else 4, gloss=0.45)
    for f in (0.16, 0.34, 0.56)[: leaves + 1]:
        at, tan = along_path(path, [f])
        add_spindles(mesh, at - tan * 0.004, tan, 0.008, (r0 + (r1 - r0) * f) * 2.9, rgba(color * 0.55), belly=0.5)
    for f in rng.uniform(0.25, 0.62, leaves):
        at, _ = along_path(path, [f])
        dry_leaf(mesh, rng, at[0], rng.uniform(0, 6.28), rng.uniform(0.12, 0.24), rng.uniform(0.006, 0.011), (color if leaf_color is None else leaf_color) * rng.uniform(0.75, 1.05), fine)


def dry_leaf(mesh, rng, root, azimuth, length, width, color, fine=True):
    """A leaf of a cereal that has died: a ribbon that rises, breaks over, twists about itself and rolls in at the edges."""
    rows, cols = (26, 5) if fine else (10, 3)
    s = np.linspace(0, 1, rows)
    path = stem_path(root, azimuth, rng.uniform(0.2, 0.6), rng.uniform(1.4, 2.7), length, rows, rng.uniform(0.7, 1.4))
    tan = normalize(np.gradient(path, axis=0))
    flat = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    normal = np.cross(tan, flat)
    turn = (rng.choice([-1, 1]) * rng.uniform(1.5, 6.5) * s ** 1.3 + rng.uniform(-0.4, 0.4))[:, None]
    across = flat * np.cos(turn) + normal * np.sin(turn)
    up = np.cross(across, tan)
    v = np.linspace(-1, 1, cols)[None]
    half = (0.5 * width * (0.7 + 0.3 * smoothstep(0, 0.2, s)) * np.clip(1 - s ** 3, 0.03, 1) * (1 - 0.35 * smoothstep(0.3, 1, s)))[:, None]
    roll = 0.9 * smoothstep(0.0, 0.7, s)[:, None] * np.abs(v)
    pts = path[:, None] + across[:, None] * (half * v * np.cos(roll))[..., None] + up[:, None] * (half * np.abs(v) * np.sin(roll))[..., None]
    mottle = 1.0 + 0.16 * np.sin(s * 31 + rng.uniform(0, 6)) * np.sin(s * 11)
    col = np.broadcast_to(color * mottle[:, None, None] * np.where(np.abs(v) < 0.1, 1.15, 1.0)[..., None], (rows, cols, 3))
    mesh.add(pts, quads=grid_quads(1, rows, cols), color=np.concatenate([col, np.full((rows, cols, 1), 0.45)], axis=-1).reshape(-1, 4), gloss=0.1)


def wheat(rng, size=1.0, tone=_same, fine=False, stems=None, ripeness=1.0, droop=0.5, hang=None, neck=None, crook=None, lean=None, ear=None, awns=0.062,
          heading=None, uneven=0.14) -> MeshData:
    """Wheat: two to four stems from one root, 0.95 m tall to the ear at ``size`` 1, whose necks bend under ears 7 to 10 cm long.

    ``droop`` is the mix of hanging and standing ears in the field (see :func:`droops`). For a single ear that has to look a certain way ``hang`` is
    the angle of its tip from upright, ``neck`` the angle at its foot, ``crook`` the length over which the stem turns over (0.05 is a sharp hook, 0.2 a
    wide arc), ``lean`` the lean of the stem below, and ``heading`` the way it bends. ``uneven`` is the spread of the heights, all told."""
    mesh = MeshData()
    color, green = ripened(ripeness), tone(STEM * [0.9, 1.0, 1.0])
    for c in range(stems or int(rng.integers(2, 5))):
        h = 0.95 * size * rng.uniform(1 - uneven, 1 + uneven)
        fall = float(droops(rng, 1, droop)[0]) if hang is None else hang
        ln = (ear or rng.uniform(0.072, 0.100)) * size ** 0.5
        tilt = rng.uniform(0.0, 0.12) if lean is None else lean
        bent = tilt + (fall - tilt) * rng.uniform(0.55, 0.75) if neck is None else neck
        path, foot = hooked(rng, h, ln, tilt, bent, fall, rng.uniform(0.05, 0.16) if crook is None else crook, rng.uniform(0, 6.28) if heading is None else heading, 90 if fine else 26)
        path = path + np.append(rng.normal(0, 0.012, 2), 0.0) * (c > 0)
        shade = rng.uniform(0.82, 1.12)
        stem = (color * [1.0, 0.98, 0.9] * ripeness + green * (1 - ripeness)) * shade
        _mark(mesh, "ear_foot", path[foot])
        _mark(mesh, "stem", path[: foot + 1])
        with mesh.on_stem(path[: foot + 1], 0.9):
            straw(mesh, rng, path[: foot + 1], stem, int(rng.integers(1, 3)), fine=fine)
            wheat_ear(mesh, rng, path[foot:], color * rng.uniform(0.85, 1.12), awns * rng.uniform(0.9, 1.1), fine)
    return mesh


def far_crop(rng, radius: float, stems: int, height: float, widen: float, ripeness=1.0, droop=0.5, awns=0.062, row_spacing: float = 0.0, tone=_same, uneven=0.14) -> MeshData:
    """A round patch of a crop for the distance: ``stems`` stems, each ``widen`` times too wide, with one plain ear.

    The caller sows fewer stems by the same factor, so that the cover stays. With ``row_spacing`` the stems stand in rows along Y, which
    meet those of the next patch when patches are set down a whole number of rows apart."""
    mesh = MeshData()
    root, _, _ = disc(rng, stems, radius)
    if row_spacing > 0:
        root[:, 0] = np.round(root[:, 0] / row_spacing) * row_spacing + rng.normal(0, 0.012, stems)
    h = height * rng.uniform(1 - uneven, 1 + uneven, stems)
    a, fall, lean = rng.uniform(0, 2 * np.pi, stems), droops(rng, stems, droop), rng.uniform(0.0, 0.12, stems)
    way = np.stack([np.cos(a), np.sin(a), np.zeros(stems)], axis=1)
    turned = lambda angle: way * np.sin(angle)[:, None] + np.array([0, 0, 1.0]) * np.cos(angle)[:, None]
    ear = 0.085 * rng.uniform(0.85, 1.15, stems)
    knee = root + turned(lean) * (h - 0.07)[:, None]
    foot = knee + turned(0.55 * (lean + fall)) * 0.07
    color = ripened(ripeness) * rng.uniform(0.80, 1.15, (stems, 1))
    straw_color = color * 0.85 * ripeness + tone(STEM) * (1 - ripeness)
    axis = mesh.add_axes(np.stack([root, 0.5 * (root + knee), foot], axis=1), 0.9, 1.5)
    solid = lambda c, share: np.concatenate([c, np.full((stems, 1), share)], axis=1)
    add_tubes(mesh, np.stack([root, knee, foot], axis=1), np.array([[0.0016, 0.0013, 0.0011]]) * widen, solid(straw_color, 0.2)[:, None, :], axis=axis)
    d = turned(0.25 * lean + 0.75 * fall)
    add_spindles(mesh, foot, d, ear * 1.05, 0.013 * widen ** 0.8, solid(color * 0.92, 0.3), solid(np.minimum(color * 1.1, 0.8), 0.4), belly=0.45, axis=axis)
    if awns > 0:
        # The awns of an ear melt into a pale brush around its upper half.
        for _ in range(3 if widen < 3 else 1):
            out = normalize(d + rng.normal(0, 0.22, (stems, 3)))
            add_spindles(mesh, foot + d * (ear * 0.45)[:, None], out, ear * 0.55 + awns * rng.uniform(0.8, 1.1, stems), 0.0042 * widen ** 0.8,
                         solid(np.minimum(color * 1.1, 0.8), 0.6), solid(np.minimum(color * 1.15, 0.8), 0.9), belly=0.3, flatten=0.3, axis=axis)
    return mesh
