"""What tall shoots carry: the plume of a reed and the spike of a bulrush. Pure NumPy.

A plume has hundreds of spikelets, so a few are made once and drawn wherever a reed needs one. A spike is simple and is made for each shoot."""

from __future__ import annotations

import numpy as np

from . import strips
from .forms import ramp
from .parts import UP, Surface, chance, frames, sheet_faces, unit
from .tissue import blend, rgb

PLUMES = 10                     # different plumes at each level
GRAINS = (0.0016, 0.007)        # pixel size in meters up to which the two finer levels are used
BROWN, POLLEN, MALE = rgb("#54341f"), rgb("#b89a3a"), rgb("#8b7350")


def level_of(grain: np.ndarray) -> np.ndarray:
    return np.searchsorted(GRAINS, grain)


def plumes() -> list[Surface]:
    """Plumes 1 m long, standing along z and nodding toward x: three levels of ``PLUMES`` each."""
    return [_plume(k, level) for level in range(3) for k in range(PLUMES)]


def _plume(number: int, level: int) -> Surface:
    rng = np.random.default_rng([77, number])
    nod, count = np.radians(rng.uniform(18.0, 55.0)), 46
    t = np.linspace(0.0, 1.0, 9)
    a = nod * t ** 1.5
    way = np.stack([np.sin(a), 0.05 * np.sin(5.0 * t + number), np.cos(a)], -1)
    spine = strips.walk(np.zeros((1, 3)), unit(way[:-1])[None], np.ones(1))
    # branches come in whorls, the lower ones longer; all of them trail to the lee side
    at = np.sort(rng.uniform(0.02, 0.97, count)) if level < 2 else np.linspace(0.05, 0.9, 9)
    n = len(at)
    foot, d = strips.at_share(spine, at, np.zeros(n, np.int64))
    around = rng.uniform(0.0, 2.0 * np.pi, n)
    out = np.stack([np.cos(around) + 0.55, np.sin(around), 0.0 * around], -1)
    long = (0.42 * (1.0 - at) ** 0.75 + 0.10) * rng.uniform(0.7, 1.2, n)
    pieces = 5 if level == 0 else 3
    q = (np.arange(pieces) + 0.5) / pieces
    start = unit(d * 1.6 + strips.square(out, d) * rng.uniform(0.25, 0.75, n)[:, None])
    branch = strips.walk(foot, strips.lean(strips.lean(np.repeat(start[:, None], pieces, 1), np.array([1.0, 0.0, 0.0]), 0.55 * q[None]), -UP, (rng.uniform(0.25, 0.95, n)[:, None] * q[None] ** 1.3)), long)
    made = [strips.ribbons("plume", "down", spine, np.array([[0.0, 1.0, 0.0]]), 0.006 * (1.0 - 0.8 * t)[None], 2, 0.0, {"gs_shade": 0.75})]
    if level == 2:                                                         # a few soft tongues with the outline and the cover of the whole
        half = 0.045 * np.interp(np.linspace(0, 1, pieces + 1), [0.0, 0.4, 1.0], [0.5, 1.0, 0.15])[None] * np.ones((n, 1))
        made.append(strips.ribbons("plume", "down", branch, out, half, 2, 0.0, {"gs_shade": rng.uniform(0.75, 1.15, n)}))
        return Surface.join(made, f"plume_{level}_{number}")
    if level == 1:
        half = 0.016 * np.interp(np.linspace(0, 1, pieces + 1), [0.0, 0.3, 0.7, 1.0], [0.25, 1.0, 1.0, 0.1])[None] * np.ones((n, 1))
        made.append(strips.ribbons("plume", "down", branch, out, half, 2, 0.0, {"gs_shade": rng.uniform(0.7, 1.2, n)}))
        made.append(strips.ribbons("plume", "down", branch, np.cross(out, strips.tangents(branch)[:, 1]), half, 2, 0.0, {"gs_shade": rng.uniform(0.7, 1.2, n)}))
        return Surface.join(made, f"plume_{level}_{number}")
    made.append(strips.ribbons("plume", "down", branch, out, np.full((n, pieces + 1), 0.0022), 2, 0.0, {"gs_shade": 0.8}))
    # spikelets along the outer part of each branch, slender and open, with their hairs as a lighter rim
    each = 13
    who = np.repeat(np.arange(n), each)
    base, along = strips.at_share(branch, rng.uniform(0.18, 1.0, n * each), who)
    turn = rng.uniform(0.0, 2.0 * np.pi, n * each)
    aside = strips.square(np.stack([np.cos(turn), np.sin(turn), 0.3 * np.ones(n * each)], -1), along)
    tip = unit(along + 0.35 * aside - 0.25 * UP)
    bent = np.stack([tip, unit(tip - 0.25 * UP)], 1)
    grain = strips.walk(base, bent, rng.uniform(0.035, 0.065, n * each))
    half = np.array([0.0030, 0.0075, 0.0008])[None] * rng.uniform(0.7, 1.25, n * each)[:, None]
    shade = rng.uniform(0.70, 1.25, n * each)
    made.append(strips.ribbons("plume", "down", grain, aside, half, 2, 0.0, {"gs_shade": shade}))
    made.append(strips.ribbons("plume", "down", grain, np.cross(aside, tip), 0.8 * half, 2, 0.0, {"gs_shade": shade}))
    return Surface.join(made, f"plume_{level}_{number}")


def spikes(at, way, size, burst, ripe, pollen, p, grain, wide, ids) -> Surface:
    """The spikes of bulrushes, which end at ``at`` in the direction ``way``: a brown cylinder of female flowers, and above it the thinner male part,
    yellow with pollen for two weeks and then a bare stalk. ``burst`` is how far the cylinder has come apart into down."""
    made, pollen = [], np.broadcast_to(pollen, size.shape)
    for low, high, sides, rows in ((0.0, 0.0022, 12, 26), (0.0022, 0.009, 7, 14), (0.009, np.inf, 4, 8)):
        which = np.nonzero((grain >= low) & (grain < high))[0]
        if not len(which):
            continue
        n = len(which)
        v = np.r_[0.0, np.linspace(0.008, 0.60, rows - 6), 0.615, 0.64, 0.80, 0.985, 1.0]
        fat = np.interp(v, [0.0, 0.008, 0.03, 0.57, 0.60, 0.615, 0.64, 0.80, 0.985, 1.0], [0.20, 0.62, 1.0, 0.94, 0.60, 0.18, 0.0, 0.0, 0.0, 0.0])
        thin = np.interp(v, [0.0, 0.615, 0.64, 0.80, 0.985, 1.0], [0.0, 0.05, 0.40, 0.36, 0.22, 0.02])
        female = v <= 0.615
        male = 0.22 + 0.78 * pollen[which] + 0.5 * (1.0 - ripe[which]) * (1.0 - pollen[which])
        half = 0.5 * p.head_width * np.sqrt(size[which])[:, None] * (fat[None] * (0.45 + 0.55 * ripe[which])[:, None] + thin[None] * np.minimum(male, 1.0)[:, None])
        half = half * wide[which][:, None]
        line = at[which][:, None] + way[which][:, None] * ((v - 0.02) * p.head_length)[None, :, None] * np.clip(size[which], 0.3, 1.1)[:, None, None]
        number = (ids[which] % (1 << 30))[:, None, None] * 512 + np.arange(rows)[None, :, None] * 16 + np.arange(sides)[None, None]
        lump = chance(number, 751)
        lump = 0.5 * lump + 0.25 * (np.roll(lump, 1, 1) + np.roll(lump, 1, 2))
        # it bursts in patches, from one side first
        side = np.cos(2.0 * np.pi * (np.arange(sides)[None, None] / sides + chance(ids[which], 752)[:, None, None]))
        open_ = ramp(1.5 * burst[which][:, None, None] - 0.55 * lump - 0.25 * (side + 1.0) * (1.0 - burst[which][:, None, None]), 0.05, 0.55) * female[None, :, None]
        a = 2.0 * np.pi * np.arange(sides) / sides
        x = strips.square(np.array([0.31, 0.94, 0.12]), way[which])
        ring = np.cos(a)[None, :, None] * x[:, None] + np.sin(a)[None, :, None] * np.cross(way[which], x)[:, None]
        out = half[..., None] * (1.0 + open_ * (1.9 * lump - 0.35) * (1.0 - 0.45 * ramp(burst[which], 0.7, 1.0))[:, None, None])
        points = line[:, :, None] + out[..., None] * ring[:, None] - open_[..., None] * 0.5 * half[..., None, None] * UP
        green = blend(rgb("#5d6b34"), BROWN, ripe[which])
        color = np.where(female[None, :, None, None], green[:, None, None], blend(blend(green, MALE, ripe[which]), POLLEN, pollen[which])[:, None, None])
        color = blend(np.broadcast_to(color, points.shape), rgb(p.head_old), open_)
        rest = np.stack([half[..., None] * np.cos(a) + 40.0 * chance(ids[which], 753)[:, None, None], half[..., None] * np.sin(a), np.broadcast_to((v * p.head_length)[None, :, None], out.shape)], -1)
        made.append(Surface.of("spikes", "down", points.reshape(-1, 3), sheet_faces(rows, sides, n, closed=True), {
            "gs_along": np.broadcast_to(v[None, :, None], out.shape).reshape(-1), "gs_side": np.zeros(out.size), "gs_rest": rest.reshape(-1, 3), "gs_color": color.reshape(-1, 3)}))
        loose = which[burst[which] > 0.15] if high < 0.01 and low == 0.0 else which[:0]
        if len(loose):                                                     # tufts of down that hang from it and blow about
            m = 70
            who = np.repeat(np.arange(len(loose)), m)
            number = (ids[loose][who] % (1 << 30)) * 512 + np.tile(np.arange(m), len(loose))
            c = lambda k: chance(number, 760 + k)
            t = 0.05 + 0.55 * c(0)
            spot = at[loose][who] + way[loose][who] * ((t - 0.02) * p.head_length)[:, None]
            b = 2.0 * np.pi * c(1)
            x = strips.square(np.array([0.31, 0.94, 0.12]), way[loose])[who]
            out = np.cos(b)[:, None] * x + np.sin(b)[:, None] * np.cross(way[loose][who], x)
            long = 0.010 + 0.022 * c(2)
            d = np.stack([unit(out + 0.3 * UP * (c(3) - 0.5)[:, None]), unit(out - 0.9 * UP * c(4)[:, None] + 0.5 * np.array([1.0, 0.0, 0.0]) * (c(5) - 0.5)[:, None])], 1)
            hair = strips.walk(spot + 0.35 * p.head_width * out, d, long * ramp(burst[loose][who] - 0.5 * c(6), 0.05, 0.3))
            made.append(strips.ribbons("spikes", "down", hair, np.cross(out, way[loose][who]), np.array([0.0035, 0.0065, 0.0012])[None] * (0.5 + c(7))[:, None], 2, 0.0, {"gs_color": rgb(p.head_old) * (0.85 + 0.35 * c(8))[:, None]}))
    return Surface.join(made, "spikes")
