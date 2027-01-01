"""Hair as a closed skin around its strands, for people under some 130 pixels tall. NumPy only.

    key = hair_shell.key_of(params)                             # style, and the nearest of a few steps of length and of how bald
    points, faces, bound, shade, edge = hair_shell.load(key, figure)

Growing a long cut takes ten seconds, so the shells are kept in ``hair_shells.npz`` beside this file: outlines of the strands of ``hair.py`` on
the ordinary body. ``tools/hair_shells.py`` makes it again, which is worth doing after a change of the cuts that shows from afar. A style that
is not in the file is grown when it is asked for.
"""

from __future__ import annotations

import os

import numpy as np

from . import hair
from .surface import Nearest

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hair_shells.npz")
#: share of the hairs of a whole head that is grown to find the outline
SHARE = 0.05
#: what each style is made in several sizes of, in millimeters; any other style has one
SIZES = {"crop": ("length", (14, 32, 52)), "slick": ("length", (20, 45)), "coily": ("afro", (15, 32, 55, 90)), "edged": ("afro", (30, 48)), "long": ("long", (130, 230, 340)), "layers": ("long", (150, 230, 320)),
         "ponytail": ("long", (130, 260))}
BALD = {"crop": (0.0, 0.4, 0.8), "textured": (0.0, 0.4), "side part": (0.0, 0.4), "swept back": (0.0, 0.4), "edged": (0.0, 0.6), "slick": (0.0, 0.5), "buzz": (0.0, 0.4, 0.8), "coily": (0.0, 0.6)}


def key_of(params) -> str:
    """The shell for a head of hair: "crop_32_0.4"."""
    near = lambda steps, value: min(steps, key=lambda s: abs(s - value))
    name, sizes = SIZES.get(params.style, (None, (0,)))
    style = params.style
    if (params.classic and style in ("bob", "long")) or (style == "buzz" and not params.own_line):
        style += "_classic"
    return f"{style}_{near(sizes, getattr(params, name, 0.0)) if name else 0}_{near(BALD.get(params.style, (0.0,)), params.bald)}"


def keys() -> list[str]:
    """Every shell there is for the styles ``hair.py`` has."""
    styles = hair.HairParams.__dataclass_fields__["style"].metadata["choices"]
    return [f"{style}{suffix}_{size}_{bald}" for style in styles for suffix in (("", "_classic") if style in ("bob", "long", "buzz") else ("",))
            for size in SIZES.get(style, (None, (0,)))[1] for bald in BALD.get(style, (0.0,))]


def load(key: str, figure):
    """Points, triangles, the four nearest points of the head to each (distance, index among the points of the head), light and shade, and
    which points lie at the edge."""
    with np.load(FILE) as kept:
        if f"{key}/v" in kept:
            v, faces, edge, shade = (kept[f"{key}/{name}"] for name in ("v", "faces", "edge", "shade"))
            v = v.astype(float) / 1e4
            return v, faces.astype(np.int64), Nearest(figure.rest[np.flatnonzero(figure["head"])])(v, 4), shade.astype(float), edge
    return grow(key, figure)


def grow(key: str, figure):
    """The same from the strands."""
    style, size, bald = key.rsplit("_", 2)
    style, classic, _ = style.partition("_classic")
    params = hair.HairParams.from_dict({"style": style, "bald": float(bald), "baby": 0.0, **({SIZES[style][0]: float(size)} if style in SIZES else {})})
    if classic:
        params.classic, params.own_line = True, 0.0
    params.density = SHARE
    strands = [s for s in hair.grow(figure, (), params) if s.name == "scalp"][0]
    return wrap(strands.points, Nearest(figure.rest[np.flatnonzero(figure["head"])]), clipped=style in ("buzz", "edged") and not classic)


def save(figure, path: str = FILE) -> dict:
    """Grow them all and write the file."""
    out = {}
    for key in keys():
        v, faces, _, shade, edge = grow(key, figure)
        out |= {f"{key}/v": np.round(v * 1e4).astype(np.int16), f"{key}/faces": faces.astype(np.uint16), f"{key}/edge": edge, f"{key}/shade": shade.astype(np.float16)}
    np.savez_compressed(path, **out)
    return out


def wrap(points, near, across: int = 26, up: int = 15, clipped=False):
    """A closed skin around strands: how far they reach from the middle of the head in every direction, open where none are."""
    p = points[:, ::2].reshape(-1, 3)
    roots = points[:, 0]
    middle = np.array([0.0, 0.5 * (roots[:, 1].min() + roots[:, 1].max()), np.quantile(roots[:, 2], 0.35)])
    d = p - middle
    r = np.linalg.norm(d, axis=1)
    lon = np.arctan2(d[:, 0], -d[:, 1])
    lat = np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1))
    low = max(float(np.quantile(lat, 0.004)), -1.35)
    i = np.clip(((lon + np.pi) / (2 * np.pi) * across).astype(int), 0, across - 1)
    k = np.clip(((lat - low) / (np.pi / 2 - low) * up).astype(int), 0, up - 1)
    cell = i * up + k
    order = np.lexsort((r, cell))
    start = np.searchsorted(cell[order], np.arange(across * up))
    count = np.searchsorted(cell[order], np.arange(across * up), side="right") - start
    size = np.array([np.cos(low + (kk + 0.5) * (np.pi / 2 - low) / up) for kk in range(up)])          # cells near the pole are small
    full = count.reshape(across, up) / np.maximum(size, 0.06) > 0.10 * np.median((count.reshape(across, up) / np.maximum(size, 0.06))[count.reshape(across, up) > 0])
    reach = np.where(count > 0, r[order][np.minimum(start + (count * 0.90).astype(int), len(r) - 1)], 0.0).reshape(across, up)
    around = [(i, k) for i in (-1, 0, 1) for k in (-1, 0, 1) if i or k]
    for _ in range(3):                                                      # a hole among full cells is a gap between locks, not bare skin
        padded, deep = np.pad(full, ((0, 0), (1, 1)), mode="edge"), np.pad(reach, ((0, 0), (1, 1)), mode="edge")
        near_by = [np.roll(np.roll(padded, -i, 0), -k, 1)[:, 1:-1] for i, k in around]
        far_by = [np.roll(np.roll(deep, -i, 0), -k, 1)[:, 1:-1] for i, k in around]
        many = np.sum(near_by, 0)
        fill = ~full & (many >= 5)
        reach = np.where(fill, np.sum([n * f for n, f in zip(near_by, far_by)], 0) / np.maximum(many, 1), reach)
        full = full | fill
    # corners take the mean of the full cells around them
    height, some = np.zeros((across, up + 1)), np.zeros((across, up + 1))
    for di in (0, -1):
        for dk in (0, -1):
            c, f = np.roll(reach, -di, 0), np.roll(full, -di, 0)
            rows = np.arange(up + 1) + dk
            ok = (rows >= 0) & (rows < up)
            height[:, ok] += (c * f)[:, rows[ok]]
            some[:, ok] += f[:, rows[ok]]
    height[:, up], some[:, up] = height[:, up].sum(), max(some[:, up].sum(), 1)
    height /= np.maximum(some, 1)
    a, b = np.meshgrid(-np.pi + np.arange(across) * 2 * np.pi / across, low + np.arange(up + 1) * (np.pi / 2 - low) / up, indexing="ij")
    v = middle + height[..., None] * np.stack([np.cos(b) * np.sin(a), -np.cos(b) * np.cos(a), np.sin(b)], -1)
    n = lambda ii, kk: (ii % across) * (up + 1) + kk
    faces = np.array([[n(ii, kk), n(ii, kk + 1), n(ii + 1, kk + 1), n(ii + 1, kk)] for ii in range(across) for kk in range(up) if full[ii, kk]], int)
    used, faces = np.unique(faces, return_inverse=True)
    v = v.reshape(-1, 3)[used]
    faces = faces.reshape(-1, 4)
    # no rim like a cap's: at the edge the hair lies on the skin; elsewhere locks stand up unevenly, in light and shade
    count = np.bincount(faces.ravel(), minlength=len(v))
    top = used % (up + 1) == up
    rng = np.random.default_rng(5)
    lock = rng.normal(0, 1, len(v)).clip(-2, 2)
    edge = (count < 4) & ~top
    skin_at = near.points[near(v, 1)[1][:, 0]]
    v = np.where(edge[:, None], skin_at + 0.15 * (v - skin_at), v + 0.0035 * lock[:, None] * (v - middle) / np.linalg.norm(v - middle, axis=1, keepdims=True))
    if clipped:                                                          # the shell of a clipped cut can be thinner than its unevenness
        far = np.linalg.norm(v - middle, axis=1, keepdims=True)
        lack = np.linalg.norm(skin_at - middle, axis=1, keepdims=True) + .005 - far
        v = np.where(edge[:, None], v, v + (v - middle) / far * np.clip(lack, 0, .015))
    deep = np.clip((v[:, 2] - v[:, 2].min()) / 0.10, 0, 1)
    shade = np.exp(0.24 * lock + 0.10 * rng.normal(0, 1, len(v))) * (0.62 + 0.38 * deep)
    return v, np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]), near(v, 4), shade, edge
