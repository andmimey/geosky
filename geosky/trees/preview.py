"""Fast line drawings of tree skeletons, with no Blender needed.

Used while tuning growth parameters: a drawing takes a fraction of a second, a render takes
many. Output is a grayscale PNG written with the standard library only.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np


def write_png(path: str, gray: np.ndarray) -> str:
    """Write a 2D array of floats in 0..1 (top row first) as an 8-bit grayscale PNG."""
    img = (np.clip(gray, 0.0, 1.0) * 255).astype(np.uint8)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return path


def draw(skeletons, path: str | None = None, view: str = "front", size: int = 700, extent: float | None = None,
         ground: bool = True, rod: bool = True, leaves: bool = True) -> np.ndarray:
    """Draw one or more skeletons. ``view`` is ``front`` (looking north), ``side`` or ``top``.

    Wood is drawn as dark lines whose width follows the branch radius; live tips are marked
    with a soft gray dot that stands for foliage. A 2 m rod with a mark at every half meter gives
    the scale.
    """
    if not isinstance(skeletons, (list, tuple)):
        skeletons = [skeletons]
    ax = {"front": (0, 2), "side": (1, 2), "top": (0, 1)}[view]
    pts = np.concatenate([s.pos for s in skeletons])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    cx = (lo[ax[0]] + hi[ax[0]]) / 2
    if view == "top":
        cy = (lo[ax[1]] + hi[ax[1]]) / 2
        span = extent or max(hi[ax[0]] - lo[ax[0]], hi[ax[1]] - lo[ax[1]], 1.0) * 1.1
        y0 = cy - span / 2
    else:
        span = extent or max(hi[ax[0]] - lo[ax[0]], hi[2] - min(lo[2], 0.0), 2.0) * 1.1
        y0 = min(lo[2], 0.0) - span * 0.03
    x0 = cx - span / 2
    scale = size / span
    img = np.ones((size, size), dtype=np.float32)

    def to_px(p):
        return (p[:, ax[0]] - x0) * scale, size - 1 - (p[:, ax[1]] - y0) * scale

    for s in skeletons:
        if leaves:
            tips = s.tip == 1
            tx, ty = to_px(s.pos[tips])
            rad = max(1, int(0.12 * scale))
            for dx in range(-rad, rad + 1):
                for dy in range(-rad, rad + 1):
                    if dx * dx + dy * dy <= rad * rad:
                        xi = np.clip((tx + dx).astype(int), 0, size - 1)
                        yi = np.clip((ty + dy).astype(int), 0, size - 1)
                        np.minimum.at(img, (yi, xi), 0.72)
        has = s.parent >= 0
        if not has.any():
            continue                    # a tree that died in the shade of the others
        a, b = s.pos[s.parent[has]], s.pos[has]
        r = s.radius[has]
        ax_, ay_ = to_px(a)
        bx_, by_ = to_px(b)
        steps = int(max(2, np.ceil(np.max(np.hypot(bx_ - ax_, by_ - ay_))) + 1))
        t = np.linspace(0.0, 1.0, steps)[None, :]
        xs = ax_[:, None] + (bx_ - ax_)[:, None] * t
        ys = ay_[:, None] + (by_ - ay_)[:, None] * t
        half = np.maximum(r * scale, 0.5)
        shade = np.clip(0.45 - 0.45 * np.minimum(half / 1.5, 1.0), 0.0, 0.45)
        max_half = int(np.ceil(half.max()))
        for off in range(-max_half, max_half + 1):
            ok = half >= abs(off) - 0.5
            if not ok.any():
                continue
            for axis in (0, 1):
                xo = xs[ok] + (off if axis == 0 else 0)
                yo = ys[ok] + (off if axis == 1 else 0)
                xi = np.clip(xo.astype(int), 0, size - 1)
                yi = np.clip(yo.astype(int), 0, size - 1)
                val = np.broadcast_to(shade[ok][:, None], xi.shape)
                np.minimum.at(img, (yi.ravel(), xi.ravel()), val.ravel())
    if view != "top":
        if ground:
            gy = int(size - 1 - (0.0 - y0) * scale)
            if 0 <= gy < size:
                img[gy, :] = np.minimum(img[gy, :], 0.5)
        if rod:
            fx = int((lo[ax[0]] - x0) * scale * 0.5) + 6
            for k in range(4):
                top = int(size - 1 - (0.5 * (k + 1) - y0) * scale)
                bot = int(size - 1 - (0.5 * k - y0) * scale)
                img[max(top, 0):max(bot, 0), fx:fx + max(2, int(0.06 * scale))] = 0.2 if k % 2 == 0 else 0.6
    if path:
        write_png(path, img)
    return img


def sheet(images, path: str, columns: int | None = None, gap: int = 8) -> str:
    """Tile equally sized grayscale drawings into one PNG."""
    n = len(images)
    columns = columns or n
    rows = (n + columns - 1) // columns
    h, w = images[0].shape
    out = np.ones((rows * (h + gap) + gap, columns * (w + gap) + gap), dtype=np.float32) * 0.85
    for i, im in enumerate(images):
        r, c = divmod(i, columns)
        out[gap + r * (h + gap): gap + r * (h + gap) + h, gap + c * (w + gap): gap + c * (w + gap) + w] = im
    return write_png(path, out)
