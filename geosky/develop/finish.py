"""The frame, the display and the PNG file. Rows always run from top to bottom."""

from __future__ import annotations

import struct
import zlib

import numpy as np


def crop(image, aspect, bars=False):
    """Keep the largest centered rectangle of this width to height ratio. With bars keep the canvas too."""
    if aspect is None:
        return image
    if aspect <= 0:
        raise ValueError("aspect must be positive")
    h, w = image.shape[:2]
    width = max(1, min(w, round(h * aspect)))
    height = max(1, min(h, round(w / aspect)))
    x, y = (w - width) // 2, (h - height) // 2
    frame = np.s_[y:y+height, x:x+width]
    if not bars:
        return image[frame]
    result = np.zeros_like(image)
    result[frame] = image[frame]
    return result


# IEC 61966-2-1, sRGB transfer function in both directions. Keep the straight
# portion below black too, so a negative channel never sees a fractional power.
def encode(display_linear):
    """Display-linear RGB to sRGB values, before rounding."""
    a = np.asarray(display_linear)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.maximum(a, 0)**(1 / 2.4) - 0.055)


def decode(image):
    """sRGB values to display-linear RGB."""
    a = np.asarray(image)
    return np.where(a <= 0.04045, a / 12.92, (np.maximum(a + 0.055, 0) / 1.055)**2.4)


def to_bytes(image, seed=0, frame=0):
    """Round display values with triangular dither between -1 and +1 codes, the same for all channels."""
    rng = np.random.default_rng([seed, frame, 1])
    shape = (*image.shape[:2], 1)
    noise = rng.random(shape, dtype=np.float32) - rng.random(shape, dtype=np.float32)
    return np.rint((image * 255 + noise).clip(0, 255)).astype(np.uint8)


# PNG specification, ISO/IEC 15948, signature, chunk layout and scanline filters.
_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def save_png(path, image):
    """Write an 8-bit RGB array as a non-interlaced PNG."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("save_png needs an 8-bit RGB array")
    h, w = image.shape[:2]
    with open(path, "wb") as f:
        def chunk(kind, value):
            f.write(struct.pack(">I", len(value)) + kind)
            f.write(value)
            f.write(struct.pack(">I", zlib.crc32(value, zlib.crc32(kind))))

        f.write(_SIGNATURE)
        chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        # Differences from the preceding pixel compress well and add up quickly on reading.
        rows = np.empty((h, 1 + 3 * w), np.uint8)
        rows[:, 0] = 1
        rows[:, 1:4] = image[:, 0]
        np.subtract(image[:, 1:], image[:, :-1], out=rows[:, 4:].reshape(h, w-1, 3))
        chunk(b"IDAT", zlib.compress(rows))
        chunk(b"IEND", b"")


def _unfilter(row, above, kind, stride):
    if kind == 0:
        return row
    if kind == 1:
        return np.cumsum(row.reshape(-1, stride), axis=0, dtype=np.uint8).ravel()
    if kind == 2:
        return row + above
    if kind not in (3, 4):
        raise ValueError(f"unknown PNG filter {kind}")
    # The next prediction needs the byte just recovered. Use ordinary integers
    # for the differences, wrapping only the result to eight bits.
    result = bytearray(row)
    prev = above.tobytes()
    for i in range(len(result)):
        a = result[i-stride] if i >= stride else 0
        b = prev[i]
        if kind == 3:
            prediction = (a + b) // 2
        else:
            c = prev[i-stride] if i >= stride else 0
            p = a + b - c
            da, db, dc = abs(p-a), abs(p-b), abs(p-c)
            prediction = a if da <= db and da <= dc else b if db <= dc else c
        result[i] = (result[i] + prediction) & 255
    return np.frombuffer(result, np.uint8)


def load_png(path):
    """Read an 8-bit RGB or RGBA PNG, keeping alpha when present."""
    packed = bytearray()
    header = None
    with open(path, "rb") as f:
        if f.read(8) != _SIGNATURE:
            raise ValueError("not a PNG file")
        while True:
            chunk = f.read(8)
            if len(chunk) != 8:
                raise ValueError("short PNG file")
            size, kind = struct.unpack(">I4s", chunk)
            data = f.read(size)
            if f.read(4) != struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))):
                raise ValueError(f"bad PNG checksum for {kind!r}")
            if kind == b"IHDR":
                header = data
            elif kind == b"IDAT":
                packed.extend(data)
            elif kind == b"IEND":
                break
    if not header or len(header) != 13:
        raise ValueError("bad PNG header")
    w, h, bits, mode, compression, method, interlace = struct.unpack(">IIBBBBB", header)
    if bits != 8 or mode not in (2, 6) or compression or method or interlace or not w or not h:
        raise ValueError("expected an 8-bit RGB or RGBA non-interlaced PNG")
    stride = 3 if mode == 2 else 4
    size = h * (1 + w * stride)
    decoder = zlib.decompressobj()
    data = decoder.decompress(packed, size + 1)
    if len(data) != size or not decoder.eof:
        raise ValueError("bad PNG scanline length")
    rows = np.frombuffer(data, np.uint8).reshape(h, -1)
    result = np.zeros((h, w * stride), np.uint8)
    for y, row in enumerate(rows):
        result[y] = _unfilter(row[1:], result[y-1], row[0], stride)
    return result.reshape(h, w, stride)
