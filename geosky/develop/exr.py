"""Single-part OpenEXR scanlines, including the named passes of a render.

The field sizes, flags, channel order and byte predictor here follow the OpenEXR
File Layout (openexr.com). A block holds one row, or up to 16 rows with ZIP.
"""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np

_MAGIC = 20000630
_TYPES = [np.dtype(t) for t in ("<u4", "<f2", "<f4")]
_CODECS = ("none", "rle", "zips", "zip", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab")


def _rows(codec):
    if codec not in ("none", "zip", "zips"):
        raise ValueError(f"unsupported EXR compression {codec.upper()} (use NONE, ZIPS or ZIP)")
    return 16 if codec == "zip" else 1


def _take(f, n):
    data = f.read(n)
    if len(data) != n:
        raise ValueError("short EXR file")
    return data


def _name(f):
    name = bytearray()
    while len(name) <= 255:
        b = _take(f, 1)
        if b == b"\0":
            return name.decode("utf8")
        name.extend(b)
    raise ValueError("EXR name longer than 255 bytes")


def _header(f):
    magic, version = struct.unpack("<II", _take(f, 8))
    if magic != _MAGIC:
        raise ValueError("not an OpenEXR file")
    for flag, what in ((0x1000, "multi-part"), (0x800, "deep data"), (0x200, "tiles")):
        if version & flag:
            raise ValueError(f"unsupported EXR format: {what}")
    if version & ~0x400 != 2:                         # long names are fine
        raise ValueError(f"unsupported EXR version or flags {version:#x}")
    attrs = {}
    while name := _name(f):
        _name(f)                                     # attribute type
        size, = struct.unpack("<I", _take(f, 4))
        if name in ("compression", "channels", "lineOrder", "dataWindow", "displayWindow"):
            attrs[name] = _take(f, size)
        else:
            f.seek(size, 1)
    try:
        code, = attrs["compression"]
        if attrs["lineOrder"] not in (b"\0", b"\1"):
            raise ValueError("expected increasing or decreasing EXR line order")
        data = struct.unpack("<4i", attrs["dataWindow"])
        display = struct.unpack("<4i", attrs["displayWindow"])
        entries = io.BytesIO(attrs["channels"])
    except (KeyError, struct.error) as e:
        raise ValueError(f"bad EXR header: {e}") from e
    types = {}
    while name := _name(entries):
        kind, dx, dy = struct.unpack("<I4xii", _take(entries, 16))
        if kind >= len(_TYPES) or (dx, dy) != (1, 1):
            raise ValueError(f"unsupported EXR type or subsampling in {name}")
        if name in types:
            raise ValueError(f"duplicate EXR channel {name}")
        types[name] = _TYPES[kind]
    if not types:
        raise ValueError("no channels in EXR")
    codec = _CODECS[code] if code < len(_CODECS) else str(code)
    return types, data, display, codec


def _unzip(block, size):
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(block, size + 1)
    except zlib.error as e:
        raise ValueError("bad EXR ZIP data") from e
    if len(raw) != size or not decoder.eof:
        raise ValueError("wrong EXR ZIP block length")
    even = (size + 1) // 2
    values = np.frombuffer(raw, np.uint8).copy()
    values[1:] -= 128
    np.cumsum(values, dtype=np.uint8, out=values)
    result = np.empty_like(values)
    result[::2], result[1::2] = values[:even], values[even:]
    return result


def _zip(raw):
    values = np.frombuffer(raw, np.uint8)
    ordered = np.concatenate((values[::2], values[1::2]))
    ordered[1:] = ordered[1:] - ordered[:-1] + 128
    packed = zlib.compress(ordered)
    return packed if len(packed) < len(raw) else raw


def read(path) -> dict[str, np.ndarray]:
    """Read the whole display window, top down, with zeros outside the data window.

    HALF and FLOAT give float32, UINT gives uint32. Each name gives one 2D array.
    """
    with open(path, "rb") as f:
        types, (x, y, right, bottom), (left, top, end, last), codec = _header(f)
        rows = _rows(codec)
        if not (left <= x <= right <= end and top <= y <= bottom <= last):
            raise ValueError("EXR data window must lie inside the display window")
        w = right - x + 1
        count = (bottom - y) // rows + 1
        offsets = np.frombuffer(_take(f, count * 8), "<u8")
        shape = (last - top + 1, end - left + 1)
        channels = {k: np.zeros(shape, np.uint32 if t.kind == "u" else np.float32) for k, t in types.items()}
        stride = w * sum(t.itemsize for t in types.values())
        seen = set()
        # A decreasing file puts the last block first on disk. The y in each
        # block still names its top row, and its rows run from top to bottom.
        for offset in offsets:
            f.seek(int(offset))
            row, length = struct.unpack("<iI", _take(f, 8))
            if row in seen or not y <= row <= bottom or (row - y) % rows:
                raise ValueError(f"bad EXR scanline {row}")
            seen.add(row)
            n = min(rows, bottom - row + 1)
            size = stride * n
            if length > size or (codec == "none" and length != size):
                raise ValueError("wrong EXR scanline block length")
            block = _take(f, length)
            if length < size:
                block = _unzip(block, size)
            start = 0
            for name, t in types.items():
                view = np.ndarray((n, w), t, buffer=block, offset=start, strides=(stride, t.itemsize))
                channels[name][row-top:row-top+n, x-left:x-left+w] = view
                start += w * t.itemsize
    return channels


def write(path, channels: dict[str, np.ndarray], compression="zip"):
    """Write equal 2D arrays as scanlines. Use float16 for HALF, uint32 for UINT, other floats for FLOAT."""
    codec = compression.lower()
    rows = _rows(codec)
    if not channels:
        raise ValueError("an EXR needs channels")
    names = sorted(channels)
    shape = channels[names[0]].shape
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("an EXR channel needs a height and a width")
    h, w = shape
    types = {}
    entries = bytearray()
    version = 2
    for name in names:
        a = channels[name]
        if a.shape != shape:
            raise ValueError("EXR channels must be the same size")
        t = a.dtype.newbyteorder("<")
        if t.kind == "f" and t.itemsize > 4:
            t = _TYPES[2]
        if t not in _TYPES:
            raise ValueError(f"expected float or uint32 for {name}")
        types[name] = t
        key = name.encode("utf8")
        if not 1 <= len(key) <= 255 or b"\0" in key:
            raise ValueError(f"bad EXR channel name {name!r}")
        if len(key) > 31:
            version |= 0x400
        entries += key + b"\0" + struct.pack("<I4xii", _TYPES.index(t), 1, 1)
    with open(path, "wb") as f:
        def attribute(name, kind, data):
            f.write(f"{name}\0{kind}\0".encode() + struct.pack("<I", len(data)) + data)

        f.write(struct.pack("<II", _MAGIC, version))
        attribute("channels", "chlist", entries + b"\0")
        attribute("compression", "compression", bytes([_CODECS.index(codec)]))
        for name in ("dataWindow", "displayWindow"):
            attribute(name, "box2i", struct.pack("<4i", 0, 0, w-1, h-1))
        attribute("lineOrder", "lineOrder", b"\0")
        attribute("pixelAspectRatio", "float", struct.pack("<f", 1))
        attribute("screenWindowCenter", "v2f", bytes(8))
        attribute("screenWindowWidth", "float", struct.pack("<f", 1))
        f.write(b"\0")
        table = f.tell()
        offsets = []
        f.write(bytes(8 * ((h + rows - 1) // rows)))
        for y in range(0, h, rows):
            raw = b"".join(channels[k][i].astype(t, copy=False).tobytes()
                           for i in range(y, min(y + rows, h)) for k, t in types.items())
            block = raw if codec == "none" else _zip(raw)
            offsets.append(f.tell())
            f.write(struct.pack("<iI", y, len(block)))
            f.write(block)
        f.seek(table)
        f.write(np.asarray(offsets, "<u8").tobytes())


def color(channels) -> np.ndarray:
    """Take RGB from the first complete Combined pass, falling back to bare RGB."""
    prefixes = [k[:-1] for k in channels if k.endswith("Combined.R")]
    for prefix in prefixes + [""]:
        if all(prefix + c in channels for c in "RGB"):
            return np.stack([channels[prefix + c] for c in "RGB"], axis=-1)
    raise ValueError("no Combined.R/G/B or R/G/B in the EXR")


def depth(channels):
    """The first depth pass, bare Z, or None."""
    return next((v for k, v in channels.items() if k.endswith("Depth.Z")), channels.get("Z"))
