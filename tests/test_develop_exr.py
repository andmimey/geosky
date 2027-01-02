"""Scanlines and render passes, with and without compression."""

from pathlib import Path
import struct
import zlib

import numpy as np
import pytest

from geosky.develop import exr


@pytest.mark.parametrize("size", [(1, 1), (3, 7), (35, 101)])
@pytest.mark.parametrize("codec", ["none", "ZIPS", "zip"])
def test_scanlines(size, codec, tmp_path):
    path = tmp_path / "image.exr"
    y, x = np.indices(size)
    passes = {"ViewLayer.Combined.R": (x - y).astype("f2"),
              "ViewLayer.Combined.B": (x * 0.03).astype("f4"),
              "ViewLayer.Combined.G": (y * 300).astype("f4"),
              "ViewLayer.Depth.Z": (x + y).astype("f4"),
              "ID": x.astype("u4") + 2**31, "a" * 50: x.astype(">f2")}
    exr.write(path, passes, codec)
    channels = exr.read(path)
    assert list(channels) == sorted(passes)
    for name, a in passes.items():
        assert channels[name].dtype == (np.uint32 if name == "ID" else np.float32)
        np.testing.assert_array_equal(channels[name], a)
    channels.update({c: -x for c in "RGB"})
    rgb = exr.color(channels)
    assert rgb.shape == (*size, 3)
    for i, c in enumerate("RGB"):
        np.testing.assert_array_equal(rgb[..., i], passes["ViewLayer.Combined." + c])
    np.testing.assert_array_equal(exr.depth(channels), x + y)


def test_bare_passes():
    a = np.arange(6).reshape(2, 3)
    channels = {"R": a, "G": a + 1, "B": a + 2}
    np.testing.assert_array_equal(exr.color(channels), a[..., None] + np.arange(3))
    assert exr.depth(channels) is None
    assert exr.depth({"Z": a}) is a
    with pytest.raises(ValueError, match="RGB|R/G/B"):
        exr.color({"Z": a})


def test_zip_predictor(tmp_path):
    # OpenEXR File Layout. Each float 1 has bytes 0, 0, 128, 63.
    # Even bytes alternate 0 and 128, odd bytes alternate 0 and 63.
    path = tmp_path / "white.exr"
    exr.write(path, {"R": np.ones((16, 2), np.float32)})
    data = path.read_bytes()
    marker = b"screenWindowWidth\0float\0"
    table = data.index(marker) + len(marker) + 9
    start, = struct.unpack_from("<Q", data, table)
    y, size = struct.unpack_from("<iI", data, start)
    assert y == 0 and size < 128
    predicted = zlib.decompress(data[start+8:start+8+size])
    assert predicted == bytes(65) + bytes([191, 65])*31 + bytes([191])


def test_decreasing_rows_in_a_window(tmp_path):
    path = tmp_path / "small.exr"
    a = np.arange(12, dtype="f4").reshape(3, 4)
    exr.write(path, {"R": a}, "none")
    data = bytearray(path.read_bytes())

    def value(key):
        return data.index(key) + len(key) + 4

    data[value(b"lineOrder\0lineOrder\0")] = 1
    struct.pack_into("<4i", data, value(b"displayWindow\0box2i\0"), -2, -1, 4, 3)
    struct.pack_into("<4i", data, value(b"dataWindow\0box2i\0"), -1, 1, 2, 3)
    table = value(b"screenWindowWidth\0float\0") + 5
    offsets = struct.unpack_from("<3Q", data, table)
    struct.pack_into("<3Q", data, table, *reversed(offsets))
    for i, pos in enumerate(offsets):
        struct.pack_into("<i", data, pos, i + 1)
    data[offsets[0]:] = b"".join(data[i:i+24] for i in reversed(offsets))
    path.write_bytes(data)
    np.testing.assert_array_equal(exr.read(path)["R"], np.pad(a, ((2, 0), (1, 2))))


def test_unsupported(tmp_path):
    path = tmp_path / "bad.exr"
    for flag, word in [(0x200, "tiles"), (0x800, "deep"), (0x1000, "multi-part")]:
        # OpenEXR File Layout, magic and version flags.
        path.write_bytes(struct.pack("<II", 20000630, flag | 2))
        with pytest.raises(ValueError, match=word):
            exr.read(path)
    exr.write(path, {"R": np.zeros((2, 2))})
    marker = b"compression\0compression\0\x01\0\0\0"
    path.write_bytes(path.read_bytes().replace(marker + b"\3", marker + b"\4"))
    with pytest.raises(ValueError, match="PIZ"):
        exr.read(path)


@pytest.mark.parametrize("path", sorted(Path(__file__).with_name("data").glob("*.exr")))
def test_render_files(path):
    channels = exr.read(path)
    rgb = exr.color(channels)
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.float32
    z = exr.depth(channels)
    if z is not None:
        assert z.shape == rgb.shape[:2]
    expected = path.with_suffix(".npz")
    if expected.exists():
        with np.load(expected) as passes:
            for name in passes.files:
                np.testing.assert_array_equal(channels[name], passes[name])
