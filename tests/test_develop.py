"""From a known amount of light to a displayed picture."""

import struct
import zlib

import numpy as np
import pytest

from geosky.develop import develop, develop_file, exr, film, finish, lens, looks, meter


def gray(values):
    return np.repeat(np.asarray(values, np.float32)[..., None], 3, axis=-1)


@pytest.mark.parametrize("effect", [lambda a: lens.glare(a, 0.65, 0.2), lambda a: lens.diffuse(a, 0.7)])
def test_light_is_kept(effect):
    a = np.random.default_rng(7).random((155, 301, 3), dtype=np.float32) * 5
    old = a.copy()
    b = effect(a)
    np.testing.assert_array_equal(a, old)
    np.testing.assert_allclose(b.mean((0, 1), dtype=float), a.mean((0, 1), dtype=float), atol=0.001)
    assert b.std() < a.std()
    a.fill(0)
    a[77, 150] = 30
    b = effect(a)
    assert b[77, 151, 0] > 0
    np.testing.assert_allclose(b, b[::-1], atol=1e-6)
    np.testing.assert_allclose(b, b[:, ::-1], atol=1e-6)
    np.testing.assert_allclose(b.sum(dtype=float), 90, rtol=0.001)


def test_lens():
    a = gray(np.ones((129, 257)))
    b = lens.vignette(a, 1.7)
    assert b[0, 0, 1] == pytest.approx(2**-1.7)
    assert b[64, 128, 0] == 1
    assert lens.vignette(a, 1.7, 0)[0, 128, 0] < b[0, 128, 0]
    ramp = gray(np.tile(np.arange(257), (129, 1)))
    shifted = lens.lateral_color(ramp, 4)
    r, g, b = shifted[64, 200]
    assert r < g < b
    for k in (-4, 4):
        np.testing.assert_allclose(lens.distort(a, k), a, atol=1e-6)
        assert lens.distort(ramp, k)[64, 128, 0] == pytest.approx(128)
    point = a * 0
    point[64, 128] = point[8, 8] = 1
    b = lens.soften(point, 5, 8)
    assert 0 < b[8, 8, 0] < b[64, 128, 0] < 1
    assert lens.apply(a, {}) is a


@pytest.mark.parametrize("name", looks.LOOKS)
def test_response(name):
    curve = looks.resolve(name)["film"]["curve"]
    stops = np.linspace(-10, 10, 20001)
    light = np.repeat((0.18 * np.exp2(stops))[:, None], 3, axis=1)
    result = film.respond(light, curve)
    assert np.min(np.diff(result[:, 0])) >= -1e-12
    np.testing.assert_allclose(result[10000], curve["middle"], atol=1e-8)
    display = finish.encode(result[:, 0])
    assert display[0] == pytest.approx(curve["black"])
    assert display[-1] == pytest.approx(curve["white"])
    slope = np.diff(display) / 0.001
    assert np.abs(np.diff(slope)).max() < 0.002
    assert slope[10000] == pytest.approx(curve["contrast"] * np.log(2) * 0.18**(1/2.2) / 2.2, rel=0.001)


@pytest.mark.parametrize("name", looks.LOOKS)
def test_untinted_gray(name):
    settings = looks.resolve(name)
    settings["film"].update(temperature=0, tint=0, shadows=[0, 0], highlights=[0, 0],
                            grain_color=0, halation=0)
    ramp = gray(np.tile(np.geomspace(0.0002, 20, 301), (77, 1)))
    assert np.ptp(develop(ramp, settings), axis=2).max() <= 1


def test_color_and_film():
    a = gray(np.full((51, 301), 0.3))
    assert np.array_equal(film.halation(a, 0.3), a)
    a[25, 150] = 10
    r, g, b = film.halation(a, 0.4)[25, 151]
    assert r > g > b > 0.3
    warm = film.white_balance(a, 30)
    assert warm[0, 0, 0] > warm[0, 0, 2]
    np.testing.assert_allclose(warm @ meter.LUMA, a @ meter.LUMA, rtol=1e-6)
    tinted = film.apply(a, {"tint": 0.15})
    assert tinted[0, 0, 0] > tinted[0, 0, 1]
    bands = gray([[0.1, 0.5, 0.9]])
    split = film.color(bands, shadows=(-0.04, 0), highlights=(0.04, 0))
    assert split[0, 0, 2] > split[0, 0, 0] and split[0, 2, 0] > split[0, 2, 2]
    np.testing.assert_array_equal(split[:, 1], bands[:, 1])
    assert np.ptp(film.color(warm, saturation=0), axis=2).max() == 0
    primaries = np.eye(3, dtype=np.float32)[None]
    moved = film.color(primaries, green_hue=0.2)
    assert moved[0, 1, 0] > 0
    np.testing.assert_array_equal(moved[:, ::2], primaries[:, ::2])
    for name in ("none", "yellow", "orange", "red", "green"):
        assert np.ptp(film.monochrome(primaries, name), axis=2).max() == 0
    assert film.monochrome(primaries, "red")[0, 0, 0] > film.monochrome(primaries, "yellow")[0, 0, 0]


def test_blue_hue():
    light = np.array([[[0.1, 0.3, 0.8], [0.2, 0.4, 0.3], [0.6, 0.6, 0.6]]], np.float32)
    assert film.blue_hue(light, 0) is light
    shifted = film.blue_hue(light, 22.8)
    np.testing.assert_allclose(shifted[0, 0], [0.29, 0.26, 0.8])
    np.testing.assert_array_equal(shifted[:, 1:], light[:, 1:])
    assert film.blue_hue(light, -10)[0, 0, 0] < light[0, 0, 0]
    balanced = film.white_balance(light, 15)
    graded = film.apply(light, {"temperature": 15, "blue_hue": 22.8})
    np.testing.assert_allclose(graded, film.apply(film.blue_hue(balanced, 22.8), {}))


def test_grain():
    a = gray(np.full((128, 2048), finish.encode(0.18)))
    b = film.grain(a, 0.018, size=2.1, seed=29)
    c = film.grain(a, 0.018, size=2.1, seed=29, frame=1)
    assert (b-a).std() == pytest.approx(0.018, rel=0.1)
    assert abs(np.corrcoef((b-a).ravel(), (c-a).ravel())[0, 1]) < 0.02
    np.testing.assert_array_equal(b, film.grain(a, 0.018, size=2.1, seed=29))
    np.testing.assert_array_equal(film.grain(a * 0, 0.1), a * 0)


def test_finish(tmp_path):
    a = np.linspace(-0.1, 1, 10000)
    np.testing.assert_allclose(finish.decode(finish.encode(a)), a, atol=1e-12)
    a = gray(np.ones((10, 12)))
    assert finish.crop(a, 2).shape == (6, 12, 3)
    assert finish.crop(a, 0.8).shape == (10, 8, 3)
    barred = finish.crop(a, 2, bars=True)
    assert barred.shape == a.shape and barred[:2].sum() == 0 and barred[2:8].min() == 1
    a = finish.to_bytes(a * 0.5, 2, 3)
    assert a.min() == 127 and a.max() == 128
    path = tmp_path / "rgb.png"
    finish.save_png(path, a)
    np.testing.assert_array_equal(finish.load_png(path), a)


def test_rgba_filters(tmp_path):
    # PNG specification, ISO/IEC 15948. Two pixels of the same color,
    # repeated on five rows, once with each of the scanline filters.
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    pixel = bytes([40, 80, 100, 120])
    rows = (b"\0" + pixel * 2 + b"\1" + pixel + bytes(4) + b"\2" + bytes(8) +
            b"\3" + bytes(v//2 for v in pixel) + bytes(4) + b"\4" + bytes(8))
    path = tmp_path / "rgba.png"
    header = struct.pack(">IIBBBBB", 2, 5, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    np.testing.assert_array_equal(finish.load_png(path), np.tile(list(pixel), (5, 2, 1)))


def test_meter():
    a = gray(np.full((100, 100), 0.09))
    a[0], a[-1] = 40, 0
    assert meter.average(a, "even") == pytest.approx(1)
    assert meter.key(a, 1) == {"below": 0.01, "above": 0.01}
    a[:50], a[50:] = 0.18 * 64, 0.18
    assert meter.average(a, "center") == pytest.approx(-3)
    assert abs(meter.average(a, "sky_aware")) < 1


def test_looks_and_file(tmp_path):
    with pytest.raises(ValueError, match="film.curve.contrast"):
        looks.resolve({"film": {"curve": {"contrats": 0.7}}})
    with pytest.raises(ValueError, match="natural"):
        looks.resolve("natral")
    look = {"preset": "print", "exposure": "meter", "compensation": 0.25, "film": {"grain": 0.02}}
    resolved = looks.resolve(look)
    assert resolved["film"]["curve"] == looks.resolve("print")["film"]["curve"]
    assert looks.resolve("print")["film"]["grain"] != 0.02
    assert looks.resolve() == looks.resolve("natural")
    a = gray(np.full((35, 49), 0.09))
    source, target = tmp_path / "a.exr", tmp_path / "a.png"
    exr.write(source, {c: a[..., i] for i, c in enumerate("RGB")})
    report = develop_file(source, target, look, seed=9)
    assert report["meter"] == pytest.approx(1)
    assert report["exposure"] == pytest.approx(1.25)
    assert report["look"] == resolved
    np.testing.assert_array_equal(finish.load_png(target), develop(a, resolved, seed=9))
    assert not np.array_equal(develop(a, look, seed=9), develop(a, look, seed=10))


def test_size_independence():
    def picture(w):
        x = (np.arange(w) + 0.5) / w
        y = (np.arange(w//4)[:, None] + 0.5) / w
        a = gray(0.02 + 1.4 * (1 + np.cos(27*x + 15*y)))
        return develop(a, {"preset": "print", "lens": {"diffusion": 0.12, "distortion": -1, "lateral_color": 1},
                           "film": {"grain": 0}}).astype(float)
    small = picture(1024)
    large = picture(2048).reshape(256, 2, 1024, 2, 3).mean((1, 3))
    assert abs(small - large).mean() < 1


def test_plain_gray_ramp():
    light = gray([[0, 0.18, 1, 1.5, 4]])
    levels = film.apply(light, looks.resolve("plain")["film"])[0, :, 0]
    assert levels[0] == 0
    assert levels[1] == pytest.approx(finish.encode(0.18))
    assert 0.88 < levels[2] < 0.93
    assert levels[2] < levels[3] < levels[4]
