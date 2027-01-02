"""Pictures whose tone, detail and falloff are known."""

import json
import sys

import numpy as np
import pytest

from geosky import cli
from geosky.develop import develop, exr, finish, lens, looks, match


def chart(w):
    y, x = np.mgrid[:w*2//3, :w]
    inks = np.random.default_rng(23).uniform(0.2, 1.2, (8, 12, 3))
    patches = inks[y*8//len(y), x*12//w]
    return (patches * np.exp2(-6 + 9*x[..., None]/w)).astype(np.float32)


def test_tone_and_color():
    a = np.full((128, 96, 3), 128, np.uint8)
    description = match.describe(a)
    assert description["luma_p50"] == pytest.approx(128/255)
    assert description["chroma"] < 0.001
    assert description["mid_a"] == pytest.approx(0, abs=0.001)
    assert description["mid_b"] == pytest.approx(0, abs=0.001)
    assert description["grain_rms"] == 0
    a[:, :48] = (255, 0, 0)
    a[:, 48:] = (0, 0, 0)
    red = match.describe(a)
    assert red["below_002"] == 0.5
    assert red["light_a"] > 75 and red["light_b"] > 60
    assert red["hue_030"] == 1
    assert red["vignette_stops"] is None


@pytest.mark.parametrize("sigma", [0.9, 1.4, 2.1])
def test_blur(sigma):
    # A continuous Gaussian in frequency space, independent of the lens code.
    shape = (320, 512)
    a = np.random.default_rng(2).uniform(0.1, 0.9, shape)
    r2 = np.fft.fftfreq(shape[0])[:, None]**2 + np.fft.fftfreq(shape[1])**2
    b = np.fft.ifft2(np.fft.fft2(a) * np.exp(-2*np.pi**2 * r2 * sigma**2)).real
    picture = np.repeat(b[..., None], 3, axis=2)
    assert match.describe(picture)["blur_px"] == pytest.approx(sigma, rel=0.15)
    picture[:, :256], picture[:, 256:] = 0.05, 0.95
    edge = lens.soften(picture.astype(np.float32), sigma * 2048 / 512)
    # The normal distribution puts its tenth and ninetieth percentiles 2.563 sigma apart.
    assert match.describe(edge)["rise_px"] == pytest.approx(2.563*sigma, rel=0.15)


@pytest.mark.parametrize("amount", [0.008, 0.024])
def test_grain_and_vignette(amount):
    rng = np.random.default_rng(10)
    a = np.full((256, 400, 3), 0.7, np.float32)
    grain = rng.normal(0, amount, a.shape)
    measured = match.describe(a + grain)
    assert measured["grain_rms"] == pytest.approx(amount, rel=0.15)
    assert 0 < measured["grain_length_px"] < 1
    smooth = match.describe(a + lens._gaussian(grain, 1.5))
    assert smooth["grain_length_px"] > 2
    b = lens.vignette(a, 1.3)
    assert match.describe(b)["vignette_stops"] == pytest.approx(1.3, rel=0.15)


def test_differences():
    a = finish.encode(np.full((64, 64, 3), 0.36))
    b = finish.encode(np.full((64, 64, 3), 0.18))
    same = match.compare(a, a)
    assert same["score"] == 0
    result = match.compare(a, b)
    assert result["differences"]["luma_p50"]["difference"] == pytest.approx(1)
    assert result["differences"]["luma_p50"]["unit"] == "stops"
    assert len(result["worst"]) == 5
    assert result["worst"][0].startswith("luma_")
    json.dumps(result, allow_nan=False)


def test_fit():
    light = chart(256)
    target = develop(light, "print")
    base = looks.resolve("natural")
    fitted, before, after = match.fit(light, target, base)
    assert after["score"] < 0.4 * before["score"]
    assert np.abs(develop(light, fitted).astype(float) - target).mean() < 3
    assert base == looks.resolve("natural")
    assert fitted["aspect"] == base["aspect"]
    assert fitted["monochrome"] == base["monochrome"]
    for key in base["lens"].keys() - {"softness"}:
        assert fitted["lens"][key] == base["lens"][key]
    assert match.compare(develop(light, fitted), target)["score"] == pytest.approx(after["score"])


def test_commands(tmp_path, capsys):
    light = chart(48)
    source = str(tmp_path / "chart.exr")
    target = str(tmp_path / "result.png")
    saved = tmp_path / "fitted.json"
    exr.write(source, {key: light[..., i] for i, key in enumerate("RGB")})
    assert cli.main(["looks"]) == 0
    assert "natural" in capsys.readouterr().out
    assert cli.main(["develop", source, "--out", target]) == 0
    capsys.readouterr()
    assert cli.main(["match", "--fit", source, target, "--out", str(saved)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["after"]["score"] == 0
    assert json.loads(saved.read_text()) == looks.resolve()
    assert cli.main(["develop", source, "--look", str(saved), "--set", "film.grain=0.02",
                     "lens.vignette=0.4", "--set", "film.curve.black=0.05"]) == 0
    look = json.loads(capsys.readouterr().out)["look"]
    assert look["film"]["grain"] == 0.02 and look["film"]["curve"]["black"] == 0.05
    assert cli.main(["match", str(tmp_path / "chart.png"), target]) == 0
    assert json.loads(capsys.readouterr().out)["score"] > 0
    assert cli.main(["develop", source, "--set", "film.grian=0"]) == 2
    assert "grain" in capsys.readouterr().err
    assert "bpy" not in sys.modules
