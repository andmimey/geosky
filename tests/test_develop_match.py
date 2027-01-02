"""Pictures whose tone, detail and falloff are known."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from geosky import cli
from geosky.develop import develop, exr, finish, lens, looks, match, meter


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


def test_summary_uses_display_codes_once():
    gray = np.full((160, 256, 3), 0.46, np.float32)
    noisy = gray + np.random.default_rng(43).normal(0, 0.015, gray.shape)
    result = match.compare(gray, noisy)
    change = -result["differences"]["smooth_rms"]["difference"]
    assert 3 < change < 5
    assert f"{change:.2f} codes RMS quieter" in match.summary(result)


def test_no_neutral_evidence():
    colored = np.full((96, 160, 3), [0.7, 0.5, 0.4], np.float32)
    assert match.describe(colored)["neutral_middle_b"] is None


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
    assert cli.main(["match", "--fit", source, target, "--out", str(saved), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["after"]["score"] == 0
    assert json.loads(saved.read_text()) == looks.resolve()
    assert cli.main(["develop", source, "--look", str(saved), "--set", "film.grain=0.02",
                     "lens.vignette=0.4", "--set", "film.curve.black=0.05"]) == 0
    look = json.loads(capsys.readouterr().out)["look"]
    assert look["film"]["grain"] == 0.02 and look["film"]["curve"]["black"] == 0.05
    assert cli.main(["match", str(tmp_path / "chart.png"), target, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["score"] > 0
    numbers = tmp_path / "comparison.json"
    assert cli.main(["match", str(tmp_path / "chart.png"), target, "--out", str(numbers)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 6 and "limit" in lines[-1]
    assert json.loads(numbers.read_text())["score"] > 0
    assert cli.main(["develop", source, "--look", '{"film":{"blue_hue":22.8}}']) == 0
    assert json.loads(capsys.readouterr().out)["look"]["film"]["blue_hue"] == 22.8
    assert cli.main(["match", "--fit", source, target, "--out", str(saved)]) == 0
    assert "Split tones" in capsys.readouterr().out
    for exposure in ("meter", "-0.75"):
        assert cli.main(["develop", source, "--exposure", exposure, "--seed", "7", "--frame", "2"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["exposure"] == (report["meter"] if exposure == "meter" else -0.75)
        expected = develop(light, {"exposure": report["exposure"]}, seed=7, frame=2)
        np.testing.assert_array_equal(finish.load_png(report["path"]), expected)
    assert cli.main(["develop", source, "--set", "film.grian=0"]) == 2
    assert "grain" in capsys.readouterr().err
    assert "bpy" not in sys.modules


def swatches(width, seed):
    """Different inks, positions and brightness patterns, including some gray cards."""
    rng = np.random.default_rng(seed)
    h = width * 2 // 3
    values = np.exp2(np.linspace(-5, 2.5, 160)).reshape(10, 16, 1) * 0.18
    colors = rng.uniform(0.2, 1.8, (10, 16, 3))
    colors[:, ::3] = 1
    patches = rng.permutation((colors * values).reshape(-1, 3)).reshape(10, 16, 3)
    y, x = np.mgrid[:h, :width]
    return patches[y*10//h, x*16//width].astype(np.float32)


def check_grade(look, exposure, temperature, saturation, same_scene=False):
    assert abs(look["compensation"] - exposure) < (0.12 if same_scene else 0.25)
    assert abs(look["film"]["temperature"] - temperature) < (7 if same_scene else 12)
    assert abs(look["film"]["saturation"] - saturation) < (0.05 if same_scene else 0.08)
    assert look["lens"]["softness"] < 1.5
    assert 0.85 <= look["film"]["curve"]["contrast"] <= 1.25


@pytest.mark.parametrize("preset,exposure,temperature,saturation", [
    ("seventies", -0.3, 30, 0.8),
    ("natural", 0.45, -25, 1.16),
])
def test_other_subject(preset, exposure, temperature, saturation):
    source = swatches(512, 9)
    recipe = {"preset": preset, "compensation": exposure,
              "film": {"temperature": temperature, "saturation": saturation}}
    target = match._resize(develop(swatches(400, 22), recipe, seed=4).astype(np.float32)/255, 320)
    fitted, before, after = match.fit(source, target)
    assert before["width"] == after["width"] == 320
    assert after["score"] < before["score"]
    check_grade(fitted, exposure, temperature, saturation)
    assert fitted["lens"]["vignette"] == looks.resolve()["lens"]["vignette"]
    assert match.compare(develop(source, fitted), target)["score"] == pytest.approx(after["score"])


@pytest.mark.parametrize("tree", ["a", "b"])
def test_tree_reference(tree):
    data = Path(__file__).resolve().parents[1] / ".develop-tmp"
    render = data / f"tree_{tree}.exr"
    reference = data / "reference_a.jpg"
    if not render.exists() or not reference.exists():
        pytest.skip("the local render and film frame are absent")
    pytest.importorskip("PIL")
    light = exr.color(exr.read(render))
    fitted, before, after = match.fit(light, match._load(reference))
    assert before["width"] == after["width"] == 768
    assert after["score"] < before["score"]
    check_grade(fitted, -0.3, 30, 0.8, same_scene=tree == "a")
    if tree == "a":
        assert "Check the scene" not in match.summary(after)


def test_common_scale():
    a = develop(chart(192))
    b = np.repeat(np.repeat(a, 3, axis=0), 3, axis=1)
    for first, second in ((a, b), (b, a)):
        result = match.compare(first, second)
        assert result["width"] == 192
        assert result["score"] == pytest.approx(0, abs=1e-8)
        assert result["picture"]["grain_rms"] == pytest.approx(result["reference"]["grain_rms"])


@pytest.mark.parametrize("stops", [3, 5, -5])
def test_limits_and_score(stops):
    light = chart(160)
    target = develop(light, {"compensation": stops})
    forecast = match.compare(develop(light), target)
    fitted, before, after = match.fit(light, target)
    assert after["score"] <= before["score"]
    if stops == 3:
        assert "compensation" not in after["limits"]
        assert fitted["compensation"] == pytest.approx(3, abs=0.15)
    else:
        assert "compensation" in match.summary(forecast).splitlines()[-1]
        assert "compensation" in after["limits"]
        assert fitted["compensation"] == np.sign(stops) * 4
    assert fitted["lens"]["distortion"] == 0
    assert fitted["lens"]["softness"] <= 1.2
    assert fitted["film"]["grain"] <= 0.025


def test_split_tones_and_sky():
    light = np.full((128, 320, 3), 0.18, np.float32)
    light[:42] *= 0.15
    light[-42:] *= 6
    stock = {"shadows": [0, -0.01], "highlights": [0.02, -0.03]}
    fitted, _, _ = match.fit(light, develop(light, {"film": stock}))
    for key in stock:
        np.testing.assert_allclose(fitted["film"][key], stock[key], atol=0.005)
    assert fitted["film"]["blue_hue"] == 0

    light[:50] = [0.12, 0.32, 0.65]
    target = develop(light, {"film": {"blue_hue": 22.8}})
    fitted, _, _ = match.fit(light, target)
    assert fitted["film"]["blue_hue"] == pytest.approx(22.8, abs=4)
    light[:50] = 0.22
    fitted, _, _ = match.fit(light, target)
    assert fitted["film"]["blue_hue"] == 0


def test_dark_room():
    # A sweep of dark tones, one colored surface and a small opening.
    x = np.arange(384) / 384
    light = np.broadcast_to(np.exp2(-9 + 6*x[:, None]), (180, 384, 3)).astype(np.float32)
    light[65:96, 157:204] = 0.5
    light[:60, :160] *= [1.35, 1, 0.3]
    target = develop(light, {"compensation": 2.4, "film": {"saturation": 1.2}})
    fitted, _, after = match.fit(light, target)
    assert fitted["compensation"] == pytest.approx(2.4, abs=0.15)
    assert fitted["film"]["saturation"] == pytest.approx(1.2, abs=0.1)
    assert not after["limits"]


def test_shadow_distribution():
    # Most of the room is in deep shadow. The opening still has to hold
    # its brightness when the low end of the curve comes down.
    ramp = 0.18 * np.exp2(-6.7 + 6*np.arange(400)/400)
    light = np.broadcast_to(ramp[:, None], (240, 400, 3)).astype(np.float32)
    light[70:170, 145:245] = 1.6
    reference = develop(light, {"film": {"curve": {"contrast": 1.16, "toe": 0.08}}})
    fitted, _, _ = match.fit(light, reference)

    def levels(picture):
        return np.percentile(picture @ meter.LUMA, [5, 25, 50, 75, 95])

    expected = levels(reference)
    assert expected[1] <= 3 and expected[2] < 25 and expected[4] > 200
    np.testing.assert_allclose(levels(develop(light, fitted)), expected, atol=1.5)


@pytest.mark.parametrize("band,level,tone", [
    ("highlights", 2.5, [0.045, -0.045]),
    ("highlights", 2.5, [-0.04, -0.01]),
    ("shadows", 0.022, [-0.04, 0.012]),
])
def test_smooth_cast_without_gray_middles(band, level, tone):
    # A smooth sky or shadow over green ground, with a small, bright colored object.
    light = np.full((180, 320, 3), [0.035, 0.14, 0.018], np.float32)
    light[:70] = level
    light[10:40, 235:265] = [5, 4, 0.02]
    reference = develop(light, {"film": {band: tone}})
    fitted, _, _ = match.fit(light, reference)
    result = develop(light, fitted)
    np.testing.assert_allclose(fitted["film"][band], tone, atol=0.01)
    patch = np.s_[:60, :220]
    np.testing.assert_allclose(result[patch].mean((0, 1)), reference[patch].mean((0, 1)), atol=2)


def test_small_bright_object_is_not_a_cast():
    light = np.full((180, 320, 3), 0.18, np.float32)
    light[10:40, 235:265] = 2.5
    reference = develop(light)
    reference[10:40, 235:265] = [225, 220, 200]
    fitted, _, _ = match.fit(light, reference)
    assert fitted["film"]["highlights"] == [0, 0]


def test_glare_and_falloff():
    light = np.full((128, 320, 3), 0.01, np.float32)
    light[50:75, 140:165] = 5
    target = develop(light, {"lens": {"glare": 0.055}})
    fitted, before, after = match.fit(light, target)
    assert 0.035 < fitted["lens"]["glare"] <= 0.06
    assert fitted["lens"]["vignette"] == looks.resolve()["lens"]["vignette"]
    assert after["score"] < before["score"]
    light.fill(0.18)
    fitted, _, _ = match.fit(light, develop(light, {"lens": {"vignette": 0.9}}))
    assert fitted["lens"]["vignette"] > 0.6
    assert fitted["lens"]["glare"] == looks.resolve()["lens"]["glare"]


def test_texture_is_not_grain():
    light = np.random.default_rng(10).random((128, 256, 3), dtype=np.float32)
    start = {"film": {"grain": 0.007}}
    fitted, before, after = match.fit(light, develop(light, {"compensation": 0.5}), start)
    assert before["picture"]["smooth_rms"] is None
    assert fitted["film"]["grain"] == 0.007
    assert "smooth" in after["notes"][0]
    assert fitted["film"]["blue_hue"] == 0


def test_coarse_grain_survives_seam_check():
    noise = np.random.default_rng(3).normal(size=(180, 320, 1)).astype(np.float32)
    noise = lens._gaussian(noise, 0.8)
    picture = np.repeat(0.65 + noise * (0.015 / noise.std()), 3, axis=2)
    assert match.describe(picture)["smooth_rms"] == pytest.approx(0.015, rel=0.25)


def test_common_hues():
    def patches(green):
        light = np.full((96, 320, 3), 0.18, np.float32)
        light[32:, :green] = [0.06, 0.25, 0.05]
        light[32:, green:] = [0.31, 0.17, 0.035]
        return light

    light = patches(210)
    target = develop(patches(100), {"film": {"saturation": 0.9}})
    fitted, _, after = match.fit(light, target)
    assert fitted["film"]["saturation"] == pytest.approx(0.9, abs=0.08)
    assert "green" in match.summary(after) and "scene" in match.summary(after)


def check_grain(amounts):
    assert 0.002 <= min(amounts) <= max(amounts) <= 0.008
    assert max(amounts) / min(amounts) <= 1.5


def test_grain_at_three_widths():
    # A pale sky over fine texture. Put a slight jump at each eight-pixel
    # boundary in the reference as a stand-in for compression.
    rng = np.random.default_rng(4)
    light = rng.uniform(0.02, 0.3, (320, 1920, 3)).astype(np.float32)
    light[:160] = np.linspace(1.4, 2.4, 160)[:, None, None]
    small = match._resize(light, 1280)
    target = develop(small, {"film": {"grain": 0.004}}, seed=7).astype(np.float32)
    y, x = np.indices(target.shape[:2])
    target += rng.integers(-2, 3, (32, 160))[y//8, x//8, None]
    amounts = []
    for width in (960, 1280, 1920):
        fitted, before, after = match.fit(match._resize(light, width), target/255)
        assert before["reference"]["smooth_rms"] is not None
        assert not after["notes"]
        amounts.append(fitted["film"]["grain"])
    check_grain(amounts)


@pytest.mark.parametrize("grain", [0.004, 0.012])
def test_gray_card_grain(grain):
    def card(width):
        return np.full((width//16, width, 3), 0.18, np.float32)

    reference = develop(card(1280), {"film": {"grain": grain}}, seed=7)
    amounts = []
    for width in (960, 1280, 1920):
        fitted, _, _ = match.fit(card(width), reference)
        amounts.append(fitted["film"]["grain"])
    assert max(amounts) / min(amounts) <= 1.5
    assert np.allclose(amounts, grain, rtol=0.3)


def local_pair(name):
    data = Path(__file__).resolve().parents[1] / ".develop-tmp"
    render, reference = data / f"{name}_a.exr", data / f"{name}_reference.jpg"
    if not render.exists() or not reference.exists():
        pytest.skip("the local render and reference are absent")
    pytest.importorskip("PIL")
    return exr.color(exr.read(render)), match._load(reference)


def test_field_reference():
    light, reference = local_pair("field")
    amounts = []
    for width in (960, 1280, 1920):
        fitted, before, after = match.fit(match._resize(light, width), reference)
        assert after["score"] < before["score"]
        assert abs(fitted["compensation"] - 0.95) <= 0.25
        assert abs(fitted["film"]["temperature"] - 24) <= 12
        assert abs(fitted["film"]["saturation"] - 0.9) <= 0.06
        amounts.append(fitted["film"]["grain"])
    check_grain(amounts)


def test_interior_reference():
    fitted, before, after = match.fit(*local_pair("interior"))
    assert after["score"] < before["score"]
    assert abs(fitted["compensation"] - 2.4) <= 0.3
    assert abs(fitted["film"]["saturation"] - 1.2) <= 0.1
    assert not after["limits"]
