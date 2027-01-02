"""Kinds sown in their own way, single plants set into the picture, and a crop of cereal. Needs no Blender."""

import math

import numpy as np
import pytest

from geosky import leaf_optics
from geosky.ground import cereals, field, field_plants, flora_geometry, grass, grass_geometry, grass_wind, grass_year
from geosky.ground.grass_colors import withers

EYE = grass.Viewpoint((0.0, 0.0, 1.0), 1.0, 1.14, 600.0, 16.0)


def layers(spec, viewpoint=EYE, seed=3):
    params, _, _ = grass.resolve(spec)
    return grass.plan_layers(params, seed, viewpoint)


def of(found, *words):
    return [l for l in found if all(w in l["name"] for w in words)]


# ------------------------------------------------------------------------------------------ plants
def test_what_is_wrong_is_said_by_key_and_number():
    for spec, words in (({"plants": [{"species": "dock"}, {"species": "triffid"}]}, "plants.1: unknown species 'triffid'"),
                        ({"plants": [{"species": "dock", "drift": 3}]}, "plants.0: Unknown SownPlant parameter"),
                        ({"plants": [{"species": "dock", "range": [40, 3]}]}, "plants.0: range"),
                        ({"stand": [{"species": "dock", "across": 0.5}]}, "stand.0: give across and top"),
                        ({"crop": "rice"}, "Unknown crop 'rice'")):
        with pytest.raises(ValueError, match=words.replace(".", r"\.")):
            grass.resolve(spec)
    _, _, notes = grass.resolve({"plants": [{"species": "dock", "head_size": 2.0, "density": 200}]})
    assert any("plants.0: density lowered" in n for n in notes) and "plants.0: head_size does nothing for dock" in notes


def test_each_kind_has_its_own_number_height_and_patches():
    found = layers({"plants": [{"species": "cow_parsley", "density": 0.5, "height": 0.6, "patchiness": 0.3, "patch_size": 14},
                               {"species": "cow_parsley", "density": 2.0, "height": 0.9, "patchiness": 0.8, "patch_size": 3}]})
    wide, small = of(found, "plants cow_parsley 0")[0], of(found, "plants cow_parsley 1")[0]
    assert (wide["density"], wide["drift"], wide["drift_size"]) == (0.5, 0.3, 14) and (small["density"], small["drift"], small["drift_size"]) == (2.0, 0.8, 3)
    top = lambda layer: np.mean([np.concatenate(m.verts)[:, 2].max() for m in layer["models"]])
    assert 0.55 < top(wide) / top(small) < 0.78
    assert wide["drift_key"] != small["drift_key"], "two sowings of one kind have patches of their own"


def test_a_kind_keeps_its_color_to_the_horizon():
    """Each level carries about the same area of heads per square meter of ground."""
    entry = {"species": "cow_parsley", "density": 2.0, "patchiness": 0.0}
    found = layers({"flower_density": 0.0, "plants": [entry]})
    far, horizon = of(found, "far cow_parsley")[0], of(found, "horizon cow_parsley")[0]
    near = of(found, "plants cow_parsley")[0]
    assert near["end"] == far["start"] and far["end"] == horizon["start"] and horizon["end"] == EYE.limit

    def cover(layer):
        """Area of the discs of an average model times models per square meter."""
        total = 0.0
        for m in layer["models"]:
            a = m.arrays()
            p = a["verts"][a["tris"]]
            total += 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()
        return layer["density"] * total / len(layer["models"])

    assert 0.6 < cover(horizon) / cover(far) < 1.6
    for layer in (far, horizon):
        color = layer["models"][0].arrays()["color"]
        assert np.any(np.all(np.abs(color[:, :3] - np.array(flora_geometry.SPECIES["cow_parsley"][2])) < 0.2, axis=1))
    plain = grass.field_color(grass.resolve({"flower_density": 0.0})[0])
    white = grass.field_color(grass.resolve({"flower_density": 0.0, "plants": [entry]})[0])
    short = grass.field_color(grass.resolve({"flower_density": 0.0, "plants": [{**entry, "range": [0, 50]}]})[0])
    assert np.all(white > plain + 0.01) and np.allclose(short, plain), "the ground past the last blade follows what grows that far"


def test_what_has_set_seed_is_green_in_the_distance_too():
    def far(**more):
        layer = of(layers({"plants": [{"species": "cow_parsley", "density": 2.0, **more}]}), "far cow_parsley")[0]
        colors = np.concatenate([m.arrays()["color"][:, :3] for m in layer["models"]])
        return colors[colors.max(axis=1) > 0.08], layer
    (bloom, _), (mixed, _), (seed, _) = far(seeding=0.0), far(), far(seeding=1.0)
    white = lambda c: np.median(c[:, 0] / c[:, 1])
    assert bloom[:, 0].mean() > mixed[:, 0].mean() > 2 * seed[:, 0].mean()
    assert white(bloom) > 0.95 and np.percentile(seed[:, 0] / seed[:, 1], 90) < 0.75
    one, two = (field.far_heads(field.sown([{"species": "cow_parsley", "fullness": f}])[0]) for f in (1.0, 0.5))
    assert one == 2 * two


def test_range_keeps_a_kind_between_two_distances():
    found = of(layers({"plants": [{"species": "charlock", "range": [3, 40]}]}), "charlock")
    assert min(l["start"] or 0 for l in found) == 3 and max(l["end"] for l in found) == 40
    assert not of(found, "horizon")
    only_far = of(layers({"plants": [{"species": "charlock", "range": [100, 400]}]}), "charlock")
    assert {l["name"].split()[0] for l in only_far} == {"far", "horizon"}


def test_plants_grow_without_a_viewpoint():
    found = layers({"plants": ["dock"], "crop": "wheat"}, viewpoint=None)
    assert len(of(found, "dock")) == 1 and len(of(found, "crop")) == 1
    assert all(l["end"] is None for l in found)


def test_few_plants_are_few_in_the_distance_too():
    """A disc of far heads holds three at least, so a rare kind gets fewer discs."""
    some, rare = (of(layers({"plants": [{"species": "dock", "density": d, "patchiness": 0.0}]}), "far dock")[0] for d in (1.0, 0.01))
    assert rare["density"] * 3 < 0.05 * some["density"] * 3
    winter = grass_year.through_year({"preset": "meadow"}, 0.0)
    assert sum(l["density"] for l in of(layers(winter), "far buttercup")) < 1e-3


# ------------------------------------------------------------------------------------------ models
@pytest.mark.parametrize("name", flora_geometry.TALL)
def test_tall_plants_have_their_height_and_follow_their_words(name):
    make, natural = flora_geometry.SPECIES[name][:2]
    tops = [np.concatenate(make(np.random.default_rng(k)).verts)[:, 2].max() for k in range(8)]
    assert 0.8 < np.mean(tops) / natural < 1.2, tops
    usual = make(np.random.default_rng(2)).arrays()["verts"]
    for word in field_plants.SHAPES[name]:
        other = make(np.random.default_rng(2), **{word: 0.5 if word != "seeding" else 1.0}).arrays()["verts"]
        assert other.shape != usual.shape or not np.allclose(other, usual), word
    assert grass._flower_size(name, grass.GrassParams(height=0.05, stalks=0.0)) == 1.0, "short grass does not shrink it"


@pytest.mark.parametrize("name", ["cow_parsley", "goosefoot"])
def test_a_plant_at_the_lens_branches_like_the_one_in_the_field(name):
    """``fine`` adds petals and sides, and moves nothing."""
    make = flora_geometry.SPECIES[name][0]
    coarse, fine = (make(np.random.default_rng(5), fine=f) for f in (False, True))
    assert np.allclose(np.concatenate(coarse.places["heads"]), np.concatenate(fine.places["heads"]))
    assert fine.triangle_count() > 1.2 * coarse.triangle_count()


def test_wheat_hangs_and_stands():
    rng = np.random.default_rng(1)
    for mix, (lo, hi) in {0.0: (0.3, 1.1), 0.5: (1.3, 1.7), 1.0: (1.8, 2.7)}.items():
        assert lo < np.mean(cereals.droops(rng, 4000, mix)) < hi
    assert np.ptp(cereals.droops(rng, 400, 0.5)) > 2.0, "a field has all of them at once"
    path, foot = cereals.hooked(rng, 0.9, 0.09, 0.05, 1.8, 2.6, 0.06, 0.0, 200)
    d = np.diff(path, axis=0)
    angle = np.arccos(d[:, 2] / np.linalg.norm(d, axis=1))
    assert abs(np.linalg.norm(d, axis=1).sum() - 0.99) < 1e-9
    assert angle[: int(0.7 * foot)].max() < 0.12 and abs(angle[foot] - 1.8) < 0.1 and abs(angle[-1] - 2.6) < 0.1, "straight, then a hook under the ear"


def test_an_ear_has_awns_or_none():
    bearded, bald = (cereals.wheat(np.random.default_rng(4), stems=1, hang=0.3, awns=a) for a in (0.062, 0.0))
    assert np.concatenate(bearded.places["husks"]).shape[0] > 35 and "husks" not in bald.places
    top = lambda m: np.concatenate(m.verts)[:, 2].max()
    assert 0.03 < top(bearded) - top(bald) < 0.08
    green, ripe = (cereals.ripened(r) for r in (0.0, 1.0))
    assert green[1] > green[0] and ripe[0] > ripe[1] > ripe[2]


def test_plants_bend_downwind_with_their_parts():
    for model in (cereals.wheat(np.random.default_rng(2)), cereals.far_crop(np.random.default_rng(2), 0.3, 40, 0.9, 1.6)):
        a = model.arrays()
        moved = grass_wind.bend_model(a, 0.5) - a["verts"]
        assert moved[:, 0].mean() > 0.03 and np.abs(moved[(a["verts"][:, 2] < 0.01) & (a["along"] < 0.02)]).max() < 0.006


# -------------------------------------------------------------------------------------------- crop
def test_a_crop_stands_evenly_at_every_distance():
    found = layers({"preset": "grain_field", "crop": {"ears": 240, "height": 0.8}})
    parts = [l for l in found if l["name"].endswith("crop")]
    assert [l["name"] for l in parts] == ["crop", "middle crop", "far crop", "horizon crop"]
    assert all(l["even"] and not l["clumped"] and l["drift"] == 0 for l in parts)
    assert all(a["end"] == b["start"] for a, b in zip(parts, parts[1:])) and parts[-1]["end"] == EYE.limit
    for l, widen in zip(parts[1:], (1.6, 4.0, 14.0)):
        ears = np.mean([m.axis_count for m in l["models"]]) * l["density"] * widen
        assert ears == pytest.approx(240, rel=0.05), "fewer stems by as much as they are wider"
    assert parts[0]["density"] * 3 == pytest.approx(240)
    params, _, _ = grass.resolve({"preset": "grain_field", "crop": {"height": 1.2}})
    assert grass.canopy_height(params) == 1.2


def test_rows_go_through_the_patches_and_leave_in_wind():
    calm = {l["name"]: l for l in layers({"preset": "grain_field"}) if "crop" in l["name"]}
    assert calm["crop"]["row"]["spacing"] == 0.15 and "turn" not in calm["crop"]["row"]
    assert calm["middle crop"]["row"]["turn"] == 1.0 and "row" not in calm["horizon crop"]
    roots = np.concatenate(calm["middle crop"]["models"][0].axis_points)[:, 0, 0]
    off = np.abs(roots / 0.15 - np.round(roots / 0.15)) * 0.15
    assert np.median(off) < 0.015, "stems of a patch stand on its rows"
    windy = {l["name"]: l for l in layers({"preset": "grain_field", "wind_lean": 0.1}) if "crop" in l["name"]}
    assert "row" in windy["crop"] and "row" not in windy["middle crop"]
    assert field.crop_of({"preset": "wheat", "ripeness": 0.5}).ripeness == 0.5 and field.crop_of(None) is None


# ------------------------------------------------------------------------------------------- stand
def camera(lens=40.0, sensor=36.0, aspect=2.4, pitch=0.0):
    """Eye, corners of the picture and forward vector of a camera at 0.95 m that looks north."""
    w, h = 0.5 * sensor / lens, 0.5 * sensor / lens / aspect
    c, s = math.cos(pitch), math.sin(pitch)
    forward, up, right = np.array([0, c, s]), np.array([0, -s, c]), np.array([1.0, 0, 0])
    return np.array([0, 0, 0.95]), [forward + right * x * w + up * y * h for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))], forward


def test_a_place_in_the_picture_becomes_a_place_in_the_field():
    eye, corners, forward = camera()
    assert np.allclose(field.seen_at(eye, corners, forward, 0.5, 0.5, 4.0), [0, 4, 0.95])
    x, y, z = field.seen_at(eye, corners, forward, 1.0, 0.0, 4.0)
    assert np.allclose([x, y], [0.45 * 4, 4]) and z == pytest.approx(0.95 + 0.45 / 2.4 * 4)


@pytest.mark.parametrize("tilt, turn", [(0, 0), (14, 200), (-25, 77)])
def test_the_top_of_a_plant_comes_where_it_was_asked_for(tilt, turn):
    eye, corners, forward = camera(pitch=0.06)
    slope = lambda x, y: 0.05 * x - 0.02 * y
    tip = np.array([0.08, -0.05, 1.3])
    target = field.seen_at(eye, corners, forward, 0.7, 0.3, 3.0)
    turning = field.turned(tilt, turn, forward)
    root, scale = field.settle(tip, turning, target, slope)
    assert np.allclose(root + turning @ tip * scale, target, atol=2e-3)
    assert root[2] == pytest.approx(slope(*root[:2])) and 0.5 < scale < 1.5
    assert np.allclose(turning @ turning.T, np.eye(3))


def test_a_plant_tilts_to_the_right_and_an_ear_bends_where_it_is_told():
    _, _, forward = camera()
    assert (field.turned(20, 0, forward) @ [0, 0, 1.0])[0] > 0.3, "positive leans to the right of the picture"
    ear = np.array([1.0, 0, 0])                                   # the way an ear bends before it is turned
    assert np.allclose([field.turned(0, t, forward) @ ear for t in (0, 90, 180)], [[1, 0, 0], [0, 1, 0], [-1, 0, 0]], atol=1e-9)


def test_a_place_under_the_ground_is_noticed():
    eye, corners, forward = camera()
    target = field.seen_at(eye, corners, forward, 0.5, 1.0, 8.0)
    assert field.settle([0, 0, 1.0], np.eye(3), target, lambda x, y: 0.0)[1] < 0


def test_dew_hangs_on_the_stem_near_the_ear():
    model = cereals.wheat(np.random.default_rng(3), fine=True, stems=1, hang=1.5)
    at, radius = field.drop_places(np.random.default_rng(1), model, 8)
    assert len(at) == len(radius) >= 24 and radius.max() < 0.002
    foot = model.places["ear_foot"][0][0]
    assert np.linalg.norm(at - foot, axis=1).max() < 0.45


# ------------------------------------------------------------------------- a field without a dead leaf
def test_dryness_zero_has_no_dead_leaf_anywhere():
    for d, some in ((0.0, False), (0.07, True)):
        dry = grass_geometry.blade_dryness(np.random.default_rng(1), 5000, d)
        assert (dry > 0).any() == some
        assert (withers(d) > 0) == some
    stalk = grass_geometry.stalk_clump(np.random.default_rng(1), "rye", 0.7, 3, 0.05, 0.0, 0.003).arrays()
    assert stalk["dry"].max() == 0.0
    lush, _, _ = grass.resolve({"preset": "lush"})
    assert lush.dryness == 0 and lush.stalks == 0 and lush.thatch == 0
    for layer in grass.plan_layers(lush, 2, EYE):
        assert max(m.arrays()["dry"].max() for m in layer["models"]) == 0.0, layer["name"]


def test_fields_with_dead_leaves_keep_theirs():
    """The share of dead blades of every other preset is what it was."""
    for name, preset in grass.PRESETS.items():
        if name != "lush":
            assert withers(grass.resolve({"preset": name})[0].dryness) == 1.0, name
    a = np.random.default_rng(9)
    dead = a.random(2000) < 0.03 + 0.92 * 0.3 ** 1.3
    assert np.array_equal(grass_geometry.blade_dryness(np.random.default_rng(9), 2000, 0.3) >= 0.75, dead)


def test_the_year_of_a_lush_field():
    june, august, winter = (grass_year.through_year({"preset": "lush"}, t) for t in (0.42, 0.66, 0.02))
    assert june["dryness"] == 0.0 < august["dryness"] < winter["dryness"]
    density = lambda spec, name: sum(e["density"] for e in spec["plants"] if e["species"] == name)
    assert density(june, "cow_parsley") == pytest.approx(0.95)
    assert density(august, "cow_parsley") < 1e-3 < density(august, "goosefoot") and density(winter, "goosefoot") < 1e-3
    assert len(june["plants"]) == len(winter["plants"]), "no layer drops out, so the others keep their places"
    for name in flora_geometry.TALL:
        assert grass_year._bloom(name, 0.42) > 0.99, f"{name} stands in early summer, as the spec describes it"


# --------------------------------------------------------------------------------------- leaf sheen
def test_the_skin_of_a_leaf_follows_fresnel():
    assert leaf_optics.skin_share(1.0) == leaf_optics.skin_share(0.2, sheen=0.0) == leaf_optics.GLOSS
    face, slant, grazing = (leaf_optics.skin_share(math.cos(math.radians(a))) for a in (20, 60, 88))
    assert face < 0.021 and 0.04 < slant < 0.09 and grazing == leaf_optics.SHEEN_MOST
    for reflected, passed in (leaf_optics.LEAF, leaf_optics.YOUNG, leaf_optics.BLADE):
        most = (1 + leaf_optics.VARIATION) * np.array(reflected) + passed
        for a in range(0, 90, 5):
            share = leaf_optics.skin_share(math.cos(math.radians(a)))
            assert np.all(share + (most - leaf_optics.GLOSS) * (1 - share + leaf_optics.GLOSS) < 1.0)


def test_sheen_changes_no_twig_and_is_off_by_itself():
    from geosky.trees import foliage
    make = lambda **more: foliage.FoliageParams.from_dict({k: v for k, v in {**foliage.PRESETS["beech"], **more}.items() if k != "description"})
    plain, sheen = make(natural_leaf_light=True), make(natural_leaf_light=True, grazing_sheen=0.5)
    assert plain.grazing_sheen == 0.0 == grass.GrassParams().grazing_sheen
    assert foliage._model_key(plain, 1, "summer") == foliage._model_key(sheen, 1, "summer")
    assert foliage._light_name(plain) == "_natural" and foliage._light_name(sheen) == "_natural_sheen0.5"
    assert foliage._light_name(make(grazing_sheen=0.5)) == ""


def test_rusty_heads_redden_the_stalks_and_zero_changes_nothing():
    from geosky.ground import grass
    plain = grass_geometry.stalk_clump(np.random.default_rng(3), "panicle", 0.7, 3, 0.05, 0.5, 0.003).arrays()
    same = grass_geometry.stalk_clump(np.random.default_rng(3), "panicle", 0.7, 3, 0.05, 0.5, 0.003, rust=0.0).arrays()
    assert all(np.array_equal(plain[key], same[key]) for key in plain)
    red = grass_geometry.stalk_clump(np.random.default_rng(3), "panicle", 0.7, 3, 0.05, 0.5, 0.003, rust=1.0).arrays()
    ratio = lambda mesh: mesh["color"][:, 0].sum() / mesh["color"][:, 1].sum()
    assert ratio(red) > 1.3 * ratio(plain)
    far = grass_geometry.far_patch(np.random.default_rng(3), grass_geometry.BladeStyle(0.3, 0.004, dryness=0.5), 0.5, 40, 12, 0.7, 2.0, rust=1.0).arrays()
    even = grass_geometry.far_patch(np.random.default_rng(3), grass_geometry.BladeStyle(0.3, 0.004, dryness=0.5), 0.5, 40, 12, 0.7, 2.0).arrays()
    changed = np.any(far["color"] != even["color"], axis=1)          # the blades of the patch stay as they were
    assert changed.any() and far["color"][changed, 0].sum() > 1.5 * far["color"][changed, 1].sum()
    straw = grass.field_color(grass.GrassParams(stalks=120, dryness=0.45))
    rusty = grass.field_color(grass.GrassParams(stalks=120, dryness=0.45, rusty_heads=0.8))
    assert rusty[0] / rusty[1] > 1.15 * straw[0] / straw[1]
