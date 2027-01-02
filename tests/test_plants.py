"""Plants that are neither trees nor grass: how they grow, in plain NumPy. Needs no Blender."""

import json

import numpy as np
import pytest

from geosky import spec as specs
from geosky.plants import species
from geosky.plants.forms import FORMS, Moment, Place
from geosky.plants.parts import Eyes, Scatter, Surface

KINDS = sorted(species.SPECIES)
ENVIRONMENTS = {"forest", "meadow", "mountain", "desert", "tundra", "wetland", "coast", "ocean", "city"}


def grow(name, age=None, season=0.4, seed=3, **params):
    kind = species.resolve({"species": name, "params": params})
    return kind["module"].grow(kind["params"], Moment(kind["age"] if age is None else age, season), seed, Place())


def full_age(name):
    """An age to look at a species in. A climber on open ground covers a hundred square meters when it is old, so a young one has to do."""
    kind = species.SPECIES[name]
    return min(kind["age"], 8) if kind["form"] == "climber" else kind["age"]


def eyes(plant, away=None):
    """A camera with the plant in the picture, or one ``away`` meters from it."""
    lo, hi = plant.bounds()
    if away is None:
        return Eyes.filling(lo, hi)
    return Eyes(np.array([[0.0, -away, 0.5 * (lo[2] + hi[2])]]), np.array([0.7 / 960]))


def surfaces(plant, view):
    return [p for p in plant.parts(view) if isinstance(p, Surface)]


def body(plant, view):
    """The points of the plant's own skin: its stems, pads, stalks or leaves."""
    return next(s for s in surfaces(plant, view) if s.material in ("skin", "pad", "leaf", "bark", "tissue", "raft", "wood")).points


def apart(a, b, count=250):
    """How far the points of ``a`` lie from the nearest point of ``b``, in meters, at ``count`` places."""
    some = a[:: max(len(a) // count, 1)]
    return np.array([np.sqrt(((b - p) ** 2).sum(1).min()) for p in some])


def triangles(plant, view):
    return sum(p.triangles for p in plant.parts(view))


@pytest.mark.parametrize("name", KINDS)
def test_every_species_names_its_form_and_where_it_grows(name):
    kind = species.SPECIES[name]
    assert kind["form"] in FORMS
    assert kind["environments"] and set(kind["environments"]) <= ENVIRONMENTS
    assert len(kind["description"]) > 20
    assert species.resolve({"species": name})["notes"] == []            # no value outside its range, no unknown name


@pytest.mark.parametrize("name", KINDS)
def test_a_seed_gives_the_same_plant_and_another_seed_another(name):
    a, b, c = (grow(name, age=full_age(name), seed=seed) for seed in (3, 3, 4))
    view = eyes(a)
    for one, two in zip(a.parts(view), b.parts(view), strict=True):
        assert np.array_equal(one.points, two.points)
        for key in one.attributes:
            assert np.array_equal(one.attributes[key], two.attributes[key])
    first, other = body(a, view), body(c, view)
    assert first.shape != other.shape or not np.allclose(first, other)


@pytest.mark.parametrize("age", [0, 0.2, 1, 2, 7])
@pytest.mark.parametrize("name", KINDS)
def test_a_seedling_is_small_and_whole(name, age):
    plant = grow(name, age=age)
    for part in plant.parts(eyes(plant)):
        assert np.isfinite(part.points).all()
        assert all(np.isfinite(v).all() for v in part.attributes.values())
        if isinstance(part, Surface) and len(part.corners):
            assert part.corners.min() >= 0 and part.corners.max() < len(part.points)
    if age <= 1:
        assert plant.facts()["height_m"] < 0.2


@pytest.mark.parametrize("name", KINDS)
def test_nothing_jumps_as_a_plant_grows(name):
    """The surface at 30.1 lies on the surface at 30.0 but for a tenth of a year's growth, and a tenth of that time moves it a tenth
    as far. A part that appeared or vanished at once would show in the last step, which is nine hours."""
    for age in (0.35 * full_age(name), full_age(name)):
        a = grow(name, age=age)
        # near enough to draw every shoot of a climber. What is left out of a distant one is in test_climbers.py
        view = Eyes.filling(*a.bounds(), pixels=6000 if species.SPECIES[name]["form"] == "climber" else 400)
        size = np.linalg.norm(a.bounds()[1] - a.bounds()[0])
        if species.SPECIES[name]["form"] == "climber":
            size = max(size, 1.3)    # a young vine is small and grows two meters a year
        reeds = species.SPECIES[name]["form"] == "reeds"
        if reeds:
            size = max(size, 1.7)    # so does a young clump of reeds, by shoots that come up beside it
        old = body(a, view)
        for step, most in ((0.1, 0.2), (0.01, 0.025), (0.001, 0.004)):
            new = body(grow(name, age=age + step), view)
            up = new[new[:, 2] > 0.02] if reeds else new                   # a shoot may come up away from the others, but from the ground
            assert apart(up, old).max() < most * size, (age, step)
            assert apart(old, new).max() < most * size, (age, step)


@pytest.mark.parametrize("name", KINDS)
def test_spines_and_teeth_and_leaves_come_and_go_slowly(name):
    """What stands on the skin grows in and falls off; none appears at its full size. Leaves and flowers that open in spring are
    counted against those of early May, of June and of summer."""
    age = full_age(name)
    full: dict = {}
    for season in (0.35, 0.45, 0.6):
        plant = grow(name, age=age, season=season)
        for p in plant.parts(eyes(plant, 4.0)):
            if isinstance(p, Scatter):
                full[p.name] = max(full.get(p.name, 0.0), p.scale.sum())
    for season in (0.3, 0.6):
        a, b = grow(name, age=age, season=season), grow(name, age=age, season=season + 0.003)
        view = eyes(a, 4.0)
        for one in a.parts(view):
            if isinstance(one, Scatter):
                two = next(p for p in b.parts(view) if p.name == one.name)
                assert abs(two.scale.sum() - one.scale.sum()) < 0.01 * max(one.scale.sum(), full.get(one.name, 0.0)) + 3 * one.scale.max()


@pytest.mark.parametrize("name", KINDS)
def test_the_year_turns_without_a_step(name):
    age = full_age(name)
    a, b = grow(name, age=age, season=1.0), grow(name, age=age + 1, season=0.0)
    view = eyes(a)
    for one, two in zip(a.parts(view), b.parts(view), strict=True):
        assert one.points.shape == two.points.shape
        assert np.allclose(one.points, two.points, atol=1e-6)


@pytest.mark.parametrize("name, age", [("aloe", 7), ("century_plant", 24), ("century_plant", 26), ("century_plant", 27)])
def test_a_flower_stalk_shoots_up_in_weeks_and_not_overnight(name, age):
    tall = [grow(name, age=age, season=s).facts()["height_m"] for s in np.linspace(0.0, 1.0, 366)]
    assert np.abs(np.diff(tall)).max() < 0.06 * max(tall)


def test_a_century_plant_flowers_once_and_dies():
    before, after = grow("century_plant", age=23).facts(), grow("century_plant", age=24, season=0.6).facts()
    assert before["height_m"] < 2.0 and after["height_m"] > 5.0
    assert grow("century_plant", age=30).facts()["leaves"] < 0.3 * before["leaves"]


def test_a_saguaro_grows_as_slowly_as_a_saguaro():
    tall = {age: grow("saguaro", age=age).facts() for age in (10, 30, 50, 100, 150)}
    assert 0.01 < tall[10]["height_m"] < 0.10
    assert 0.7 < tall[30]["height_m"] < 1.4
    assert 1.8 < tall[50]["height_m"] < 4.0
    assert 5.0 < tall[100]["height_m"] < 9.0
    assert 7.0 < tall[150]["height_m"] < 13.0
    assert tall[50]["arms"] == 0 and tall[100]["arms"] >= 1


def test_an_arm_grows_out_of_the_stem():
    """A new arm starts inside the stem and is a bump before it is an arm."""
    count, wide = [], []
    for age in np.arange(60.0, 90.0, 0.5):
        facts = grow("saguaro", age=age).facts()
        count.append(facts["arms"])
        wide.append(facts["width_m"])
    assert count[0] < count[-1] and np.diff(count).min() >= 0
    assert np.abs(np.diff(wide)).max() < 0.08


def test_sizes_of_the_others():
    assert 2.5 < grow("organ_pipe").facts()["height_m"] < 5.5
    assert grow("organ_pipe").facts()["arms"] >= 8
    barrel = grow("golden_barrel").facts()
    assert 0.35 < barrel["height_m"] < 0.9 and 0.8 < barrel["width_m"] / barrel["height_m"] < 1.3
    assert 1.0 < grow("prickly_pear").facts()["height_m"] < 2.2
    agave = grow("century_plant").facts()
    assert 0.8 < agave["height_m"] < 1.7 and 1.6 < agave["width_m"] < 3.5
    assert 0.35 < grow("aloe", season=0.6).facts()["height_m"] < 0.8


def test_ribs_multiply_with_age():
    ribs = [grow("saguaro", age=a).facts()["ribs"] for a in (5, 40, 130)]
    assert ribs[0] < ribs[-1] and ribs == sorted(ribs)
    assert 11 <= ribs[0] <= 14 and 19 <= ribs[-1] <= 25


def test_a_stem_fills_after_rain():
    dry, wet = grow("saguaro", season=0.50), grow("saguaro", season=0.70)
    assert wet.facts()["water"] > dry.facts()["water"] + 0.2
    assert wet.facts()["stem_diameter_m"] > dry.facts()["stem_diameter_m"]


def test_flowers_keep_to_their_season():
    def open_now(name, season):
        return sum(p.triangles for p in grow(name, season=season).parts(eyes(grow(name))) if p.name in ("flowers", "stalk"))

    assert open_now("saguaro", 0.39) > 0 and open_now("saguaro", 0.05) == 0
    assert open_now("golden_barrel", 0.42) > 0 and open_now("golden_barrel", 0.95) == 0
    assert open_now("prickly_pear", 0.37) > 0
    assert open_now("aloe", 0.2) > open_now("aloe", 0.7)


def test_a_far_plant_costs_little():
    for name in KINDS:
        plant = grow(name)
        near, far = triangles(plant, eyes(plant, 3.0)), triangles(plant, eyes(plant, 100.0))
        assert far < 0.25 * near, name
        assert far < 60_000, name


def test_a_copy_near_the_camera_is_drawn_finely():
    """The original stands 60 m away, a copy of it at half size, turned a quarter, 2 m from the camera."""
    view = Eyes(np.array([[0.0, 0.0, 1.5]]), np.array([0.7 / 960]))
    alone = view.seen_from_copies([], (0.0, 60.0, 0.0))
    copied = view.seen_from_copies([((0.0, 2.0, 0.0), np.pi / 2, 0.5)], (0.0, 60.0, 0.0))
    assert np.allclose(alone.points, [[0.0, -60.0, 1.5]])
    assert np.allclose(copied.points[1], [-4.0, 0.0, 3.0])               # in the meters of the plant, before it is halved and turned
    plant = grow("golden_barrel")
    assert triangles(plant, copied) > 5 * triangles(plant, alone)


def test_a_plant_on_a_slope_shows_no_gap_under_its_foot():
    kind = species.resolve({"species": "saguaro"})
    slope = Place(np.array([0.0, 0.0, 0.0]), lambda x, y: 0.4 * np.asarray(x))
    plant = kind["module"].grow(kind["params"], Moment(100, 0.4), 3, slope)
    assert body(plant, eyes(plant))[:, 2].min() < -0.4 * 0.9 * plant.stems[0].half


def test_spines_stand_in_rows_on_the_ribs():
    plant = grow("golden_barrel", age=45)
    spines = next(p for p in plant.parts(eyes(plant, 1.5)) if isinstance(p, Scatter) and p.name == "spines")
    skin = body(plant, eyes(plant, 1.5))
    assert np.quantile(apart(spines.points, skin, 200), 0.95) < 0.02     # on the skin, not in the air
    assert np.allclose(np.linalg.det(spines.frames), 1.0, atol=1e-6)


def test_a_spec_scatters_and_lines_up_plants_as_it_does_trees():
    out = specs.normalize({"seed": 3, "season": "winter", "plants": [
        "saguaro", {"species": "prickly_pear", "count": 5, "spacing": 3, "age_range": [4, 20], "area": {"center": [5, 0], "radius": 12}},
        {"species": "saguaro", "lineup": {"ages": [0.5, 30, 130], "spacing": 4}}]})
    plants = out["plants"]
    assert len(plants) == 9 and out["notes"] == []
    assert plants[0]["name"] == "saguaro_1" and plants[0]["season"] == 0.04
    assert [p["age"] for p in plants[-3:]] == [0.5, 30.0, 130.0]
    scattered = plants[1:6]
    assert all(4 <= p["age"] <= 20 for p in scattered) and len({p["age"] for p in scattered}) > 1
    at = np.array([p["position"][:2] for p in scattered])
    gap = np.linalg.norm(at[:, None] - at[None], axis=2) + 100 * np.eye(5)
    assert gap.min() >= 3 - 1e-6
    assert specs.normalize({"trees": ["rowan"]})["plants"] == []


def test_an_unknown_plant_and_a_wrong_value_are_named():
    with pytest.raises(ValueError, match="Unknown plant 'triffid'"):
        species.resolve({"species": "triffid"})
    assert species.resolve({"species": "saguaro", "params": {"ribs": 900}})["notes"]


def test_a_species_file_of_your_own(tmp_path):
    path = tmp_path / "squat.json"
    path.write_text(json.dumps({"based_on": "saguaro", "age": 80, "params": {"arms": 0}}))
    kind = species.resolve({"species": str(path)})
    assert kind["age"] == 80 and kind["params"].arms == 0 and kind["form"] == "ribbed"
