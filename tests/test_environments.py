"""The environments every preset names, and what a spec gets that names one. Needs no Blender."""

import json

import numpy as np
import pytest

from geosky import catalog, cli, environments
from geosky import spec as specs
from geosky.ground import grass, rocks, terrain
from geosky.plants import species as plants
from geosky.sky import clouds
from geosky.trees import species as trees
from geosky.water import body

PARTS = {"species": trees.SPECIES, "grass": grass.PRESETS, "terrain": terrain.PRESETS, "rocks": rocks.PRESETS, "clouds": clouds.PRESETS,
         "water": body.PRESETS, "plants": plants.SPECIES}
ANYWHERE = {"tabletop", "small_world"}               # clouds for a table and for a mossy ball


def test_the_environments_are_these_nine():
    assert environments.ENVIRONMENTS == ("forest", "meadow", "mountain", "desert", "tundra", "wetland", "coast", "ocean", "city")
    assert plants.ENVIRONMENTS is body.ENVIRONMENTS is environments.ENVIRONMENTS
    assert set(environments.CHOICES) == set(environments.ENVIRONMENTS)


@pytest.mark.parametrize("part", PARTS)
def test_every_preset_names_where_it_belongs(part):
    for name, preset in PARTS[part].items():
        where = preset.get("environments", [])
        assert set(where) <= set(environments.ENVIRONMENTS) and len(set(where)) == len(where), name
        assert where or name in ANYWHERE, f"{part} {name} belongs nowhere"


@pytest.mark.parametrize("name", environments.ENVIRONMENTS)
def test_what_is_chosen_belongs_to_the_environment(name):
    parts = {"terrain": terrain, "grass": grass, "water": body}
    for part, choice in environments.CHOICES[name].items():
        if part in parts:
            assert name in PARTS[part][choice["preset"]]["environments"], part
            found = parts[part].resolve(choice)
            assert not (found[2] if part == "grass" else found.notes), part


def test_the_catalog_lists_them():
    out = {part: {"presets": {k: v["description"] for k, v in presets.items()}, "environments": {k: v["environments"] for k, v in presets.items() if "environments" in v}}
           for part, presets in PARTS.items()}
    table = environments.table(out)
    assert list(table) == list(environments.ENVIRONMENTS)
    assert "stony_desert" in table["desert"]["terrain"] and "saguaro" in table["desert"]["plants"]
    assert "species" not in table["tundra"], "no trees grow on the tundra"
    assert "park" in table["city"]["grass"] and "plane" in table["city"]["species"]
    page = catalog.markdown({"grass": out["grass"]})
    assert "| preset | what it is | environments |" in page and "| city |" in page


def test_the_command_line_filters(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_catalog", lambda: {"grass": {"presets": {"lawn": "Mown.", "wild": "Rough."}, "environments": {"lawn": ["city"], "wild": ["meadow"]}},
                                                  "bark": {"presets": {"oak": "Ridged."}}})
    assert cli.main(["presets", "grass", "--environment", "city"]) == 0
    assert json.loads(capsys.readouterr().out) == {"grass": {"lawn": "Mown."}}
    assert cli.main(["presets", "--environment", "meadow"]) == 0
    assert json.loads(capsys.readouterr().out) == {"grass": {"wild": "Rough."}}
    assert cli.main(["presets", "grass"]) == 0
    assert json.loads(capsys.readouterr().out) == {"grass": {"lawn": "Mown.", "wild": "Rough."}}
    assert cli.main(["environments"]) == 0
    assert json.loads(capsys.readouterr().out)["city"]["grass"] == ["lawn"]
    with pytest.raises(SystemExit):
        cli.main(["presets", "grass", "--environment", "moon"])


# ---------------------------------------------------------------------------------------- in a spec

def test_an_environment_fills_what_is_missing_and_says_so():
    out = specs.normalize({"environment": "desert", "plants": ["saguaro"]})
    assert out["terrain"] == {"preset": "stony_desert"} and out["grass"] == {"preset": "desert_tufts"}
    assert out["sky"]["sun_elevation"] == environments.CHOICES["desert"]["sky"]["sun_elevation"]
    assert len(out["notes"]) == 1
    for word in ("desert", "stony_desert", "desert_tufts", "sun_elevation 26"):
        assert word in out["notes"][0]


def test_it_never_overrides_the_spec():
    said = {"environment": "tundra", "terrain": {"preset": "hills", "relief": 40}, "grass": False, "sky": {"sun_elevation": 7}}
    out = specs.normalize(said)
    assert out["terrain"] == said["terrain"] and out["grass"] is None
    assert out["sky"]["sun_elevation"] == 7 and out["sky"]["sun_azimuth"] == environments.CHOICES["tundra"]["sky"]["sun_azimuth"]
    assert "hills" not in out["notes"][0] and "grass" not in out["notes"][0]
    assert said["sky"] == {"sun_elevation": 7}, "the spec itself is left as it was"
    assert specs.normalize({"environment": "tundra", "terrain": None})["terrain"] is None
    part = specs.normalize({"environment": "desert", "terrain": {"washes": 0.9}})
    assert part["terrain"] == {"preset": "stony_desert", "washes": 0.9}


def test_an_empty_sky_gets_thin_high_cloud_and_a_sky_of_ones_own_does_not():
    assert specs.normalize({"environment": "meadow"})["sky"]["high_clouds"] == environments.HIGH_CLOUDS["meadow"]
    assert "high_clouds 0.25" in specs.normalize({"environment": "meadow"})["notes"][0]
    assert specs.normalize({"environment": "meadow", "sky": {"sun_elevation": 12}})["sky"]["high_clouds"] == environments.HIGH_CLOUDS["meadow"]
    for own in ({"clouds": [{"preset": "cumulus_field"}]}, {"clouds": None}, {"sky": {"high_clouds": 0.0}}, {"sky": {"overcast": True}},
                {"sky": {"dusk": True}}):
        sky = specs.normalize({"environment": "meadow", **own})["sky"]
        assert sky.get("high_clouds", 0.0) == own.get("sky", {}).get("high_clouds", 0.0), own
    assert set(environments.HIGH_CLOUDS) == set(environments.ENVIRONMENTS)


def test_water_comes_only_with_the_land_that_was_chosen():
    assert specs.normalize({"environment": "ocean"})["water"]["body"] == [{"preset": "sea"}]
    assert specs.normalize({"environment": "ocean"})["terrain"] is None
    assert specs.normalize({"environment": "coast"})["water"]["body"] == [{"preset": "sea"}]
    assert "body" not in specs.normalize({"environment": "coast", "terrain": "dunes"})["water"]
    assert specs.normalize({"environment": "city", "island": "meadow"})["terrain"] is None


def test_a_wetland_has_water():
    choice = environments.CHOICES["wetland"]
    x, y = np.meshgrid(*[np.arange(-60.0, 60.1, 2.0)] * 2)
    for seed in range(1, 6):
        land = terrain.generate(terrain.resolve(choice["terrain"]), seed)          # at the resolution of a scene, since the land differs with it
        assert 0.2 < (land.sampler.height_at(x, y) < choice["water"]["level"]).mean() < 0.9


def test_the_coast_says_where_the_sea_is():
    assert "sea lies to the north" in specs.normalize({"environment": "coast"})["notes"][0]
    assert "sea" not in specs.normalize({"environment": "coast", "terrain": "dunes"})["notes"][0]


def test_without_an_environment_nothing_changes():
    spec = {"trees": ["english_oak"], "sky": {"sun_elevation": 12}}
    assert environments.fill(spec) is spec
    out = specs.normalize(spec)
    assert out["terrain"] is None and out["grass"] is None and out["sky"] == {"sun_elevation": 12} and out["notes"] == []


def test_filling_twice_is_filling_once():
    once = environments.fill({"environment": "desert"})
    assert environments.fill(once) == once
    assert specs.normalize(once)["notes"] == specs.normalize({"environment": "desert"})["notes"]


def test_a_film_can_vary_what_the_environment_chose():
    film = {"environment": "desert", "sequence": {"frames": 3, "vary": {"terrain.washes": [0.0, 1.0], "sky.sun_elevation": [10, 50]}}}
    one = specs.normalize(specs.at_frame(film, 1))
    assert one["terrain"] == {"preset": "stony_desert", "washes": 0.5} and one["sky"]["sun_elevation"] == 30
    assert "stony_desert" in one["notes"][0]


def test_an_unknown_environment_is_refused():
    with pytest.raises(ValueError, match="Known: forest, meadow"):
        specs.normalize({"environment": "moon"})


def test_a_tree_file_may_name_its_environments(tmp_path):
    path = tmp_path / "pear.json"
    path.write_text(json.dumps({"based_on": "rowan", "environments": ["meadow"]}))
    assert trees.load(str(path))["environments"] == ["meadow"]
    path.write_text(json.dumps({"based_on": "rowan"}))
    assert trees.load(str(path))["environments"] == trees.SPECIES["rowan"]["environments"]
    path.write_text(json.dumps({"environments": "meadow"}))
    with pytest.raises(ValueError, match="environments must be a list"):
        trees.load(str(path))
