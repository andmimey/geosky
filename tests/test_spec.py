"""The spec file format: what a file may say and how it is read. Needs no Blender."""

import json
import os

from geosky import spec as specs
from geosky.trees import tree


def test_a_minimal_spec_gets_its_defaults():
    out = specs.normalize({"trees": ["english_oak"]})
    assert out["trees"][0]["species"] == "english_oak"
    assert out["trees"][0]["name"] == "english_oak_1"
    assert out["season"] == "summer" and out["scale_rod"] is False
    assert out["cameras"][0]["name"] == "main"
    assert out["notes"] == []


def test_an_unknown_key_is_reported_and_not_silently_drawn():
    out = specs.normalize({"tree": ["english_oak"]})
    assert any("unknown key 'tree'" in note for note in out["notes"])


def test_a_species_file_is_read_from_beside_the_spec(tmp_path):
    (tmp_path / "kinds").mkdir()
    (tmp_path / "kinds" / "bog_birch.json").write_text(json.dumps(
        {"based_on": "silver_birch", "age": 9, "params": {"max_height": 6}}))
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"trees": [{"species": "kinds/bog_birch.json"}]}))
    out = specs.load(str(path))
    entry = out["trees"][0]
    assert entry["name"] == "bog_birch_1"
    assert os.path.isabs(entry["species"]) and os.path.exists(entry["species"])
    grown, res, _ = tree.grow(entry)
    assert grown.skeleton().metrics()["age_years"] == 9
    assert res["params"].max_height == 6


def test_an_obstacle_mesh_is_read_from_beside_the_spec(tmp_path):
    (tmp_path / "barn.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"obstacles": [{"type": "mesh", "file": "barn.obj"}], "trees": ["rowan"]}))
    shape = specs.load(str(path))["obstacles"][0]["shape"]
    assert shape["file"] == str(tmp_path / "barn.obj")


def test_a_scatter_keeps_its_trees_apart():
    out = specs.normalize({"seed": 3, "trees": [{"species": "silver_birch", "count": 6, "spacing": 4,
                                                 "area": {"center": [0, 0], "radius": 12}}]})
    spots = [t["position"] for t in out["trees"]]
    assert len(spots) == 6
    for i, a in enumerate(spots):
        for b in spots[i + 1:]:
            assert (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 >= 4 ** 2 - 1e-6


def test_a_season_may_be_a_time_of_year():
    out = specs.normalize({"season": 0.85, "trees": ["english_oak", {"species": "larch", "season": "winter"}]})
    assert out["season"] == 0.85
    assert out["trees"][0]["season"] == 0.85
    # a word beside a time is turned into a day of that season, so that every tree is built the same way
    assert out["trees"][1]["season"] == specs.SEASON_TIMES["winter"]
    assert out["notes"] == []


def test_a_season_that_is_neither_is_reported():
    out = specs.normalize({"season": "monsoon", "trees": [{"species": "rowan", "season": 3.25}]})
    assert out["season"] == "summer"
    assert out["trees"][0]["season"] == 0.25
    assert len(out["notes"]) == 2


def test_litter_turns_a_season_word_into_a_day():
    out = specs.normalize({"season": "autumn", "litter": True, "trees": ["english_oak"]})
    assert out["litter"] == {}
    assert out["season"] == out["trees"][0]["season"] == specs.SEASON_TIMES["autumn"]
    assert any("litter needs a time of year" in note for note in out["notes"])


def test_the_days_that_stand_for_the_seasons_fall_in_them():
    from geosky.trees.leaf_year import season_at
    from geosky.trees.phenology import CALENDARS

    for word, day in specs.SEASON_TIMES.items():
        assert season_at(CALENDARS["temperate"], day) == word
        assert season_at(CALENDARS["temperate_oak"], day) == word


def test_an_island_takes_the_place_of_terrain():
    out = specs.normalize({"island": "meadow", "terrain": "hills", "grass": "meadow"})
    assert out["island"] == {"preset": "meadow"} and out["terrain"] is None
    assert any("island" in note for note in out["notes"])
