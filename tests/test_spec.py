"""The spec file format: what a file may say and how it is read. Needs no Blender."""

import json
import os

import pytest

from geosky import spec as specs
from geosky.trees import tree


def test_a_minimal_spec_gets_its_defaults():
    out = specs.normalize({"trees": ["english_oak"]})
    assert out["trees"][0]["species"] == "english_oak"
    assert out["trees"][0]["name"] == "english_oak_1"
    assert out["season"] == "summer" and out["scale_rod"] is False
    assert out["cameras"][0]["name"] == "main"
    assert out["notes"] == []


def test_a_picture_is_developed_unless_the_spec_says_no():
    assert specs.normalize({})["look"] == specs.DEFAULT_LOOK == "natural"
    assert specs.normalize({"look": "print"})["look"] == "print"
    assert specs.normalize({"look": False})["look"] is False
    assert specs.normalize({"look": {"preset": "print", "film": {"grain": 0.0}}})["notes"] == []
    with pytest.raises(ValueError):
        specs.normalize({"look": "no_such_look"})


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


def test_a_sequence_passes_through_its_values():
    doc = {"clouds": {"preset": "mediocris"}, "grass": "meadow", "rocks": [{"preset": "boulder"}],
           "cameras": [{"name": "main", "location": [0, -10, 2]}],
           "sequence": {"frames": 5, "vary": {"clouds.0.time": [30, 40], "grass.wind_time": [-2.0, 0.0, 6.0], "rocks.age": [0, 1],
                                              "cameras.0.location": [[0, -10, 2], [4, -10, 2]],
                                              "season": ["winter", "spring", "summer", "autumn", "winter"]}}}
    assert specs.frame_count(doc) == 5 and specs.frame_count({"trees": []}) == 1
    first, third, last = (specs.at_frame(doc, k) for k in (0, 2, 4))
    assert "sequence" not in first and doc["grass"] == "meadow"           # the spec itself is left alone
    assert first["clouds"]["time"] == 30 and third["clouds"]["time"] == 35 and last["clouds"]["time"] == 40
    assert first["grass"] == {"preset": "meadow", "wind_time": -2.0} and third["grass"]["wind_time"] == 0.0
    assert specs.at_frame(doc, 3)["grass"]["wind_time"] == 3.0 and last["grass"]["wind_time"] == 6.0
    assert first["rocks"][0]["age"] == 0 and third["rocks"][0]["age"] == 0.5 and last["rocks"][0]["age"] == 1
    assert third["cameras"][0]["location"] == [2, -10, 2]
    assert [specs.at_frame(doc, k)["season"] for k in range(5)] == ["winter", "spring", "summer", "autumn", "winter"]
    assert specs.normalize(first)["notes"] == [] and specs.normalize(doc)["notes"] == []


def test_a_sequence_says_what_is_wrong_with_it():
    base = {"clouds": [{"preset": "mediocris"}, {"preset": "cirrus"}]}
    for vary, word in (({"cloud.0.time": [0, 1]}, "no 'cloud'"), ({"clouds.time": [0, 1]}, "list of 2"), ({"clouds.5.time": [0, 1]}, "list of 2"),
                       ({"clouds.0.time": [3]}, "two or more"), ({"clouds.0.preset": ["mediocris", "congestus"]}, "one for each"),
                       ({"clouds.0": [0, 1]}, None), ({"seed.x": [0, 1]}, "does not lead")):
        doc = {**base, "seed": 1, "sequence": {"frames": 3, "vary": vary}}
        if word is None:
            assert specs.at_frame(doc, 1)["clouds"][0] == 0.5              # a whole entry can be replaced, if that is what is asked
            continue
        with pytest.raises(ValueError) as error:
            specs.at_frame(doc, 1)
        assert word in str(error.value), (vary, str(error.value))
    with pytest.raises(ValueError):
        specs.frame_count({"sequence": {"vary": {}}})
    with pytest.raises(ValueError):
        specs.at_frame({"sequence": {"frames": 3}}, 0)
