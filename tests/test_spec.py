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
