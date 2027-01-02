"""What belongs together: the environments of the earth that every preset names, and what a scene gets that names one.

``"environment": "desert"`` in a spec fills in the ground, the sky and the ground cover, each only where the spec says nothing about
it. Plants, trees, rocks and most water stay a matter of the spec, since they need a place.
"""

from __future__ import annotations

WHAT: dict[str, str] = {
    "forest": "Woodland, from a glade to the edge of the mountains.",
    "meadow": "Open grassland, pasture and savanna.",
    "mountain": "High ground of rock, scree and short turf.",
    "desert": "Dry land of stones or sand, with cacti and a few tufts.",
    "tundra": "Treeless land over frozen ground: moss, lichen, sedge and dark pools.",
    "wetland": "Low ground under shallow water, bogs and pond margins.",
    "coast": "Beach, dunes and the land behind them.",
    "ocean": "Open sea.",
    "city": "Squares, streets and walls, parks and street trees. There are no buildings yet.",
}

ENVIRONMENTS = tuple(WHAT)

#: What a spec gets for each part it leaves out. Water goes with the land chosen here and is left out with it.
CHOICES: dict[str, dict] = {
    "forest": {"terrain": {"preset": "flat"}, "sky": {"sun_elevation": 42.0, "sun_azimuth": 150.0}, "floor": {"preset": "leaf_litter"}, "grass": {"preset": "woodland"}},
    "meadow": {"terrain": {"preset": "meadow"}, "sky": {"sun_elevation": 38.0, "sun_azimuth": 135.0}, "grass": {"preset": "meadow"}},
    "mountain": {"terrain": {"preset": "mountains"}, "sky": {"sun_elevation": 34.0, "sun_azimuth": 240.0, "altitude": 1800.0}, "grass": {"preset": "wild"}},
    "desert": {"terrain": {"preset": "stony_desert"}, "sky": {"sun_elevation": 26.0, "sun_azimuth": 245.0, "aerosol": 0.7}, "grass": {"preset": "desert_tufts"}},
    "tundra": {"terrain": {"preset": "tundra"}, "sky": {"sun_elevation": 20.0, "sun_azimuth": 225.0, "aerosol": 0.6}, "grass": {"preset": "tundra"}},
    "wetland": {"terrain": {"preset": "flat", "relief": 3.0, "feature_size": 60.0}, "sky": {"sun_elevation": 28.0, "sun_azimuth": 220.0}, "grass": {"preset": "wild"},
                "water": {"preset": "bog_pool", "radius": 0, "level": -0.35}},
    "coast": {"terrain": {"preset": "coast"}, "sky": {"sun_elevation": 36.0, "sun_azimuth": 200.0}, "grass": {"preset": "wild"},
              "water": {"preset": "sea"}},
    "ocean": {"sky": {"sun_elevation": 30.0, "sun_azimuth": 215.0}, "water": {"preset": "sea"}},
    "city": {"terrain": {"preset": "flat"}, "sky": {"sun_elevation": 40.0, "sun_azimuth": 140.0}, "paving": {"preset": "square"}},
}

#: Thin high cloud for a sky the spec leaves empty: a bare sky is rare. It is painted on the sky and costs no time. A spec that speaks
#: of clouds in any way (``clouds``, ``sky.high_clouds``, an overcast, a dusk) gets none of it.
HIGH_CLOUDS: dict[str, float] = {"forest": 0.2, "meadow": 0.25, "mountain": 0.2, "desert": 0.12, "tundra": 0.3, "wetland": 0.3, "coast": 0.25,
                                 "ocean": 0.25, "city": 0.2}
OWN_SKY = ("high_clouds", "overcast", "dusk")

#: The cover of the ground where a spec brings land or grass of its own. Paving and the floor of a wood go only with the land chosen here.
OWN_LAND: dict[str, dict] = {"forest": {"grass": {"preset": "wild"}}, "city": {"grass": {"preset": "park"}}}
COVERS = ("floor", "paving")

#: Said in the notes as well when the land was chosen here.
HINTS = {"coast": "the sea lies to the north, so give the camera an azimuth near 200 to look over it"}

#: Keys of a preset that describe it and are no parameters.
ABOUT = ("description", "environments")


def values(preset: dict) -> dict:
    """The parameters of a preset, without what only describes it."""
    return {k: v for k, v in preset.items() if k not in ABOUT}


def fill(spec: dict) -> dict:
    """The spec with what its ``environment`` adds: the parts it leaves out, and missing settings of the sky.

    Nothing that the spec says is changed, and a part that is there as ``false`` or ``null`` stays away. ``environment`` becomes a dict
    with the name and ``notes`` on what was chosen, so that filling a spec twice is the same as filling it once.
    """
    asked = spec.get("environment")
    if asked in (None, False) or isinstance(asked, dict) and "notes" in asked:
        return spec
    name = asked.get("name") if isinstance(asked, dict) else asked
    if name not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment {name!r}. Known: {', '.join(ENVIRONMENTS)}")
    out, chosen = dict(spec), []
    choices = CHOICES[name]
    if name in OWN_LAND and any(part in spec for part in ("terrain", "island", "ground", "grass", *COVERS)):
        choices = {**{k: v for k, v in choices.items() if k not in COVERS}, **OWN_LAND[name]}
        if spec.get("floor") or spec.get("wood"):
            choices["grass"] = CHOICES[name].get("grass", choices["grass"])
    sky = spec.get("sky")
    if "clouds" not in spec and sky is not False and not (isinstance(sky, dict) and any(key in sky for key in OWN_SKY)):
        choices = {**choices, "sky": {**choices.get("sky", {}), "high_clouds": HIGH_CLOUDS[name]}}
    for part, choice in choices.items():
        said = spec.get(part)
        if part == "terrain" and part not in spec and any(spec.get(other) not in (None, False) for other in ("island", "ground")):
            continue                                                   # the scene stands on something else
        if part == "floor" and part not in spec and spec.get("wood"):
            continue                                                   # a wood brings its own
        if part == "water" and out.get("terrain") != CHOICES[name].get("terrain"):
            continue
        if part not in spec:
            out[part] = dict(choice)
            chosen.append(f"{part} {_words(choice)}")
        elif isinstance(said, dict) and part == "sky":
            missing = {k: v for k, v in choice.items() if k not in said}
            if missing:
                out[part] = {**missing, **said}
                chosen.append(f"{part} {_words(missing)}")
        elif part in ("terrain", "grass") and (said is True or isinstance(said, dict) and "preset" not in said):
            out[part] = {**choice, **(said if isinstance(said, dict) else {})}
            chosen.append(f"{part} {_words(choice)} with the values given")
    note = f"environment {name!r} chose {'; '.join(chosen)}" if chosen else f"environment {name!r} chose nothing: the spec has its own {', '.join(choices)}"
    if name in HINTS and out.get("terrain") == CHOICES[name]["terrain"]:
        note += f". Note that {HINTS[name]}"
    out["environment"] = {"name": name, "notes": [note]}
    return out


def _words(choice: dict) -> str:
    return ", ".join(str(v) if k == "preset" else f"{k} {v:g}" for k, v in choice.items())


def table(catalog: dict) -> dict:
    """Every environment with what a scene gets that names it and the presets that belong to it, by part, from :func:`geosky.catalog.collect`."""
    out = {}
    for name, about in WHAT.items():
        parts = {part: [preset for preset, where in entry["environments"].items() if name in where]
                 for part, entry in catalog.items() if isinstance(entry, dict) and entry.get("environments")}
        out[name] = {"about": about, "a scene gets": {part: _words(choice) for part, choice in CHOICES[name].items()},
                     **{part: presets for part, presets in parts.items() if presets}}
    return out
