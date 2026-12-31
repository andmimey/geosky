"""Climbers by name: how each grows, what its leaves look like, and where it is at home.

The numbers were set by eye against how the plants grow, not measured. ``params`` are :class:`ClimberParams`, ``foliage`` are
values of the trees' ``FoliageParams`` (a climber's leaf is drawn by the same code and shaded by the same material) and
``bark`` those of its ``BarkParams``. ``age`` is a good age to show the species at.
"""

from __future__ import annotations

SPECIES: dict[str, dict] = {
    "ivy": {
        "description": "Common ivy (Hedera helix). Evergreen; climbs by rootlets straight up trunks and walls, with lobed leaves that become plain ones on the bushy flowering shoots of an old plant.",
        "environments": ["forest", "city", "coast"],
        "form": "climber", "age": 18,
        "params": {"hold": "cling", "shoot_length": 0.62, "settle": 3, "max_height": 24, "spacing": 0.05, "branching": 0.5, "climb": 1.0,
                   "wander": 0.55, "shade_tolerance": 0.9, "leaders": 3, "loose": 0.012, "loose_length": 0.35, "stiff": 0.18, "bush": 0.7, "bush_from": 11,
                   "tip_radius": 0.0012, "girth": 0.10, "fuse": 0.5, "holdfast": "rootlets", "internode": 0.036, "evergreen": True,
                   "leaf_life": 2.7, "spurs": 0.8, "spur_life": 40, "spur_leaves": 3, "thinnest": 0.07, "stalk": 0.85, "tilt": 0.45, "hang": 0.6, "disorder": 0.35, "calendar": "ivy"},
        "foliage": {"leaf_type": "palmate", "leaf_length": 0.052, "lobes": 5, "lobe_spread": 205, "basal_length": 0.60, "sinus": 0.72,
                    "lobe_teeth": 0, "teeth": 0, "tip_point": 0.6, "evergreen": True, "fold": 0.07, "curl": 0.35, "roll": 0.30,
                    "ruffle": 0.012, "leaf_color": "#3b5230", "spring_color": "#8aa653", "autumn_colors": [], "underside_color": "#8a9c6c",
                    "underside": 0.7, "translucency": 0.22, "gloss": 0.62, "veins": 5.0, "vein_slope": 0.9, "vein_width": 0.011,
                    "vein_color": "#b9c79a", "vein_contrast": 0.62, "stalk_color": "#7d7a4e", "stalk_width": 0.0014, "stem_color": "#6a6a44",
                    "color_variation": 0.9},
        "plain": {"leaf_type": "simple", "lobes": 0, "leaf_width": 0.70, "widest": 0.34, "base_point": 0.62, "tip_point": 1.25, "fullness": 2.0},
        "bark": {"preset": "generic", "shoot_color": [0.085, 0.085, 0.035], "shoot_radius": 0.0035, "skin_color": [0.20, 0.17, 0.13],
                 "skin_color2": [0.14, 0.115, 0.085], "lenticels": 0.1, "crust": "furrowed", "crust_start": 0.008, "crust_full": 0.035,
                 "crust_color": [0.22, 0.19, 0.15], "crust_color2": [0.15, 0.125, 0.095], "ridge_width": 0.02, "ridge_length": 0.16,
                 "furrow_depth": 0.006, "lichen": 0.25, "algae": 0.2},
    },
    "virginia_creeper": {
        "description": "Virginia creeper (Parthenocissus quinquefolia). Climbs walls and trunks by tendrils with pads; leaves of five leaflets turn scarlet in early autumn and fall.",
        "environments": ["city", "forest"],
        "form": "climber", "age": 9,
        "params": {"hold": "cling", "shoot_length": 1.5, "settle": 2.5, "max_height": 18, "spacing": 0.10, "branching": 0.55, "climb": 0.8,
                   "wander": 0.6, "shade_tolerance": 0.6, "leaders": 4, "loose": 0.06, "loose_length": 0.9, "stiff": 0.22, "tip_radius": 0.0016,
                   "girth": 0.05, "fuse": 0.15, "holdfast": "pads", "internode": 0.075, "evergreen": False, "spurs": 0.75, "spur_life": 14,
                   "spur_leaves": 2, "stalk": 1.05, "tilt": 0.5, "hang": 0.85, "disorder": 0.4, "size_variation": 0.25, "calendar": "creeper"},
        "foliage": {"leaf_type": "fan", "leaf_length": 0.098, "leaflets": 5, "leaflet_length": 1.0, "leaf_width": 0.46, "widest": 0.58,
                    "base_point": 1.05, "tip_point": 1.25, "teeth": 9, "tooth_depth": 0.03, "fold": 0.16, "curl": 0.45, "roll": 0.2, "ruffle": 0.02,
                    "leaf_color": "#4a6a36", "spring_color": "#8d9a45", "autumn_colors": ["#8a6a2c", "#c4401f", "#b3201c", "#94161c", "#6d1420"],
                    "underside_color": "#8fa07c", "underside": 0.32, "translucency": 0.42, "gloss": 0.4, "veins": 8.0, "vein_slope": 0.8,
                    "vein_contrast": 0.4, "stalk_color": "#9a5a45", "stalk_width": 0.0018, "stem_color": "#7a5a40", "color_variation": 0.65},
        "bark": {"preset": "generic", "shoot_color": [0.13, 0.075, 0.045], "shoot_radius": 0.003, "skin_color": [0.17, 0.125, 0.09],
                 "skin_color2": [0.12, 0.085, 0.06], "lenticels": 0.5, "lenticel_width": 0.003, "lenticel_height": 0.004,
                 "crust": "fibrous", "crust_start": 0.012, "crust_full": 0.05, "crust_color": [0.18, 0.14, 0.105], "crust_color2": [0.12, 0.09, 0.065],
                 "ridge_width": 0.015, "ridge_length": 0.25, "furrow_depth": 0.004, "lichen": 0.1, "algae": 0.1},
    },
    "wisteria": {
        "description": "Chinese wisteria (Wisteria sinensis). Winds round stems and branches and cannot climb a bare wall; hanging lilac flower clusters open in early May before the feathery leaves.",
        "environments": ["city", "forest"],
        "form": "climber", "age": 14,
        "params": {"hold": "twine", "grasp": 0.17, "pitch": 50, "hand": 1.0, "shoot_length": 2.2, "settle": 3, "max_height": 16, "spacing": 0.24, "thinnest": 0.008,
                   "branching": 0.45, "side_angle": 50, "side_vigor": 0.6, "climb": 1.0, "wander": 0.35, "shade_tolerance": 0.6, "leaders": 2,
                   "loose": 0.8, "loose_length": 1.1, "stiff": 0.45, "tip_radius": 0.0022, "girth": 0.35, "fuse": 0.0, "holdfast": "none",
                   "internode": 0.085, "evergreen": False, "spurs": 0.8, "spur_life": 18, "spur_leaves": 3, "stalk": 0.22, "tilt": 0.7, "stand": 0.6, "hang": 0.55,
                   "disorder": 0.5, "flowers": "racemes", "flowers_from": 6, "flowering": 0.75, "flower_length": 0.27, "calendar": "wisteria"},
        "foliage": {"leaf_type": "pinnate", "leaf_length": 0.24, "leaflets": 5, "leaflet_length": 0.30, "leaf_width": 0.36, "widest": 0.36,
                    "base_point": 0.6, "tip_point": 1.5, "fold": 0.14, "curl": 0.35, "roll": 0.25, "ruffle": 0.03, "droop": 0.45,
                    "leaf_color": "#587339", "spring_color": "#8f8f4a", "autumn_colors": ["#8c913c", "#bfa83a", "#cda838", "#a88a3a"],
                    "underside_color": "#8fa277", "underside": 0.5, "translucency": 0.45, "gloss": 0.35, "veins": 8.0, "stalk_color": "#8c9455",
                    "stalk_width": 0.0022, "stem_color": "#7a6a4a", "petal_color": "#b9a9de", "petal_base_color": "#e6e0f0"},
        "bark": {"preset": "generic", "shoot_color": [0.12, 0.10, 0.045], "shoot_radius": 0.004, "skin_color": [0.25, 0.235, 0.205],
                 "skin_color2": [0.19, 0.175, 0.15], "lenticels": 0.45, "lenticel_width": 0.004, "lenticel_height": 0.003, "stripes": 0.4,
                 "crust": "none", "lichen": 0.25, "algae": 0.15, "lumps": 0.5},
    },
}


def get(name: str) -> dict:
    if name not in SPECIES:
        raise ValueError(f"Unknown climber {name!r}. Known: {sorted(SPECIES)}")
    return SPECIES[name]
