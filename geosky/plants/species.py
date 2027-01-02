"""The species of the ``plants`` part. Each names its ``form``, which is how it is built, and the ``environments`` it lives in.

``pattern`` says how the plants of a scatter stand to each other (scatter.py). ``age`` is a good age to show the species at. ``params`` are parameters of its form (`geosky params plants`), tuned to the size,
growth and habit that floras and field studies give for the plant.

A species of your own goes in a JSON file with the same fields, and its path takes the place of the name in a spec. With
``"based_on"`` it starts from a species of this file, and then ``params`` only needs what differs:

    {"description": "A saguaro that lost its head to lightning.", "based_on": "saguaro", "age": 130, "params": {"arms": 14}}
"""

from __future__ import annotations

import json
import os

from ..environments import ENVIRONMENTS
from .forms import FORMS, load

SPECIES: dict[str, dict] = {
    "saguaro": {
        "description": "Saguaro (Carnegiea gigantea). A tall ribbed column that is a meter high at 30 years and grows arms after 60. White flowers at the tips in May, red split fruit in June and July.",
        "form": "ribbed", "environments": ["desert"], "age": 130,
        "params": {},
    },
    "organ_pipe": {
        "description": "Organ pipe cactus (Stenocereus thurberi). Many slender columns from one foot, curved out at the ground and then upright. Pale flowers in early summer, red fruit with the rains.",
        "form": "ribbed", "environments": ["desert"], "age": 90,
        "params": {"max_height": 5.2, "growth_rate": 0.105, "slow_start": 0.35, "girth": 0.165, "girth_height": 0.16, "foot_taper": 0.05, "top_taper": 0.10, "dome": 1.35, "waists": 0.05, "crook": 0.05,
                   "arms": 30, "arm_age": 9, "arm_every": 3.1, "arm_low": 0.0, "arm_high": 0.04, "arm_angle": 26, "arm_out": 1.05, "arm_spread": 0.60, "arm_girth": 1.0, "arm_vigor": 1.0,
                   "arm_reach": 0.98, "drooping": 0.0, "ribs": 16, "ribs_young": 11, "rib_height": 0.5, "rib_depth": 0.50, "rib_round": 1.9, "areole_spacing": 0.021, "areole_size": 0.004,
                   "radials": 8, "radial_length": 0.013, "centrals": 2, "central_length": 0.026, "spine_width": 0.0010, "spine_down": 0.35, "bristle_height": None, "spine_color": "#a8a199",
                   "spine_young": "#6e4230", "spine_old": "#a5a19a", "color": "#6c7e56", "color_young": "#829358", "wax": 0.22, "cork_age": 55, "cork_height": 0.7, "scars": 0,
                   "flowers": 0.05, "flower_height": 1.8, "flower_zone": 0.45, "flower_from": 0.36, "flower_until": 0.50, "flower_width": 0.062, "flower_color": "#efd9d6", "flower_tip": "#e2b9bd",
                   "fruit_length": 0.055, "fruit_color": "#9a4436", "fruit_days": 65},
    },
    "prickly_pear": {
        "description": "Engelmann's prickly pear (Opuntia engelmannii). A sprawling shrub of flat gray-green pads that stand on each other, with yellow flowers in April and May and purple fruit from July on.",
        "form": "pads", "environments": ["desert"], "age": 16,
        "params": {},
    },
    "golden_barrel": {
        "description": "Golden barrel (Echinocactus grusonii). A slow globe of sharp ribs under curved golden spines, with yellow flowers in the felt of its crown in early summer.",
        "form": "ribbed", "environments": ["desert", "city"], "age": 45,
        "params": {"max_height": 1.1, "growth_rate": 0.024, "slow_start": 0.04, "girth": 0.90, "girth_height": 0.26, "foot_taper": 0.12, "top_taper": 0.0,
                   "dome": 0.86, "crown_dip": 0.16, "waists": 0.02, "crook": 0.0, "arms": 0, "ribs": 36, "ribs_young": 15, "rib_height": 0.02, "rib_depth": 0.80,
                   "rib_round": 1.35, "tubercles": 0.03, "swelling": 0.06, "areole_spacing": 0.0145, "areole_size": 0.0055, "radials": 11, "radial_length": 0.036, "radial_spread": 66,
                   "centrals": 4, "central_length": 0.055, "central_spread": 34, "spine_width": 0.0018, "spine_down": 0.5, "spine_curve": 0.22, "bristle_height": None,
                   "spine_color": "#e6c768", "spine_young": "#efca50", "spine_old": "#c2ab7c", "color": "#5f7d49", "color_young": "#77954f", "wax": 0.12, "cork_age": 30, "cork_height": 0.22,
                   "scars": 0, "blemish": 0.25, "wool": 0.36, "wool_color": "#f0e2b4", "flowers": 0.30, "flower_height": 0.28, "flower_zone": 0.13, "flower_from": 0.34, "flower_until": 0.52, "flower_days": 3,
                   "flower_width": 0.048, "flower_color": "#e8c21d", "flower_tip": "#f0d23c", "fruit_length": 0.024, "fruit_color": "#a89a5c", "fruit_splits": False, "fruit_days": 70},
    },
    "century_plant": {
        "description": "Century plant (Agave americana). A blue-gray rosette of stiff gutter-shaped leaves with toothed edges and black end spines. It flowers once, on a mast of 6 m, and dies.",
        "form": "rosette", "environments": ["desert", "coast", "city"], "age": 14,
        "params": {},
    },
    "aloe": {
        "description": "Barbados aloe (Aloe vera). A clump of upright, fleshy gray-green leaves with small pale teeth, and yellow hanging flowers on a stalk in winter and early spring.",
        "form": "rosette", "environments": ["desert", "coast", "city"], "age": 7,
        "params": {"leaf_length": 0.56, "half_grown": 2.0, "leaves_per_year": 7, "leaves": 22, "spear": 2, "skirt": 2, "offsets": 6, "offset_age": 2.5, "leaf_width": 0.17, "widest": 0.0, "thickness": 0.40,
                   "channel": 0.62, "spread": 62, "inner": 10, "recurve": -14, "folded": 0.0, "unruly": 0.55, "core": 0.05, "tooth": 0.0028, "tooth_spacing": 0.013, "tip_spine": 0.004,
                   "horn_color": "#b98f6a", "color": "#7f9a68", "color_young": "#8daa72", "color_dead": "#a08057", "wax": 0.32, "prints": 0.0, "spots": 0.25, "flowering": "spike",
                   "flower_age": 3.5, "flower_from": 0.02, "flower_time": 0.27, "stalk_height": 0.86, "stalk_radius": 0.007, "flower_length": 0.029, "flower_count": 110,
                   "flower_color": "#ecc43e", "bud_color": "#bcae52"},
    },
    "ivy": {
        "description": "Common ivy (Hedera helix). Evergreen; climbs by rootlets straight up trunks and walls, with lobed leaves that become plain ones on the bushy flowering shoots of an old plant.",
        "form": "climber", "environments": ["forest", "city", "coast"], "age": 18,
        "params": {},
    },
    "virginia_creeper": {
        "description": "Virginia creeper (Parthenocissus quinquefolia). Climbs walls and trunks by tendrils with pads; its leaves of five leaflets turn scarlet in early autumn and fall.",
        "form": "climber", "environments": ["city", "forest"], "age": 9,
        "params": {"shoot_length": 1.5, "settle": 2.5, "max_height": 18, "spacing": 0.1, "branching": 0.55, "climb": 0.8, "wander": 0.6, "shade_tolerance": 0.6, "leaders": 4,
                   "thinnest": 0.05, "loose": 0.06, "loose_length": 0.9, "stiff": 0.22, "bush": 0.0, "tip_radius": 0.0016, "girth": 0.05, "fuse": 0.15,
                   "holdfast": "pads", "internode": 0.075, "evergreen": False, "spurs": 0.75, "spur_life": 14, "spur_leaves": 2, "stalk": 1.05, "tilt": 0.5,
                   "hang": 0.85, "disorder": 0.4, "size_variation": 0.25, "calendar": "creeper", "leaf_type": "fan", "leaf_length": 0.098, "leaf_width": 0.46, "widest": 0.58,
                   "base_point": 1.05, "tip_point": 1.25, "teeth": 9, "tooth_depth": 0.03, "fold": 0.16, "curl": 0.45, "roll": 0.2, "ruffle": 0.02, "stalk_width": 0.0018,
                   "leaf_color": "#4a6a36", "spring_color": "#7d8c42", "autumn_colors": ["#8a6a2c", "#c4401f", "#b3201c", "#94161c", "#6d1420"], "underside_color": "#8fa07c",
                   "underside": 0.32, "color_variation": 0.65, "translucency": 0.42, "gloss": 0.4, "veins": 8.0, "vein_slope": 0.8, "vein_width": 0.01, "vein_color": "#a9b27a",
                   "vein_contrast": 0.4, "stalk_color": "#9a5a45", "shoot_color": "#654d3c", "shoot_radius": 0.003, "skin_color": "#736355", "skin_color2": "#615245", "lenticels": 0.5,
                   "lenticel_width": 0.003, "lenticel_height": 0.004, "crust": "fibrous", "crust_start": 0.012, "crust_full": 0.05, "crust_color": "#76695b", "crust_color2": "#615548",
                   "ridge_width": 0.015, "ridge_length": 0.25, "furrow_depth": 0.004, "lichen": 0.1, "algae": 0.1},
    },
    "wisteria": {
        "description": "Chinese wisteria (Wisteria sinensis). Winds round stems and branches and cannot climb a bare wall; hanging lilac flower clusters open in early May before the feathery leaves.",
        "form": "climber", "environments": ["city", "forest"], "age": 14,
        "params": {"hold": "twine", "pitch": 50, "shoot_length": 2.2, "max_height": 16, "spacing": 0.24, "branching": 0.45, "side_angle": 50, "side_vigor": 0.6, "wander": 0.35,
                   "shade_tolerance": 0.6, "leaders": 2, "thinnest": 0.008, "loose": 0.8, "loose_length": 1.1, "stiff": 0.45, "bush": 0.0, "tip_radius": 0.0022,
                   "girth": 0.35, "fuse": 0.0, "holdfast": "none", "internode": 0.085, "evergreen": False, "spur_life": 18, "stalk": 0.22, "tilt": 0.7, "hang": 0.55,
                   "stand": 0.6, "disorder": 0.5, "flowers": "racemes", "flowers_from": 6, "flowering": 0.75, "flower_length": 0.27, "calendar": "wisteria", "leaf_type": "pinnate",
                   "leaf_length": 0.24, "leaf_width": 0.36, "widest": 0.36, "base_point": 0.6, "tip_point": 1.5, "leaflet_length": 0.3, "fold": 0.14, "roll": 0.25, "ruffle": 0.03,
                   "droop": 0.45, "stalk_width": 0.0022, "leaf_color": "#587339", "spring_color": "#8f8f4a", "autumn_colors": ["#8c913c", "#bfa83a", "#cda838", "#a88a3a"],
                   "underside_color": "#8fa277", "underside": 0.5, "translucency": 0.45, "gloss": 0.35, "veins": 8.0, "vein_slope": 0.8, "vein_width": 0.01, "vein_color": "#a9b27a",
                   "vein_contrast": 0.55, "stalk_color": "#8c9455", "shoot_color": "#61593c", "shoot_radius": 0.004, "skin_color": "#89857d", "skin_color2": "#79746c", "stripes": 0.4,
                   "lenticels": 0.45, "lenticel_width": 0.004, "lenticel_height": 0.003, "crust": "none", "lumps": 0.5, "algae": 0.15},
    },
    "wild_saguaro": {
        "description": "Saguaro (Carnegiea gigantea) as it stands in the wild, where no two are alike: from bare spears to candelabras, with arms from low and high on the stem, stubs, lazy and twisted ones and some that frost has bent down.",
        "form": "ribbed", "environments": ["desert"], "pattern": "random", "age": 130,
        "params": {"arm_variety": 1.0},
    },
    "tree_prickly_pear": {
        "description": "Indian fig (Opuntia ficus-indica), a prickly pear that becomes a small tree: an old one stands on a round, brown, woody trunk that was its first pads, under a crown of large gray-green ones. Nearly without long spines; yellow flowers in May, red fruit.",
        "form": "pads", "environments": ["desert", "coast", "city"], "pattern": "clumped", "age": 30,
        "params": {"height": 3.1, "reach": 1.9, "budding": 1.25, "vigor_years": 4.5, "trunks": 2, "trunk": 1.0, "trunk_girth": 0.26, "pad_length": 0.37, "pad_width": 0.56, "pad_thickness": 0.022, "widest": 0.60, "fan": 48, "twist": 62,
                   "upright": 0.42, "droop": 0.16, "buckle": 0.30, "areole_spacing": 0.042, "areole_size": 0.0022, "spines": 1, "spine_length": 0.012, "bare": 0.8, "cork_age": 6, "color": "#6f8560", "wax": 0.55, "blemish": 0.6},
    },
    "common_reed": {
        "description": "Common reed (Phragmites australis). Dense stands of leafy stems to 3 m in and beside still water, with brown plumes from August that turn to silver; straw-colored and broken in winter.",
        "form": "reeds", "environments": ["wetland", "meadow", "forest", "coast"], "pattern": "clumped", "age": 8,
        "params": {},
    },
    "bulrush": {
        "description": "Bulrush or broadleaf cattail (Typha latifolia). Gray-green strap leaves that stand in fans from the mud, and stems with a brown velvet cylinder from July that bursts into white down in late winter.",
        "form": "reeds", "environments": ["wetland", "meadow", "forest", "city"], "pattern": "clumped", "age": 7,
        "params": {"spread": 1.3, "creep": 0.22, "grown": 3.0, "density": 26, "clumps": 0.65, "shallowest": -0.10, "deepest": 0.75, "cover": 0.45, "patch": 3.0, "height": 1.95, "height_spread": 0.14, "follow": 0.5,
                   "stem_radius": 0.0125, "slant": 4, "bow": 4, "habit": "foot", "leaves": 9, "leaf_from": 0.02, "leaf_until": 0.09, "leaf_length": 1.85, "leaf_width": 0.017, "leaf_angle": 8, "arch": 38,
                   "arch_late": 3.6, "fold": 0.10, "twist": 210, "one_sided": 0.15, "taper": 0.78, "head": "spike", "heading": 0.34, "head_length": 0.30, "head_width": 0.027, "head_from": 0.41,
                   "head_ripe": 0.62, "head_color": "#54341f", "head_old": "#cfc2a6", "sprout_from": 0.24, "sprout_until": 0.34, "stretch": 0.24, "wither_from": 0.68, "wither_until": 0.88,
                   "leaf_fall": 0.15, "breaking": 0.62, "falls_from": 1.20, "falls_until": 1.62, "color": "#5b7556", "color_young": "#6f8f50", "color_turning": "#a19455", "color_dry": "#ae9468", "gloss": 0.35},
    },
    "white_water_lily": {
        "description": "White water lily (Nymphaea alba). Round leaves of a hand's length that lie on the surface over half a meter to two of water, from May to October, and white flowers with yellow hearts from June to September.",
        "form": "lily", "environments": ["wetland", "forest", "meadow", "city"], "pattern": "clumped", "age": 7,
        "params": {},
    },
    "male_fern": {
        "description": "Male fern (Dryopteris filix-mas). A funnel of arching fronds a meter long around a scaly crown, in the shade of woods. They unroll in April and May, and brown and sink in winter.",
        "form": "fern", "environments": ["forest", "mountain", "city"], "pattern": "clumped", "age": 12,
        "params": {},
    },
    "bracken": {
        "description": "Bracken (Pteridium aquilinum). Single fronds on tall stalks from a root that creeps far, each spread like a roof of many feathers; yellow and rust brown from September, and a flat brown mat in winter.",
        "form": "fern", "environments": ["forest", "mountain", "meadow"], "pattern": "clumped", "age": 10,
        "params": {"habit": "creeping", "spread": 1.6, "creep": 0.35, "density": 9.0, "grown": 4.0, "length": 1.45, "length_spread": 0.28, "stalk": 0.44, "stalk_radius": 0.0048, "rise": 86, "arch": 62, "arch_from": 0.34,
                   "division": 2, "pairs": 13, "pinna_length": 0.34, "pinna_angle": 72, "widest": 0.0, "droop": 24, "lobes": 13, "lobe_shape": 0.34, "unroll_from": 0.33, "unroll_until": 0.45, "unroll_time": 0.13,
                   "turn_from": 0.69, "turn_until": 0.80, "dry_from": 0.74, "dry_until": 0.86, "fall_from": 0.86, "fall_until": 1.02, "gone_from": 1.35, "gone_until": 1.72,
                   "color": "#52702f", "color_young": "#7f9a4c", "color_turning": "#a68d47", "color_dry": "#7f583b", "color_stalk": "#6f7a3c"},
    },
    "creosote_bush": {
        "description": "Creosote bush (Larrea tridentata). An open fan of gray stems with small, shining olive leaves at their ends; yellow flowers in spring and white woolly fruit after them. It covers the hot plains, evenly spaced.",
        "form": "shrub", "environments": ["desert"], "pattern": "even", "age": 40,
        "params": {},
    },
    "big_sagebrush": {
        "description": "Big sagebrush (Artemisia tridentata). A lumpy gray-green cushion on twisted trunks with shredding bark; spires of tiny flowers in September that stay as straw.",
        "form": "shrub", "environments": ["desert", "mountain"], "pattern": "even", "age": 30,
        "params": {"height": 1.15, "width": 1.5, "belly": 0.36, "lumps": 0.34, "grown": 20, "stems": 6, "stem_every": 2.0, "base": 0.05, "rise": 52, "rise_spread": 26, "upturn": 26, "crook": 0.42, "forks": 10, "twigs": 10,
                   "bare": 0.24, "fork_angle": 44, "branch_length": 0.46, "stem_radius": 0.026, "dead": 0.16, "sprigs": 9, "sprig_length": 0.060, "outline": "wedge", "leaves": 15, "leaf_length": 0.021, "leaf_width": 0.0075,
                   "leaf_angle": 44, "drought": 0.30, "dry_month": 0.62, "flower": "plume", "flowers": 0.15, "flower_size": 0.27, "flower_from": 0.58, "flower_until": 0.84, "fruit": 0.75, "fruit_until": 1.35,
                   "color": "#7d876f", "color_young": "#8b9478", "color_dry": "#8a7b5c", "color_bark": "#6f655a", "color_twig": "#8a8270", "color_flower": "#a59a4c", "color_fruit": "#9c8a68", "translucency": 0.5, "gloss": 0.05},
    },
    "brittlebush": {
        "description": "Brittlebush (Encelia farinosa). A low, even dome of silver leaves that is covered with yellow daisies on bare stalks from February to May; in the dry summer it drops most leaves.",
        "form": "shrub", "environments": ["desert"], "pattern": "even", "age": 8,
        "params": {"height": 0.72, "width": 1.15, "belly": 0.06, "lumps": 0.10, "grown": 5, "stems": 12, "stem_every": 0.25, "base": 0.04, "rise": 42, "rise_spread": 36, "upturn": 22, "crook": 0.20, "forks": 8, "twigs": 6,
                   "bare": 0.30, "fork_angle": 34, "branch_length": 0.50, "stem_radius": 0.008, "dead": 0.05, "sprigs": 5, "sprig_length": 0.070, "outline": "oval", "leaves": 9, "leaf_length": 0.052, "leaf_width": 0.027,
                   "leaf_angle": 56, "drought": 0.70, "dry_month": 0.58, "flower": "daisy", "flowers": 0.60, "flower_size": 0.034, "stalk": 0.25, "flower_from": 0.08, "flower_until": 0.42, "fruit": 0.6, "fruit_until": 0.80,
                   "color": "#89927c", "color_young": "#9aa38c", "color_dry": "#8f8260", "color_bark": "#9a8d76", "color_twig": "#a8a085", "color_flower": "#e0b21e", "color_fruit": "#a08f6c", "translucency": 0.5, "gloss": 0.05},
    },
    "ocotillo": {
        "description": "Ocotillo (Fouquieria splendens). A sheaf of thorny gray wands 3 to 5 m long that never branch; green with small leaves for some weeks after rain, with red torches of flowers at the tips in spring.",
        "form": "wands", "environments": ["desert"], "pattern": "random", "age": 45,
        "params": {},
    },
}

FIELDS = ("description", "form", "environments", "pattern", "age", "params", "based_on")


def title(name) -> str:
    """A species' own name, or the name of its file without folder and ending."""
    name = str(name)
    return os.path.splitext(os.path.basename(name))[0] if name.lower().endswith(".json") else name


def find(name) -> dict:
    """The entry of a species, or of a species file, checked and complete."""
    if not str(name).lower().endswith(".json"):
        if name not in SPECIES:
            raise ValueError(f"Unknown plant {name!r}. Known: {', '.join(sorted(SPECIES))}, or the path of a JSON file of your own")
        return SPECIES[name]
    try:
        with open(name, encoding="utf-8") as f:
            own = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Plant file {name}: {exc}") from None
    if not isinstance(own, dict) or set(own) - set(FIELDS):
        raise ValueError(f"Plant file {name}: must hold one JSON object with fields from {', '.join(FIELDS)}")
    base = own.pop("based_on", None)
    if base is not None and base not in SPECIES:
        raise ValueError(f"Plant file {name}: based_on {base!r} is not a species. Known: {', '.join(sorted(SPECIES))}")
    start = SPECIES[base] if base else {"description": title(name), "environments": [], "age": 20, "params": {}}
    merged = {**start, **own, "params": {**start["params"], **own.get("params", {})}}
    if merged.get("form") not in FORMS:
        raise ValueError(f"Plant file {name}: needs based_on or a form ({', '.join(FORMS)})")
    return merged


def resolve(entry: dict) -> dict:
    """What a plant entry of a spec comes to: its form's module, its filled-in parameters, its age and notes on what was clamped."""
    kind = find(entry.get("species", "saguaro"))
    module, params = load(kind["form"])
    p = params.from_dict({**kind["params"], **(entry.get("params") or {})})
    age = entry.get("age")
    return {"module": module, "form": kind["form"], "params": p, "age": float(kind["age"] if age is None else age), "notes": p.notes}
