"""Species presets: growth parameters plus the bark and foliage that go with them.

Each names the ``environments`` it is at home in (geosky/environments.py); for a tree that man plants in streets and parks that is the city.

Each preset is a starting point, not a botanical model: the numbers were tuned by eye so that
the tree takes the habit of its species when grown in the open. ``age`` is a good age to show
the species at.

A species of your own goes in a JSON file with the same fields, and its path takes the place of the
name in a spec (``"species": "my_trees/old_pear.json"``):

    {"description": "Old pear by the barn. Upright, dense, a little one-sided.",
     "based_on": "rowan",
     "age": 40,
     "params": {"shoot_length": 0.4, "max_height": 13, "branch_angle": 35},
     "bark": "elm", "foliage": "cherry"}

Every field is optional. ``based_on`` names a preset from this file to start from; ``params`` and
``mesh`` then only need what differs.
"""

from __future__ import annotations

import json
import os
from dataclasses import fields

BROADLEAF = {"side_vigor": 0.6, "side_vigor_mature": 1.0, "maturity_age": 20}

SPECIES: dict[str, dict] = {
    "generic": {
        "description": "A plain broadleaf tree with a short trunk and a rounded crown.",
        "environments": ["forest", "meadow", "city"],
        "age": 25,
        "params": {"full_grown": 30, **BROADLEAF, "reach": 4.5},
        "bark": "generic", "foliage": "generic",
    },

    # temperate broadleaf trees, and ginkgo, which is no broadleaf by descent but lives and looks like one
    "english_oak": {
        "description": "English oak (Quercus robur). Stout trunk, heavy crooked limbs and a broad, domed crown that ends up wider than tall.",
        "environments": ["forest", "meadow"],
        "age": 45,
        "params": {"full_grown": 45, "calendar": "temperate_oak", "shoot_length": 0.5, "max_height": 24, "reach": 6.5, "side_vigor": 0.7, "side_vigor_mature": 1.08,
                   "maturity_age": 25, "branch_angle": 62, "branch_angle_variation": 14, "crook": 0.32, "acrotony": 0.7,
                   "tip_abortion": 0.08, "shed_threshold": 0.14, "clear_trunk": 2.2, "sag": 0.4, "pipe_exponent": 2.3,
                   "upward": 0.3, "girth_gain": 0.09, "irregularity": 0.4, "ground_clearance": 1.8},
        "mesh": {"flare": 1.8, "flare_height": 0.7, "flare_lobes": 6},
        "bark": "oak", "foliage": "oak",
    },
    "beech": {
        "description": "European beech (Fagus sylvatica). Smooth gray trunk, branches that sweep up and out in flat layered sprays, dense shade.",
        "environments": ["forest"],
        "age": 45,
        "params": {"full_grown": 45, "phyllotaxis": "distichous", "lateral_planar": 0.7, "shoot_length": 0.55, "max_height": 32, "reach": 6.5,
                   "side_vigor": 0.75, "side_vigor_mature": 1.05, "maturity_age": 25, "branch_angle": 48, "crook": 0.08,
                   "shed_threshold": 0.08, "shade_cast": 0.4, "break_threshold": 0.2, "upward": 0.5, "node_spacing": 0.13,
                   "tip_radius": 0.0022, "clear_trunk": 2.5, "budbreak": 0.4, "irregularity": 0.22, "ground_clearance": 1.2},
        "mesh": {"flare": 1.7, "flare_height": 0.6, "flare_lobes": 5, "flare_lobe_depth": 0.25},
        "bark": "beech", "foliage": "beech",
    },
    "hornbeam": {
        "description": "Hornbeam (Carpinus betulus). A fluted gray trunk and many fine ascending branches in a dense egg-shaped crown.",
        "environments": ["forest", "city"],
        "age": 35,
        "params": {"full_grown": 40, "phyllotaxis": "distichous", "shoot_length": 0.45, "max_height": 20, "reach": 4.5, "side_vigor": 0.7,
                   "side_vigor_mature": 0.95, "maturity_age": 25, "branch_angle": 38, "upward": 0.8, "shed_threshold": 0.08,
                   "node_spacing": 0.09, "tip_radius": 0.0018, "lateral_planar": 0.4, "clear_trunk": 1.6, "crook": 0.12},
        "mesh": {"flare": 1.6, "flare_lobes": 7, "flare_lobe_depth": 0.3, "flare_height": 1.2},
        "bark": "hornbeam", "foliage": "hornbeam",
    },
    "silver_birch": {
        "description": "Silver birch (Betula pendula). Slender white trunk, a light open crown and thin hanging twigs.",
        "environments": ["forest", "meadow", "city"],
        "age": 25,
        "params": {"full_grown": 28, "ring_width": 0.0016, "clear_bole": 0.1, "calendar": "temperate_free", "shoot_length": 0.65, "max_height": 22, "reach": 3.0, "side_vigor": 0.5, "side_vigor_mature": 0.72,
                   "twig_vigor": 0.72, "maturity_age": 30, "branch_angle": 40, "node_spacing": 0.1, "tip_radius": 0.0018,
                   "shed_threshold": 0.3, "shade_cast": 0.2, "sag": 0.8, "leaf_load": 0.05, "stiffness": 7.0,
                   "pipe_exponent": 2.6, "upward": 0.5, "crook": 0.12, "clear_trunk": 2.0, "break_threshold": 0.35, "weeping": 0.9, "weeping_order": 3, "irregularity": 0.3, "ground_clearance": 1.2},
        "mesh": {"flare": 1.3, "flare_height": 0.3, "flare_lobes": 3},
        "bark": "birch", "foliage": "birch",
    },
    "black_alder": {
        "description": "Black alder (Alnus glutinosa). A straight trunk to the top with short level branches: a narrow cone for a broadleaf tree.",
        "environments": ["wetland", "forest"],
        "age": 30,
        "params": {"full_grown": 35, "clear_bole": 0.08, "calendar": "temperate_free", "shoot_length": 0.7, "max_height": 24, "reach": 3.5, "side_vigor": 0.42, "side_vigor_mature": 0.6,
                   "twig_vigor": 0.8, "maturity_age": 40, "branch_angle": 62, "horizontal": 0.4, "shed_threshold": 0.25,
                   "clear_trunk": 2.0, "node_spacing": 0.13},
        "bark": "alder", "foliage": "alder",
    },
    "white_poplar": {
        "description": "White poplar (Populus alba). Fast, tall and rather open, with a leaning trunk and an uneven rounded crown.",
        "environments": ["forest", "city"],
        "age": 30,
        "params": {"full_grown": 35, "clear_bole": 0.1, "calendar": "temperate_free", "shoot_length": 0.8, "max_height": 26, "reach": 5.0, "side_vigor": 0.75, "side_vigor_mature": 1.0,
                   "maturity_age": 20, "branch_angle": 50, "crook": 0.2, "shed_threshold": 0.25, "node_spacing": 0.15,
                   "clear_trunk": 2.5},
        "bark": "poplar", "foliage": "poplar",
    },
    "lombardy_poplar": {
        "description": "Lombardy poplar (Populus nigra 'Italica'). A tall narrow column: every branch turns straight up beside the trunk.",
        "environments": ["meadow", "city"],
        "age": 30,
        "params": {"full_grown": 35, "calendar": "temperate_free", "shoot_length": 0.9, "max_height": 32, "reach": 8.0, "side_vigor": 0.7, "branch_angle": 30,
                   "branch_angle_variation": 5, "upward": 1.6, "clear_trunk": 0.4, "shed_threshold": 0.2,
                   "node_spacing": 0.15, "crook": 0.06, "sag": 0.2, "phototropism": 0.3, "irregularity": 0.15, "ground_clearance": 0.3},
        "bark": "poplar", "foliage": {"preset": "poplar", "short_shoots": 0.0},
    },
    "weeping_willow": {
        "description": "Weeping willow (Salix x sepulcralis). An upright trunk with arching limbs and long curtains of shoots that hang to the ground.",
        "environments": ["city", "meadow"],
        "age": 25,
        "params": {"full_grown": 30, "calendar": "temperate_free", "shoot_length": 0.95, "max_height": 12, "reach": 8.0, "side_vigor": 1.05, "branch_angle": 60,
                   "upward": 0.5, "sag": 0.35, "leaf_load": 0.05, "stiffness": 7.0, "tip_radius": 0.0018,
                   "node_spacing": 0.2, "shed_threshold": 0.08, "crook": 0.1, "clear_trunk": 2.2, "pipe_exponent": 2.0,
                   "budbreak": 0.35, "leader_upward": 2.0, "weeping": 2.0, "weeping_order": 3, "break_threshold": 0.15, "trunk_sag": 0.1, "ground_clearance": 0.5, "irregularity": 0.3, "tip_abortion": 0.0},
        "mesh": {"flare": 1.7, "flare_height": 0.6},
        "bark": "willow", "foliage": "willow",
    },
    "plane": {
        "description": "London plane (Platanus x hispanica). A big street tree with a tall trunk, heavy spreading limbs and flaking patchwork bark.",
        "environments": ["city"],
        "age": 45,
        "params": {"full_grown": 50, "clear_bole": 0.1, "shoot_length": 0.7, "max_height": 32, "reach": 7.5, "side_vigor": 0.7, "side_vigor_mature": 1.0,
                   "maturity_age": 30, "branch_angle": 55, "crook": 0.22, "clear_trunk": 3.5, "node_spacing": 0.15,
                   "shed_threshold": 0.16, "sag": 0.6, "irregularity": 0.35, "ground_clearance": 2.2},
        "mesh": {"flare": 1.6, "flare_height": 0.6},
        "bark": "plane", "foliage": {"preset": "plane", "short_shoots": 0.0},
    },
    "linden": {
        "description": "Common linden, or lime (Tilia x europaea). A tall, dense, regular dome whose lower branches arch down.",
        "environments": ["city", "forest"],
        "age": 40,
        "params": {"full_grown": 45, "phyllotaxis": "distichous", "shoot_length": 0.55, "max_height": 30, "reach": 5.5, "side_vigor": 0.65,
                   "side_vigor_mature": 0.95, "maturity_age": 30, "branch_angle": 50, "shed_threshold": 0.1,
                   "lateral_planar": 0.4, "sag": 0.9, "shade_cast": 0.4, "node_spacing": 0.11, "clear_trunk": 2.5, "ground_clearance": 1.4},
        "bark": "linden", "foliage": "linden",
    },
    "field_elm": {
        "description": "Field elm (Ulmus minor). A tall, narrow crown carried high on a straight trunk, with fine zigzag twigs.",
        "environments": ["forest", "meadow", "city"],
        "age": 40,
        "params": {"full_grown": 45, "clear_bole": 0.1, "phyllotaxis": "distichous", "shoot_length": 0.6, "max_height": 30, "reach": 4.5, "side_vigor": 0.55,
                   "side_vigor_mature": 0.85, "maturity_age": 35, "branch_angle": 38, "upward": 0.7, "lateral_planar": 0.5,
                   "node_spacing": 0.1, "tip_radius": 0.002, "clear_trunk": 3.5, "crook": 0.18},
        "bark": "elm", "foliage": "elm",
    },
    "wych_elm": {
        "description": "Wych elm (Ulmus glabra). Broader than the field elm: a short trunk dividing into long arching limbs.",
        "environments": ["forest", "mountain"],
        "age": 40,
        "params": {"full_grown": 45, "phyllotaxis": "distichous", "shoot_length": 0.6, "max_height": 28, "reach": 6.0, "side_vigor": 0.8,
                   "side_vigor_mature": 1.05, "maturity_age": 25, "branch_angle": 50, "upward": 0.5, "lateral_planar": 0.5,
                   "node_spacing": 0.14, "tip_radius": 0.0022, "sag": 0.5, "clear_trunk": 2.5},
        "bark": "elm", "foliage": "elm",
    },
    "ash": {
        "description": "Common ash (Fraxinus excelsior). A tall open crown of few, thick, paired twigs that curve up at the ends.",
        "environments": ["forest", "meadow"],
        "age": 40,
        "params": {"full_grown": 45, "clear_bole": 0.08, "phyllotaxis": "opposite", "shoot_length": 0.7, "max_height": 30, "reach": 6.0, "side_vigor": 0.7,
                   "side_vigor_mature": 1.0, "maturity_age": 25, "branch_angle": 45, "tip_radius": 0.004,
                   "node_spacing": 0.18, "budbreak": 0.35, "upward": 0.9, "sag": 0.9, "shed_threshold": 0.25,
                   "clear_trunk": 3.0, "shade_cast": 0.35, "pipe_exponent": 2.6},
        "bark": "ash", "foliage": {"preset": "ash", "short_shoots": 0.0},
    },
    "norway_maple": {
        "description": "Norway maple (Acer platanoides). Paired branches and a dense, even, rounded crown on a short trunk.",
        "environments": ["forest", "city"],
        "age": 35,
        "params": {"full_grown": 40, "clear_bole": 0.06, "phyllotaxis": "opposite", "shoot_length": 0.55, "max_height": 24, "reach": 5.5, "side_vigor": 0.75,
                   "side_vigor_mature": 1.05, "maturity_age": 20, "branch_angle": 50, "shade_cast": 0.4,
                   "shed_threshold": 0.12, "node_spacing": 0.14, "budbreak": 0.4, "clear_trunk": 2.2},
        "bark": "maple", "foliage": {"preset": "maple", "short_shoots": 0.0},
    },
    "japanese_maple": {
        "description": "Japanese maple (Acer palmatum). A small garden tree with a low forking trunk and fine twigs in level layers.",
        "environments": ["city", "forest"],
        "age": 25,
        "params": {"full_grown": 30, "phyllotaxis": "opposite", "shoot_length": 0.3, "max_height": 7, "reach": 2.8, "side_vigor": 1.0,
                   "side_vigor_mature": 1.1, "branch_angle": 55, "horizontal": 0.7, "node_spacing": 0.07,
                   "tip_radius": 0.0014, "clear_trunk": 0.6, "crook": 0.25, "lateral_planar": 0.5, "budbreak": 0.4,
                   "shed_threshold": 0.12, "light_cell": 0.2, "upward": 0.2, "ground_clearance": 0.4},
        "mesh": {"flare": 1.4, "flare_height": 0.2},
        "bark": "maple", "foliage": {"preset": "japanese_maple", "short_shoots": 0.0},
    },
    "horse_chestnut": {
        "description": "Horse chestnut (Aesculus hippocastanum). Thick paired twigs, a tall domed crown, lower branches that droop and turn up at the ends.",
        "environments": ["city"],
        "age": 45,
        "params": {"full_grown": 50, "phyllotaxis": "opposite", "shoot_length": 0.5, "max_height": 26, "reach": 6.0, "side_vigor": 0.8,
                   "side_vigor_mature": 1.05, "maturity_age": 25, "tip_radius": 0.005, "node_spacing": 0.18,
                   "budbreak": 0.4, "branch_angle": 55, "sag": 1.1, "upward": 0.9, "leaf_load": 0.12,
                   "shade_cast": 0.5, "clear_trunk": 2.5, "pipe_exponent": 2.65, "ground_clearance": 1.6},
        "mesh": {"flare": 1.7, "flare_height": 0.6},
        "bark": "chestnut", "foliage": {"preset": "chestnut", "short_shoots": 0.0},
    },
    "japanese_cherry": {
        "description": "Japanese flowering cherry (Prunus serrulata). A vase of stiffly ascending limbs on a short trunk, pink in spring.",
        "environments": ["city"],
        "age": 25,
        "params": {"full_grown": 28, "shoot_length": 0.5, "max_height": 10, "reach": 4.0, "side_vigor": 1.0, "side_vigor_mature": 1.1,
                   "branch_angle": 40, "upward": 0.5, "clear_trunk": 1.8, "tip_radius": 0.0035, "node_spacing": 0.14,
                   "budbreak": 0.4, "crook": 0.12, "light_cell": 0.25},
        "bark": "cherry", "foliage": "cherry",
    },
    "rowan": {
        "description": "Rowan, or mountain ash (Sorbus aucuparia). A small, slender, open tree with ascending branches and red berries in autumn.",
        "environments": ["mountain", "forest"],
        "age": 25,
        "params": {"full_grown": 27, "ring_width": 0.0014, "shoot_length": 0.45, "max_height": 12, "reach": 2.6, "side_vigor": 0.7, "side_vigor_mature": 0.95,
                   "branch_angle": 40, "tip_radius": 0.0035, "node_spacing": 0.14, "budbreak": 0.4,
                   "shed_threshold": 0.22, "clear_trunk": 1.6, "light_cell": 0.25},
        "bark": "cherry", "foliage": "rowan",
    },
    "magnolia": {
        "description": "Saucer magnolia (Magnolia x soulangeana). A small tree, often with several stems, with thick sparse twigs and large flowers in spring.",
        "environments": ["city"],
        "age": 25,
        "params": {"full_grown": 30, "shoot_length": 0.35, "max_height": 8, "reach": 3.0, "side_vigor": 1.0, "side_vigor_mature": 1.1,
                   "clear_trunk": 0.6, "branch_angle": 50, "upward": 0.8, "crook": 0.2, "tip_radius": 0.004,
                   "budbreak": 0.4, "node_spacing": 0.12, "light_cell": 0.2, "ground_clearance": 0.4},
        "mesh": {"flare": 1.4, "flare_height": 0.25},
        "bark": "beech", "foliage": "magnolia",
    },
    "ginkgo": {
        "description": "Ginkgo (Ginkgo biloba). A few long, straight limbs that rise steeply from the trunk, with short stubby side shoots: an open, uneven, upright crown, clear yellow in autumn.",
        "environments": ["city"],
        "age": 40,
        "params": {"full_grown": 50, "shoot_length": 0.55, "max_height": 28, "reach": 6.0, "side_vigor": 0.72, "side_vigor_mature": 0.9, "maturity_age": 40,
                   "twig_vigor": 0.66, "branch_angle": 48, "upward": 0.35, "budbreak": 0.24, "acrotony": 0.8, "crook": 0.08,
                   "shed_threshold": 0.18, "tip_radius": 0.004, "node_spacing": 0.12, "clear_trunk": 2.0, "irregularity": 0.5,
                   "ground_clearance": 1.6, "sag": 0.2, "pipe_exponent": 2.1, "girth_gain": 0.09, "calendar": "temperate"},
        "bark": "elm", "foliage": "poplar",
    },

    # conifers
    "scots_pine": {
        "description": "Scots pine (Pinus sylvestris). Conical when young; with age the lower branches go and a flat, irregular crown sits on a bare orange trunk.",
        "environments": ["forest", "mountain"],
        "age": 45,
        "params": {"full_grown": 50, "ring_width": 0.0015, "clear_bole": 0.34, "broken_crown": 1.5, "phyllotaxis": "whorled", "whorl_count": 5, "whorl_count_lateral": 4, "acrotony": 1.0,
                   "shoot_length": 0.5, "max_height": 26, "reach": 4.5, "side_vigor": 0.5, "side_vigor_mature": 0.85,
                   "twig_vigor": 0.85, "maturity_age": 40, "branch_angle": 70, "leaf_years": 3, "shed_threshold": 0.12,
                   "upward": 0.6, "tip_radius": 0.004, "node_spacing": 0.16, "crook": 0.3, "clear_trunk": 3.0,
                   "shade_cast": 0.3, "shed_patience": 1, "horizontal": 0.5, "irregularity": 0.4},
        "bark": "pine", "foliage": "pine",
    },
    "stone_pine": {
        "description": "Stone pine, or umbrella pine (Pinus pinea). A tall bare trunk that opens into rising limbs like the ribs of an umbrella, under a wide dense dome.",
        "environments": ["coast", "city"],
        "age": 60,
        "params": {"full_grown": 60, "ring_width": 0.0018, "clear_bole": 0.45, "calendar": "mediterranean", "phyllotaxis": "whorled", "whorl_count": 5, "whorl_count_lateral": 4, "acrotony": 1.0,
                   "shoot_length": 0.42, "max_height": 15.5, "reach": 7.0, "side_vigor": 0.75, "side_vigor_mature": 1.05,
                   "maturity_age": 25, "twig_vigor": 0.95, "branch_angle": 52, "leaf_years": 3, "shed_threshold": 0.24,
                   "shed_patience": 1, "upward": 0.6, "tip_radius": 0.004, "node_spacing": 0.17, "crook": 0.12, "clear_trunk": 7.0,
                   "shade_cast": 0.35, "irregularity": 0.1, "ground_clearance": 4.6, "pipe_exponent": 2.25, "sag": 0.3},
        "bark": "pine", "foliage": "pine",
    },
    "norway_spruce": {
        "description": "Norway spruce (Picea abies). A regular spire with whorled branches that sweep down and lift at the tips, green to the ground.",
        "environments": ["forest", "mountain"],
        "age": 35,
        "params": {"full_grown": 50, "ring_width": 0.0016, "phyllotaxis": "whorled", "whorl_count": 7, "whorl_count_lateral": 2, "interwhorl": 1.0,
                   "acrotony": 1.0, "shoot_length": 0.6, "max_height": 40, "reach": 4.5, "side_vigor": 0.42,
                   "twig_vigor": 0.75, "branch_angle": 75, "horizontal": 1.0, "upward": 0.0, "leaf_years": 6,
                   "shed_threshold": 0.05, "clear_trunk": 0.5, "sag": 1.0, "lateral_planar": 0.8, "node_spacing": 0.10,
                   "irregularity": 0.12, "ground_clearance": 0.15},
        "bark": "spruce", "foliage": "spruce",
    },
    "silver_fir": {
        "description": "Silver fir (Abies alba). Like a spruce but stiffer and more regular, with level tiers of flat branches.",
        "environments": ["forest", "mountain"],
        "age": 35,
        "params": {"full_grown": 50, "ring_width": 0.0018, "phyllotaxis": "whorled", "whorl_count": 5, "whorl_count_lateral": 2, "interwhorl": 0.6,
                   "acrotony": 1.0, "shoot_length": 0.55, "max_height": 40, "reach": 3.8, "side_vigor": 0.4,
                   "twig_vigor": 0.8, "branch_angle": 85, "horizontal": 2.0, "upward": 0.0, "leaf_years": 6,
                   "shed_threshold": 0.07, "clear_trunk": 0.6, "sag": 0.3, "lateral_planar": 1.0, "node_spacing": 0.12,
                   "irregularity": 0.1, "ground_clearance": 0.3},
        "bark": "spruce", "foliage": "fir",
    },
    "larch": {
        "description": "European larch (Larix decidua). A deciduous conifer: a light, open cone with drooping branchlets, gold in autumn.",
        "environments": ["mountain", "forest"],
        "age": 35,
        "params": {"full_grown": 50, "ring_width": 0.0016, "clear_bole": 0.15, "calendar": "larch", "phyllotaxis": "whorled", "whorl_count": 5, "whorl_count_lateral": 3, "interwhorl": 0.5,
                   "acrotony": 0.8, "shoot_length": 0.7, "max_height": 35, "reach": 4.0, "side_vigor": 0.38,
                   "twig_vigor": 0.8, "branch_angle": 70, "sag": 1.8, "upward": 0.5, "shed_threshold": 0.1,
                   "clear_trunk": 1.5, "tip_radius": 0.002, "node_spacing": 0.14, "irregularity": 0.2, "ground_clearance": 0.6},
        "bark": "larch", "foliage": "larch",
    },
    "cedar_of_lebanon": {
        "description": "Cedar of Lebanon (Cedrus libani). A stout trunk carrying wide, level plates of foliage with air between them; the top flattens and forks with age.",
        "environments": ["mountain", "city"],
        "age": 60,
        "params": {"full_grown": 60, "calendar": "conifer", "phyllotaxis": "whorled", "whorl_count": 3, "whorl_count_lateral": 3, "interwhorl": 0.15,
                   "acrotony": 1.0, "shoot_length": 0.48, "max_height": 28, "reach": 7.0, "side_vigor": 0.5, "side_vigor_mature": 0.75,
                   "maturity_age": 50, "twig_vigor": 0.82, "branch_angle": 65, "horizontal": 2.5, "upward": 0.3, "lateral_planar": 1.0,
                   "leaf_years": 4, "shed_threshold": 0.14, "node_spacing": 0.2, "crook": 0.12, "clear_trunk": 1.8, "shade_cast": 0.4,
                   "irregularity": 0.4, "ground_clearance": 1.5, "pipe_exponent": 2.25, "tip_abortion": 0.0},
        "mesh": {"flare": 1.6, "flare_height": 0.8},
        "bark": "larch", "foliage": {"preset": "larch", "evergreen": True},
    },
    "coast_redwood": {
        "description": "Coast redwood (Sequoia sempervirens). A very tall straight trunk, thick and flared at the foot, with branches that stay short for its height and dip a little.",
        "environments": ["forest", "coast"],
        "age": 60,
        "params": {"full_grown": 80, "character": 0.5, "clear_bole": 0.3, "calendar": "conifer", "phyllotaxis": "whorled", "whorl_count": 4, "whorl_count_lateral": 2, "interwhorl": 0.8,
                   "shoot_length": 0.95, "max_height": 75, "reach": 2.6, "side_vigor": 0.34, "twig_vigor": 0.78, "branch_angle": 80,
                   "horizontal": 0.8, "upward": 0.0, "leaf_years": 4, "shed_threshold": 0.14, "clear_trunk": 5.0, "sag": 4.0,
                   "reaction_wood": 0.4, "lateral_planar": 0.8, "node_spacing": 0.16, "irregularity": 0.4, "ground_clearance": 1.5,
                   "pipe_exponent": 2.0, "girth_gain": 0.08, "epicormic": 0.8, "crook": 0.06,
                   "tip_abortion": 0.0, "leader_upward": 4.0},
        "mesh": {"flare": 1.8, "flare_height": 1.4, "flare_lobes": 7, "flare_lobe_depth": 0.25, "trunk_sides": 48},
        "bark": "redwood", "foliage": "redwood",
    },
    "italian_cypress": {
        "description": "Italian cypress (Cupressus sempervirens). A dark, dense, pencil-thin column.",
        "environments": ["city", "meadow"],
        "age": 35,
        "params": {"full_grown": 50, "ring_width": 0.0015, "calendar": "mediterranean", "shoot_length": 0.5, "max_height": 25, "reach": 4.0, "side_vigor": 0.55, "twig_vigor": 0.8,
                   "branch_angle": 28, "branch_angle_variation": 4, "upward": 2.0, "leaf_years": 4, "shed_threshold": 0.05,
                   "clear_trunk": 0.2, "node_spacing": 0.08, "crook": 0.05, "sag": 0.1, "phototropism": 0.2,
                   "tip_radius": 0.002, "light_cell": 0.2, "irregularity": 0.1, "ground_clearance": 0.1},
        "mesh": {"flare": 1.3, "flare_height": 0.3},
        "bark": "cypress", "foliage": "cypress",
    },

    # evergreen broadleaf trees and trees of dry climates
    "olive": {
        "description": "Olive (Olea europaea). A short, thick, twisted trunk under a low gray-green crown of fine evergreen twigs.",
        "environments": ["meadow", "coast"],
        "age": 60,
        "params": {"full_grown": 60, "ring_width": 0.002, "calendar": "mediterranean", "phyllotaxis": "opposite", "shoot_length": 0.3, "max_height": 8, "reach": 3.8, "side_vigor": 1.05,
                   "crook": 0.6, "branch_angle": 60, "clear_trunk": 1.2, "pipe_exponent": 2.3, "girth_gain": 0.08,
                   "leaf_years": 2, "node_spacing": 0.09, "tip_radius": 0.0014, "shed_threshold": 0.2,
                   "budbreak": 0.4, "light_cell": 0.2, "irregularity": 0.4, "ground_clearance": 0.9},
        "mesh": {"flare": 2.2, "flare_height": 0.5, "flare_lobes": 7, "flare_lobe_depth": 0.4},
        "bark": "olive", "foliage": "olive",
    },
    "eucalyptus": {
        "description": "Blue gum eucalyptus (Eucalyptus globulus). A tall clean trunk and an open, irregular crown of hanging evergreen leaves.",
        "environments": ["forest", "coast"],
        "age": 35,
        "params": {"full_grown": 45, "clear_bole": 0.28, "calendar": "mediterranean", "shoot_length": 1.0, "max_height": 40, "reach": 6.0, "side_vigor": 0.55, "side_vigor_mature": 0.85,
                   "maturity_age": 35, "branch_angle": 40, "shed_threshold": 0.15, "clear_trunk": 5.0, "leaf_years": 2,
                   "sag": 1.0, "crook": 0.25, "pipe_exponent": 2.5, "budbreak": 0.6, "node_spacing": 0.18, "shade_cast": 0.4, "upward": 0.8, "irregularity": 0.4},
        "bark": "eucalyptus", "foliage": "eucalyptus",
    },
    "live_oak": {
        "description": "Southern live oak (Quercus virginiana). A short, thick trunk and long heavy limbs that run out low and crooked under a crown twice as wide as it is tall; evergreen.",
        "environments": ["coast", "forest", "city"],
        "age": 55,
        "params": {"full_grown": 55, "calendar": "mediterranean", "shoot_length": 0.58, "max_height": 13, "reach": 8.5, "side_vigor": 1.05,
                   "side_vigor_mature": 1.1, "maturity_age": 20, "branch_angle": 65, "branch_angle_variation": 14, "upward": 0.15,
                   "horizontal": 0.25, "crook": 0.35, "acrotony": 0.7, "tip_abortion": 0.08, "shed_threshold": 0.16,
                   "clear_trunk": 1.6, "ground_clearance": 1.6, "node_spacing": 0.19, "tip_radius": 0.0025, "pipe_exponent": 2.2,
                   "girth_gain": 0.09, "irregularity": 0.4, "sag": 0.9, "reaction_wood": 0.4, "shade_cast": 0.4},
        "mesh": {"flare": 1.8, "flare_height": 0.8, "flare_lobes": 6},
        "bark": "oak", "foliage": {"preset": "olive", "fruit": "none"},
    },
    "umbrella_thorn": {
        "description": "Umbrella thorn acacia (Vachellia tortilis). The flat-topped tree of the African savanna: a bare trunk that forks into spreading limbs under a thin, level sheet of foliage.",
        "environments": ["desert", "meadow"],
        "age": 40,
        "params": {"full_grown": 40, "calendar": "mediterranean", "shoot_length": 0.45, "max_height": 8.5, "reach": 6.0, "side_vigor": 1.05, "branch_angle": 36,
                   "branch_angle_variation": 10, "upward": 0.7, "crook": 0.25, "shed_threshold": 0.4, "shed_patience": 1,
                   "break_threshold": 0.4, "clear_trunk": 3.5, "ground_clearance": 3.0, "leaf_years": 2, "node_spacing": 0.13,
                   "tip_radius": 0.0018, "pipe_exponent": 2.05, "sag": 0.1, "shade_cast": 0.35, "tip_abortion": 0.05, "irregularity": 0.3,
                   # a slim vase when young; the crown flattens once it stands above the browsing animals
                   "stages": [{"from_age": 14, "over": 4, "params": {"horizontal": 1.4, "upward": 0.6, "branch_angle": 60,
                                                                    "lateral_planar": 0.6}}]},
        "mesh": {"flare": 1.5, "flare_height": 0.4},
        "bark": "elm", "foliage": {"preset": "olive", "fruit": "none"},
    },
}


def describe() -> list[dict]:
    """A short table of the presets, for listing."""
    return [{"name": k, "description": v["description"], "age": v.get("age", 25)} for k, v in SPECIES.items()]


#: what a species file may hold, and what kind of value each field takes
FIELDS = {"description": str, "based_on": str, "environments": list, "age": (int, float), "params": dict, "mesh": dict,
          "bark": (str, dict), "foliage": (str, dict)}


def get(name: str) -> dict:
    """The preset called ``name``, or the species described by the JSON file at the path ``name``."""
    if name in SPECIES:
        return SPECIES[name]
    if str(name).lower().endswith(".json"):
        return load(name)
    raise ValueError(f"Unknown species {name!r}. Give the path of a .json file for a species of your own, "
                     f"or one of: {', '.join(sorted(SPECIES))}")


def title(name: str) -> str:
    """A short name for a species: the preset's own, or the file name without its folder and ending."""
    return name if name in SPECIES else os.path.splitext(os.path.basename(str(name)))[0]


def _fits(value, kind: str) -> bool:
    """Whether ``value`` can stand for a parameter declared as ``kind``. Only numbers are checked here."""
    if not kind.startswith(("int", "float")) or (value is None and "None" in kind):
        return True
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load(path: str) -> dict:
    """Read a species file and check it, so that a mistake is reported with the name of the file."""
    from .bark_presets import PRESETS as barks
    from .foliage import PRESETS as leaves
    from .mesh import MeshParams
    from .params import TreeParams

    def fault(what):
        return ValueError(f"Species file {path}: {what}")

    try:
        with open(path, encoding="utf-8") as f:
            own = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"Species file {path} not found (looked in {os.path.dirname(os.path.abspath(path))})") from None
    except OSError as exc:
        raise fault(f"cannot be read ({exc.strerror})") from None
    except json.JSONDecodeError as exc:
        raise fault(f"not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}") from None
    except UnicodeDecodeError:
        raise fault("not a text file") from None
    if not isinstance(own, dict):
        raise fault("must hold one JSON object with fields such as params, bark and foliage")
    unknown = sorted(set(own) - set(FIELDS))
    if unknown:
        raise fault(f"unknown field(s) {', '.join(unknown)}. Known: {', '.join(FIELDS)}")
    for key, value in own.items():
        if not isinstance(value, FIELDS[key]) or isinstance(value, bool):
            wanted = {"age": "a number", "params": "an object", "mesh": "an object", "environments": "a list"}.get(
                key, "a preset name or an object" if key in ("bark", "foliage") else "text")
            raise fault(f"{key} must be {wanted}, not {value!r}")
    base = own.pop("based_on", None)
    if base is not None and base not in SPECIES:
        raise fault(f"based_on {base!r} is not a preset. Known: {', '.join(sorted(SPECIES))}")
    start = SPECIES[base] if base else {}
    merged = {**start, **own}
    for key, params in (("params", TreeParams), ("mesh", MeshParams)):
        merged[key] = {**start.get(key, {}), **own.get(key, {})}
        wrong = [f.name for f in fields(params) if f.name in merged[key] and not _fits(merged[key][f.name], f.type)]
        if wrong:
            raise fault(f"{key}: {', '.join(wrong)} must be a number")
        try:
            params.from_dict(merged[key])
        except (TypeError, ValueError) as exc:
            raise fault(f"{key}: {exc}") from None
    for key, known in (("bark", barks), ("foliage", leaves)):
        value = merged.setdefault(key, "generic")
        preset = value if isinstance(value, str) else value.get("preset", "generic")
        if preset not in known:
            raise fault(f"{key} {preset!r} is not a preset. Known: {', '.join(sorted(known))}")
    merged.setdefault("description", title(path))
    return merged
