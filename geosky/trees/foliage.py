"""Leaves, needles, flowers and the small twigs that carry them.

``make_twigs(spec, seed, season)`` builds a handful of twig models for one kind of foliage. The
tree module then places thousands of instances of them on a grown skeleton: an *end* twig on each
living shoot tip, *side* twigs along the young wood behind it, or, for conifers, a *sleeve* around
each piece of young shoot. All blades are real geometry (outline meshes, no image textures).

A twig model has its base at the origin, grows along +Z and has its upper side toward +X.

The season is one of four words, or a time of year. ``make_twigs`` serves the words: every twig of the
tree is at the same stage. :class:`YearTwigs` serves a time given as a number: it models each twig
once and shows it at any stage, so that every twig of a crown can open, turn and drop its leaves
on its own days (leaf_year.py decides which).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

import numpy as np

from ..paramset import P, ParamSet
from . import far
from .leaf_parts import LEAF, PART, PETAL, STEM, TwigMesh
from .leaf_twigs import Stage, TwigBuilder, hex_rgb
from .leaf_year import END, SIDE, SLEEVE, dress, unit_hash
from .sprays import SPRAY

#: which method of TwigBuilder models each kind of twig
MAKERS = {"end": "end_twig", "side": "side_twig", "sleeve": "sleeve", "spray": "spray"}
SEASONS = ("spring", "summer", "autumn", "winter")
NEEDLE_TYPES = ("needle", "bundle", "tuft", "scale")


@dataclass
class FoliageParams(ParamSet):
    """Everything that shapes and colors one kind of foliage. Start from a preset and override a few values."""

    # ---------------------------------------------------------------- general
    leaf_type: str = P("simple", doc="Kind of foliage. simple: one blade with a midrib (oak, beech, birch). palmate: veins and lobes fan out from the stalk (maple, plane). pinnate: leaflets in pairs along a stalk (ash, rowan). fan: leaflets spread like a hand (horse chestnut). needle: single short needles (spruce, fir). bundle: long needles in bundles (pine). tuft: rosettes of soft needles on spurs (larch). scale: flat forked sprays of scale-covered shoots (cypress, thuja).", group="general", choices=("simple", "palmate", "pinnate", "fan", "needle", "bundle", "tuft", "scale"))
    detail: str = P("medium", doc="Triangle budget. low: distant trees and forests. medium: a tree that fills the frame. high: close-ups of a branch, with full leaf teeth and vein relief; about five times the triangles of medium. far: for a tree 20 m or more from the camera: each leaf is one plain blade and each spray of a conifer seven, and all of a tree's are one mesh, so copies of it cost next to nothing. It has no flowers or fruit, and at a time of year given as a number it is for evergreen conifers only.", group="general", choices=("far", "low", "medium", "high"))
    evergreen: bool = P(False, doc="True keeps the leaves on in autumn and winter.", group="general")
    variants: int = P(5, 1, 12, "Different twig models of each kind. More hides repetition and takes longer to build.", "general")
    scale: float = P(1.0, 0.3, 3.0, "Size of all twigs. Change leaf_length first; use this only to make the whole spray larger or smaller.", "general")

    # ------------------------------------------------------------------- blade
    leaf_length: float = P(0.09, 0.005, 0.6, "Blade length in meters, without the stalk. For pinnate leaves the whole leaf. The strongest control on how fine or coarse the crown looks.", "blade")
    leaf_width: float = P(0.55, 0.03, 1.4, "Blade (or leaflet) width over its length. 0.12 willow, 0.6 beech, 0.95 linden.", "blade")
    widest: float = P(0.45, 0.1, 0.9, "Where the blade is broadest: 0 at the stalk, 1 at the tip. 0.28 birch, 0.45 beech, 0.65 oak.", "blade")
    base_point: float = P(0.65, 0.3, 2.0, "Shape of the base: 0.5 rounded, 1 wedge-shaped, above 1 drawn into the stalk.", "blade")
    tip_point: float = P(1.0, 0.3, 2.5, "Shape of the tip: 0.5 rounded, 1 pointed, 1.6 drawn out to a long point.", "blade")
    fullness: float = P(2.0, 1.3, 5.0, "How long the sides stay parallel. 1.5 is diamond-like, 2 oval, 3.5 strap-shaped.", "blade")
    heart: float = P(0.0, 0.0, 0.3, "Depth of the notch at the base, in blade lengths. 0.12 gives the heart shape of linden.", "blade")
    asymmetry: float = P(0.0, 0.0, 0.2, "How much further one half starts up the stalk. 0.07 for elm, 0.05 for linden.", "blade")
    teeth: int = P(0, 0, 60, "Fine teeth on each side of the margin (on each side of a lobe for palmate leaves). Reduced on medium detail and left out on low.", "blade")
    tooth_depth: float = P(0.02, 0.0, 0.1, "Depth of the fine teeth in blade lengths.", "blade")
    double_teeth: float = P(0.0, 0.0, 1.0, "Small teeth on the large teeth (birch, elm, hornbeam). Seen on high detail only.", "blade")
    wavy: float = P(0.0, 0.0, 0.3, "Gentle in and out of the margin, seen from above.", "blade")
    lobes: int = P(0, 0, 11, "For simple leaves, rounded lobes on each side (oak: 4). For palmate leaves, the total number of lobes (maple 5, Japanese maple 7).", "blade")
    lobe_depth: float = P(0.55, 0.0, 0.95, "Simple lobed leaves: how far the gaps cut toward the midrib.", "blade")
    lobe_forward: float = P(0.25, 0.0, 1.0, "Simple lobed leaves: how much the lobes point toward the tip.", "blade")
    lobe_spread: float = P(215.0, 60.0, 320.0, "Palmate leaves: angle in degrees between the two lowest lobes.", "blade")
    basal_length: float = P(0.55, 0.2, 1.0, "Palmate leaves: length of the lowest lobes compared with the middle one.", "blade")
    sinus: float = P(0.48, 0.1, 0.9, "Palmate leaves: how far from the stalk the gaps between lobes start. 0.25 is cut nearly to the stalk, 0.65 is shallow.", "blade")
    lobe_width: float = P(0.175, 0.04, 0.4, "Palmate leaves: half-width of a lobe over its length.", "blade")
    lobe_teeth: int = P(2, 0, 5, "Palmate leaves: large points on each side of a lobe.", "blade")
    lobe_tooth_depth: float = P(0.13, 0.0, 0.3, "Palmate leaves: length of those points in blade lengths.", "blade")
    leaflets: int = P(5, 2, 15, "Pinnate leaves: pairs of leaflets. Fan leaves: number of leaflets.", "blade")
    leaflet_length: float = P(0.32, 0.05, 1.2, "Length of a leaflet over leaf_length.", "blade")

    # ----------------------------------------------------------------- posture
    stalk: float = P(0.2, 0.0, 2.0, "Stalk length over blade length. Long stalks (0.6 and more) let leaves hang and turn.", "posture")
    stalk_width: float = P(0.0013, 0.0003, 0.006, "Stalk thickness in meters.", "posture")
    fold: float = P(0.16, 0.0, 1.2, "How far the two halves fold up along the midrib, in radians. 0 is flat; 0.4 a clear V.", "posture")
    curl: float = P(0.45, -1.5, 3.0, "How far the tip bends down along the blade, in radians. Negative bends it up.", "posture")
    roll: float = P(0.35, -2.0, 3.0, "How far the margins bend down. Negative makes the blade cup upward.", "posture")
    ruffle: float = P(0.015, 0.0, 0.15, "Waviness of the margin up and down, in blade lengths.", "posture")
    droop: float = P(0.35, 0.0, 1.5, "How strongly leaves sink from their stalk toward the ground. 0.1 stiff, 0.8 limp. For conifers, how far the side shoots hang: near 0 for the level sprays of fir, 1 and more for the curtains of Norway spruce.", "posture")
    hang: float = P(0.0, 0.0, 1.0, "Set toward 1 for species whose twigs hang (birch, willow, eucalyptus): leaves then droop along the twig instead of off its underside.", "posture")
    face_sky: float = P(0.55, 0.0, 1.0, "How strongly blades turn their upper side to the upper side of the twig. High gives layered, calm foliage; low gives a restless crown with more light coming through.", "posture")
    disorder: float = P(0.5, 0.0, 1.5, "Random tilt of each leaf. Raise it if leaves look combed.", "posture")

    # ------------------------------------------------------------- arrangement
    arrangement: str = P("spiral", doc="How leaves sit on the shoot: spiral (oak, cherry, poplar), two_ranked (left and right in one plane: beech, elm, linden, hornbeam), opposite (pairs, each turned 90 degrees: maple, ash, horse chestnut).", group="arrangement", choices=("spiral", "two_ranked", "opposite"))
    leaves: int = P(26, 0, 200, "Leaves on an end twig, with its side shoots. The first thing to raise when a crown looks thin; aim for 0.08 to 0.15 m2 of leaf per end twig (see the report).", "arrangement")
    twig_length: float = P(0.24, 0.03, 1.2, "Length of an end twig in meters.", "arrangement")
    side_shoots: int = P(3, 0, 12, "Side shoots on an end twig (varies by one between variants).", "arrangement")
    side_shoot_length: float = P(0.45, 0.05, 1.5, "Their length compared with the end twig.", "arrangement")
    side_leaves: int = P(6, 0, 40, "Leaves on a side twig.", "arrangement")
    side_length: float = P(0.07, 0.005, 0.8, "Stem length of a side twig in meters.", "arrangement")
    leaf_angle: float = P(52.0, 5.0, 100.0, "Angle in degrees between a leaf stalk and the shoot.", "arrangement")
    flatten: float = P(0.35, 0.0, 1.0, "How much the leaves of a shoot spread into one layer. 1 for beech sprays.", "arrangement")
    tip_cluster: float = P(0.3, 0.0, 3.0, "Crowding of leaves toward the shoot tip. 1 and more for oak, cherry, magnolia.", "arrangement")
    size_variation: float = P(0.16, 0.0, 0.5, "Random spread of leaf size.", "arrangement")
    twig_bend: float = P(0.18, 0.0, 1.0, "Random bend of the shoots, in radians.", "arrangement")
    twig_droop: float = P(0.15, -1.0, 3.0, "How far an end twig bends over toward the ground, in radians.", "arrangement")
    zigzag: float = P(0.05, 0.0, 0.5, "Change of direction at each node (beech, elm, linden: 0.12).", "arrangement")
    twig_radius: float = P(0.003, 0.0005, 0.01, "Radius of an end twig at its base in meters. Match it to the tree's tip_radius.", "arrangement")
    twig_tip_radius: float = P(0.0011, 0.0003, 0.006, "Radius of a shoot at its tip in meters.", "arrangement")
    side_density: float = P(0.75, 0.0, 1.0, "Share of the young nodes behind the shoot tips that carry a side twig. Raise it to fill the inside of the crown.", "arrangement")
    short_shoots: float = P(0.0, 0.0, 1.0, "Share of the nodes on older thin wood that carry a short leafy shoot, which is a side twig (side_leaves, side_length). Without them all leaves are at the ends, and the wood behind them is bare. 0.3 to 0.6 suits an old oak or beech seen from under its crown. They get fewer as the wood thickens. Not for conifers.", "arrangement")
    short_shoot_wood: float = P(0.012, 0.001, 0.05, "Radius in meters from which wood carries no short shoots any more.", "arrangement")
    side_angle: float = P(50.0, 5.0, 100.0, "Angle in degrees between a side twig or side shoot and the shoot it grows from.", "arrangement")
    level: float = P(0.55, 0.0, 1.0, "How strongly twigs turn their upper side to the sky. 0.9 for flat sprays (beech, fir), 0.3 for random.", "arrangement")

    # ----------------------------------------------------------------- needles
    needle_length: float = P(0.018, 0.002, 0.3, "Needle length in meters. Spruce 0.018, fir 0.025, Scots pine 0.055.", "needles")
    needle_width: float = P(0.0013, 0.0003, 0.006, "Needle width in meters; for scale foliage, the thickness of the finest shoots.", "needles")
    needles_per_cm: float = P(15.0, 1.0, 60.0, "Needles per centimeter of shoot. The main density control for conifers.", "needles")
    needle_angle: float = P(55.0, 5.0, 95.0, "Angle in degrees between needles and shoot; for scale foliage, the angle at which the spray forks.", "needles")
    comb: float = P(0.3, 0.0, 1.0, "0: needles stand all around the shoot like a brush. 1: they part to the two sides (fir, yew).", "needles")
    needle_lift: float = P(0.15, -0.5, 1.0, "How much needles curve toward the upper side of the shoot.", "needles")
    bundle: int = P(2, 1, 60, "Needles per bundle (pine 2 to 5) or per tuft (larch about 30).", "needles")
    tuft_spacing: float = P(0.016, 0.004, 0.1, "Distance between needle tufts in meters (larch).", "needles")
    spray_spacing: float = P(0.006, 0.002, 0.04, "Distance between forks of a scale spray in meters (cypress, thuja).", "needles")
    sleeve_unit: float = P(0.12, 0.02, 0.5, "Length at which a sleeve is modeled, in meters. Keep it near the tree's node_spacing.", "needles")
    sleeve_shoots: int = P(2, 0, 20, "Side shoots on each sleeve. They fill the gaps between the branches of the skeleton; raise for a denser crown.", "needles")
    sleeve_shoot_length: float = P(0.7, 0.1, 4.0, "Length of those side shoots compared with the sleeve. 0.7 suits a tree whose skeleton has many small branches; 1.5 to 2.5 gives the full, hanging fringe of an old spruce.", "needles")
    side_forks: int = P(0, 0, 10, "Small shoots on every side shoot of a conifer twig. 2 to 4 gives broad flat sprays (spruce, fir).", "needles")
    sleeve_density: float = P(0.85, 0.0, 2.0, "Needles along the sleeve itself compared with the shoot tips.", "needles")
    tip_rise: float = P(0.1, -1.0, 1.5, "How far conifer shoot tips turn up, in radians.", "needles")

    # ----------------------------------------------------------------- sprays
    sprays: float = P(0.0, 0.0, 60.0, "For conifers: flat side shoots with needles on each meter of the thin wood behind the young shoots, as many as it carries at its best. They are the fine branchlets that the growth model leaves out. Without them (0) a crown is a shell of needles around bare poles, which shows from below and from within. 15 to 25 closes a crown; raise it if sky still comes through in the middle of boughs, lower it for a thin, old or sick tree.", "sprays")
    spray_length: float = P(0.18, 0.03, 0.8, "Length of a spray in meters. Longer ones hang further from the wood and make boughs look fuller and coarser.", "sprays")
    spray_shoots: int = P(6, 0, 16, "Side shoots on a spray, left and right in turn.", "sprays")
    spray_years: float = P(16.0, 1.0, 120.0, "Age of the wood at which the last sprays on it are gone. They thin out over the last three quarters of that time. Low keeps the foliage at the ends of the boughs; high carries it in toward the trunk, as on trees in moist shade.", "sprays")
    spray_wood: float = P(0.012, 0.002, 0.06, "Radius in meters from which wood carries no sprays any more.", "sprays")
    spray_uneven: float = P(0.5, 0.0, 1.0, "How much one bough differs from the next in the foliage it carries. 0 fills all of them alike, which makes the crown a regular cone; 1 leaves some nearly bare, as in an old or crowded tree.", "sprays")
    spray_clumps: float = P(0.8, 0.0, 4.0, "Size in meters of the clumps that sprays gather in, with air between them. This is what makes boughs read as boughs. Larger clumps suit larger trees: 0.6 on a young spruce, 1.1 on a tall redwood. 0 spreads the sprays evenly, like fog.", "sprays")
    spray_variation: float = P(0.5, 0.0, 1.5, "Difference in color between one spray, one bough and one tree and the next: some are paler and yellower, some darker and bluer. 0 gives a crown of one flat green.", "sprays")
    dying: float = P(0.03, 0.0, 1.0, "Share of the sprays that are turning brown before they drop. They hang in deep shade first, along the inner boughs. 0.02 to 0.05 is a healthy tree, 0.3 one in trouble. Without any, a conifer looks painted.", "sprays")
    dying_color: str = P("#85542c", doc="Color of a spray that has died. Sprays on their way there pass through a dull yellow.", group="sprays")

    # ------------------------------------------------------------------- color
    leaf_color: str = P("#52683a", doc="Summer color of the upper side, as a hex color. Real leaves are dark and dull: keep saturation below 50 percent and brightness below 45 percent.", group="color")
    spring_color: str = P("#7f9a3f", doc="Color of unfolding leaves.", group="color")
    autumn_colors: list = P(["#6f7a35", "#b08a2e", "#a8641f", "#7a4a22"], doc="Autumn colors from hex colors. Each leaf takes one, chosen by leaf and by twig, so neighbors in the list also appear side by side on the tree. An empty list keeps leaves green.", group="color")
    underside_color: str = P("#8a9a78", doc="Color of the underside; for needles, of the two pale bands.", group="color")
    underside: float = P(0.55, 0.0, 1.0, "How much of the underside color shows. 1 for silvery undersides (olive, fir).", "color")
    color_variation: float = P(1.0, 0.0, 2.0, "Difference in brightness and hue between leaves and between twigs. 0 looks artificial.", "color")
    translucency: float = P(0.42, 0.0, 0.8, "Share of light that passes through a leaf. Thin leaves (beech, birch, maple) 0.45, leathery ones (olive, magnolia) 0.25.", "color")
    glow: float = P(2.1, 0.5, 4.0, "Brightness of the light that comes through a leaf, against the color of its upper side. Raise it for a crown lit from the side or from behind. Only green, grown leaves follow it: young and dry ones stay at 2.1.", "color")
    natural_leaf_light: bool = P(False, doc="Give green leaves the share of light that real ones send back and let through: about 12 and 8 percent in green, and less in red and blue. This makes them darker than most painted colors and keeps crowns from glowing. leaf_color, translucency and glow then count only for leaves that have turned; the differences between single leaves stay. Not for needles.", group="color")
    grazing_sheen: float = P(0.0, 0.0, 1.0, "With natural_leaf_light, how much more the waxy skin of a leaf mirrors where it is seen at a slant. 0 mirrors 2 percent from every side, 1 follows Fresnel's law: a pale sheen of sky on the leaves near the outline of a crown and on those that lie along the line of sight. It shows most under an overcast or hazy sky and against the light.", "color")
    pale_young_leaves: bool = P(False, doc="With natural_leaf_light, let leaves that have just opened send back and let through more light than grown ones, about 17 and 18 percent in green, as they hold less of the green pigment. They darken as they grow up. Without it they are as dark as summer leaves from the first day.", group="color")
    dry_leaf_light: bool = P(False, doc="With natural_leaf_light, let leaves that have turned take the light as dry ones do: they let hardly a tenth of it through. Crowns in autumn then have deep shade between their boughs, where painted leaves glow in each other's light. autumn_colors still sets their color.", group="color")
    turn_together: bool = P(False, doc="Let the leaves of one twig turn at nearly the same time. Boughs then differ more from each other than the leaves on them do, and a crown that turns shows large patches of one color. It counts where the season is a time of year.", group="color")
    sun_leaves: float = P(0.0, 0.0, 1.0, "How much leaves differ by where in the crown they grew. Those in full sun are thicker: a little darker, shinier, and with less light coming through. Those in the shade are thin and pale. At 0 the sunny ones are only lighter in color. An old tree has 0.7 unless told otherwise. Not for needles.", "color")
    worn_leaves: float = P(0.0, 0.0, 0.6, "Share of the leaves that have begun to yellow before autumn or lie damaged, whole boughs of them together, as from August on. An old tree gets up to 0.1 of them late in summer, if the season is a time of year. Not for needles.", "color")
    gloss: float = P(0.45, 0.0, 1.0, "Shine of the upper side. 0.2 matte (rowan), 0.7 shiny (pear, magnolia).", "color")
    veins: float = P(9.0, 2.0, 30.0, "Side veins along each half of the blade.", "color")
    vein_slope: float = P(0.8, 0.0, 3.0, "Slant of the side veins toward the tip. 0 runs straight out, 1 at 45 degrees.", "color")
    vein_width: float = P(0.010, 0.001, 0.05, "Half-width of the midrib in blade lengths.", "color")
    vein_color: str = P("#a9b27a", doc="Color of midrib and veins.", group="color")
    vein_contrast: float = P(0.55, 0.0, 1.0, "How clearly the veins stand out.", "color")
    stalk_color: str = P("#8c9455", doc="Color of the leaf stalks (reddish for many maples).", group="color")
    stem_color: str = P("#6b5a43", doc="Color of the young shoots.", group="color")

    # ------------------------------------------------------------------ season
    autumn_progress: float = P(0.5, 0.0, 1.0, "How far autumn has come, used when the season is autumn. 0.15: a few turned twigs. 0.5: mixed colors, most leaves on. 0.85: all turned, half fallen. 1: nearly bare.", "season")
    fall_limit: float = P(1.0, 0.0, 1.0, "The autumn_progress at which leaves stop falling. Color, droop and curl go on, so a twig can be dry and curled and still full. 0.4 keeps nearly all leaves on, 1 lets them go as usual.", "season")
    spring_size: float = P(0.6, 0.0, 1.0, "Size of leaves in spring compared with summer. 0 leaves the twigs bare, for trees that flower first.", "season")
    spring_leaves: float = P(1.0, 0.0, 1.0, "Share of leaves already out in spring.", "season")
    flowers: str = P("none", doc="Spring flowers: cherry (hanging clusters of double pink flowers), magnolia (large tulip-shaped flowers), candle (upright white spikes of horse chestnut), umbel (flat cream heads of rowan), catkins.", group="season", choices=("none", "cherry", "magnolia", "candle", "umbel", "catkins"))
    fruit: str = P("none", doc="Fruit: rowan (orange-red berries), cones (spruce, pine or larch, by leaf_type), alder (small woody cones), balls (plane), olives, catkins.", group="season", choices=("none", "rowan", "cones", "alder", "balls", "olives", "catkins"))
    fruit_seasons: list = P(["autumn"], doc="Seasons in which the fruit shows: any of spring, summer, autumn, winter.", group="season")
    ornament: float = P(0.5, 0.0, 1.0, "Share of end twigs that carry flowers or fruit. For cherry blossom and olives, how many each twig carries.", "season")
    petal_color: str = P("#f3d9e0", doc="Color of the petals toward their tips.", group="season")
    petal_base_color: str = P("#d98aa6", doc="Color of the petals at the base and outside.", group="season")
    fruit_color: str = P("#6a4a30", doc="Color of cones, catkins, balls and olives.", group="season")
    bud_length: float = P(0.006, 0.0, 0.05, "Length of winter buds in meters. Beech 0.016, oak 0.006, magnolia 0.022.", "season")
    bud_width: float = P(0.24, 0.05, 0.6, "Radius of a bud over its length.", "season")
    bud_color: str = P("#7a5234", doc="Color of the buds.", group="season")


_CONIFER = {"evergreen": True, "leaf_width": 0.1, "twig_length": 0.13, "side_shoots": 3, "side_shoot_length": 0.6,
            "twig_droop": 0.0, "side_angle": 48.0, "level": 0.8, "gloss": 0.4, "translucency": 0.3,
            "autumn_colors": [],
            "twig_tip_radius": 0.0015, "stem_color": "#8a6a45"}

PRESETS: dict[str, dict] = {
    "generic": {"description": "A plain oval leaf, for a tree of no particular species."},
    "oak": {
        "description": "English oak: lobed leaves with almost no stalk, crowded at the shoot tips; russet in autumn.",
        "leaf_length": 0.098, "leaf_width": 0.66, "widest": 0.62, "base_point": 0.8, "tip_point": 0.45, "lobes": 4,
        "lobe_depth": 0.6, "lobe_forward": 0.25, "stalk": 0.06, "leaves": 34, "side_leaves": 6, "tip_cluster": 1.0,
        "fold": 0.20, "curl": 0.35, "ruffle": 0.03, "droop": 0.25, "veins": 5.0, "vein_slope": 0.9, "leaf_angle": 58,
        "leaf_color": "#4d6334", "spring_color": "#8b9150", "underside_color": "#84946f", "gloss": 0.5,
        "autumn_colors": ["#7c7a34", "#a87c2c", "#96602a", "#7b4a24", "#5f3d22"], "stem_color": "#6d6350",
        "spring_size": 0.68,
    },
    "beech": {
        "description": "European beech: smooth oval leaves with straight veins in flat, layered sprays; copper in autumn.",
        "leaf_length": 0.078, "leaf_width": 0.64, "widest": 0.47, "base_point": 0.62, "tip_point": 0.85,
        "wavy": 0.03, "stalk": 0.12, "arrangement": "two_ranked", "flatten": 0.9, "face_sky": 0.85, "level": 0.92,
        "disorder": 0.35, "leaves": 34, "side_leaves": 6, "tip_cluster": 0.0, "zigzag": 0.12, "droop": 0.2,
        "ruffle": 0.022, "veins": 8.0, "vein_slope": 0.75, "fold": 0.10, "curl": 0.3, "translucency": 0.48,
        "gloss": 0.55, "leaf_color": "#48602f", "spring_color": "#86a83f",
        "autumn_colors": ["#a99a35", "#c08a2e", "#b06a28", "#8d4d24", "#6f3d22"], "bud_length": 0.017,
        "bud_width": 0.10, "bud_color": "#8a5a36", "stem_color": "#5d5246", "twig_radius": 0.0023,
    },
    "birch": {
        "description": "Silver birch: small toothed diamond-shaped leaves on thin hanging twigs; clear yellow in autumn.",
        "leaf_length": 0.046, "leaf_width": 0.80, "widest": 0.28, "base_point": 0.62, "tip_point": 1.25,
        "fullness": 1.7, "teeth": 11, "tooth_depth": 0.035, "double_teeth": 1.0, "stalk": 0.42, "leaves": 66,
        "side_leaves": 9, "twig_length": 0.36, "side_shoots": 4, "side_length": 0.10, "hang": 0.6, "droop": 0.7,
        "twig_droop": 0.9, "twig_radius": 0.0019, "twig_tip_radius": 0.0007, "stalk_width": 0.0009, "flatten": 0.3,
        "face_sky": 0.35, "disorder": 0.8, "tip_cluster": 0.0, "level": 0.5, "veins": 7.0, "vein_slope": 0.9,
        "translucency": 0.48, "leaf_color": "#566d35", "spring_color": "#8fae45", "gloss": 0.5,
        "autumn_colors": ["#b3a63a", "#d0aa2c", "#d8a226", "#c98f28"], "stem_color": "#57382b", "flowers": "catkins",
        "fruit": "catkins", "fruit_seasons": ["winter"], "fruit_color": "#a39452", "ornament": 0.45,
        "bud_length": 0.005,
    },
    "maple": {
        "description": "Norway maple: broad five-lobed leaves with long points, in pairs on long stalks; yellow to orange in autumn.",
        "leaf_type": "palmate", "leaf_length": 0.108, "lobes": 5, "lobe_spread": 216, "basal_length": 0.55,
        "sinus": 0.48, "lobe_width": 0.175, "lobe_teeth": 2, "lobe_tooth_depth": 0.13, "stalk": 0.85,
        "stalk_width": 0.0016, "arrangement": "opposite", "leaves": 18, "side_leaves": 4, "side_shoots": 2,
        "leaf_angle": 55, "droop": 0.32, "flatten": 0.45, "face_sky": 0.75, "fold": 0.10, "curl": 0.5, "roll": 0.25,
        "ruffle": 0.02, "veins": 6.0, "vein_slope": 1.0, "vein_width": 0.007, "translucency": 0.48,
        "leaf_color": "#4c6432", "spring_color": "#93a544",
        "autumn_colors": ["#a3a238", "#cfac35", "#d9a22e", "#d5852b", "#b5532a"], "stalk_color": "#9a6a48",
        "stem_color": "#6a5038", "bud_length": 0.008, "bud_color": "#7a3b2c", "disorder": 0.7,
    },
    "japanese_maple": {
        "description": "Japanese maple: small, deeply cut seven-lobed leaves in light layers; scarlet in autumn.",
        "leaf_type": "palmate", "leaf_length": 0.055, "lobes": 7, "lobe_spread": 245, "basal_length": 0.45,
        "sinus": 0.36, "lobe_width": 0.10, "lobe_teeth": 0, "teeth": 13, "tooth_depth": 0.012, "tip_point": 1.5,
        "stalk": 0.65, "stalk_width": 0.0009, "arrangement": "opposite", "leaves": 40, "side_leaves": 8,
        "side_shoots": 4, "twig_length": 0.22, "flatten": 0.75, "face_sky": 0.85, "level": 0.9, "disorder": 0.35,
        "droop": 0.55, "fold": 0.08, "curl": 0.6, "roll": 0.1, "veins": 7.0, "vein_width": 0.007, "vein_slope": 1.0,
        "translucency": 0.5, "gloss": 0.3, "leaf_color": "#5a7038", "spring_color": "#9a9a45",
        "stalk_color": "#9a4a3a", "twig_radius": 0.0016, "twig_tip_radius": 0.0008,
        "autumn_colors": ["#c98a2c", "#cf5a24", "#b8301f", "#98201c", "#7a1a1c"], "stem_color": "#6a3f30",
        "bud_length": 0.004, "bud_color": "#8a3a2c",
    },
    "plane": {
        "description": "London plane: very large, broadly lobed leaves and round fruit on long stalks; dull yellow-brown in autumn.",
        "leaf_type": "palmate", "leaf_length": 0.15, "lobes": 5, "lobe_spread": 200, "basal_length": 0.5,
        "sinus": 0.60, "lobe_width": 0.25, "lobe_teeth": 2, "lobe_tooth_depth": 0.08, "stalk": 0.42,
        "stalk_width": 0.0022, "leaves": 11, "side_leaves": 2, "side_shoots": 1, "tip_cluster": 0.2, "droop": 0.35,
        "fold": 0.12, "curl": 0.5, "face_sky": 0.7, "veins": 6.0, "vein_slope": 1.0, "vein_width": 0.007,
        "leaf_color": "#546b36", "spring_color": "#98a552",
        "autumn_colors": ["#8b8b3a", "#b0922f", "#a87830", "#80552c"], "stem_color": "#6f6248", "fruit": "balls",
        "fruit_seasons": ["summer", "autumn", "winter"], "fruit_color": "#7d7a45", "ornament": 0.4,
        "bud_length": 0.008,
    },
    "linden": {
        "description": "Linden (lime): toothed heart-shaped leaves in two ranks; soft yellow in autumn.",
        "leaf_length": 0.085, "leaf_width": 0.92, "widest": 0.40, "base_point": 0.5, "tip_point": 1.3,
        "fullness": 2.4, "heart": 0.12, "asymmetry": 0.05, "teeth": 24, "tooth_depth": 0.02, "stalk": 0.5,
        "arrangement": "two_ranked", "flatten": 0.75, "face_sky": 0.7, "level": 0.75, "leaves": 24, "side_leaves": 4,
        "zigzag": 0.12, "droop": 0.6, "tip_cluster": 0.0, "veins": 7.0, "vein_slope": 0.9, "leaf_color": "#4f6735",
        "spring_color": "#8dab46", "underside_color": "#8fa27a",
        "autumn_colors": ["#94963a", "#bfa236", "#c9a433", "#a5802e"], "stem_color": "#6b4a35", "bud_length": 0.007,
        "bud_color": "#8a3f2e", "bud_width": 0.3,
    },
    "cherry": {
        "description": "Flowering cherry 'Kanzan': hanging clusters of double pink flowers with small bronze leaves in spring; orange and red in autumn.",
        "leaf_length": 0.105, "leaf_width": 0.50, "widest": 0.52, "base_point": 0.65, "tip_point": 1.5, "teeth": 26,
        "tooth_depth": 0.013, "stalk": 0.22, "leaves": 30, "side_leaves": 6, "tip_cluster": 0.8, "side_length": 0.04,
        "droop": 0.55, "curl": 0.6, "fold": 0.28, "veins": 9.0, "vein_slope": 0.8, "gloss": 0.55,
        "leaf_color": "#496032", "spring_color": "#7c6b3a", "spring_size": 0.40, "spring_leaves": 0.3,
        "flowers": "cherry", "ornament": 0.85, "petal_color": "#ffe5eb", "petal_base_color": "#fcb6c9",
        "autumn_colors": ["#a8922f", "#cf8a2c", "#cb5f26", "#b03f22"], "stalk_color": "#8a5a40",
        "stem_color": "#6a4a3a", "bud_length": 0.007, "bud_color": "#6a4430", "twig_radius": 0.0035,
        "side_density": 1.0,
    },
    "willow": {
        "description": "Weeping willow: narrow leaves on long hanging shoots; pale yellow in autumn.",
        "leaf_length": 0.105, "leaf_width": 0.135, "widest": 0.38, "base_point": 0.9, "tip_point": 1.5, "teeth": 24,
        "tooth_depth": 0.004, "stalk": 0.06, "leaves": 125, "side_leaves": 36, "twig_length": 0.8, "side_shoots": 3,
        "side_shoot_length": 0.6, "side_length": 0.45, "side_density": 0.8, "side_angle": 32, "leaf_angle": 34,
        "hang": 0.85, "droop": 0.5, "twig_droop": 1.1, "twig_radius": 0.0019, "twig_tip_radius": 0.0007,
        "tip_cluster": 0.0, "flatten": 0.1, "face_sky": 0.2, "curl": 0.5, "fold": 0.25, "level": 0.5, "veins": 16.0,
        "vein_slope": 0.7, "leaf_color": "#647a42", "spring_color": "#a0ac4c", "underside_color": "#94a68a",
        "underside": 0.8, "autumn_colors": ["#a3a440", "#c4b03c", "#c8a838"], "stem_color": "#8a7d3f",
        "bud_length": 0.005,
    },
    "poplar": {
        "description": "Black or Lombardy poplar: small triangular leaves on long flat stalks that flutter; bright yellow in autumn.",
        "leaf_length": 0.062, "leaf_width": 0.95, "widest": 0.26, "base_point": 0.5, "tip_point": 1.5,
        "fullness": 1.8, "teeth": 16, "tooth_depth": 0.012, "stalk": 0.75, "leaves": 42, "side_leaves": 7,
        "droop": 0.6, "disorder": 0.9, "face_sky": 0.25, "flatten": 0.1, "tip_cluster": 0.3, "side_angle": 35,
        "level": 0.3, "veins": 6.0, "gloss": 0.65, "leaf_color": "#50693a", "spring_color": "#94a048",
        "autumn_colors": ["#a5a03a", "#d2ae30", "#d9a628"], "stalk_color": "#a59a58", "stem_color": "#84765a",
        "bud_length": 0.011, "bud_width": 0.16,
    },
    "ash": {
        "description": "Ash: large leaves of nine to thirteen leaflets, in pairs; falls green to pale yellow. Black buds.",
        "leaf_type": "pinnate", "leaf_length": 0.26, "leaflets": 5, "leaflet_length": 0.34, "leaf_width": 0.36,
        "widest": 0.45, "base_point": 0.85, "tip_point": 1.3, "teeth": 16, "tooth_depth": 0.012, "stalk": 0.18,
        "stalk_width": 0.0022, "arrangement": "opposite", "leaves": 9, "side_leaves": 2, "side_shoots": 1,
        "leaf_angle": 58, "droop": 0.28, "fold": 0.18, "curl": 0.35, "veins": 9.0, "face_sky": 0.55,
        "leaf_color": "#4b6336", "spring_color": "#889b4a", "autumn_colors": ["#7f8a3a", "#a8a040", "#bfa93e"],
        "stem_color": "#77755f", "bud_length": 0.007, "bud_width": 0.4, "bud_color": "#231c18", "tip_cluster": 0.6,
        "twig_tip_radius": 0.002, "twig_radius": 0.004,
    },
    "rowan": {
        "description": "Rowan (mountain ash): feathery leaves of many small leaflets, cream flower heads, orange-red berries; red in autumn.",
        "leaf_type": "pinnate", "leaf_length": 0.175, "leaflets": 6, "leaflet_length": 0.30, "leaf_width": 0.32,
        "widest": 0.45, "base_point": 0.6, "tip_point": 0.95, "fullness": 2.6, "teeth": 12, "tooth_depth": 0.022,
        "stalk": 0.15, "leaves": 14, "side_leaves": 4, "side_shoots": 2, "tip_cluster": 0.8, "side_length": 0.04,
        "droop": 0.3, "fold": 0.15, "gloss": 0.25, "veins": 10.0, "leaf_color": "#4f683d", "spring_color": "#87a04c",
        "autumn_colors": ["#a98c32", "#cc7a2a", "#c04f24", "#9a2f22"], "stem_color": "#6c5f52", "flowers": "umbel",
        "petal_color": "#f3efdc", "petal_base_color": "#e6dfbd", "fruit": "rowan",
        "fruit_seasons": ["summer", "autumn"], "ornament": 0.5, "bud_length": 0.012, "bud_width": 0.2,
        "bud_color": "#4e3a38", "twig_radius": 0.0035,
    },
    "chestnut": {
        "description": "Horse chestnut: big hand-shaped leaves of seven leaflets and upright white flower candles in spring.",
        "leaf_type": "fan", "leaf_length": 0.21, "leaflets": 7, "leaflet_length": 1.0, "leaf_width": 0.36,
        "widest": 0.68, "base_point": 1.25, "tip_point": 0.8, "teeth": 24, "tooth_depth": 0.01, "stalk": 0.75,
        "stalk_width": 0.0032, "arrangement": "opposite", "leaves": 6, "side_leaves": 2, "side_shoots": 1,
        "leaf_angle": 60, "droop": 0.35, "fold": 0.22, "curl": 0.55, "veins": 15.0, "vein_slope": 0.8,
        "face_sky": 0.8, "level": 0.7, "tip_cluster": 1.0, "leaf_color": "#486030", "spring_color": "#748a3e",
        "spring_size": 0.8, "flowers": "candle", "ornament": 0.6, "petal_color": "#fdf8ee",
        "petal_base_color": "#ecc9a0", "autumn_colors": ["#93882f", "#b98b2e", "#a0652a", "#7a4826"],
        "stem_color": "#7a6550", "bud_length": 0.022, "bud_width": 0.3, "bud_color": "#4d2a1c",
        "twig_tip_radius": 0.003, "twig_radius": 0.005, "twig_length": 0.16,
    },
    "hornbeam": {
        "description": "Hornbeam: pleated oval leaves with double teeth in flat sprays; yellow in autumn.",
        "leaf_length": 0.075, "leaf_width": 0.54, "widest": 0.45, "base_point": 0.52, "tip_point": 1.05, "teeth": 13,
        "tooth_depth": 0.026, "double_teeth": 1.0, "stalk": 0.13, "arrangement": "two_ranked", "flatten": 0.85,
        "face_sky": 0.8, "level": 0.85, "leaves": 38, "side_leaves": 6, "tip_cluster": 0.0, "zigzag": 0.12,
        "droop": 0.25, "veins": 13.0, "vein_slope": 0.8, "vein_contrast": 0.7, "disorder": 0.4, "gloss": 0.35,
        "leaf_color": "#4a6231", "spring_color": "#84a340",
        "autumn_colors": ["#9a9836", "#c0a034", "#b98a30", "#8f6229"], "bud_length": 0.007, "bud_width": 0.18,
        "stem_color": "#63523f", "twig_radius": 0.0019,
    },
    "elm": {
        "description": "Elm: rough toothed leaves with a lopsided base in two ranks; yellow in autumn.",
        "leaf_length": 0.085, "leaf_width": 0.58, "widest": 0.52, "base_point": 0.55, "tip_point": 1.2,
        "asymmetry": 0.08, "teeth": 15, "tooth_depth": 0.028, "double_teeth": 1.0, "stalk": 0.07,
        "arrangement": "two_ranked", "flatten": 0.8, "face_sky": 0.75, "level": 0.8, "leaves": 34, "side_leaves": 6,
        "tip_cluster": 0.0, "zigzag": 0.13, "veins": 13.0, "gloss": 0.25, "leaf_color": "#475f33",
        "spring_color": "#83a040", "autumn_colors": ["#94913a", "#bf9f34", "#ab7f2e"], "stem_color": "#64503f",
        "bud_length": 0.005, "twig_radius": 0.0021,
    },
    "alder": {
        "description": "Alder: dark round leaves with a blunt tip and small woody cones; falls green to brown.",
        "leaf_length": 0.075, "leaf_width": 0.92, "widest": 0.60, "base_point": 0.75, "tip_point": 0.42, "teeth": 14,
        "tooth_depth": 0.018, "stalk": 0.28, "leaves": 26, "side_leaves": 5, "droop": 0.35, "veins": 7.0,
        "gloss": 0.65, "leaf_color": "#415a32", "spring_color": "#7a9440",
        "autumn_colors": ["#56663a", "#6d6d38", "#735a30"], "stem_color": "#5e4c42", "fruit": "alder",
        "fruit_seasons": ["summer", "autumn", "winter"], "fruit_color": "#4a3526", "ornament": 0.5,
        "flowers": "catkins", "bud_length": 0.008, "bud_color": "#6a4350",
    },
    "magnolia": {
        "description": "Saucer magnolia: large pink and white tulip-shaped flowers on bare twigs in spring, then broad leaves.",
        "leaf_length": 0.145, "leaf_width": 0.55, "widest": 0.64, "base_point": 1.0, "tip_point": 0.85,
        "stalk": 0.12, "leaves": 16, "side_leaves": 4, "side_shoots": 2, "tip_cluster": 0.6, "droop": 0.4,
        "gloss": 0.5, "translucency": 0.35, "veins": 9.0, "leaf_color": "#4d6634", "spring_color": "#93a94c",
        "spring_size": 0.0, "flowers": "magnolia", "ornament": 0.85, "petal_color": "#fbf1f0",
        "petal_base_color": "#cf6f97", "autumn_colors": ["#94913a", "#b3943a", "#8a6230"], "stem_color": "#756a5c",
        "bud_length": 0.022, "bud_width": 0.28, "bud_color": "#8b8a72", "twig_radius": 0.004,
    },
    "eucalyptus": {
        "description": "Eucalyptus (gum): long sickle-shaped gray-green leaves that hang edge-on to the sun; evergreen.",
        "evergreen": True, "leaf_length": 0.145, "leaf_width": 0.165, "widest": 0.35, "base_point": 0.8,
        "tip_point": 1.45, "stalk": 0.16, "leaves": 62, "side_leaves": 16, "twig_length": 0.32, "side_length": 0.12,
        "hang": 0.7, "droop": 1.0, "twig_droop": 0.7, "face_sky": 0.1, "flatten": 0.0, "disorder": 0.9, "curl": 0.4,
        "fold": 0.08, "level": 0.3, "leaf_color": "#66785a", "spring_color": "#78865a", "underside_color": "#76886a",
        "underside": 0.3, "translucency": 0.25, "gloss": 0.45, "veins": 14.0, "vein_contrast": 0.45,
        "vein_color": "#b5b58a", "autumn_colors": [], "stem_color": "#8a5b41", "stalk_color": "#a08a55",
        "side_shoots": 4,
    },
    "olive": {
        "description": "Olive: small narrow gray-green leaves, silver underneath, on stiff thin twigs; evergreen.",
        "evergreen": True, "leaf_length": 0.056, "leaf_width": 0.21, "widest": 0.5, "base_point": 0.8,
        "tip_point": 0.85, "stalk": 0.08, "arrangement": "opposite", "leaves": 92, "side_leaves": 16,
        "side_shoots": 5, "side_length": 0.09, "tip_cluster": 0.0, "leaf_angle": 42, "droop": 0.05, "flatten": 0.0,
        "face_sky": 0.15, "disorder": 0.6, "level": 0.3, "fold": 0.12, "curl": 0.15, "roll": 0.9,
        "leaf_color": "#5b6a4a", "spring_color": "#75845a", "underside_color": "#b3baa6", "underside": 0.95,
        "translucency": 0.15, "gloss": 0.5, "veins": 9.0, "vein_contrast": 0.4, "autumn_colors": [],
        "stem_color": "#8a8574", "fruit": "olives", "fruit_seasons": ["summer", "autumn"], "fruit_color": "#4c5030",
        "ornament": 0.5, "twig_radius": 0.0016,
    },
    "pine": {
        **_CONIFER,
        "description": "Scots pine: long blue-green needles in pairs, in brushes toward the shoot ends; evergreen.",
        "leaf_type": "bundle", "bundle": 2, "needle_length": 0.058, "needle_width": 0.0015, "needles_per_cm": 17.0,
        "needle_angle": 42.0, "comb": 0.0, "needle_lift": 0.10, "sleeve_shoots": 3, "side_shoots": 7,
        "tip_rise": 0.45, "twig_radius": 0.004, "twig_tip_radius": 0.0026, "leaf_color": "#5a6c48",
        "spring_color": "#6c8050", "underside_color": "#8a9a86", "underside": 0.4, "stem_color": "#9a7a4c",
        "level": 0.6, "fruit": "cones", "fruit_seasons": ["spring", "summer", "autumn", "winter"], "ornament": 0.06,
        "fruit_color": "#6f5338", "bud_length": 0.013, "bud_width": 0.2, "bud_color": "#8a5a3a",
        "side_shoot_length": 0.7, "sleeve_shoot_length": 1.1, "twig_length": 0.18,
    },
    "spruce": {
        **_CONIFER,
        "description": "Norway spruce: short stiff dark needles around orange-brown shoots, hanging cones; evergreen.",
        "leaf_type": "needle", "needle_length": 0.018, "needle_width": 0.0013, "needles_per_cm": 20.0,
        "needle_angle": 55.0, "comb": 0.35, "needle_lift": 0.22, "sleeve_shoots": 5, "side_shoots": 4,
        "side_shoot_length": 0.75, "leaf_color": "#50693b", "spring_color": "#5f7f38", "underside_color": "#6f8468",
        "underside": 0.35, "stem_color": "#96683c", "fruit": "cones",
        "fruit_seasons": ["summer", "autumn", "winter"], "ornament": 0.03, "fruit_color": "#7d5a38",
        "bud_length": 0.006, "bud_color": "#8a5a34", "tip_rise": 0.15, "droop": 1.1, "sleeve_shoot_length": 1.9,
        "side_forks": 3, "twig_length": 0.16, "sprays": 24.0, "spray_length": 0.18, "spray_years": 22.0, "spray_clumps": 0.7,
    },
    "fir": {
        **_CONIFER,
        "description": "Silver fir: flat dark needles parted to both sides in level sprays, two white bands underneath; evergreen.",
        "leaf_type": "needle", "needle_length": 0.025, "needle_width": 0.0021, "needles_per_cm": 15.0,
        "needle_angle": 68.0, "comb": 0.85, "needle_lift": 0.10, "sleeve_shoots": 4, "side_shoots": 4,
        "side_shoot_length": 0.7, "level": 0.95, "leaf_color": "#445b38", "spring_color": "#6c8c40",
        "underside_color": "#a9b8ad", "underside": 0.95, "gloss": 0.6, "stem_color": "#7f7058", "bud_length": 0.005,
        "bud_color": "#7d4e34", "tip_rise": 0.05, "droop": 0.08, "sleeve_shoot_length": 1.4, "side_forks": 3,
        "twig_length": 0.16, "sprays": 24.0, "spray_length": 0.18, "spray_years": 24.0, "spray_clumps": 0.7,
    },
    "redwood": {
        **_CONIFER,
        "description": "Coast redwood: flat dark green sprays all along the boughs, hanging a little, some of them rust brown; evergreen.",
        "leaf_type": "needle", "needle_length": 0.018, "needle_width": 0.0021, "needles_per_cm": 15.0,
        "needle_angle": 62.0, "comb": 0.85, "needle_lift": 0.06, "sleeve_shoots": 4, "side_shoots": 5,
        "side_shoot_length": 0.7, "level": 0.9, "leaf_color": "#384d2e", "spring_color": "#6c8c40",
        "underside_color": "#63745a", "underside": 0.6, "gloss": 0.25, "translucency": 0.12, "stem_color": "#6f5c3c",
        "bud_length": 0.003, "bud_color": "#7d5a34", "tip_rise": 0.0, "droop": 0.6, "sleeve_shoot_length": 1.5,
        "side_forks": 3, "twig_length": 0.20, "sprays": 24.0, "spray_length": 0.30, "spray_years": 55.0,
        "spray_uneven": 0.6, "spray_clumps": 1.1, "spray_shoots": 7, "dying": 0.05,
    },
    "larch": {
        **_CONIFER,
        "description": "Larch: soft light-green needle tufts along thin hanging twigs; turns gold and falls in autumn.",
        "evergreen": False, "leaf_type": "tuft", "bundle": 30, "needle_length": 0.029, "needle_width": 0.0013,
        "tuft_spacing": 0.015, "sleeve_shoots": 5, "side_shoots": 5, "side_shoot_length": 0.8, "hang": 0.7,
        "level": 0.5, "leaf_color": "#637d42", "spring_color": "#8fb04c", "underside_color": "#7f9560",
        "underside": 0.3, "gloss": 0.2, "translucency": 0.45, "autumn_colors": ["#b79a38", "#cf9c2c", "#c7862a"],
        "stem_color": "#a58a5c", "twig_radius": 0.0022, "twig_tip_radius": 0.0011, "fruit": "cones",
        "fruit_seasons": ["summer", "autumn", "winter"], "ornament": 0.08, "fruit_color": "#6f5238",
        "bud_length": 0.003, "spring_size": 0.7, "tip_rise": 0.0, "sleeve_shoot_length": 1.8, "twig_length": 0.18,
    },
    "cypress": {
        **_CONIFER,
        "description": "Cypress and thuja: dense, dark, finely forked sprays of scale-covered shoots; evergreen.",
        "leaf_type": "scale", "needle_width": 0.002, "needle_angle": 42.0, "spray_spacing": 0.0055,
        "twig_length": 0.14, "side_shoots": 2, "sleeve_shoots": 7, "side_shoot_length": 0.75, "level": 0.3,
        "gloss": 0.3, "leaf_color": "#41573a", "spring_color": "#587040", "underside_color": "#4c6244",
        "underside": 0.2, "stem_color": "#6b5238", "bud_length": 0.0, "twig_radius": 0.002,
        "sleeve_shoot_length": 0.9, "sprays": 20.0, "spray_length": 0.14, "spray_years": 20.0, "spray_clumps": 0.4,
        "spray_uneven": 0.3, "dying": 0.02,
    },
}


def _resolve(spec: dict | str) -> tuple[str, FoliageParams]:
    """Preset name and full parameters for a spec: a name, or a dict of overrides with an optional "preset"."""
    spec = {"preset": spec} if isinstance(spec, str) else dict(spec)
    name = spec.pop("preset", "generic")
    if name not in PRESETS:
        raise ValueError(f"Unknown foliage preset {name!r}. Known: {sorted(PRESETS)}")
    values = {k: v for k, v in PRESETS[name].items() if k != "description"}
    values.update({k: v for k, v in spec.items() if k != "description"})
    return name, FoliageParams.from_dict(values)


def season_stage(p: FoliageParams, season: str) -> Stage:
    """What a season means for the geometry of a twig: leaf size, leaves lost, flowers, fruit."""
    if season not in SEASONS:
        raise ValueError(f"season={season!r} is not one of {SEASONS}")
    fruit = p.fruit if season in p.fruit_seasons else "none"
    stage = Stage(fruit=fruit)
    if p.evergreen:
        return stage
    if season == "spring":
        stage.leaf_scale = p.spring_size
        stage.leaf_share = p.spring_leaves if p.spring_size > 0 else 0.0
        stage.limp = 0.25
        stage.flowers = p.flowers
    elif season == "autumn":
        a = p.autumn_progress
        stage.leaf_share = 1.0 - 0.95 * np.clip((min(a, p.fall_limit) - 0.25) / 0.75, 0, 1) ** 1.8
        stage.limp = 0.15 + 0.35 * a
    elif season == "winter":
        stage.leaf_share = 0.0
    stage.buds = season in ("autumn", "winter") or p.leaf_type in NEEDLE_TYPES
    return stage


def _mix(p: FoliageParams, stage: Stage, kind: str) -> tuple[int, int]:
    """How many variants carry flowers or fruit, and how often to enter the plain ones.

    Instances are drawn evenly from the objects of a collection, so a small share of decorated
    twigs (cones on one twig in thirty) is made by listing the plain variants several times.
    """
    if stage.flowers == stage.fruit == "none" or kind in ("sleeve", "spray") or p.ornament <= 0:
        return 0, 1
    if stage.flowers == "cherry" or stage.fruit == "olives":
        return p.variants, 1   # here ornament sets the number per twig
    share = p.ornament * (1.0 if kind == "end" else 0.4)
    decorated = int(np.clip(round(share * p.variants), 1, p.variants))
    plain = p.variants - decorated
    if plain == 0:
        return decorated, 1
    return decorated, int(np.clip(round(decorated * (1 - share) / (share * plain)), 1, 25))


def _to_object(name: str, twig: TwigMesh, materials: dict[int, object], collection, copies: int = 1) -> None:
    """Blender objects from a twig mesh, with the attributes its shaders read. Copies share the mesh."""
    import bpy

    mesh = _to_mesh(name, twig.arrays(), materials)
    for i in range(copies):
        obj = bpy.data.objects.new(name if i == 0 else f"{name}_{i}", mesh)
        obj["gs_light"], obj["gs_rand"] = 0.75, 0.5   # used when a twig is rendered on its own
        collection.objects.link(obj)


def _to_mesh(name: str, data: dict, materials: dict[int, object]):
    """A Blender mesh from the arrays of a twig, with the attributes its shaders read."""
    import bpy

    tris = data["tris"].astype(np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(data["verts"]))
    mesh.loops.add(tris.size)
    mesh.polygons.add(len(tris))
    mesh.vertices.foreach_set("co", data["verts"].astype(np.float32).ravel())
    mesh.loops.foreach_set("vertex_index", tris.ravel())
    mesh.polygons.foreach_set("loop_start", np.arange(0, tris.size, 3, dtype=np.int32))
    uv = mesh.uv_layers.new(name="leaf_uv")
    uv.data.foreach_set("uv", data["uv"].astype(np.float32).ravel())
    for key, values in (("lf_rand", data["rand"]), ("lf_edge", data["edge"])):
        attr = mesh.attributes.new(key, "FLOAT", "POINT")
        attr.data.foreach_set("value", values.astype(np.float32))
    used = [k for k in materials if (data["mat"] == k).any()]
    if PART in used:
        attr = mesh.attributes.new("lf_color", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", data["color"].astype(np.float32).ravel())
    slot = {k: i for i, k in enumerate(used)}
    for k in used:
        mesh.materials.append(materials[k])
    mesh.polygons.foreach_set("material_index", np.array([slot[k] for k in data["mat"]], dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(tris), dtype=bool))
    mesh.update(calc_edges=True)
    return mesh


#: the parameters of sprays, which are models of their own and leave the other twigs as they are
SPRAYS = tuple(n for n, f in FoliageParams.__dataclass_fields__.items() if f.metadata.get("group") == "sprays")
# The options that only change how leaves take the light, and the words for them in the names of twigs.
LIGHT = {"natural_leaf_light": "natural", "grazing_sheen": "sheen", "pale_young_leaves": "pale", "dry_leaf_light": "dry", "turn_together": "together"}


def _model_key(p, seed: int, stage: str) -> str:
    """A short name for the twig models that these parameters make; the models' random numbers come from it too. What only says
    where twigs stand, how their leaves take the light or how many of them fall is left out, so it changes nothing else about
    the twigs."""
    shape = {k: v for k, v in p.to_dict().items() if k not in ("short_shoots", "short_shoot_wood", "fall_limit", "sun_leaves", "worn_leaves", *LIGHT, *SPRAYS)}
    return hashlib.sha1(json.dumps([shape, seed, stage], sort_keys=True).encode()).hexdigest()[:8]


def _light_name(p, season: str = "") -> str:
    """What sets twigs apart that differ only in how their leaves take the light and turn, in how many are left in autumn, or in their sprays."""
    words = [word if option != "grazing_sheen" else f"{word}{p.grazing_sheen:g}" for option, word in LIGHT.items()
             if getattr(p, option) and (p.natural_leaf_light or option == "turn_together")]
    words += [f"{word}{value:.2g}" for word, value in (("sun", p.sun_leaves), ("worn", p.worn_leaves)) if value > 0.0]
    if season == "autumn" and p.fall_limit < p.autumn_progress:
        words.append(f"kept{p.fall_limit:g}")
    if p.sprays > 0.0:
        own = {k: getattr(p, k) for k in ("spray_length", "spray_shoots", "spray_variation", "dying", "dying_color")}
        words.append("s" + hashlib.sha1(json.dumps(own, sort_keys=True).encode()).hexdigest()[:6])
    return "".join("_" + word for word in words)


def _kinds(p) -> tuple:
    """The kinds of twig that a foliage is made of."""
    if p.leaf_type not in NEEDLE_TYPES:
        return "end", "side"
    return ("end", "sleeve", "spray") if p.sprays > 0.0 else ("end", "sleeve")


def make_twigs(spec: dict | str, seed: int = 0, season: str = "summer") -> dict:
    """Build the twig models for one kind of foliage.

    ``spec`` is a preset name, or ``{"preset": name, ...FoliageParams overrides}``. Returns the
    collections of variants (``end``, ``side`` or ``sleeve`` and ``spray``), how the tree should place them
    (``side_density``, ``short_shoots``, ``short_shoot_wood``, ``side_angle``, ``level``, ``scale``, ``sleeve_unit``, and all
    parameters as ``params`` for sprays) and a ``report``. With ``detail`` "far" there are no models in the file: ``far`` has
    what far.py makes the one mesh of a tree from.
    A second call with the same arguments returns the collections already in the file.
    """
    import bpy

    from . import leaf_shading as shading
    from .build import hidden_collection

    t0 = time.time()
    name, p = _resolve(spec)
    stage = season_stage(p, season)
    key = _model_key(p, seed, season)
    label = f"geosky_{name}_{season}_{key}{_light_name(p, season)}"
    conifer = p.leaf_type in NEEDLE_TYPES
    kinds = _kinds(p)
    result = {"end": None, "side": None, "sleeve": None, "spray": None, "params": p, "side_density": p.side_density, "side_angle": p.side_angle,
              "level": p.level, "scale": p.scale, "short_shoots": p.short_shoots, "short_shoot_wood": p.short_shoot_wood}
    if conifer:
        result["sleeve_unit"] = p.sleeve_unit
    ready = [bpy.data.collections.get(f"{label}_{k}") for k in kinds]
    if all(c is not None and len(c.objects) for c in ready):
        result.update(dict(zip(kinds, ready)))
        result["report"] = json.loads(ready[0]["geosky_report"])
        return result

    autumn = p.autumn_progress if season == "autumn" and not p.evergreen else 0.0
    fresh = season == "spring" and not p.evergreen
    base = hex_rgb(p.spring_color if fresh else p.leaf_color)
    if p.detail == "far":
        made = bpy.data.materials.get(label + "_leaf") or shading.leaf_material(label + "_leaf", p, base, autumn, fresh=fresh)
        result.update(far={"material": made, "share": stage.leaf_share, "models": None if conifer else far.leaf_models(p, stage, seed)},
                      report={"preset": name, "season": season, "detail": p.detail, "notes": list(p.notes)})
        return result
    materials = {LEAF: shading.leaf_material(label + "_leaf", p, base, autumn, fresh=fresh),
                 STEM: shading.stem_material(label + "_stem", p),
                 PETAL: shading.petal_material(label + "_petal", p),
                 PART: shading.part_material(label + "_part")}
    report = {"preset": name, "season": season, "detail": p.detail, "notes": list(p.notes)}
    for number, kind in enumerate(kinds):
        coll = hidden_collection(f"{label}_{kind}")
        stats = []
        decorated, copies = _mix(p, stage, kind)
        for i in range(p.variants):
            rng = np.random.default_rng([seed, number, i, int(key[:6], 16)])
            builder = TwigBuilder(p, stage, rng, decorate=i < decorated)
            twig = getattr(builder, MAKERS[kind])(i)
            if twig.triangle_count == 0:
                twig.add(np.zeros((3, 3)), [(0, 1, 2)], np.zeros((3, 2)), STEM)   # an empty instance
            _to_object(f"{label}_{kind}_{i}", twig, materials, coll, copies=1 if i < decorated else copies)
            stats.append((twig.leaf_count, twig.triangle_count, round(float(twig.leaf_area), 4)))
        report[kind] = {"leaves": [s[0] for s in stats], "triangles": [s[1] for s in stats],
                        "leaf_area_m2": [s[2] for s in stats]}
        result[kind] = coll
    for k, mat in materials.items():
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    report["build_seconds"] = round(time.time() - t0, 2)
    result["end"]["geosky_report"] = json.dumps(report)
    result["report"] = report
    return result


class YearTwigs:
    """The twigs of one kind of foliage at every stage of the year.

    Each variant is modeled once, with its leaves, the buds under them, flowers and fruit. The
    stages (leaves unfolding in ``OPENING`` steps, then falling one by one) are cut from that model
    when a twig first needs them and kept, so a sequence of pictures gets quicker as it goes.
    ``placement`` holds what :class:`~geosky.trees.leaf_year.Crown` needs to place the twigs.
    """

    OPENING = 24

    def __init__(self, spec: dict | str, seed: int = 0):
        from . import leaf_shading as shading

        self.name, self.p = _resolve(spec)
        self.seed = seed
        p = self.p
        if p.detail == "far" and not (p.evergreen and p.leaf_type in NEEDLE_TYPES):
            p.detail = "low"                    # leaves that open and fall on days of their own need models
        key = _model_key(p, seed, "year")
        self.label = f"geosky_{self.name}_year_{key}{_light_name(p)}"
        conifer = p.leaf_type in NEEDLE_TYPES
        self.kinds = {{"end": END, "side": SIDE, "sleeve": SLEEVE, "spray": SPRAY}[word]: word for word in _kinds(p)}
        self.placement = {"side_density": p.side_density, "side_angle": p.side_angle, "level": p.level, "scale": p.scale,
                          "short_shoots": p.short_shoots, "short_shoot_wood": p.short_shoot_wood,
                          "sleeve": True if conifer else None, "sleeve_unit": p.sleeve_unit if conifer else None,
                          "sprays": p if conifer and (p.sprays > 0.0 or p.detail == "far") else None}
        self.materials = {LEAF: shading.leaf_material(self.label + "_leaf", p, hex_rgb(p.leaf_color), None),
                          STEM: shading.stem_material(self.label + "_stem", p),
                          PETAL: shading.petal_material(self.label + "_petal", p),
                          PART: shading.part_material(self.label + "_part")}
        stage = Stage(whole_year=True, buds=conifer, flowers=p.flowers, fruit=p.fruit)
        #: per kind and variant: the arrays of the full model and the list of its leaves
        self.models: dict[int, list[tuple]] = {}
        self._made: dict[str, object] = {}
        if p.detail == "far":
            return
        for number, (kind, word) in enumerate(self.kinds.items()):
            self.models[kind] = []
            for i in range(p.variants):
                rng = np.random.default_rng([seed, number, i, int(key[:6], 16)])
                builder = TwigBuilder(p, stage, rng, decorate=True, bud_rng=np.random.default_rng([seed, number, i, 77]))
                twig = getattr(builder, MAKERS[word])(i)
                self.models[kind].append((twig.arrays(), twig.leaves))

    def _model(self, name: str, kind: int, variant: int, step: int, fallen: int, flowers: int, fruit: bool):
        """The Blender object for one stage of one variant, made on first use."""
        import bpy

        obj = self._made.get(name)
        if obj is None:
            twig, leaves = self.models[kind][variant]
            data = dress(twig, leaves, step / self.OPENING, fallen, flowers / 8.0, fruit)
            if len(data["tris"]) == 0:
                data = {k: (np.zeros((3, *v.shape[1:]), v.dtype) if k not in ("tris", "uv", "mat") else v) for k, v in data.items()}
                data.update(tris=np.array([[0, 1, 2]]), uv=np.zeros((1, 3, 2)), mat=np.array([STEM]))   # an empty instance
            obj = self._made[name] = bpy.data.objects.new(name, _to_mesh(name, data, self.materials))
            obj.use_fake_user = True    # it is kept between moments at which no twig shows it
        return obj

    def place(self, name: str, points, keys: np.ndarray, state: dict, season: str = "summer", collection=None, shade: dict | None = None) -> list:
        """Instancers for the twigs ``points`` (TwigPoints) at the stage given by ``state`` (see ``Crown.leaves``).

        ``keys`` are the lasting numbers of the twigs, which decide the variant each one shows.
        ``season`` is the word for the time of year; it says whether fruit is on the tree.
        ``shade`` has the tone of every twig and how far it has died, for conifers with sprays.
        """
        import bpy

        from . import build as tbuild

        p, objects = self.p, []
        if p.detail == "far":
            obj = tbuild.mesh_object(name + "_foliage", far.sprays(points, p, self.seed, {**(shade or {}), "gs_young": state["young"]}),
                                     collection=collection, smooth=False, uv_name="leaf_uv")
            obj.data.materials.append(self.materials[LEAF])
            return [obj]
        # flowers open with the first leaves and are over when the leaves are full grown
        bloom = np.sin(np.pi * np.clip(state["opened"] * 1.15, 0.0, 1.0)) ** 0.6 if p.flowers != "none" else np.zeros(len(points))
        # for cherry blossom and olives ``ornament`` sets the number per twig, and every twig carries them
        ornate = (unit_hash(keys, 83_000_249) < p.ornament) | (p.flowers == "cherry" or p.fruit == "olives")
        fruit = ornate & (p.fruit != "none" and season in p.fruit_seasons)
        for kind in self.kinds:
            chosen = np.nonzero(points.kind == kind)[0]
            if len(chosen) == 0:
                continue
            count = np.array([len(leaves) for _, leaves in self.models[kind]])
            variant = np.minimum((unit_hash(keys[chosen], 89_000_267) * len(count)).astype(np.int64), len(count) - 1)
            step = np.rint(state["opened"][chosen] * self.OPENING).astype(np.int64)
            fallen = np.floor(state["fallen"][chosen] * count[variant] + 0.5).astype(np.int64)
            bare = fallen >= count[variant]             # a twig that has lost every leaf looks like one yet to open
            step, fallen = np.where(bare, 0, step), np.where(bare, 0, fallen)
            flowers = np.rint(np.where(ornate[chosen], bloom[chosen], 0.0) * 8).astype(np.int64)
            table = np.stack([variant, step, fallen, flowers, fruit[chosen].astype(np.int64)], axis=1)
            stages, which = np.unique(table, axis=0, return_inverse=True)
            library = bpy.data.collections.new(f"{name}_{self.kinds[kind]}_stages")
            names = []
            for v, s, f, fl, fr in stages:
                label = f"{self.label}_{self.kinds[kind]}_{v:02d}_{s:02d}_{f:03d}_{fl}{fr}"
                library.objects.link(self._model(label, kind, int(v), int(s), int(f), int(fl), bool(fr)))
                names.append(label)
            # instances are picked by the alphabetical place of their model in the collection
            place = np.empty(len(names), np.int64)
            place[np.argsort(names)] = np.arange(len(names))
            obj = tbuild.twig_instancer(f"{name}_{self.kinds[kind]}_twigs", points, points.kind == kind, library, collection=collection,
                                        sleeve_unit=self.placement["sleeve_unit"] if kind == SLEEVE else None)
            values = {"gs_turned": state["turned"][chosen], "gs_young": state["young"][chosen], **{k: v[chosen] for k, v in (shade or {}).items()}}
            obj.data.attributes["gs_variant"].data.foreach_set("value", place[which.ravel()].astype(np.int32))
            for key, v in values.items():
                obj.data.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", v.astype(np.float32))
            objects.append(obj)
        return objects


def describe() -> list[dict]:
    """The parameter table: name, default, range, group and meaning of each foliage parameter."""
    return FoliageParams().describe()
