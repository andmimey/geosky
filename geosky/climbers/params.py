"""What can be set about a climber. ``ClimberParams().describe()`` returns the whole table."""

from __future__ import annotations

from dataclasses import dataclass

from ..paramset import P as _P, ParamSet

#: where a species is at home; the words every part of geosky uses for this
ENVIRONMENTS = ("forest", "meadow", "mountain", "desert", "tundra", "wetland", "coast", "ocean", "city")


def P(default, lo=None, hi=None, doc: str = "", group: str = "growth", choices=None):
    return _P(default, lo, hi, doc, group, choices)


@dataclass
class ClimberParams(ParamSet):
    # ------------------------------------------------------------------ holding on
    hold: str = P("cling", doc="How it climbs. cling: rootlets or pads that hold on to any surface, so it goes straight up walls and thick trunks (ivy, Virginia creeper). twine: the shoot winds round a stem and cannot climb a wall or a trunk thicker than grasp allows (wisteria, honeysuckle).", group="hold", choices=("cling", "twine"))
    grasp: float = P(0.17, 0.005, 0.6, "Radius in meters of the thickest stem a twiner can wind round. On anything thicker, or on a wall, it only leans and falls over.", "hold")
    pitch: float = P(48.0, 15.0, 80.0, "How steeply a twiner winds, in degrees from level. 30 lies in close coils, 65 is a long stretched screw.", "hold")
    hand: float = P(1.0, -1.0, 1.0, "Which way a twiner winds, seen from above as it rises: 1 counterclockwise (Chinese wisteria, bindweed), -1 clockwise (Japanese wisteria, honeysuckle, hop).", "hold")

    # ---------------------------------------------------------------------- growth
    shoot_length: float = P(0.8, 0.05, 8.0, "Length in meters that a strong shoot adds in one year once the plant is established.")
    settle: float = P(3.0, 0.5, 10.0, "Years until a young plant grows at full speed. Climbers spend their first years on roots.")
    max_height: float = P(20.0, 0.3, 60.0, "Height in meters above its foot where upward growth stops.")
    spacing: float = P(0.05, 0.015, 0.6, "Distance in meters between neighboring shoots once a place is covered. The first thing to lower when the support shows through, and the main cost: half the spacing is twice the stem and twice the leaves.")
    branching: float = P(0.5, 0.0, 1.0, "Share of the free places beside older stems where a side shoot starts each year. Low leaves single ropes on a bare support, high closes the cover quickly.")
    side_angle: float = P(45.0, 10.0, 90.0, "Angle in degrees at which a side shoot leaves its stem.")
    side_vigor: float = P(0.7, 0.1, 1.2, "Length of a side shoot compared with the shoot it comes from.")
    climb: float = P(1.0, -0.5, 3.0, "How strongly shoots head upward. 0 spreads evenly in every direction, 2 makes straight parallel ropes.")
    wander: float = P(0.5, 0.0, 2.0, "How much shoots weave from side to side.")
    shade_tolerance: float = P(0.8, 0.0, 1.0, "How well it grows in the shade. 1 as well as in the open; at 0.2 it hardly moves on a trunk under a dense crown. In the sun it makes no difference.")
    leaders: int = P(2, 1, 12, "Shoots that a plant sends up from its foot.")

    thinnest: float = P(0.05, 0.004, 0.3, "Radius in meters of the thinnest branches it follows. Ivy stays on the trunk and the heavy limbs, and hangs where it runs off them.", "hold")

    # ------------------------------------------------------------- shoots in the air
    loose: float = P(0.04, 0.0, 1.0, "Share of side shoots that let go of the support and hang or stand out from it.", "air")
    loose_length: float = P(0.6, 0.0, 6.0, "Length in meters that a loose shoot reaches over the years.", "air")
    stiff: float = P(0.3, 0.03, 3.0, "Length in meters over which a loose shoot bends over under its own weight. 0.15 hangs like a curtain, 1 arches out.", "air")
    bush: float = P(0.0, 0.0, 2.0, "Length in meters of the self-supporting flowering shoots that some climbers grow at the top, out in the light. They thicken old ivy into a bush. 0 for none.", "air")
    bush_from: float = P(10.0, 0.0, 60.0, "Age in years at which the first of them appear.", "air")

    # ------------------------------------------------------------------------ stems
    tip_radius: float = P(0.0013, 0.0003, 0.01, "Radius in meters of a stem at its growing tip.", "stems")
    girth: float = P(0.12, 0.0, 2.0, "Wood laid down for every square meter of leaf in a year, in square centimeters of stem. This is what makes old stems thick: raise it if a 40-year-old ivy still has stems like string.", "stems")
    fuse: float = P(0.45, 0.0, 1.0, "How far a stem that clings is flattened against its support and grown onto it. 0 lies on it like a hose, 0.8 is half sunk in.", "stems")
    holdfast: str = P("rootlets", doc="What is drawn between stem and support: rootlets (the brown fringe of ivy), pads (the small branched tendrils of Virginia creeper) or none.", group="stems", choices=("none", "rootlets", "pads"))

    # ----------------------------------------------------------------------- leaves
    internode: float = P(0.04, 0.01, 0.4, "Distance in meters between leaves along a shoot.", "leaves")
    evergreen: bool = P(False, doc="True keeps every leaf for leaf_life years; false drops all of them each autumn.", group="leaves")
    leaf_life: float = P(2.6, 0.5, 8.0, "Years a leaf lives on an evergreen. More gives a deeper coat of leaves.", "leaves")
    spurs: float = P(0.7, 0.0, 1.0, "Share of the old leaf places that carry leaves again in later years, on short side shoots. What keeps an old wall covered.", "leaves")
    spur_life: float = P(12.0, 1.0, 60.0, "Years such a place stays alive, on average.", "leaves")
    spur_leaves: int = P(2, 1, 6, "Leaves at such a place.", "leaves")
    stalk: float = P(1.0, 0.1, 3.0, "Leaf stalks compared with the length of the blade. Long stalks bring every leaf out into the light and close the cover.", "leaves")
    tilt: float = P(0.45, 0.0, 1.0, "How far leaves turn from the support toward the light. 0 lies flat against the wall, 1 faces the brightest sky.", "leaves")
    hang: float = P(0.7, 0.0, 1.0, "How strongly leaf tips point down, as on a tiled roof. 0 lets them point anywhere.", "leaves")
    stand: float = P(0.2, 0.0, 1.0, "How far leaves stand away from the support. 0 lies along it, 0.8 points outward, as the long feathery leaves of wisteria do.", "leaves")
    disorder: float = P(0.35, 0.0, 1.5, "Random turn of each leaf. Raise it if the cover looks combed.", "leaves")
    size_variation: float = P(0.22, 0.0, 0.6, "Random spread of leaf size.", "leaves")

    # ---------------------------------------------------------------------- flowers
    flowers: str = P("none", doc="racemes: long hanging clusters of pea flowers in spring, for wisteria.", group="flowers", choices=("none", "racemes"))
    flowers_from: float = P(5.0, 0.0, 40.0, "Age in years at which it first flowers.", "flowers")
    flowering: float = P(0.5, 0.0, 1.0, "Share of the older leaf places that carry a flower cluster.", "flowers")
    flower_length: float = P(0.24, 0.03, 1.0, "Length of a flower cluster in meters.", "flowers")

    # ------------------------------------------------------------------------- year
    calendar: str = P("ivy", doc="When it grows, turns and sheds: ivy (evergreen, grows from late April to September), creeper (turns early and is bare by late November), wisteria (flowers in early May with the first leaves, turns late).", group="year", choices=("ivy", "creeper", "wisteria"))

    # ------------------------------------------------------------------------- cost
    simplify: float = P(0.0, 0.0, 0.97, "For a climber seen from far off: share of the leaves left out, with the others drawn larger so that they cover as much. At 0.8 a tree 40 m away looks the same but for a little more bark showing. Growth does not change.", "cost")
