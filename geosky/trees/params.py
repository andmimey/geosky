"""Tree growth parameters.

Every parameter is a plain number or word with a documented meaning and range, so that a
person or an AI agent can reason about what to change. ``TreeParams.describe()`` returns the
whole table; ``geosky params`` prints it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..paramset import P as _P, ParamSet


def P(default, lo=None, hi=None, doc: str = "", group: str = "growth", choices=None):
    return _P(default, lo, hi, doc, group, choices)


@dataclass
class TreeParams(ParamSet):
    # ------------------------------------------------------------------ growth
    shoot_length: float = P(0.5, 0.05, 2.5, "Length in meters that a vigorous shoot in full light adds in one year.")
    node_spacing: float = P(0.12, 0.03, 0.5, "Distance in meters between nodes, the places where side buds sit. Smaller is finer and slower.")
    vigor: float = P(1.0, 0.3, 3.0, "Growth resource per unit of light caught. Above 1, half-shaded shoots still grow at full length.")
    max_height: float = P(25.0, 0.5, 120.0, "Height in meters where upward growth stops; growth slows as the tree nears it.")
    reach: float = P(6.0, 0.3, 40.0, "Distance from the trunk, measured along a branch in meters, at which its shoots have slowed to half. Sets how far the crown spreads: the crown radius ends up a little larger than this.")
    side_vigor: float = P(0.8, 0.15, 1.4, "Growth of a side branch compared with the axis it grows from, in equal light. Near 1, side branches keep pace and the tree spreads into a round crown with heavy limbs (oak, plane). Around 0.5 there is one clear leader with shorter side branches (spruce, young poplar). Below 0.35 the leader dominates completely. Above 1 the side branches outgrow the leader (shrubs, flat-topped trees).")
    twig_vigor: float | None = P(None, 0.15, 1.4, "The same ratio for every further level of branching (a branch's side shoots, their side shoots, and so on). Leave empty to use side_vigor. Conifers want a low side_vigor (0.3 to 0.45) with a higher twig_vigor (0.6 to 0.8), so that branches stay short but fill out.")
    side_vigor_mature: float | None = P(None, 0.15, 1.4, "Value that side_vigor drifts to by maturity_age. Leave empty to keep it constant. Most broadleaf trees lose their single leader with age: start near 0.6 and end near 1.")
    maturity_age: float = P(30.0, 3.0, 200.0, "Age in years by which side_vigor has reached side_vigor_mature.")
    irregularity: float = P(0.25, 0.0, 0.8, "How unequal the branches are. Every branch gets its own growth rate, partly passed on to its side branches, so some limbs run ahead and others lag. 0 gives a smooth, even outline like a clipped dome; 0.3 the lumpy outline of a real crown; 0.6 a ragged one.")

    # ---------------------------------------------------------------- branching
    phyllotaxis: str = P("spiral", doc="How buds are arranged along a shoot: spiral (one per node, 137.5 degrees apart: oak, birch, poplar), distichous (one per node, alternating left and right in a plane: beech, elm, linden), opposite (pairs, each pair turned 90 degrees: maple, ash, horse chestnut), whorled (a ring of buds at the end of each year's shoot: pine, spruce, fir).", group="branching", choices=("spiral", "distichous", "opposite", "whorled"))
    whorl_count: int = P(5, 2, 9, "Buds per whorl on the trunk, for whorled phyllotaxis.", "branching")
    whorl_count_lateral: int = P(2, 1, 6, "Buds per whorl on side branches, for whorled phyllotaxis. 2 gives the flat fans of spruce and fir.", "branching")
    interwhorl: float = P(0.0, 0.0, 1.0, "For whorled trees, chance of an extra bud on nodes between whorls.", "branching")
    branch_angle: float = P(55.0, 10.0, 110.0, "Angle in degrees between a new side shoot and its parent. 90 is square to the parent.", "branching")
    branch_angle_variation: float = P(8.0, 0.0, 40.0, "Random spread of the branch angle, in degrees.", "branching")
    branch_chance: float = P(0.5, 0.0, 1.0, "Chance that a bud with enough vigor opens into a side shoot.", "branching")
    acrotony: float = P(0.6, -1.0, 1.0, "Where along a year's shoot the side branches form. 1: only near the tip, which gives tiers (most trees). 0: evenly. -1: near the base (shrubs).", "branching")
    break_threshold: float = P(0.3, 0.02, 1.0, "Light a dormant bud needs before it can open, as a fraction of full light. Higher keeps the inside of the crown bare.", "branching")
    bud_life: int = P(3, 1, 40, "Years a dormant bud stays able to open.", "branching")
    apical_death: float = P(0.02, 0.0, 1.0, "Yearly chance that the bud at a shoot tip dies (frost, flowering). A side shoot then takes over, giving forked, zigzag branches.", "branching")
    lateral_planar: float = P(0.0, 0.0, 1.0, "How much side branches keep their own side shoots in a flat, level plane. 1 gives flat sprays (beech, spruce); 0 lets them point any way.", "branching")

    # ---------------------------------------------------------------- direction
    leader_upward: float = P(2.0, 0.0, 6.0, "How strongly the trunk leader turns back to vertical, per meter grown.", "direction")
    upward: float = P(0.4, -4.0, 4.0, "How strongly side branches turn upward as they grow, per meter. Negative makes them turn down (weeping forms).", "direction")
    phototropism: float = P(0.6, 0.0, 4.0, "How strongly shaded shoots turn toward the brightest sky, per meter.", "direction")
    horizontal: float = P(0.0, 0.0, 4.0, "How strongly side branches turn level, per meter. Gives the layered look of cedar, fir or dogwood.", "direction")
    weeping: float = P(0.0, 0.0, 6.0, "How strongly the finer branches turn downward as they grow, per meter. The trunk and main limbs still rise, so 1.5 to 3 gives hanging curtains of shoots (weeping willow, weeping birch).", "direction")
    weeping_order: int = P(2, 1, 6, "Branching level from which weeping applies: 1 is every branch off the trunk, 2 their side branches, and so on.", "direction")
    gnarl: float = P(0.15, 0.0, 1.5, "Random change of direction from node to node. 0 is ruler straight; 0.5 is twisted like an old oak or olive.", "direction")

    # -------------------------------------------------------------------- light
    shade_cast: float = P(0.30, 0.02, 2.0, "How much shade a meter of leafy shoot casts (leaf area times extinction, m2 per m). Higher gives a hollow crown with leaves only on the outside.", "light")
    leaf_years: int = P(1, 1, 8, "Years a shoot keeps its foliage. 1 for deciduous trees; 3 to 6 for conifers and other evergreens.", "light")
    shed_threshold: float = P(0.15, 0.0, 0.8, "A branch whose leaves get less than this fraction of full light is dropped. Low (0.05 to 0.1) for shade-tolerant, dense trees such as beech and fir; high (0.25 to 0.4) for light-demanding, open trees such as birch, pine and larch.", "light")
    shed_patience: int = P(2, 1, 10, "Years a branch may stay below shed_threshold before it is dropped.", "light")
    clear_trunk: float = P(1.8, 0.0, 30.0, "Height in meters below which branches on the trunk are removed, as on street trees or where deer browse.", "light")
    ground_clearance: float = P(1.0, 0.0, 6.0, "Branches that hang lower than this above the ground are trimmed back, as grazing animals or a mower would. 0 lets the crown sweep the ground.", "light")
    light_cell: float = P(0.3, 0.1, 1.0, "Size in meters of the cells used to work out shade. Advanced.", "light")

    # --------------------------------------------------------------------- wood
    tip_radius: float = P(0.003, 0.0006, 0.012, "Radius in meters of a shoot tip.", "wood")
    pipe_exponent: float = P(2.4, 1.8, 3.2, "How branch cross-sections add up where they join: r_parent^n = sum of r_child^n. 2 gives thick trunks, 3 slender ones.", "wood")
    taper: float = P(0.6, 0.0, 6.0, "Extra thickening along a shoot's length, as the cross-section of this many tips per meter.", "wood")
    girth_gain: float = P(0.06, 0.0, 0.3, "Share of a branch's working cross-section that turns into permanent wood each year. It keeps old and pruned trees thickening after their crown has stopped growing.", "wood")
    stiffness: float = P(8.0, 0.2, 16.0, "Stiffness of green wood in GPa. Lower lets branches sag more under their own weight.", "wood")
    wood_density: float = P(900.0, 300.0, 1300.0, "Density of green wood in kg per m3.", "wood")
    leaf_load: float = P(0.06, 0.0, 1.0, "Weight of foliage, in kg per meter of leafy shoot.", "wood")
    sag: float = P(0.5, 0.0, 20.0, "Multiplier on bending under weight. 0 switches sagging off; 1 is plain beam bending; above 1 for weeping forms. Trees resist some of the load with reaction wood, so values below 1 are normal.", "wood")
    trunk_sag: float = P(0.1, 0.0, 1.0, "How much of the sag applies to the trunk. Trunks hold themselves upright with reaction wood, so this is small.", "wood")
