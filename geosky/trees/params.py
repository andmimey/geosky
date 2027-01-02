"""Tree growth parameters.

Every parameter is a plain number or word with a documented meaning and range, so that a
person or an AI agent can reason about what to change. ``TreeParams.describe()`` returns the
whole table; ``geosky params`` prints it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from ..paramset import P as _P, ParamSet


def P(default, lo=None, hi=None, doc: str = "", group: str = "growth", choices=None):
    return _P(default, lo, hi, doc, group, choices)


#: settled when the tree is planted, so a stage cannot change them
PLANTING = ("stages", "lean", "lean_azimuth", "light_cell", "calendar")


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
    apical_control: float = P(0.0, -1.0, 1.0, "Which end of the whole crown gets the growth. Above 0 the top is favored and the lowest branches weaken, for a tall tree with a narrow foot. Below 0 the base is favored: the leader slows and low branches catch up with it, for a shrub or a small tree with many low stems (set clear_trunk and ground_clearance to 0 as well, or the low stems are trimmed away). 0 leaves it to light and side_vigor. acrotony does the same within a single year's shoot.")
    stages: list = P([], doc="Changes with age: a list of {\"from_age\": years, \"params\": {...}} entries, usually written as the key stages of the tree itself. From that age on the tree grows by the new values; what has grown stays. Add \"over\": years to let numbers drift to their new values instead of switching at once. Later entries win. Use it for a tree that shoots up when young and spreads later, or one whose life gets harder.")

    # ----------------------------------------------------------------- old age
    full_grown: int = P(45, 5, 400, "Age in years at which the tree has about its full size and begins to grow old. Up to then nothing else in this group acts. From then on, over about a third of that time again, its shoots get short and are renewed in place, every limb settles at a size of its own, limbs are lost now and then, and the trunk thickens slowly. Set it above the age of the tree to have it grow on as a young one.", "old age")
    character: float = P(1.0, 0.0, 2.0, "How far an old tree stands apart from others of its species: one is taller, another broader, one has most of its crown on one side, as where a neighbor stood once, or leans. What it is follows from the seed. 0 makes all alike, 1 is the difference between neighbors in a park, 2 gives odd ones.", "old age")
    broken_crown: float = P(1.0, 0.0, 2.0, "How much the crown of an old tree breaks up into the crowns of its limbs, each a mound of its own with gaps between them. 0 keeps the even dome of a young tree, 1 is the outline of an old tree in the open, 2 a ragged one. irregularity does the same for the growth of young branches.", "old age")
    clear_bole: float = P(0.0, 0.0, 0.8, "Share of its height up to which the trunk of an old tree has lost its branches: 0 for crowns that stay low in the open, such as oak, beech and spruce, a third for an old Scots pine. The crown does not begin at one height all around. clear_trunk does the same at a height in meters, for young trees too.", "old age")
    lost_limbs: float = P(2.0, 0.0, 20.0, "Large limbs that an old tree loses to storms in a hundred years. Each leaves a window in the crown that closes only in part. Which and when follows from the seed. 0 for a tree that nothing happened to, 2 to 4 for most, 8 for an exposed place.", "old age")
    dead_wood: float = P(0.0, 0.0, 1.0, "Share of the branches that die on an old tree, thick or thin, that stay on it bare: twigs for a few years, limbs for some decades, dropping from their thin ends inward. At 0 what dies falls, and so do long thin twigs with only a leaf or two at the end, which look like wire against the sky. 0.3 leaves a few snags in a full crown; 1 together with lost_limbs of 6 or more makes a ragged veteran with a dead top.", "old age")
    ring_width: float = P(0.0022, 0.0005, 0.02, "Most that the trunk of an old tree grows in radius in a year, in meters; its limbs grow less. A young tree thickens with its crown, faster than this.", "old age")

    # ---------------------------------------------------------------- branching
    phyllotaxis: str = P("spiral", doc="How buds are arranged along a shoot: spiral (one per node, 137.5 degrees apart: oak, birch, poplar), distichous (one per node, alternating left and right in a plane: beech, elm, linden), opposite (pairs, each pair turned 90 degrees: maple, ash, horse chestnut), whorled (a ring of buds at the end of each year's shoot: pine, spruce, fir).", group="branching", choices=("spiral", "distichous", "opposite", "whorled"))
    whorl_count: int = P(5, 2, 9, "Buds per whorl on the trunk, for whorled phyllotaxis.", "branching")
    whorl_count_lateral: int = P(2, 1, 6, "Buds per whorl on side branches, for whorled phyllotaxis. 2 gives the flat fans of spruce and fir.", "branching")
    interwhorl: float = P(0.0, 0.0, 1.0, "For whorled trees, chance of an extra bud on nodes between whorls.", "branching")
    branch_angle: float = P(55.0, 10.0, 110.0, "Angle in degrees between a new side shoot and its parent. 90 is square to the parent.", "branching")
    branch_angle_variation: float = P(8.0, 0.0, 40.0, "Random spread of the branch angle, in degrees.", "branching")
    budbreak: float = P(0.5, 0.0, 1.0, "Share of side buds that break into a shoot in a year, among those with enough light. Low keeps long clean branches with few forks; high makes a twiggy crown.", "branching")
    acrotony: float = P(0.6, -1.0, 1.0, "Where along a year's shoot the side branches form. 1: only near the tip, which gives tiers (most trees). 0: evenly. -1: near the base (shrubs).", "branching")
    break_threshold: float = P(0.3, 0.02, 1.0, "Light a dormant bud needs before it can open, as a fraction of full light. Higher keeps the inside of the crown bare.", "branching")
    bud_longevity: int = P(4, 1, 60, "Years a side bud can wait before it opens. Its chance halves with every year of waiting, so high numbers matter mostly after a cut, when old buds are called on.", "branching")
    tip_abortion: float = P(0.02, 0.0, 1.0, "Yearly share of shoot tips that abort. The nearest living side bud then carries the branch on, which gives the forked, zigzag limbs of oak, linden and elm. In an old crown, where shoots are short, that takes renewal. 0 keeps every axis running straight.", "branching")
    renewal: float | None = P(None, 0.0, 1.0, "How well a crown that has reached its size renews its twigs. Its yearly shoots are then so short that side buds no longer open, while shoot tips go on dying (tip_abortion, shade), so over the decades it would thin out to bare limbs, the outermost and lowest first. With renewal side buds go on opening into short shoots. Leave it empty and it comes by itself once the tree is full_grown. A number holds for the whole life: 0 lets an old crown open up to bare limbs, 0.5 to 0.8 gives a full crown with windows, 1 a dense one.", "branching")
    epicormic: float = P(0.0, 0.0, 1.0, "How readily old wood on the trunk and limbs sprouts when light suddenly reaches shaded bark (a neighbor falls, the crown is cut) or the crown above dies back. 0.7 to 1 for trees that sprout freely (oak, linden, plane, eucalyptus, willow, elm), 0.1 to 0.3 for ash, birch and maple, 0 for beech and most conifers. Coast redwood is the conifer that sprouts. The sprouts are not held to clear_trunk (a lift event takes them off), but ground_clearance trims those near the ground.", "branching")
    lateral_planar: float = P(0.0, 0.0, 1.0, "How much side branches keep their own side shoots in a flat, level plane. 1 gives flat sprays (beech, spruce); 0 lets them point any way.", "branching")

    # ---------------------------------------------------------------- direction
    leader_upward: float = P(2.0, 0.0, 6.0, "How strongly the trunk leader turns back to vertical, per meter grown.", "direction")
    lean: float = P(0.0, 0.0, 75.0, "Angle from vertical, in degrees, at which the tree starts out, as on a steep bank or after being pushed over. The leader then turns back to vertical as it grows and leaves a curved butt. How long the curve is depends on leader_upward: at 2 it is over within a meter or two, at 0.4 it takes several meters, at 0.1 the whole trunk leans.", "direction")
    lean_azimuth: float = P(0.0, 0.0, 360.0, "Compass bearing the tree leans toward: 0 north, 90 east, 180 south, 270 west. Only matters with lean.", "direction")
    upward: float = P(0.4, -4.0, 4.0, "How strongly side branches turn upward as they grow, per meter. Negative makes them turn down (weeping forms).", "direction")
    phototropism: float = P(0.6, 0.0, 4.0, "How strongly shaded shoots turn toward the brightest sky, per meter.", "direction")
    horizontal: float = P(0.0, 0.0, 4.0, "How strongly side branches turn level, per meter. Gives the layered look of cedar, fir or dogwood.", "direction")
    weeping: float = P(0.0, 0.0, 6.0, "How strongly the finer branches turn downward as they grow, per meter. The trunk and main limbs still rise, so 1.5 to 3 gives hanging curtains of shoots (weeping willow, weeping birch).", "direction")
    weeping_order: int = P(2, 1, 6, "Branching level from which weeping applies: 1 is every branch off the trunk, 2 their side branches, and so on.", "direction")
    crook: float = P(0.15, 0.0, 1.5, "How much a shoot wanders from node to node. 0 grows ruler straight; 0.3 gives the elbows of an oak; 0.5 suits an old olive.", "direction")

    # -------------------------------------------------------------------- light
    shade_cast: float = P(0.30, 0.02, 2.0, "How much shade a meter of leafy shoot casts (leaf area times extinction, m2 per m). Higher gives a hollow crown with leaves only on the outside.", "light")
    leaf_years: int = P(1, 1, 8, "Years a shoot keeps its foliage. 1 for deciduous trees; 3 to 6 for conifers and other evergreens.", "light")
    shed_threshold: float = P(0.15, 0.0, 0.8, "Self-pruning: a branch dies back when its leaves get less than this share of open-sky light. Low (0.05 to 0.1) for shade-bearing, dense trees such as beech and fir; high (0.25 to 0.4) for light-demanding, open trees such as birch, pine and larch.", "light")
    shed_patience: int = P(2, 1, 10, "Years a branch can stay below shed_threshold before it dies.", "light")
    clear_trunk: float = P(1.8, 0.0, 30.0, "Height of the crown base in meters: side branches on the trunk below it are taken off. About 2.5 over a path, 5 over a road, 0 for a tree furnished to the ground.", "light")
    ground_clearance: float = P(1.0, 0.0, 6.0, "Branches that hang lower than this above the ground are trimmed back, as grazing animals or a mower would. 0 lets the crown sweep the ground.", "light")
    shade_avoidance: float = P(0.0, 0.0, 1.0, "How much a shaded tree puts into its leader to reach the light: the leader stretches, with more room between its buds, and side branches come fewer and weaker. No effect in the open. Around 0.7 suits light-demanding trees in a wood or a narrow yard (ash, birch, poplar, oak).", "light")
    shade_plagiotropy: float = P(0.0, 0.0, 1.0, "How much shaded side branches turn level and spread their shoots in one flat plane, so that no leaf covers another. The tree's own crown shades too, so the lower branches of a tree in the open respond as well. Around 0.8 suits trees that live under others (beech, hemlock, fir, hornbeam).", "light")
    crown_shyness: float = P(0.0, 0.0, 1.0, "How strongly the crown keeps apart from its neighbors. It is the yearly chance that a shoot tip, bud or new shoot within shyness_gap of another tree's leafy twigs is knocked off in the wind. Trees grown together then stand with channels of sky between their crowns. 0 lets crowns grow into each other. 0.8 to 1 gives clean channels, 0.3 to 0.5 narrower, ragged ones. It is best documented for pines and eucalyptus; beech, hornbeam and linden wear at each other too. Only trees that have it lose anything, so give it to every tree of a stand. A tree alone does not change.", "light")
    shyness_gap: float = P(1.2, 0.0, 3.0, "How close, in meters, another tree's twigs may come before crown_shyness acts, measured between shoot tips. Leaves fill part of it from both sides: 0.9 leaves about 0.2 m of open sky where crowns come closest, 1.3 about 0.4 m. A small tree hardly swings: the gap opens as the tree grows from 5 m tall to 15 m.", "light")
    calendar: str = P("auto", doc="The seasons the tree keeps, which sets when in the year its shoots lengthen, its leaves open, turn and fall, and its dead branches come down. auto picks temperate for a tree that keeps its leaves one year and conifer for one that keeps them longer. temperate: one spring flush (beech, maple). temperate_oak: late leaves, a second flush in summer. temperate_free: grows all summer (birch, poplar, willow). conifer: evergreen, new shoots in early summer. larch: a conifer that goes bare. mediterranean: evergreen, grows in spring and autumn, never bare (olive, cypress, eucalyptus). It matters only when a tree is shown part way through a year.", group="light", choices=("auto", "temperate", "temperate_oak", "temperate_free", "conifer", "larch", "mediterranean"))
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
    reaction_wood: float = P(0.0, 0.0, 3.0, "How strongly branches lift their young outer ends. Wood laid down on one side of a branch pulls or pushes it upward, most where the branch is thin and thickening fast, while the heavy inner part goes on sagging. 1 is about what wood mechanics predicts. Try 1 for the upswept ends of ash, 0.5 for the sweep of old oak limbs. For boughs that dip and rise again raise sag with it: 0.6 with a sag of 5 for spruce, 0.7 with 3 for larch. Hanging shoots (weeping) are left alone.", "wood")

    def validate(self) -> list[str]:
        """Clamp numbers to their range, check the stages, and return a note for each change."""
        notes = super().validate()
        if not isinstance(self.stages, (list, tuple)):
            raise ValueError('stages must be a list of {"from_age": years, "params": {...}} entries')
        self.stages = sorted((self._stage(s, notes) for s in self.stages), key=lambda s: s["from_age"])
        return notes

    @staticmethod
    def _stage(stage: dict, notes: list) -> dict:
        """One checked entry of ``stages``."""
        if not isinstance(stage, dict) or not isinstance(stage.get("params"), dict) or "from_age" not in stage:
            raise ValueError(f'a stage needs "from_age" (years) and "params" (an object), got {stage!r}')
        unknown = set(stage) - {"from_age", "over", "params"}
        if unknown:
            raise ValueError(f"Unknown key(s) in a stage: {sorted(unknown)}. Known: from_age, over, params")
        fixed = sorted(set(stage["params"]) & set(PLANTING))
        if fixed:
            raise ValueError(f"A stage cannot change {', '.join(fixed)}: settled when the tree is planted")
        checked = TreeParams.from_dict(stage["params"])
        age = int(stage["from_age"])
        notes += [f"stage from age {age}: {n}" for n in checked.notes]
        return {"from_age": age, "over": max(int(stage.get("over", 1)), 1),
                "params": {k: getattr(checked, k) for k in stage["params"]}}

    def at_age(self, age: int) -> "TreeParams":
        """The parameters in force at ``age``: these, with every stage up to then applied in turn.

        A stage with ``over`` moves its numbers a step each year, starting in its first. Words and
        parameters that may be empty switch at once.
        """
        if not self.stages:
            return self
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        whole = {f.name for f in fields(self) if f.type == "int"}
        for stage in self.stages:
            if age < stage["from_age"]:
                break
            share = min((age - stage["from_age"] + 1) / stage["over"], 1.0)
            for name, new in stage["params"].items():
                old = values[name]
                if share < 1.0 and all(isinstance(v, (int, float)) for v in (old, new)):
                    new = old + (new - old) * share
                    new = round(new) if name in whole else new
                values[name] = new
        return TreeParams(**values)
