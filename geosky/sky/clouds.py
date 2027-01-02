"""Volumetric clouds for Cycles: single cumulus, cumulus fields, stratocumulus decks, soft high sheets, cirrus, and the weather
around a small world.

``build(spec, seed)`` makes a cloud from a small dict::

    {"preset": "fair_weather", "position": [0, 4000, 1000], "size": [900, 750, 350]}

The shape comes from :mod:`geosky.sky.density` (plain numpy). It is written once to an OpenVDB
file in ``cache_dir`` and loaded as a Volume object, so asking for the same shape again is quick.
Light, haze and density are material settings and never cause a rebuild.

A cloud with a ``time`` (minutes) is alive. Build the same spec and seed at a slightly later time and
the same cloud comes back slightly later in its life, so a timelapse is a loop over ``time``::

    {"preset": "mediocris", "time": 24.0, "lifetime": 45, "turret_life": 14, "wind_azimuth": 80}

Its shape comes from :mod:`geosky.sky.evolution`. :func:`bake` writes the shape of a later frame
while the current one renders. A cloud without a time is still and looks as it always did.

A large one that should hold up across the whole picture wants a fine grid and the options for it::

    {"preset": "mediocris", "time": 24.0, "resolution": 700, "lobe_spread": 1, "cauliflower": true, "torn_edges": true, "broken_base": true}

Behind it, ``broken_layer`` makes a broken bank near the skyline and the last scraps of older clouds high up, and
``visibility`` with ``sky_haze`` lets all of them fade into the sky of the scene with distance.

A sheet (:mod:`geosky.sky.sheet`, presets ``altostratus`` and ``cirrostratus``) is soft on every side and
made to be flown through. Its ``time`` lets it drift and slide over itself; see "A camera inside a sheet".

One kind goes around a ball, for example a rock that has worn into a small world: ``shell``, the same soft veils wound
into bands and slow swirls that float over it (:mod:`geosky.sky.shell`). In a scene spec, ``"around": "rocks.0"`` fits it to
a rock::

    {"preset": "small_world", "around": "rocks.0", "time": 30}

How the light is set up
-----------------------
Cloud droplets absorb almost nothing, so the material scatters all light (albedo 1). Two phase
lobes are added: a narrow forward one, which makes the silver lining when the sun is behind the
cloud, and a nearly even one. The even lobe stands in for the hundreds of small deflections of a
real cloud: scattering less often but over wider angles gives almost the same picture (the
similarity relations of Wyman, Patterson and Wilson 1989) for far fewer bounces. About 24 bounces
then give white crowns and gray hollows. Fewer than 12 look like wet clay.

A camera inside a sheet
-----------------------
Thin cloud right in front of the lens shows every fault: grain, because each ray meets something else on its
way, steps between voxels, and bands, because the picture is nearly one color. For a sheet at the size of a
valley, with threads near the camera about 100 m apart::

    {"preset": "altostratus", "size": [3000, 3000, 540], "position": [0, 0, 760], "veils": 6, "streak_width": 110,
     "streak_length": 1300, "wave_length": 700, "detail_radius": 1500, "resolution": 600}

- Voxels of 5 to 8 m across the wind near the camera: twice ``detail_radius`` divided by ``resolution``. They are
  2.5 times as long along the wind, where nothing is fine. Against voxels of 4 m, 6 m differ by about as much as
  the grain does; 12 m blur the threads. Voxels are read with cubic interpolation, so they never show as cells.
- ``silver_lining`` 0, as in the preset. At 0.5 the narrow forward lobe makes 1.6 to 2.2 times the grain and adds
  nothing unless the camera looks toward the sun.
- Leave Cycles to its default way through a volume. The older one, which marches in even steps
  (``cycles.volume_biased``), is no less grainy here and takes several times longer.
- 48 to 64 samples with the denoiser for a draft, 128 for a final. Two renders of one frame with different seeds
  then differ by 1 step of 255 or less in most pixels and by 3 or 4 in the worst hundredth.
- ``light_bounces`` 12. At this optical depth 48 look the same; 6 are a little darker.
- No thread turns solid: density bends over toward three times the mean, so light goes at least 50 m between two
  turns in the preset, many voxels. Raise ``optical_depth`` beyond 10 and that is no longer so.
- ``visibility`` 0. The haze is meant for clouds that are far away.
- Save 16 bits, grade, and add half a step of noise before going down to 8 bits, or the white will band.
- A new ``time`` is a new shape and a new file. When the camera moves tens of meters per frame the sheet may
  stand still. To let it drift as well take small steps: at ``drift`` 10, 0.01 minutes move it by 6 m.
  :func:`bake` prepares the next file while a frame renders.

On an integrated graphics chip, with 64 samples, a frame of this sheet took 47 seconds at 960 by 960 pixels with
cloud all around and 32 on the way out of it, and 167 seconds at 1920 by 1920. Twice the samples take about twice
as long. The preset at its full 30 km took 94 to 160 seconds at 960 by 960, on a busier machine.

A thin sheet that a camera on the ground sees nearly edge on, low over the land, wants the opposite: 100 km wide or more,
a ``streak_width`` of kilometers, and ``fade`` in place of ``visibility``. If it is more than 300 times as wide as it is thick,
:func:`build` lets Cycles march through it in even steps after all, because the default way draws flat patches there.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import cache, environments
from ..paramset import P, ParamSet
from . import density as fields
from . import evolution, sheet, shell

# Raise this when density.py changes shape, so that old cache files are not reused.
SHAPE_VERSION = 7
# The same for evolution.py, which makes clouds that have a ``time``.
LIFE_VERSION, LAYER_VERSION = 16, 1
LIFE_OPTIONS = {"lobe_spread": 0.0, "cauliflower": False, "torn_edges": False, "broken_base": False, "fold_mist": 0.03, "fold_limit": None}
# And for sheet.py, which makes the soft layered sheets, and shell.py, which puts clouds around a ball.
SHEET_VERSION, SHELL_VERSION = 1, 2
KINDS = ("heap", "field", "layer", "cirrus", "sheet", "shell")
# Share of the scattering in the forward lobe, and the anisotropy of the two lobes.
FORWARD_SHARE, FORWARD_G, EVEN_G = 0.5, 0.85, 0.1


@dataclass
class CloudParams(ParamSet):
    # ---------------------------------------------------------------- placement
    kind: str = P("heap", doc="What to build. heap: one cumulus cloud. field: many cumulus clouds that share a base height. layer: a stratocumulus deck. cirrus: a thin sheet of high ice cloud. sheet: thin soft veils one above the other, drawn into long threads, with no hard edge on any side; a camera can pass through it. shell: a sheet laid around a ball, such as a rock worn round, in thin veils, bands and slow swirls like the weather of a planet.", group="placement", choices=KINDS)
    position: list = P([0.0, 0.0, 1000.0], doc="x, y and base height in meters. x and y are the middle of the cloud or field; z is the flat base (the condensation level). Real cumulus bases sit at 600 to 2000 m, lower in damp air; stratocumulus at 500 to 2000 m; cirrus at 6000 to 12000 m. For a sheet z is about where it ends below, with thin trails hanging a little lower; altostratus sits at 2000 to 6000 m. For a shell this is the middle of the ball. For a side view of a cloud from the ground, stand 4 to 8 times the base height away.", group="placement")
    size: list = P([900.0, 750.0, 400.0], doc="Width, depth and thickness in meters. Fair-weather cumulus are 200 to 1000 m wide and half as thick; towering cumulus are 1 to 3 km in every direction. For a field, layer or cirrus this is the area covered and the thickness of the largest cloud. A sheet covers an ellipse of this width and depth, fades out over the outer third, and is 300 to 1500 thick. For a shell it is the diameter of the ball, twice, and the greatest thickness of the clouds. Small values such as [3, 2.5, 1.5] give a tabletop cloud with the same look, because density follows optical_depth.", group="placement")
    rotation: float = P(0.0, -360.0, 360.0, "Turns the whole cloud clockwise seen from above, in degrees. A cheap way to find a better side.", "placement")

    # -------------------------------------------------------------------- shape
    towers: int = P(7, 1, 60, "Number of rising turrets in one cumulus. 1 to 3 gives a single heap with a clear peak, 6 to 12 a broad cloud with several heads.", "shape")
    dome: float = P(0.6, 0.0, 1.0, "How much shorter the outer turrets are than the middle one. 0 is a level top, 0.6 a mound, 0.9 a sharp central peak with low shoulders.", "shape")
    lumps: float = P(1.0, 0.0, 3.0, "How many smaller heads grow on the big ones. Raise it if the outline looks like a few plain balls; lower it for a smoother, simpler heap.", "shape")
    puffiness: float = P(1.0, 0.0, 2.0, "Height of the cauliflower billows. 0.5 is smooth and calm, 1 a normal growing cumulus, 1.5 very knobbly. Above that it starts to look like popcorn.", "shape")
    billow_size: float = P(0.16, 0.04, 0.5, "Width of the largest billows as a fraction of the cloud's thickness. Smaller makes the cloud look bigger and farther away; use 0.08 to 0.12 for towering clouds.", "shape")
    base_flatness: float = P(0.85, 0.0, 1.0, "1 cuts the underside like a table; 0.5 lets it sag and roll. Real cumulus are close to flat.", "shape")
    lean: float = P(0.0, 0.0, 1.0, "Sideways shift of the crown downwind, as a fraction of the height. 0.2 to 0.4 looks windy.", "shape")
    wind_azimuth: float = P(80.0, -360.0, 360.0, "Compass direction the wind blows toward. Sets which way lean goes and how the streaks of cirrus and of a sheet run.", "shape")
    anvil: float = P(0.0, 0.0, 4.0, "Width of a flat ice anvil at the top, relative to the cloud's width. 0 means none. Use 1.6 to 2.5 on a towering cloud to make a thunderhead.", "shape")

    # -------------------------------------------------------------------- edges
    edge_softness: float = P(0.3, 0.0, 1.0, "Width of the soft edge where the cloud is drying out. 0.1 is crisp all over, 0.3 mixes crisp crowns with soft flanks, 0.8 is hazy. For a sheet, how thick each veil is for its water: 0.15 to 0.2 gives thin veils that fold past each other with clear air between, 0.3 a denser silk, 0.7 an even milky body. A shell has few veils and little height, so there it is 0.8 to 1; lower gives its clouds an outline.", "edges")
    wispiness: float = P(0.35, 0.0, 1.0, "Share of the skin that is torn into wisps. 0 for a young, hard-edged cloud, 0.3 to 0.5 for ordinary fair weather, 0.8 for a cloud that is falling apart. For cirrus and a sheet, how much of it is fine fibers rather than an even veil. In a sheet 0.4 is an even milk, 0.7 to 0.9 silk with fine threads, 1 combed hair. The same for a shell.", "edges")

    # -------------------------------------------------------------------- water
    optical_depth: float = P(120.0, 0.2, 3000.0, "How opaque the cloud is from base to top. Cumulus 80 to 160: raise it for harder shading between billows and darker bases, lower it to 30 to 50 for a small, thin, milky cloud. For a cloud that fills a large picture use 500 to 900, which keeps the fine billows crisp. Stratocumulus 8 to 20; above that the underside turns nearly black. Cirrus 0.5 to 3. A sheet 1 to 2 for a veil the land shows through everywhere, 3 for one that closes in places, 6 for a white floor that is dark from below. A shell 0.3 to 0.6: only the hearts of its bands turn white and the ground shows through the rest. 1 to 2 is a closed white. At the rim of the ball the eye looks along it, and it is many times as opaque there.", "water")
    base_water: float = P(0.45, 0.05, 1.0, "Density at the base relative to the crown. Lower lets light through the underside and softens it. For a sheet, the water of its lowest veils: 0.2 to 0.5 lets it thin out downward.", "water")
    unevenness: float = P(0.35, 0.0, 1.0, "How much the density varies from place to place inside the cloud. 0 looks like cotton of one grade; 0.3 to 0.5 mixes firm and thin parts.", "water")

    # -------------------------------------------------------------------- field
    coverage: float = P(0.3, 0.0, 1.0, "Share of the area under cloud, for field, layer, cirrus, sheet and shell. A shell can be filmed from 0 up: its clouds gather. Field: 0.1 few, 0.3 scattered, 0.5 broken (0.6 is about the most that fits). Layer: 0.7 to 1. Sheet: 0.6 opens it here and there, 0.95 is closed. Seen from the ground a sky looks fuller toward the horizon than this number.", "field")
    cloud_width: list = P([180.0, 1300.0], doc="Smallest and largest cloud width in a field, in meters. Small clouds always outnumber large ones.", group="field")
    clumping: float = P(0.4, 0.0, 1.0, "How strongly the clouds of a field gather in groups with clear lanes between. 0 spreads them evenly.", "field")
    variants: int = P(3, 1, 8, "Different cloud shapes per size class in a field (there are three classes). More looks richer and takes longer to generate.", "field")
    keep_clear: float = P(0.0, 0.0, 20000.0, "Radius in meters around the middle of a field that stays free of clouds, to keep the sun or the sky overhead open.", "field")
    detail_radius: float = P(6000.0, 100.0, 30000.0, "Field, layer and sheet: distance in meters from the middle within which clouds get full detail; beyond it voxels are three times larger. Put the camera near the middle and keep this at 4 to 8 times the base height. For a camera inside a sheet 2000 to 3000 is enough, and smaller gives finer voxels for the same resolution.", "field")
    lump_size: float = P(700.0, 100.0, 5000.0, "Width in meters of the rounded cells of a stratocumulus deck.", "field")
    streak_length: float = P(5000.0, 0.01, 30000.0, "Length in meters over which a cirrus streak fades out, or of the threads of a sheet or shell, about 6 to 10 times streak_width there. The preset of a shell has it for a ball 1 m across, and around a rock it grows with the ball.", "field")
    curl: float = P(0.5, 0.0, 2.0, "How much cirrus streaks bend. 0 is combed straight, 1 gives hooks and curls. In a sheet it also turns the threads of the upper veils across those of the lower ones; 0.5 is a gentle weave. In a shell it is how far the wind has wound the clouds up: 0 is plain bands, 0.3 soft hooks and long waves, 1 marble.", "field")
    gap: float = P(0.06, 0.0, 1.0, "Shell: height of the cloud bases above the ball, as a share of its diameter. At 0.016 crags stand out of the clouds like dark knobs; 0.04 floats just clear of a mossy boulder worn round, and its shadow falls beside it.", "field")
    gather: list | None = P(None, doc="Shell: the place where its clouds gather: latitude, compass bearing, reach in degrees, and the share that is left beyond it, 0 to 1. Away from that place fewer clouds form, and those are thinner. A planet seen from a camera in the south keeps a clear outline with [15, 180, 50, 0.15]: its clouds lie on the side that faces the camera and cross the rim as thin, broken veils. The place stands still while the clouds drift through it. Empty spreads them over the whole ball.", group="field")
    near: list | None = P(None, doc="Shell: a round piece in finer detail, for a camera that goes into the clouds there: latitude, compass bearing, radius in meters, and how many times finer. For example [40, 230, 0.15, 4]. It stays in its place while the clouds drift through. Its edge can show as a faint thin line in smooth cloud seen from close by, so keep that out of the picture.", group="field")

    # --------------------------------------------------------------------- life
    time: float | None = P(None, 0.0, 600.0, "Age of the cloud in minutes, for kinds heap, sheet and shell. A shell has no beginning or end either; it only changes. A sheet has no beginning or end: time only moves it along, see drift, shear and renewal, and empty is the same as 0. For a heap, empty makes a still cloud from the other settings. With a number the cloud lives: turrets rise out of its top, roll over, sag and fray while new ones follow. Build the same spec and seed at 10.0, 10.5, 11.0 and so on for the frames of a timelapse; steps of 0.2 to 0.6 minutes look smooth. 0 is the first puff, lifetime / 2 a fully grown cloud, and near lifetime only shreds are left. A living cloud has its own shape, not that of the still cloud with the same seed.", "life")
    lifetime: float = P(45.0, 5.0, 600.0, "Minutes from the first puff to the last shred. The cloud builds during the first half, holds for a while and falls apart in the last third. Small fair-weather cumulus last 10 to 30, larger ones 40 to 90.", "life")
    turret_life: float = P(14.0, 2.0, 120.0, "Minutes a single turret takes to rise, stall and evaporate. This sets the pace: lower is busier, higher is calmer. Real ones take 5 to 15 on a cloud 1 km wide, and longer on larger clouds.", "life")
    turnover: float = P(1.0, 0.0, 4.0, "How often a turret's skin rolls over from its top to its sides during its life. 0 lets turrets rise like stiff balls, 1 is a gentle roll that the eye can follow, 2 boils.", "life")
    shear: float = P(0.5, 0.0, 10.0, "How much faster the wind blows 1 km above the base than at the base, in m/s, toward wind_azimuth. In a sheet or shell the upper veils slide over the lower ones at this pace; 5 to 10 is right in a sheet. In a heap older and taller turrets lean over more. 0.3 to 0.8 bends the cloud gently, 2 tears its top away.", "life")
    drift: float = P(0.0, 0.0, 40.0, "Wind speed at the base in m/s. The whole cloud moves by this times its age toward wind_azimuth, starting from position at time 0. Of a sheet only the pattern moves, through an area that stays where position puts it; 5 to 20 is right there. The clouds of a shell go around the ball toward the east, whatever wind_azimuth says; there 0.0001 goes once around a ball of 1 m in about nine hours, and a film takes half a minute or more from frame to frame. For a heap leave it at 0, or very small, to keep the cloud in the picture.", "life")
    scud: float = P(0.5, 0.0, 1.0, "How ragged and mottled the underside is, and how many loose shreds hang under it. 0 leaves a smooth plate, 1 is an unsettled base. The base stays at one height. For a cloud with a time.", "life")
    lobe_spread: float = P(0.0, 0.0, 1.0, "How much the bulges of a heap differ in size. 0 gives bulges of much the same size, 1 a few broad heads and many small ones that break the outline. For a cloud with a time.", "life")
    cauliflower: bool = P(False, doc="Cover the heads that are rising with billows on billows, each size half as wide as the one before, down to three voxels across. Heads that dry out and the side away from the wind stay smoother. Use it for a large cloud seen in full and give it a fine grid, a resolution of 400 to 700. For a heap with a time.", group="life")
    torn_edges: bool = P(False, doc="Let the cloud come apart where it dries, on old turrets, on the side away from the wind and low on its flanks: the edge breaks up into short tufts with clear air between them. For a heap with a time.", group="life")
    broken_base: bool = P(False, doc="Break up the underside: it is closed where updrafts feed it, opens between them and toward the sides, and thickens gradually from below. A camera that looks along the base no longer sees a flat plate. For a heap with a time.", group="life")
    fold_mist: float = P(0.03, 0.0, 1.0, "With cauliflower or torn_edges: how much thin mist fills the deep, narrow folds between the heads, as a share of the density around them. 0.03 leaves them dark, 0.1 lets a little light into them, 1 fills them up.", "life")
    fold_limit: list | None = P(None, doc="Keep one fold on the front of the cloud, its side toward -y, from getting so deep that it shows as a black hole. Three numbers: the turret to the left of it, the shoulder to the right of it, and the depth in meters to leave, about a fortieth of the cloud's size. Both are counted by birth from the start of the cloud: turret n comes up about n * turret_life / towers minutes into its life and shoulder n about n * 0.19 * turret_life / towers minutes. Empty for none. For a heap with a time.", group="life")
    broken_layer: str = P("none", doc="Make something else of a heap with a time. bank: a low broken bank of many small clouds with clear lanes between them, for the distance; give it a size that is much wider than deep. remnants: only the last thin scraps near the top of a cloud whose updrafts have died; give it an optical_depth of 2 or 3. Of the other settings only the size, resolution, time and wind_azimuth then shape it.", group="life", choices=("none", "bank", "remnants"))

    # ------------------------------------------------------------------- sheet
    veils: int = P(7, 1, 24, "Number of thin veils a sheet or shell is made of, one above the other. 3 or 4 leaves each one visible, 7 gives a body with depth, 12 and more average out to an even white. A thicker sheet can take more: about one for every 100 m. A shell wants 2 to 4.", "sheet")
    streak_width: float = P(240.0, 0.001, 5000.0, "Distance in meters between the broadest threads of a sheet or shell; finer ones follow down to a twentieth of it. It sets how large a small world looks: a fourteenth of the ball in the preset, finer looks larger. For a camera inside the sheet use 150 to 300, so that several are in the picture at once. For a sheet that is only seen from afar 400 to 800 is calmer.", "sheet")
    undulation: float = P(0.1, 0.0, 0.5, "Height of the slow waves and folds of the veils, as a fraction of the thickness of the sheet or shell. 0 is a flat plate, 0.1 silk that lies loosely, 0.25 rough. A shell wants about 0.2, or its rim is drawn with a compass.", "sheet")
    wave_length: float = P(1000.0, 0.01, 20000.0, "Distance in meters from one of those waves to the next, along the wind.", "sheet")
    trails: float = P(0.8, 0.0, 1.0, "How far the veils of a sheet or shell trail falling ice below them. It softens the underside: with 0 the sheet ends below as evenly as above, with 1 long wisps hang down in places and lag behind the wind.", "sheet")
    renewal: float = P(45.0, 2.0, 600.0, "Minutes in which the pattern of a sheet or shell turns into another one while it drifts. 30 to 90 is calm and true to nature; 10 is a visible change of shape in a timelapse.", "sheet")

    # -------------------------------------------------------------------- light
    visibility: float = P(120000.0, 0.0, 1000000.0, "Distance in meters at which haze has hidden a cloud. Far clouds take on the color of the sky near the horizon. 120000 is a clean, dry day, 40000 a hazy one. 0 switches haze off, which renders faster and is right for close shots.", "light")
    sky_haze: bool = P(False, doc="With visibility: take the color of the haze from the sky of the scene itself, just above the horizon behind the cloud, and not from a table for clear air. Far clouds then match a sky with other air, dust or ozone. Rendering takes longer, up to several times.", group="light")
    fade: float = P(0.0, 0.0, 1000000.0, "Sheet: distance in meters from the camera at which the cloud has thinned away to a fiftieth. It takes the place of visibility. A thin sheet that runs on to the horizon melts into whatever sky is behind it, where haze would end in a line of a slightly different color. A thick sheet turns transparent in the distance, so leave it at 0 there.", "light")
    light_bounces: int = P(24, 2, 256, "Times light may scatter inside the cloud. 12 is a quick look with darker hollows, 24 the normal setting, 64 the softest and brightest, at about twice the render time.", "light")
    silver_lining: float = P(0.5, 0.0, 0.8, "Share of the light that droplets send straight on instead of scattering it around. It makes the bright rim of a cloud that stands in front of the sun. With the sun beside or behind the camera the picture hardly depends on it, and 0 renders about twice as fast; the density is adjusted so that the cloud stays as opaque and as bright.", "light")

    # ----------------------------------------------------------------- detail
    resolution: int = P(300, 40, 2000, "Voxels along the longest side. 160 for drafts, 300 for a cloud that fills the picture, 450 to 650 for a large final, 1200 for cirrus. Time and memory grow with the cube. For a field it counts across the largest cloud (100 to 200 is enough); for a shell, across the ball (300 for a draft, 640 for a ball that fills the picture); for a layer or a sheet, across the detailed middle. A sheet with the camera inside wants voxels of 5 to 8 m: twice detail_radius divided by this.", "detail")
    cache_dir: str | None = P(None, doc="Folder for the OpenVDB files. Empty uses a geosky_cache folder next to the .blend file; for an unsaved file the folder named by GEOSKY_CACHE, or the system temp folder.", group="detail")


PRESETS: dict[str, dict] = {
    "fair_weather": {
        "description": "Cumulus humilis: a small, wide, flat-bottomed puff of a dry summer day.",
        "environments": ["meadow", "forest", "mountain", "desert", "coast", "ocean", "city"],
        "size": [850.0, 700.0, 330.0], "towers": 6, "dome": 0.4, "wispiness": 0.42, "edge_softness": 0.35,
        "billow_size": 0.20, "optical_depth": 100.0,
    },
    "mediocris": {
        "description": "Cumulus mediocris: as tall as it is wide, with several crisp heads.",
        "environments": ["meadow", "forest", "mountain", "coast", "ocean", "city"],
        "size": [1100.0, 950.0, 800.0], "towers": 6, "dome": 0.5, "wispiness": 0.32, "edge_softness": 0.28,
        "billow_size": 0.13, "optical_depth": 150.0,
    },
    "congestus": {
        "description": "Cumulus congestus: a towering cauliflower heap, much taller than wide.",
        "environments": ["meadow", "forest", "mountain", "desert", "ocean"],
        "size": [1700.0, 1500.0, 2300.0], "position": [0.0, 0.0, 900.0], "towers": 5, "dome": 0.55, "wispiness": 0.22,
        "edge_softness": 0.22, "billow_size": 0.12, "puffiness": 1.1, "optical_depth": 260.0, "lean": 0.12,
    },
    "thunderhead": {
        "description": "Cumulonimbus: a tower that has hit the ceiling and spread into an ice anvil.",
        "environments": ["meadow", "mountain", "desert", "ocean"],
        "size": [3800.0, 3300.0, 5200.0], "position": [0.0, 0.0, 900.0], "towers": 5, "dome": 0.45, "wispiness": 0.2,
        "edge_softness": 0.25, "billow_size": 0.07, "puffiness": 1.1, "optical_depth": 320.0, "lean": 0.1, "anvil": 2.2,
    },
    "tabletop": {
        "description": "A room-sized cumulus for close hero shots, about 3 m wide and floating at 1 m.",
        "size": [3.0, 2.5, 1.5], "position": [0.0, 0.0, 1.0], "towers": 7, "dome": 0.65, "wispiness": 0.35,
        "billow_size": 0.17, "optical_depth": 110.0, "visibility": 0.0,
    },
    "cumulus_field": {
        "description": "A sky of scattered fair-weather cumulus, 40 km across, sharing one base height.",
        "environments": ["meadow", "forest", "desert", "coast", "ocean", "city"],
        "kind": "field", "size": [40000.0, 40000.0, 650.0], "coverage": 0.25, "resolution": 160, "towers": 7,
        "wispiness": 0.4, "edge_softness": 0.35, "billow_size": 0.17, "optical_depth": 45.0,
        "light_bounces": 16,
    },
    "stratocumulus": {
        "description": "A lumpy gray and white deck with a few openings, 40 km across.",
        "environments": ["meadow", "tundra", "wetland", "coast", "ocean", "city"],
        "kind": "layer", "size": [40000.0, 40000.0, 350.0], "position": [0.0, 0.0, 1300.0], "coverage": 0.85,
        "lump_size": 750.0, "optical_depth": 13.0, "edge_softness": 0.5, "wispiness": 0.35, "resolution": 500,
    },
    "cirrus": {
        "description": "Thin high ice cloud drawn into long curved streaks, 70 km across.",
        "environments": ["forest", "meadow", "mountain", "desert", "tundra", "wetland", "coast", "ocean", "city"],
        "kind": "cirrus", "size": [70000.0, 70000.0, 450.0], "position": [0.0, 0.0, 8500.0], "coverage": 0.45,
        "optical_depth": 1.4, "wispiness": 0.7, "resolution": 1600, "light_bounces": 12,
    },
    "small_world": {
        "description": "The silky clouds of a planet around a ball one meter across, such as a mossy boulder worn round: thin veils, bands and slow swirls that float over it.",
        "kind": "shell", "position": [0.0, 0.0, 0.5], "size": [1.0, 1.0, 0.018], "coverage": 0.35, "gap": 0.04, "veils": 3,
        "streak_length": 0.4, "streak_width": 0.07, "curl": 0.3, "wispiness": 0.9, "undulation": 0.22, "wave_length": 0.25, "trails": 0.6,
        "edge_softness": 1.0, "base_water": 0.5, "unevenness": 0.7, "optical_depth": 0.42, "visibility": 0.0, "silver_lining": 0.0, "drift": 0.0001,
        "shear": 0.5, "renewal": 90.0, "resolution": 800,
    },
    "altostratus": {
        "description": "A silky sheet of soft veils at middle height, white from above, thin enough in places for the land to show through. For a camera above, inside or below.",
        "environments": ["forest", "meadow", "mountain", "tundra", "wetland", "coast", "ocean", "city"],
        "kind": "sheet", "size": [30000.0, 30000.0, 700.0], "position": [0.0, 0.0, 2200.0], "coverage": 0.6, "veils": 7,
        "streak_length": 2000.0, "streak_width": 180.0, "wispiness": 0.9, "edge_softness": 0.18, "optical_depth": 4.0,
        "base_water": 0.4, "undulation": 0.15, "wave_length": 1000.0, "trails": 0.8, "drift": 10.0, "shear": 8.0,
        "renewal": 45.0, "detail_radius": 2500.0, "resolution": 800, "visibility": 0.0,
        "silver_lining": 0.0, "light_bounces": 12,
    },
    "cirrostratus": {
        "description": "A thin, wide, milky veil of ice high up, with long combed threads. The sun and the blue come through.",
        "environments": ["forest", "meadow", "mountain", "desert", "tundra", "wetland", "coast", "ocean", "city"],
        "kind": "sheet", "size": [120000.0, 120000.0, 600.0], "position": [0.0, 0.0, 7500.0], "coverage": 0.8, "veils": 4,
        "streak_length": 9000.0, "streak_width": 900.0, "wispiness": 0.8, "edge_softness": 0.5, "optical_depth": 0.7,
        "base_water": 0.6, "undulation": 0.12, "wave_length": 3000.0, "trails": 1.0, "drift": 20.0, "shear": 6.0,
        "renewal": 60.0, "detail_radius": 20000.0, "resolution": 1000, "light_bounces": 12,
    },
}


def fit_around(spec: dict, middle, radius: float) -> dict:
    """``spec`` for clouds around a ball, moved and scaled to one: a copy in which the preset's lengths are in proportion to it.

    Lengths that the spec gives itself are kept."""
    name = spec.get("preset", "small_world")
    if name not in PRESETS:
        raise ValueError(f"Unknown cloud preset {name!r}. Known: {sorted(PRESETS)}")
    values = PRESETS[name]
    if values.get("kind") != "shell" or spec.get("kind", "shell") != "shell":
        raise ValueError("only clouds of kind shell go around something, for example the preset small_world")
    ratio = 2.0 * float(radius) / values["size"][0]
    fitted = {"preset": name, "position": [float(v) for v in middle], "size": [v * ratio for v in values["size"]]}
    fitted.update({k: values[k] * ratio for k in ("streak_length", "streak_width", "wave_length", "drift")})
    return {**fitted, **spec}


def params_from_spec(spec: dict) -> CloudParams:
    """Preset values overridden by the rest of ``spec``. Unknown names raise a ValueError."""
    spec = dict(spec)
    name = spec.pop("preset", "fair_weather")
    if name not in PRESETS:
        raise ValueError(f"Unknown cloud preset {name!r}. Known: {sorted(PRESETS)}")
    values = environments.values(PRESETS[name])
    values.update(spec)
    values["position"] = [float(v) for v in values.get("position", (0.0, 0.0, 1000.0))]
    values["size"] = [float(v) for v in values.get("size", (900.0, 750.0, 400.0))]
    for key in ("position", "size"):
        if len(values[key]) != 3:
            raise ValueError(f"{key} needs three numbers, got {values[key]}")
    if min(values["size"]) <= 0:
        raise ValueError(f"size must be positive, got {values['size']}")
    if values.get("fold_limit") is not None and len(values["fold_limit"]) != 3:
        raise ValueError(f"fold_limit needs three numbers, got {values['fold_limit']}")
    return CloudParams.from_dict(values)


# ------------------------------------------------------------------------------ density cache


def shared_folder() -> str:
    """The folder for the files of an unsaved scene: ``GEOSKY_CACHE`` if that is set, otherwise ``geosky_cache`` in the system's
    temp folder. On a machine with several users that folder belongs to whoever built a cloud first, and nobody else can write
    there: they get a folder of their own beside it."""
    named = os.environ.get("GEOSKY_CACHE")
    if named:
        return os.path.join(named, "clouds")
    folder = os.path.join(tempfile.gettempdir(), "geosky_cache")
    if os.path.isdir(folder) and not os.access(folder, os.W_OK):
        import getpass
        try:
            mine = getpass.getuser()
        except (KeyError, OSError):
            mine = str(os.getpid())
        folder = f"{folder}_{mine}"
    return folder


def cache_folder(p: CloudParams) -> str:
    """The folder for OpenVDB files, created if needed."""
    import bpy

    if p.cache_dir:
        folder = bpy.path.abspath(p.cache_dir)
    elif bpy.data.filepath:
        folder = os.path.join(os.path.dirname(bpy.data.filepath), "geosky_cache")
    else:
        folder = shared_folder()
    os.makedirs(folder, exist_ok=True)
    return folder


def _as_vdb(array: np.ndarray, voxel, first=(0, 0, 0)):
    """An OpenVDB grid holding ``array``; empty voxels take no space."""
    import openvdb

    vdb = openvdb.FloatGrid()
    vdb.copyFromArray(array, ijk=first)
    if isinstance(voxel, tuple):                 # a spacing of its own along each axis
        vdb.transform = openvdb.createLinearTransform([[voxel[0], 0, 0, 0], [0, voxel[1], 0, 0], [0, 0, voxel[2], 0], [0, 0, 0, 1]])
    else:
        vdb.transform = openvdb.createLinearTransform(voxelSize=float(voxel))
    return vdb


def _one_cloud(maker, settings: dict):
    """Run one of the generators in density.py and wrap the result as an OpenVDB grid."""
    array, grid = maker(**settings)
    vdb = _as_vdb(array, grid.voxel)
    vdb.transform.postTranslate(tuple(float(v) for v in grid.origin))
    return vdb


def _cached_file(name: str, folder: str, make, settings: dict) -> tuple[str, bool]:
    """Path of the file for the grid returned by ``make()``, and whether it was there already.

    ``settings`` must hold everything the shape depends on.
    """
    import openvdb

    key = json.dumps([SHAPE_VERSION, name, settings], sort_keys=True)
    path = os.path.join(folder, f"{name}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.vdb")
    if os.path.exists(path):
        return path, True
    cache.before_work(f"the cloud grid {os.path.basename(path)}")
    vdb = make()
    vdb.name = "density"
    vdb.gridClass = openvdb.GridClass.FOG_VOLUME
    vdb.saveFloatAsHalf = True
    lo, hi = (vdb.transform.indexToWorld(i) for i in vdb.evalActiveVoxelBoundingBox())
    vdb["geosky_bounds"] = json.dumps([list(lo), list(hi)])
    vdb["geosky_voxels"] = int(vdb.activeVoxelCount())
    # Write to a side file first, so that a second process never reads half a grid.
    partial = f"{path}.{os.getpid()}.vdb"
    openvdb.write(partial, grids=[vdb])
    os.replace(partial, path)
    return path, False


def _cached_volume(name: str, folder: str, make, settings: dict):
    """Volume datablock for the grid returned by ``make()``, generated only if its file is missing,
    and some facts about it."""
    import bpy
    import openvdb

    start = time.time()
    path, reused = _cached_file(name, folder, make, settings)
    meta = openvdb.readGridMetadata(path, "density")
    volume = bpy.data.volumes.new(name)
    volume.filepath = path
    volume.render.space = "WORLD"
    facts = {
        "file": path,
        "voxels": int(meta["geosky_voxels"]),
        "voxel_size": float(meta.transform.voxelSize()[0]),
        "bounds": json.loads(meta["geosky_bounds"]),
        "reused": reused,
        "seconds": round(time.time() - start, 2),
    }
    return volume, facts


# ----------------------------------------------------------------------------------- material


def cloud_material(name: str, extinction: float, visibility: float = 0.0, forward: float = FORWARD_SHARE, fade: float = 0.0,
                   sky_haze: bool = False):
    """The cloud material. ``extinction`` is the scattering coefficient per meter at density 1.

    With ``visibility`` above 0, haze between the camera and the cloud is added inside the
    material: what the camera sees of the cloud is dimmed with distance and replaced by the color
    of the sky just above the horizon: at a distance where the haze lets a share t of the light through,
    the camera gets t of the cloud and 1 - t of that sky color (tools/cloud_haze_check.py measures it). Only
    camera rays see this, so it does not change how light moves through the cloud. The extra nodes make a render 1.3 to 1.9 times slower, so switch haze
    off (0) for close shots. ``sky_haze`` reads that color from the sky of the scene, which is slower still.

    ``fade`` above 0 does something simpler in place of that haze: the camera sees the cloud thinner with distance, down to
    a fiftieth at that many meters, and the sky behind it shows through. Light still meets the whole cloud.

    ``forward`` is the share of the forward lobe. Changing it changes the extinction by the
    similarity relations, so that light spreads through the cloud as far as before.
    """
    import bpy

    def deflected(share: float) -> float:
        return 1.0 - share * FORWARD_G - (1.0 - share) * EVEN_G

    extinction = extinction * (deflected(FORWARD_SHARE) / deflected(forward))

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    new, link = nt.nodes.new, nt.links.new

    def math_node(op: str, a, b=None):
        node = new("ShaderNodeMath")
        node.operation = op
        for socket, value in zip(node.inputs, (a, b)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                link(value, socket)
        return node.outputs[0]

    water = new("ShaderNodeAttribute")
    water.attribute_name = "density"
    sigma = math_node("MULTIPLY", water.outputs["Fac"], extinction)
    if visibility > 0 or fade > 0:
        # Only what the camera sees directly is hazed. A camera ray is known by its direction, which
        # is the line from the camera to the point being shaded. The Light Path node would say the
        # same, but its presence makes Cycles render this volume several times slower.
        view = new("ShaderNodeCameraData")
        geometry = new("ShaderNodeNewGeometry")
        ahead = new("ShaderNodeVectorTransform")
        ahead.vector_type, ahead.convert_from, ahead.convert_to = "VECTOR", "CAMERA", "WORLD"
        # By name: the inputs of this node are not in the same order in every Blender 5.3.
        link(view.outputs["View Vector"], ahead.inputs["Vector"])
        along = new("ShaderNodeVectorMath")
        along.operation = "DOT_PRODUCT"
        link(ahead.outputs["Vector"], along.inputs[0])
        link(geometry.outputs["Incoming"], along.inputs[1])
        direct = math_node("LESS_THAN", along.outputs["Value"], -0.999999)
        # 3.912 is the optical depth at which contrast has dropped to 2 percent (Koschmieder).
        clear = math_node("EXPONENT", math_node("MULTIPLY", view.outputs["View Distance"], -3.912 / (fade or visibility)))
        hidden = math_node("MULTIPLY", math_node("SUBTRACT", 1.0, clear), direct)
        shown = math_node("SUBTRACT", 1.0, hidden)
        if fade > 0:
            sigma = math_node("MULTIPLY", sigma, shown)
    shares = [math_node("MULTIPLY", sigma, share) if share > 0 else None for share in (forward, 1.0 - forward)]

    result = new("ShaderNodeAddShader")
    lobes = []
    for i, g in enumerate((FORWARD_G, EVEN_G)):
        if shares[i] is None:
            continue
        lobe = new("ShaderNodeVolumeScatter")
        lobe.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        lobe.inputs["Anisotropy"].default_value = g
        link(shares[i], lobe.inputs["Density"])
        link(lobe.outputs[0], result.inputs[i])
        lobes.append(lobe)

    if visibility > 0 and not fade:
        for lobe in lobes:
            link(shown, lobe.inputs["Color"])
        veiled = math_node("MULTIPLY", sigma, hidden)
        haze = new("ShaderNodeEmission")
        link(veiled, haze.inputs["Strength"])
        (_sky_glow if sky_haze else _horizon_glow)(mat, haze.inputs["Color"])
        # The light of the cloud that the haze hides has to end there. A scattering node with a darker color only scatters
        # less: the ray would go deeper into the cloud, find as much of its light as before and gather more haze on the way.
        lost = new("ShaderNodeVolumeAbsorption")
        lost.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        link(veiled, lost.inputs["Density"])
        veil = new("ShaderNodeAddShader")
        link(haze.outputs[0], veil.inputs[0])
        link(lost.outputs[0], veil.inputs[1])
        # Cycles skips the side of a mix that has no weight, so other rays never work out the color.
        pick = new("ShaderNodeMixShader")
        link(direct, pick.inputs["Fac"])
        link(veil.outputs[0], pick.inputs[2])
        both = new("ShaderNodeAddShader")
        link(result.outputs[0], both.inputs[0])
        link(pick.outputs[0], both.inputs[1])
        result = both

    out = new("ShaderNodeOutputMaterial")
    link(result.outputs[0], out.inputs["Volume"])
    mat.cycles.volume_interpolation = "CUBIC"
    mat.cycles.emission_sampling = "NONE"       # the haze term must not be treated as a lamp
    return mat


# Radiance of the physical sky 4 degrees above the horizon, per unit of background strength, measured
# from the sky set up by geosky.scene.set_sky at default air and aerosol. Rows are sun elevations,
# columns the angle between the viewing direction and the sun's azimuth, entries linear RGB.
HORIZON_ELEVATIONS = (0, 3, 6, 10, 20, 35, 60, 90)
HORIZON_AZIMUTHS = (180, 135, 90, 45, 20, 0)
HORIZON_RADIANCE = np.array([
    ((1.66, 0.86, 0.62), (1.39, 0.81, 0.66), (1.16, 0.81, 0.72), (2.11, 1.42, 0.95), (3.80, 2.07, 1.08), (10.35, 3.50, 0.98)),
    ((4.29, 3.78, 2.42), (3.40, 3.09, 2.18), (2.57, 2.44, 1.98), (4.61, 3.99, 2.63), (10.92, 7.41, 3.47), (45.67, 23.88, 6.20)),
    ((6.02, 6.63, 5.33), (4.75, 5.33, 4.58), (3.59, 4.11, 3.89), (6.32, 6.55, 5.24), (15.75, 13.12, 7.97), (68.54, 47.11, 20.41)),
    ((7.42, 9.27, 8.88), (5.92, 7.49, 7.54), (4.55, 5.81, 6.28), (7.78, 9.05, 8.48), (18.89, 18.09, 13.66), (70.24, 57.35, 34.51)),
    ((9.03, 12.31, 13.57), (7.44, 10.20, 11.57), (6.05, 8.29, 9.74), (9.57, 12.20, 13.08), (18.39, 20.59, 19.51), (35.42, 35.74, 30.43)),
    ((9.79, 13.69, 16.01), (8.55, 11.95, 14.19), (7.57, 10.51, 12.64), (10.46, 13.93, 15.92), (14.27, 18.03, 19.65), (16.90, 20.64, 21.87)),
    ((9.83, 13.76, 16.62), (9.44, 13.18, 15.97), (9.29, 12.88, 15.60), (10.54, 14.42, 17.17), (11.35, 15.44, 18.25), (11.66, 15.80, 18.60)),
    ((10.04, 13.91, 16.86), (10.05, 13.92, 16.86), (10.06, 13.92, 16.86), (10.06, 13.92, 16.86), (10.00, 13.88, 16.85), (10.02, 13.89, 16.85)),
])


def horizon_radiance(sun_elevation: float) -> np.ndarray:
    """Sky color just above the horizon for each angle in ``HORIZON_AZIMUTHS``, as rows of RGB."""
    flat = HORIZON_RADIANCE.reshape(len(HORIZON_ELEVATIONS), -1)
    row = [np.interp(sun_elevation, HORIZON_ELEVATIONS, flat[:, k]) for k in range(flat.shape[1])]
    return np.array(row).reshape(-1, 3)


def _sky_glow(mat, color_socket) -> None:
    """Feed ``color_socket`` with the scene's own sky four degrees above the horizon in the viewing direction."""
    from ..ground.terrain_material import sky_light, sky_settings
    from ..ground.terrain_nodes import Graph

    settings = sky_settings()
    if settings is None:                            # no sky has been set
        return _horizon_glow(mat, color_socket)
    g = Graph(mat, keep=True)
    if settings["state"] is not None:
        g.plug(color_socket, g.vector("SCALE", sky_light(g, settings, 0.0), scale=settings["strength"]))
        return
    sky = g.node("ShaderNodeTexSky", **settings["sky"])
    sky.sun_disc = False
    level = g.vector("NORMALIZE", g.vector("MULTIPLY", g.geometry("Incoming"), (-1.0, -1.0, 0.0)))
    g.plug(sky.inputs["Vector"], g.vector("NORMALIZE", g.vector("ADD", level, (0.0, 0.0, math.tan(math.radians(4.0))))))
    g.plug(color_socket, g.vector("SCALE", sky.outputs[0], scale=settings["strength"]))


def _horizon_glow(mat, color_socket) -> None:
    """Feed ``color_socket`` with the sky just above the horizon in the viewing direction, so that
    haze is bright toward the sun and blue away from it, like the sky behind it.

    A sky texture inside the material would do the same but makes the render about six times
    slower, because volume shaders run at every step of every ray.
    """
    import bpy

    from .. import scene as scenery
    from . import states

    info = scenery.sky_info()
    world = bpy.context.scene.world
    nodes = world.node_tree.nodes if world and world.node_tree else []
    strength = next((n.inputs["Strength"].default_value for n in nodes if n.type == "BACKGROUND"), scenery.SKY_GAIN)
    nt = mat.node_tree
    state = states.current()
    if state is None:
        colors = horizon_radiance(float(info["sun_elevation"])) * strength
    else:
        colors = states.color_toward(state, float(info["sun_azimuth"]) + np.array(HORIZON_AZIMUTHS, float), 4.0) * strength
    peak = float(colors.max())
    new, link = nt.nodes.new, nt.links.new
    geometry = new("ShaderNodeNewGeometry")
    toward = new("ShaderNodeVectorMath")
    toward.operation = "DOT_PRODUCT"
    azimuth = math.radians(float(info["sun_azimuth"]))
    # Incoming points back to the camera; half the negated dot product plus one half spans 0 to 1.
    toward.inputs[1].default_value = (-0.5 * math.sin(azimuth), -0.5 * math.cos(azimuth), 0.0)
    link(geometry.outputs["Incoming"], toward.inputs[0])
    shift = new("ShaderNodeMath")
    shift.inputs[1].default_value = 0.5
    link(toward.outputs["Value"], shift.inputs[0])
    ramp = new("ShaderNodeValToRGB")
    link(shift.outputs[0], ramp.inputs["Fac"])
    stops = [0.5 + 0.5 * math.cos(math.radians(a)) for a in HORIZON_AZIMUTHS]
    while len(ramp.color_ramp.elements) < len(stops):
        ramp.color_ramp.elements.new(0.5)
    for element, stop, color in zip(ramp.color_ramp.elements, stops, colors / peak):
        element.position = stop
        element.color = (*color, 1.0)
    gain = new("ShaderNodeVectorMath")
    gain.operation = "SCALE"
    gain.inputs["Scale"].default_value = peak
    link(ramp.outputs["Color"], gain.inputs[0])
    link(gain.outputs[0], color_socket)


FLAT = 300.0            # a sheet more than this many times as wide as it is thick needs the other way through a volume
FLAT_STEPS = 3.0        # length of a step on that way, as a multiple of what Cycles would take


def is_flat(p: CloudParams) -> bool:
    """Whether Cycles' usual way through a volume would draw flat patches with straight edges into this cloud.

    It looks into the box around the cloud in a fixed number of places first, to learn how dense each part of it is. In a very
    wide and thin sheet it misses some. Seen with 160 m over 160 km; 400 m over 160 km and 600 m over 120 km were clean."""
    return p.kind == "sheet" and max(p.size[:2]) > FLAT * p.size[2]


def prepare_render(light_bounces: int = 24, flat: bool = False) -> None:
    """Let light bounce often enough inside clouds. Call it again after ``render.configure``,
    which sets its own limits. Limits that are already higher are left alone.

    ``flat`` is for a very wide and thin sheet, see :func:`is_flat`. Cycles then marches through all volumes of the scene in
    even steps. A sky of two sheets took 2 to 2.5 times as long that way."""
    import bpy

    cycles = bpy.context.scene.cycles
    if flat:
        cycles.volume_biased, cycles.volume_step_rate = True, FLAT_STEPS
    cycles.volume_bounces = max(cycles.volume_bounces, light_bounces)
    cycles.max_bounces = max(cycles.max_bounces, light_bounces)


# -------------------------------------------------------------------------------------- build


def _heap_settings(p: CloudParams, size, resolution: int, seed: int) -> dict:
    wind = math.radians(p.wind_azimuth - p.rotation)
    return dict(
        size=[float(v) for v in size], resolution=resolution, seed=seed, towers=p.towers, dome=p.dome,
        lean=[p.lean * math.sin(wind), p.lean * math.cos(wind)], lumps=p.lumps, puffiness=p.puffiness,
        billow_size=p.billow_size, edge_softness=p.edge_softness, wispiness=p.wispiness,
        base_flatness=p.base_flatness, base_water=p.base_water, unevenness=p.unevenness, anvil=p.anvil,
    )


def _place(name: str, volume, collection, position, turn: float):
    import bpy

    obj = bpy.data.objects.new(name, volume)
    obj.location = position
    obj.rotation_euler = (0.0, 0.0, -math.radians(turn))
    collection.objects.link(obj)
    return obj


def build(spec: dict, seed: int = 0, collection=None) -> dict:
    """Create clouds in the current scene. See the module docstring and :class:`CloudParams`.

    Returns ``{"objects": [...], "report": {...}}``. The report lists the bounding box, the number
    and size of voxels, the cache files, timings and the render settings the cloud needs.
    """
    import bpy

    start = time.time()
    p = params_from_spec(spec)
    collection = collection or bpy.context.scene.collection
    folder = cache_folder(p)
    material = cloud_material(f"cloud_{p.kind}", p.optical_depth / p.size[2], p.visibility, p.silver_lining,
                              p.fade if p.kind == "sheet" else 0.0, p.sky_haze)
    objects, volumes, count = {"heap": _build_heap, "field": _build_field, "layer": _build_layer,
                               "cirrus": _build_cirrus, "sheet": _build_sheet, "shell": _build_shell}[p.kind](p, seed, collection, folder, material)
    prepare_render(p.light_bounces, is_flat(p))

    corners = [obj_corner for obj, facts in objects for obj_corner in _corners(obj, facts["bounds"])]
    box = [[round(float(v), 3) for v in end(corners, axis=0)] for end in (np.min, np.max)] if corners else None
    report = {
        "kind": p.kind,
        "clouds": count,
        "bounding_box": box,
        "base_height": p.position[2] if p.kind != "shell" else 0.5 * p.size[0] * 2.0 * p.gap,
        "voxels": sum(f["voxels"] for f in volumes),
        "voxel_size": round(min((f["voxel_size"] for f in volumes), default=0.0), 5),
        "extinction_per_meter": p.optical_depth / p.size[2],
        "cache_files": [f["file"] for f in volumes],
        "cache_reused": all(f["reused"] for f in volumes),
        "seconds": {"density": round(sum(f["seconds"] for f in volumes), 2), "total": round(time.time() - start, 2)},
        "render_needs": {"volume_bounces": p.light_bounces, "max_bounces": p.light_bounces,
                         **({"volume_biased": True, "volume_step_rate": FLAT_STEPS} if is_flat(p) else {})},
        "notes": p.notes + ["Call clouds.prepare_render() after render.configure(), or pass it the bounces above; "
                            "with fewer than 12 volume bounces clouds turn dark and hard."],
        "params": p.to_dict(),
    }
    return {"objects": [obj for obj, _ in objects], "report": report}


def _corners(obj, bounds) -> list:
    """World-space corners of a volume, from the bounds stored with its grid."""
    from mathutils import Matrix, Vector

    m = Matrix.LocRotScale(obj.location, obj.rotation_euler, obj.scale)
    (x0, y0, z0), (x1, y1, z1) = bounds
    return [tuple(m @ Vector((x, y, z))) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]


def _build_heap(p, seed, collection, folder, material):
    if p.time is not None:
        return _build_living(p, seed, collection, folder, material)
    settings = _heap_settings(p, p.size, p.resolution, seed)
    volume, facts = _cached_volume("cumulus", folder, lambda: _one_cloud(fields.heap_cloud, settings), settings)
    volume.materials.append(material)
    return [(_place("cumulus", volume, collection, p.position, p.rotation), facts)], [facts], 1


def _living_shape(p, seed: int) -> tuple:
    """Name, generator and settings of a cloud with a time, as ``_cached_file`` takes them."""
    settings = _heap_settings(p, p.size, p.resolution, seed)
    settings.pop("anvil")
    wind = math.radians(p.wind_azimuth - p.rotation)
    if p.broken_layer != "none":
        settings = dict(size=p.size, resolution=p.resolution, seed=seed, time=round(p.time, 4), wind=[math.sin(wind), math.cos(wind)],
                        remnants=p.broken_layer == "remnants")
        return "broken_layer", lambda: _one_cloud(evolution.broken_layer, settings), {**settings, "version": LAYER_VERSION}
    settings.update(time=round(p.time, 4), lifetime=p.lifetime, turret_life=p.turret_life, shear=p.shear,
                    turnover=p.turnover, scud=p.scud, wind=[math.sin(wind), math.cos(wind)])
    for name, usual in LIFE_OPTIONS.items():
        if getattr(p, name) != usual:                     # left out otherwise, so that clouds kept in a cache are still found
            settings[name] = getattr(p, name)
    return "living_cumulus", lambda: _one_cloud(evolution.living_cloud, settings), {**settings, "version": LIFE_VERSION}


def bake(spec: dict, seed: int = 0) -> str:
    """Write the density file of a cloud with a ``time`` ahead of :func:`build`. Returns its path, or where there are
    two that of the first: the fine middle of a sheet, or the whole of a shell with a fine window.

    This does not touch the Blender scene, so it can run in a second thread while a frame renders:
    bake the next frame of a timelapse during the current one and its build takes no time. The spec
    needs a ``cache_dir``.
    """
    p = params_from_spec(spec)
    if p.kind not in ("heap", "sheet", "shell") or p.time is None or not p.cache_dir:
        raise ValueError("bake needs a spec of kind heap, sheet or shell with a time and a cache_dir")
    os.makedirs(p.cache_dir, exist_ok=True)
    shapes = {"sheet": _sheet_parts, "shell": _shell_parts}[p.kind](p, seed) if p.kind != "heap" else [_living_shape(p, seed)]
    return [_cached_file(name, p.cache_dir, make, settings)[0] for name, make, settings in shapes][0]


def _build_living(p, seed, collection, folder, material):
    """One cumulus at a moment of its life. Only the shape is generated; drift moves the object."""
    if p.anvil > 0:
        p.notes.append("anvil is ignored for a cloud with a time")
    name, make, settings = _living_shape(p, seed)
    volume, facts = _cached_volume(name, folder, make, settings)
    volume.materials.append(material)
    wind, gone = math.radians(p.wind_azimuth), p.drift * p.time * 60.0
    position = (p.position[0] + gone * math.sin(wind), p.position[1] + gone * math.cos(wind), p.position[2])
    return [(_place("cumulus", volume, collection, position, p.rotation), facts)], [facts], 1


def _shell_look(p, seed: int) -> dict:
    """What a cloud shell looks like, for shell.Weather. Lengths are in units of the ball's radius."""
    ball, base = 0.5 * p.size[0], 1.0 + 2.0 * p.gap
    minutes = 0.0 if p.time is None else round(p.time, 4)
    around = 60.0 * minutes / (ball * base)
    gather = None
    if p.gather:
        latitude, bearing, reach, left = (float(v) for v in p.gather)
        gather = (tuple(round(float(v), 6) for v in shell.direction(latitude, bearing - p.rotation)), math.radians(reach), min(max(left, 0.0), 1.0))
    return dict(seed=seed, minutes=minutes, coverage=p.coverage, base=base, thickness=p.size[2] / ball, veils=p.veils,
                streak_length=p.streak_length / ball, streak_width=p.streak_width / ball, curl=p.curl, wispiness=p.wispiness,
                undulation=p.undulation, wave_length=p.wave_length / ball, trails=p.trails, edge_softness=p.edge_softness,
                base_water=p.base_water, unevenness=p.unevenness, renewal=p.renewal, turn=p.drift * around, shear=p.shear * p.size[2] / 1000.0 * around,
                gather=gather)


def _shell_parts(p, seed: int) -> list[tuple]:
    """The grids of a cloud shell, one or two of them, each as a name, a generator and its settings."""
    look, ball, voxel = _shell_look(p, seed), 0.5 * p.size[0], p.size[0] / p.resolution
    pieces, window = [("shell", voxel, False)], None
    if p.near:
        latitude, bearing, reach, finer = (float(v) for v in p.near)
        window = (shell.direction(latitude, bearing), reach)
        pieces.append(("shell_near", voxel / finer, True))
    parts = []
    for name, spacing, inside in pieces:
        def make(spacing=spacing, inside=inside):
            around = (window[0], window[1] / (ball * look["base"])) if inside else None
            return shell.gathered(shell.Weather(**look, finest=spacing / ball, window=around), radius=ball, voxel=spacing,
                                  window=window, only_window=inside, coarse=voxel)
        key = {**look, "radius": ball, "voxel": spacing, "coarse": voxel, "inside": inside, "window": p.near, "version": SHELL_VERSION}
        parts.append((name, make, key))
    return parts


def _build_shell(p, seed, collection, folder, material):
    """Silky veils around a ball, with a finer grid where the camera goes in."""
    import bpy

    objects, volumes = [], []
    for name, make, settings in _shell_parts(p, seed):
        volume, facts = _cached_volume(name, folder, make, settings)
        if not facts["voxels"]:                         # a clear sky, as at the start of a film in which clouds gather
            bpy.data.volumes.remove(volume)
            continue
        volume.materials.append(material)
        objects.append((_place(name, volume, collection, p.position, p.rotation), facts))
        volumes.append(facts)
    return objects, volumes, min(1, len(objects))


def _build_field(p, seed, collection, folder, material):
    """All clouds of the field in two grids: a fine one near the middle and a coarse one around it.

    Cycles prepares every volume object separately, which takes seconds each, so one grid that
    holds hundreds of clouds renders far sooner than hundreds of instances.
    """
    lo, hi = sorted(float(v) for v in p.cloud_width)
    spots = fields.scatter_field(p.size[:2], p.coverage, (lo, hi), seed, clumping=p.clumping, keep_clear=p.keep_clear)
    if not len(spots):
        raise ValueError("No cloud fits this field; raise size or coverage, or lower keep_clear or cloud_width.")
    ratio = hi / lo
    widths = [lo * ratio ** f for f in (0.2, 0.55, 0.88)]
    limits = [lo * ratio ** f for f in (0.4, 0.75)]
    voxel = hi / p.resolution

    @lru_cache(maxsize=None)
    def shape(c: int, v: int, spacing: float):
        """Shape ``v`` of size class ``c``, generated at about the spacing of the grid it goes into."""
        width = widths[c]
        # Small clouds are flatter for their width, and more of them is torn: they are the short-lived ones.
        settings = _heap_settings(p, (width, width * (0.72, 0.85, 0.95)[(v + c) % 3], p.size[2] * (width / hi) ** 1.15),
                                  max(24, round(width / spacing)), seed * 1000 + 10 * c + v)
        settings["towers"] = max(3, round(p.towers * (0.55, 0.8, 1.1)[c]))
        settings["wispiness"] = min(1.0, p.wispiness + (0.2, 0.08, 0.0)[c])
        return fields.heap_cloud(**settings)

    def assemble(near: bool, spacing: float):
        rng = np.random.default_rng([seed, 23])
        total = _as_vdb(np.zeros((1, 1, 1), np.float32), spacing)
        for x, y, width in spots:
            c = int(np.searchsorted(limits, width))
            v, spin, tall = int(rng.integers(p.variants)), rng.uniform(-math.pi, math.pi), rng.uniform(0.8, 1.2)
            if (math.hypot(x, y) < p.detail_radius) != near:
                continue
            # With a lean, every cloud must lean the same way, so only small turns are allowed.
            turn = spin if p.lean == 0 else 0.1 * spin
            grow = float(width) / widths[c]
            block, first = fields.turned_copy(*shape(c, v, spacing), spacing, (x, y, 0.0), turn,
                                              (grow, grow, min(grow * tall, 1.25)))
            # Clouds may touch, so keep the denser of the two wherever their boxes overlap.
            present = np.zeros_like(block)
            total.copyToArray(present, ijk=first)
            total.copyFromArray(np.maximum(block, present), ijk=first)
        return total

    settings = {**_heap_settings(p, p.size, p.resolution, seed), "spots": spots.round(1).tolist(), "variants": p.variants,
                "cloud_width": [lo, hi], "detail_radius": p.detail_radius}
    reach = np.hypot(spots[:, 0], spots[:, 1])
    objects, volumes = [], []
    for near, spacing in ((True, voxel), (False, 3.0 * voxel)):
        if not ((reach < p.detail_radius) == near).any():
            continue
        volume, facts = _cached_volume(f"field_{'near' if near else 'far'}", folder,
                                       lambda: assemble(near, spacing), {**settings, "voxel": spacing})
        # Coarse voxels cannot show an edge sharper than themselves, so the far part can be thinner,
        # which renders faster and looks the same.
        volume.materials.append(material if near else cloud_material("cloud_far", 0.4 * p.optical_depth / p.size[2],
                                                                     p.visibility, p.silver_lining, sky_haze=p.sky_haze))
        objects.append((_place(volume.name, volume, collection, p.position, p.rotation), facts))
        volumes.append(facts)
    return objects, volumes, len(spots)


def _build_layer(p, seed, collection, folder, material):
    """A fine deck near the middle and a coarse one around it, cut from the same pattern."""
    width = max(p.size[:2])
    core = min(width, 2.0 * p.detail_radius)
    voxel = core / p.resolution
    parts = [("deck_near", core, voxel, 0.0)]
    if width > core:
        parts.append(("deck_far", width, 3.0 * voxel, core))
    objects, volumes = [], []
    for name, span, spacing, hole in parts:
        settings = dict(width=span, thickness=p.size[2], voxel=spacing, seed=seed, coverage=p.coverage,
                        lump_size=p.lump_size, puffiness=p.puffiness, edge_softness=p.edge_softness,
                        wispiness=p.wispiness, unevenness=p.unevenness, hole=hole)
        volume, facts = _cached_volume(name, folder, lambda: _one_cloud(fields.layer_cloud, settings), settings)
        volume.materials.append(material)
        objects.append((_place(name, volume, collection, p.position, p.rotation), facts))
        volumes.append(facts)
    return objects, volumes, 1


def _build_cirrus(p, seed, collection, folder, material):
    settings = dict(size=p.size, resolution=p.resolution, seed=seed, coverage=p.coverage, streak_length=p.streak_length,
                    wind_azimuth=p.wind_azimuth - p.rotation, curl=p.curl, wispiness=p.wispiness)
    volume, facts = _cached_volume("cirrus", folder, lambda: _one_cloud(fields.cirrus_cloud, settings), settings)
    volume.materials.append(material)
    return [(_place("cirrus", volume, collection, p.position, p.rotation), facts)], [facts], 1


def _sheet_parts(p, seed: int) -> list[tuple]:
    """Name, generator and settings of the grids of a sheet, as ``_cached_file`` takes them: a fine middle and
    a coarse surrounding that fade into each other."""
    reach = 0.5 * max(p.size[:2])
    core = min(p.detail_radius, reach)
    fine = 2.0 * core / p.resolution
    common = dict(size=p.size, seed=seed, time=round(p.time or 0.0, 4), wind=math.radians(p.wind_azimuth - p.rotation), veils=p.veils,
                  coverage=p.coverage, streak_length=p.streak_length, streak_width=p.streak_width, curl=p.curl,
                  wispiness=p.wispiness, undulation=p.undulation, wave_length=p.wave_length, trails=p.trails,
                  edge_softness=p.edge_softness, unevenness=p.unevenness, drift=p.drift, shear=p.shear, renewal=p.renewal)

    def part(name: str, voxel: float, ring, **more) -> tuple:
        # Everything in a sheet is longer than it is wide and wider than it is thick, and so are its voxels.
        settings = dict(common, spacing=[2.5 * voxel, voxel, min(voxel, p.size[2] / 40.0)], ring=ring, **more)
        return name, lambda: _one_cloud(sheet.sheet_cloud, settings), {**settings, "version": SHEET_VERSION}

    if reach <= core:
        return [part("sheet", fine, [0.0, math.inf])]
    # Cycles enters and leaves a volume through the sides of its blocks of voxels. Where the two grids overlap, their voxels must
    # not lie on common planes: a ray that meets the sides of both at the same spot misses one, and a flat gray patch shows.
    return [part("sheet_near", fine, [0.0, core]), part("sheet_far", 3.0 * fine, [core, math.inf], offset=0.45)]


def _build_sheet(p, seed, collection, folder, material):
    objects, volumes = [], []
    for name, make, settings in _sheet_parts(p, seed):
        volume, facts = _cached_volume(name, folder, make, settings)
        volume.materials.append(material)
        # the first axis of the grid is the wind, which blows toward wind_azimuth whatever the rotation of the area
        objects.append((_place(name, volume, collection, p.position, p.wind_azimuth - 90.0), facts))
        volumes.append(facts)
    return objects, volumes, 1
