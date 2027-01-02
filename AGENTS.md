# Driving geosky as an agent

geosky has no interface. You write a JSON spec, geosky builds it in Blender and renders it, and
you look at the pictures and the report and change the spec. This file is the working method.
`docs/reference.md` lists every parameter and preset; `geosky/spec.py` documents the spec.

## The loop

1. Write a spec. Start from a preset and change little.
2. `geosky build spec.json --quality draft`. It prints a short report: where the pictures are,
   sizes of the trees, timings, and notes (clamped values, views that are too dark or bright).
3. Open every picture and look at it. Numbers tell you a tree is 14 m tall; only the picture
   tells you whether it looks like an oak.
4. Change one thing, build again. When it is right, build once with `--quality final`.

`draft` is half size and 24 samples, for shape and layout. `preview` (the default) is full size
and 64 samples. `final` is 256 samples.

## What makes it look real

A scene can be correct in every part and still look computed. What gives it away is nearly always on this list, and
nearly always in this order. Go down it before you touch anything else; the first lines do ten times what the last do.

| # | What gives it away | What to do |
| --- | --- | --- |
| 1 | Plants with no history: every tree of one age, whole, healthy and evenly rounded | Mix ages (`age_range` from saplings to old), mix two or three species, give the main tree a real age (an oak of 170 is an individual, one of 45 is a lollipop) and its own `seed`. See "Old trees". |
| 2 | Plants spread evenly | Stand them in groups with gaps: several small scatters, not one large one; a hedge or a wood's edge as a line; the single tree apart from it. Inside a wood use `wood`, which sorts its trees into tall and suppressed ones. See "A wood". |
| 3 | Ground that is one thing to the horizon | `field_patches` on the grass, flowers in drifts (`flower_patchiness`), several kinds of plants in patches of their own size (`grass.plants`), `bare` spots, `litter` under trees, `rocks`, a path or a bank. A late hayfield is the color of its seed heads (`stalks` with `rusty_heads`). Where two things meet (field and wood, water and shore) the edge is ragged and has its own plants. |
| 4 | No air | `"air": "haze"` as soon as the view is deeper than a kilometer or looks toward the light. Mist in mountains lies in banks with a shape and a place: `"air": {"banks": ["slopes", "valley"]}`. See "Air". |
| 5 | An empty or even sky | Clouds in the distance, low in the frame (a `cumulus_field` 5 to 10 km off), `high_clouds` 0.2 behind them. A bare blue sky is rare in a good photograph. Or no blue at all: `"overcast": true` or `"dusk": true` in `sky`. |
| 6 | Flat light | Sun at 15 to 40 degrees, from the side or from three quarters behind the subject, never behind the camera. `match_sun: true` keeps light and shade in their natural proportion. |
| 7 | A camera no person would hold | Eye height 1.5 to 1.7 m, lens 27 to 50 mm for a landscape, the horizon off the middle, something near in the frame. A long lens from far away flattens the scene into a backdrop. |
| 8 | A render shown as a picture | Nothing to do: every build is developed (`look`). Do not switch it off, and do not sharpen or saturate afterward. |

Work beside a photograph. Find one of the place and light you are after (your own, or one you may look at) and keep it
open next to every build, at the same size. Do not work from memory or from a description: the eye forgives nothing it
can compare.

1. Camera first: the height of the horizon in the frame, how large the subject stands, what the lens does to the
   distance. Nothing else can be judged before this matches.
2. Then the direction and height of the sun, read from the shadows.
3. Then the large shapes: the outline of the main tree, the line of the wood, the lie of the land.
4. Then air and sky.
5. Then the ground and everything small.
6. The look last: `geosky match out/main.png photo.jpg`, then `--fit`.

After each build name the three largest differences between the two pictures, mend the largest, build again. When the
difference is in something the spec cannot say, that is a finding about geosky: write it into your report instead of
covering it with the look.

- A bare horizon reads as the edge of a model. Close it with a far wood: two or three grown trees of 45 to 70 years,
  each with `"copies": {"count": 170, "area": {"center": [-100, 830], "size": [1500, 60]}, "spacing": 6, "scale": [0.6, 1.2]}`,
  in a band 600 to 1000 m from the camera and wider than the view. Five hundred copies cost a few seconds to build and
  little to render, and in haze they read as a wood line. Fewer than a hundred read as single trees. Land between
  camera and band can hide it: look at a draft.
- Young trees do not make a wood's edge: a real one is closed to the ground by shrubs, and there are no temperate
  shrubs yet. Until then keep the foot of a wood out of the frame, behind a rise or tall grass.
- `draft` quality is enough for steps 1 to 3. Judge air, ground and look at `preview` or better.
- A reference is for your eyes. Do not put other people's pictures into a repository or a page, and do not name a
  film or a photographer in a spec or a commit.
- `geosky advise scene.json` reads this list off a spec before anything is built: a stand of one age, the sun behind
  the camera, an empty sky, a camera on stilts. Every build repeats it as `advice` in its report. It is advice: a
  botanical plate wants what it warns about.
- The report's `notes` speak up about more by themselves: a tree whose foot is hidden by grass on a rise, a
  view that is too dark or too bright. Read both after every build.

## Commands

    geosky doctor                              is Blender found and new enough, is the compiled core in use
    geosky native                              build the compiled core (needs Rust; optional, same results, faster)
    geosky tree english_oak --age 45           one tree from four sides (add --rod for a 2 m rod to read its size against)
    geosky plant saguaro --age 130             one cactus or succulent from four sides
    geosky plant ivy --age 20 [--on wall]      a climber on a tree, on a wall or on the ground
    geosky build scene.json [--quality draft]  a whole scene
    geosky film english_oak norway_spruce      trees growing through their seasons, as numbered pictures
    geosky light scene.json light.png          where the sun gets in between the trees, without Blender
    geosky environments                        forest, desert, tundra, city ...: what each has, by part
    geosky presets [part]                      species, bark, foliage, clouds, terrain, grass, rocks, water, plants
    geosky presets grass --environment desert  only the presets that belong to an environment
    geosky params [part]                       every parameter: default, range, meaning
    geosky skeletons out.png beech ash         growth previews in seconds, no Blender
    geosky looks                               the looks a picture can be developed with
    geosky develop main.exr --look print       develop a kept render again with another look: a second, no new render
    geosky match main.png photo.jpg            what differs from a reference picture, in five plain lines
    geosky match --fit main.exr photo.jpg      fit a look to the reference (saved as look.json)
    geosky advise scene.json                   what the picture is likely to give away, read off the spec
    geosky reference                           rewrite docs/reference.md

## A scene

    {
      "name": "oak_meadow", "seed": 1, "season": "summer",
      "sky": {"sun_elevation": 30, "sun_azimuth": 240},
      "terrain": {"preset": "meadow"},
      "trees": [{"species": "english_oak", "age": 45, "position": [0, 0]}],
      "grass": {"preset": "meadow"},
      "clouds": [{"preset": "fair_weather"}],
      "cameras": [{"name": "main", "azimuth": 200, "lens": 50}],
      "render": {"resolution": [1600, 1200]}
    }

Meters, +Z up, +Y north, +X east. An azimuth is a compass bearing in degrees. A camera's
azimuth is where the camera stands as seen from the subject (200 means south-south-west of it),
and the sun's azimuth is where the sun stands. A sun behind or beside the camera lights the
subject evenly; a sun facing the camera gives rim light and glowing leaves. Low sun (15 to 35
degrees) gives shape; a noon sun flattens everything.

Each part takes `"preset"` plus any of that part's parameters as overrides. Parts you leave out
are not built: no `terrain` gives a flat plane, no `clouds` a clear sky.

- `environment`: a word such as `desert` that fills in the ground, the sky and the ground cover where the spec has none. See
  "Environments".
- `season`: `spring`, `summer`, `autumn` or `winter`, or a time of year from 0 to 1 (0.3 is late
  April, 0.85 early November). With a time, every tree is shown at that day by its own calendar:
  an oak half turned, a larch already bare, a spruce unchanged. A tree may give its own `season`.
  For the full green of summer write 0.55 or the word: at 0.45 many broadleaf trees still carry the yellow green of
  young leaves.

- `trees`: a list. Each tree has `species`, `age`, `position`, `seed`, `season`, and optional
  `params` (growth), `mesh`, `bark`, `foliage` overrides, and `events` (pruning). `species` is a
  preset name or the path of a JSON file of your own beside the spec, with the same fields as a
  preset and an optional `"based_on": "english_oak"` to start from one. With `count`
  and `area` it becomes a scatter. With `lineup` you get the same tree at several ages or in
  several seasons side by side. With `copies` the grown tree is repeated as cheap instances.
  `trunk_relief` (meters, for example 3) gives that much of the lower trunk real relief instead
  of shaded relief: use it when the camera stands within a few meters of the bark, and expect
  the render to take several times longer. For a camera that moves, add `trunk_relief_edge`
  (meters, for example 0.002) so the trunk is divided the same way in every picture.
  A species is a tree with room around it. `"grown_in": "forest"` makes it one that came up among others: a straight slender
  trunk without branches on its lower half, a narrow crown on top. `rank` says how it fared there (1 dominant, 0.1 suppressed),
  `room` how far off its neighbors stood.
- `wood`: a whole wood as one entry, `"wood": "redwood"` or `{"preset": "beech", "sun_lanes": 5}`: thousands of trees, tall and
  suppressed ones, glades, small trees below, and a floor. See "A wood".
- `plants`: a list, written like `trees`, of plants that are neither trees nor grass: cacti, succulents and climbers such as
  ivy, which grow `on` a tree, a rock, a wall or the ground. See "Plants that are neither trees nor grass".
- `litter`: `true` shows what the trees have shed: leaves in the air and on the ground, and the
  dead branches that came down. It needs the season as a time of year and turns a season word
  into one.
- `sky`: the sun (`sun_elevation`, `sun_azimuth`), the air, and `high_clouds` (0.2 a few wisps,
  1 a milky veil) for thin streaks of ice cloud behind everything. `match_sun: true` takes the strength and
  color of the sun from the sky model itself, so that light and shade stand in their natural proportion;
  the sun is then stronger than usual, so set the exposure again.
  `sun_disc: true` lets the camera see the sun itself, for pictures that look toward it.
  `overcast` and `dusk` put another sky in the place of the clear one. See "Skies without a sun".
- `air`: haze, mist or fog as a real medium that the whole scene stands in: `"haze"`, `"mist"`, or
  `{"visibility": 8, "scale_height": 400}`. See "Air".
- `terrain`: the land. Trees, rocks and the camera stand on it. The ground at the origin can be
  steep in `hills` and `mountains`: set `stage_radius` to level a spot for the subject. Land with
  a `visibility` is hazy, and the trees and rocks on it fade into the distance with it. `horizon_relief` closes the view
  with low hills (meters of height) and `horizon_distance` says how far off they stand: 20 to 40 meters high at 1200 meters, 100 at 4000.
  `river_valley` is a mountain valley cut by its river, with an `age` from 0 (a stream in a smooth
  upland) to 1 (a deep valley, a braided river, snow on the peaks). See it with a camera that
  follows the water: `"cameras": [{"along": "river", "height": 140, "lens": 33}]`. Use
  `resolution` 257 while looking for the view and 1025 for the picture: a river is narrower than
  the cells of a coarse mesh and shows in steps. Seen from above, the valley looks most natural with
  `cliff_bands`, `slope_belts`, `floodplain`, `gravel_bars`, `drifting_mist` and `clear_slopes` set to true;
  all are off unless you ask. `cliff_bands` also needs `view_width`. With it, `snowfields` lays the snow where wind and
  avalanches leave it, `rockfalls` takes a list of places where rock has come down, and `split_rock` breaks up the near wall
  on one side. `near_trees` takes the height, pitch and lens of the camera and stands single conifers in the groves that it
  sees up close; without it they are painted on. `world_radius` bends the land into a ball to stand
  on, with the origin on top: see "A world to stand on".
  Pale rock is the quickest giveaway of a mountain: real rock sends back about a tenth of the light. If yours reads
  as chalk, give `rock_color` values near 0.1.
- `island`: in place of terrain, a floating island: turf on soil on a keel of rock, with roots
  hanging from the cut edge. Give it grass. Use it with a transparent background for a subject
  that should stand on a page.
- `grass`: sown on the terrain, or on its own ground if there is no terrain. It is limited to
  what the main camera sees and thins out with distance. Trunks are kept clear for you. It
  follows the scene's season (browner in autumn and winter, no flowers in winter) unless you
  set `dryness` or `flower_density` yourself. `natural_leaf_light: true`, here and in a tree's `foliage`,
  gives green leaves the share of light that real ones send back and let through. Plants get darker and no
  longer glow; use it together with the sky's `match_sun`. Trees shown in spring also want
  `pale_young_leaves: true`, or their new leaves are as dark as those of summer. In autumn add `dry_leaf_light: true`, or the
  leaves that have turned glow; `turn_together: true` colors whole boughs at a time, and `fall_limit` 0.4 keeps the leaves on.
  A field is not one carpet: `field_patches` (0.35 by itself) lays stretches some `field_patch_size` meters across
  that are greener, taller and thicker, or yellower, shorter and thinner. 0.6 to 0.8 for rough pasture or a dry year.
  A field's color in late summer is that of its seed heads: `stalks` over 100 with `rusty_heads` 0.6 is red-brown, with 0 straw.
  `plants` sows several kinds, each in its own way; `stand` sets single plants at a place in the picture; `crop` grows a
  cereal in rows. `lush` is the preset for fresh spring growth (`meadow` is a hay meadow in seed, half of it straw). See "Fields".
- `snow`, `frost`: snow with a depth, and hoar frost on a clear morning. See "Snow and frost".
- `paving`, `walls`: hard ground and built walls, one or a list of each. See "Paving and walls".
- `floor`: the floor of a wood in place of a lawn: fallen leaves, moss, roots, twigs and bare earth. See "The floor of a wood".
- `rocks`: a list of single rocks or scatters. In a scene without trees the cameras frame the
  rocks; with trees, mark a rock `"subject": true` to have it framed too. A single rock can go on past
  `age` 1: `wear` rounds it until it is a ball, `greenery` grows moss on it as real plants (`moss` only
  paints), `wet` lets it glisten and `lift` floats it. See "A small world".
- `people` (experimental; needs `geosky people fetch` once): a list of persons and groups. A person: `{"look": "woman",
  "pose": "walk", "position": [3, -6], "facing": 180, "look_at": "main"}`; `seed` makes it someone else, `age` is 20 to 85, and `skin`, `hair`, `eyes`,
  `hands` and `suit` (a color) take a word, a number or parameters. A `count` makes it a group: `area` with a `center` and a
  `radius` or `size`, or `{"view": "main", "near": 8, "far": 150}` for the ground a camera sees, or a `path` of points to walk along;
  a `pose` list there lets every person draw one. Say who people are with `who`, a mix of weights: `{"sex": {"woman": 1, "man": 1}, "age":
  [25, 60]}` or the name of one (`"large_city"`); left out, a group is a broad mix of the world. `look`, `skin`, `hair`, `age` beside it win. Poses: `stand`, `stand_even`, `walk` (`moment` 0 to
  5), `look_up`, `hands_on_hips`, `sit` (`"on": "rocks.0"` or a height such as 0.45), `sit_ground`, `lean` (`"on": "trees.0"`). Feet
  follow the ground; nobody stands in a trunk, a rock, low branches, water or someone else, and the notes say who was moved.
  Each person is drawn as finely as the camera that shows them largest needs: from 300 pixels tall in full (half a minute and more
  each, so mind groups close to a camera), below that at four cheaper levels. `parts.people` of the report gives level and place of each.
  A camera can look at someone: `{"look_at": "people.0", "distance": 0.8}` is a portrait from the side they face, `"part": "figure"`
  the whole body, `azimuth` and `elevation` go round them. `"people.1.4"` is the fifth of a group. Tall grass hides feet: use
  `park` or `lawn` where they should show. See `examples/oak_walk.json`, `people_meadow.json` (30 people) and `people_crowd.json` (200).
  One person outside a scene can wear sewn clothes: `geosky person woman --clothes` (1 to 6 minutes the first time, then kept; needs `geosky native`). With `--shoes` as well, the trousers are cut and draped over those shoes. People in scenes wear the suit, and shoes (`"shoes": "leather"`, or false for barefoot).
- `water`: a pond, a lake, the sea or a river that runs, written like every other part: `{"preset": "pond", "at": [9, -4]}`, or just
  `"sea"`. A list holds several. See "Water".
- `water` with a `drop` instead of a preset: where a drop of rain goes. `{"drop": {"on": "trees.0"}}` lands one on the highest twig of
  the first tree and follows it: along the wood while that leads down, off it as a drip where a
  branch droops, and on from whatever it hits, to the ground. `on` can also be `rocks.0`, `terrain`
  or `island`, and `at` is the place it lands, `[x, y]` (needed on land). With `ride` (meters) a
  drop that reaches the river goes that far down it; `reach` (meters) sets how far around `at` the
  land is searched. Nothing is drawn: `parts.water` in the report has the
  way as points in the world, a time in seconds and a state for each (`on`, `falling`, `afloat`), and
  the same points in each camera's picture as shares from its left and top, which do not say whether
  something stands in front. `time` adds `now`, where the drop is that many seconds after it landed. To wet
  the bark behind a drop on a close-up trunk (`bark.trunk_piece`), use `geosky.wet` from Python: see
  `unroll` and `wet` there.
- `clouds`: a list. A single cloud without a `position` is put in the main camera's view;
  `distance` and `side` (-1 left edge, 1 right edge) move it. `altostratus` is a soft silky sheet that a
  camera may fly through and `cirrostratus` a thin milky veil high above it; see "A sheet of cloud".
  `{"preset": "small_world", "around": "rocks.0"}` puts the silky clouds of a planet around a rock.
  A heap with a `time` that fills the picture wants a `resolution` of 400 to 700 and `lobe_spread` 1, `cauliflower`, `torn_edges`
  and `broken_base`. Put others behind it with `broken_layer`: `bank` for the distance, `remnants` for thin scraps high up.
  `sky_haze` fades far clouds into the scene's own sky.
- `obstacles`: solid shapes that trees grow around and are shaded by: a box, sphere or cylinder,
  or `{"type": "mesh", "file": "barn.obj"}` for a model of your own, read from beside the spec
  (see `geosky/shapes.py`). `avoid` makes shoots turn away before they touch; `cling` makes them
  run along the surface, like a plant trained on a wall.
- `neighbors`: shade as if the trees stood in a wood. With `from_year` and `until_year` the wood
  grows up or is felled during the tree's life. `wind`: a prevailing wind they lean from.
- `cameras`: a list; each gives one picture. `azimuth`, `lens`, `margin` (1.15 fills the frame
  with the subject, 2 leaves room around it), `eye_height`, or `elevation` for a raised view,
  or an explicit `location` and `look_at`. On land with a river, `"along": "river"` stands over
  the water where it passes the stage, `height` meters up, and looks up the valley at the river
  `ahead` meters on (120 and 1500 unless you say otherwise).
  `"depth_of_field": {"distance": 7, "fstop": 2.8}` focuses at that many meters and blurs the rest: a picture taken from
  within plants, or of one thing close to the lens, is not believable without it. `roll` in degrees turns the camera about
  its line of sight (positive: the horizon runs up to the right). A hand-held horizon is rarely level to the degree, and a
  camera that looks straight up needs `roll` to turn the picture at all. `shift_y` moves the frame up or down without tilting
  the camera.
- `look`: how the picture is developed from the render: `"natural"` unless you say another (`geosky looks`), a dict
  such as `{"preset": "print", "film": {"grain": 0.01}}`, or `false` for the renderer's own picture. See "From render to photograph".
- `export`: `["usd"]`, `glb`, `fbx`, `obj` or `abc`, written next to the .blend file.

### Land you lay out

A terrain preset with a seed gives land that is found: you look at it and choose a camera. When the picture comes first (a
wall on the left that falls to the lake, a peak between two slopes), give `terrain.layout`:

    "terrain": {"preset": "mountains", "view_width": 75, "size": 8000, "resolution": 1025, "layout": {
        "floor": -60,
        "crests": [
            {"seen": [[0.0, 0.25, 3300], [0.12, 0.35, 3900], [0.25, 0.48, 4300]], "foot": [1500, 1100]},
            {"line": [[1500, 5300, 900], [1700, 2700, 1100], [2400, 600, 1000]], "foot": 1400, "points": 40}],
        "lakes": [{"around": [[-900, 120], [560, 120], [420, 5000], [-500, 5000]]}],
        "islands": [{"seen": [0.52, 0.55], "wide": 30, "deep": 18, "high": 3}]}},
    "cameras": [{"location": [0, 0, 9], "look_at": [0, 1000, 20], "lens": 24}]

- **Heights are as you give them**; the stage is not moved to 0. Give the camera three numbers for `location` and `look_at`.
  A camera with `[x, y]` and an `eye_height` also works, but then nothing may be `seen`.
- `seen` copies a skyline: read points of the crest off the picture as shares of its width and height, and give each a distance. The
  finished crest stands within about 1 percent of the picture's height of them. Crests behind one another need
  honest distances (1, 3, 8, 15 km): they decide how large the gullies look and how much air lies between.
- `foot` decides how steep a side is: a crest 800 m high with its foot 1200 m away is a mountain, 2500 m away a hill. `[left, right]` is as seen
  by somebody walking along the line from its first point to its last.
- `points` and `spurs` decide the character: 0 and 0.15 a smooth wooded hill, 40 and 0.3 a rocky ridge, 110 spires.
- Lakes, islands and low ground go by the height `water` (0). Name the water itself under `"water"`, for example
  `{"preset": "stony_lake"}`; it takes its level from the layout.
- A `shelf` is where somebody stands who looks out over a valley: even ground, an edge, a steep slope below it.
- The same rivers, creep and landslides work on it as on other land (`erosion`, `softness`, `talus_angle`, `crags`). `size` is the width of the
  finest part, which lies in front of the camera when `view_width` is set; set that a few degrees wider than the lens sees.
- It takes about 3 s at a `resolution` of 513, 7 s at 1025 and 30 s at 2049, half as much again with `geology`, and 3.4 GB of memory at 2049.
  That is paid once: the land is kept in the cache (`GEOSKY_CACHE`), and colors,
  snow and air can change without it being made again.

### Rock with beds

Steep ground made of noise looks like a crumpled curtain. `terrain.geology` gives a range one pile of hard and soft beds and
one set of joints, and the land, its colors and what grows on it all follow from them:

    "terrain": {"preset": "mountains", "geology": "limestone"}
    "terrain": {"preset": "mountains", "geology": {"preset": "sandstone", "dip": 3, "thickness": [10, 60]}}
    "terrain": {"preset": "layered_mountains"}                          limestone, with brush on its ledges

Hard beds stand as cliffs, soft ones lie back as ledges, the same bed comes back on the next mountain, chimneys run down the joints,
broken stone gathers below. Presets: `limestone`, `sandstone`, `schist` (steep slabs), `granite` (no beds, great split faces), `gray_alps` (pale
peaks over wooded slopes). It works on `hills`, `mountains`, `lake` and `coast` and on land with a `layout`.

| You see | Change |
| --- | --- |
| Lines on a wall that run the wrong way | `dip` and `dip_toward`: a wall that runs along that bearing shows the tilt |
| Everything is rock, nothing grows | `soil_slope` up (46 brush on dry mountains, 60 to 70 wet wooded ones), `bare_above` to the height where the rock begins |
| Steps like a stair | `contrast` down to 4, `thickness` with a wider span |
| Rock too pale in the sun | `colors`; 0.10 to 0.14 is sunlit gray rock, 0.2 is already a pale limestone |
| No snow on the ledges | `snow_line` lower; snow lies on the soft beds and leaves the hard ones bare |

Ledges need a fine mesh: set `view_width` (or a `layout`), or raise `resolution`; on coarser cells the beds are painted, and the build says so.
Look at such walls from 150 m and more. The land is a height field, so a face close to the camera comes out soft and has no overhangs; put
`rocks` there. It adds about 2 s to the making of the land at a `resolution` of 513, 4 s at 1025 and 16 s at 2049. Without `geology` a terrain is what it was before.

### Air

Outdoors you never see a thing itself, you see it through air. A wood 2 km away is paler and bluer than the hedge in
front of it, the sky whitens toward the horizon and around the sun, and on a damp morning light stands in the air as
shafts. A picture without this looks like a model on a table, however good the trees are.

There are two ways to have it, and they are not meant to be mixed:

| | `terrain.visibility` (the default, 45 km) | `air` |
| --- | --- | --- |
| what it is | haze painted into the land and what stands on it, by distance | a volume the renderer traces |
| sky, sun, shadows | unchanged | the sky pales, the sun gets a glow, shadows fall through the air as shafts |
| mist between trunks, fog | no | yes |
| cost | none | a frame takes two to four times as long |

    "air": "haze"                                      summer haze, 14 km
    "air": {"visibility": 8, "scale_height": 400}      heavier and lying low
    "air": {"preset": "mist", "base": -12}             mist that fills the valley below the camera

`visibility` is in kilometers: how far one can see at ground level. `scale_height` is the height in meters over which the
air thins to a third: 1200 for the haze of a day, 100 for a damp layer, a few meters for mist over a field, which trunks
stand in and crowns stand out of. Presets: `clear` (40 km), `haze` (14), `heavy_haze` (6), `mist` (1.5), `ground_mist`,
`fog` (0.3); `geosky presets air` describes them. With `air` set, leave `terrain.visibility` out: geosky then switches
the painted haze off, on the land and in the clouds, so that distance is not counted twice. `ground_mist` is the exception: it
ends over your head and leaves the distance clear, so give the land its `visibility` as well.

- Air shows most when you look toward the light, and hardly at all with the sun behind you. For shafts the sun must
  come through gaps (a crown, a wood's edge, a broken cloud) toward the camera, 20 to 60 degrees off its axis, against
  something dark.
- Haze takes light out of the sun and gives it to the shade: contrast drops, which is right. Meter again
  (`"render": {"exposure": "meter"}`) rather than pushing the sun.
- `report.parts.air.sun_from_overhead` is the share of sunlight that would reach the ground from straight above; at
  a low sun far less arrives, and fog under a low sun is dim and gray. That is what fog is.
- Mist and fog want more samples than clear air: 128 and up before the air is smooth.
- Clear mountain air is far clearer than one writes from habit: 150 to 250 km on a fine autumn day, not 60 to 80.
  With too much haze the shaded side of a mountain lifts to gray; in a photograph it is nearly black.
- Inside a wood the painted haze turns shaded trunks blue: `"air"` there, or `terrain.visibility` 200.
- Plain `air` is level: it cannot hang in shreds on one slope. For that, give it `banks` (next).

#### Mist with a shape

The slabs above are the same from one end of the land to the other. After rain, or on a cold morning, mist comes in
banks. `air.banks` is a list of them; each is a word or a dict:

    "air": {"banks": ["slopes"]}                             low cloud after rain: level shreds on the hillsides
    "air": {"banks": ["valley", {"place": "gullies"}]}       a white valley floor, and mist in the side valleys
    "air": {"banks": [{"seen": [[0.1, 0.5], [0.4, 0.55]], "wide": 250}]}         one bank where the picture needs it
    "air": {"preset": "haze", "banks": [{"preset": "valley", "deep": 40}]}       mist in the even air of a hazy morning

| Key | What it does |
| --- | --- |
| `place` | `valley`, `slopes` or `gullies`: found from the land itself |
| `seen` | the line of one bank as points of the picture, [across, down] in shares from the upper left; it lies on the land that shows there, or at a third number in meters from the camera |
| `along` | the same line as [x, y] or [x, y, z] in meters |
| `wide`, `deep`, `tall` | meters across its line, above the ground, and up and down the slope from the line. A wood stands out of a bank less deep than its trees are tall |
| `density` | 0.05 a veil, 0.25 hides what stands a few hundred meters behind, 0.8 white and solid |
| `torn` | 0 one soft body, 0.5 holes and billows, 1 shreds |
| `cover`, `between` | share of the slopes that carries mist, and how high on them, from valley floor 0 to summit 1 |

- Real low cloud is a few thick banks and many thin ones. Give two or three dense ones behind a crest or a wood, so that a
  dark edge stands before white, and lay a `veil` in front of something dark.
- Banks alone leave the painted haze of the land on and wear the same haze. With a preset or a `visibility` beside them the
  air is a medium, the painted haze goes off, and banks and air are both traced. Haze is painted or traced, never both.
- **What it costs.** The grids are worked out on the processor while the scene is built, 1 to 30 s and about 1 GB of memory for
  land 12 km deep, and kept as files like those of clouds: a second build with the same land, banks and camera reads them. Another camera
  means other grids, because voxels are fine where the camera is near. So settle the camera first, and look at banks in a draft with
  `"detail": 0.4`. A picture takes longer to render: a wide view with five banks took four times as long
  as the same view without them.
- To render on a machine whose processor is not yours to load, set `GEOSKY_CACHE` to a folder, build there without pictures
  (`geosky build scene.json --no-render`), bring the folder over, and set `GEOSKY_CACHE_ONLY=1` on the other machine: it then
  stops with the name of what is missing, where it would otherwise work it out again. This holds for clouds too.
- To let mist drift through a film, raise `shift` by a few meters from picture to picture; every picture needs its own grids.

### Skies without a sun

The clear sky is a model of air and sun, and it knows neither cloud nor the minutes after sunset. Two states of the sky
stand in for it. Each is written under `sky` as `true`, the name of a preset, or a dict:

    "sky": {"sun_elevation": 45, "sun_azimuth": 200, "overcast": true}
    "sky": {"overcast": {"preset": "thick", "brightness": 0.7}}
    "sky": {"sun_azimuth": 280, "dusk": true}
    "sky": {"sun_azimuth": 280, "dusk": {"preset": "heavy_cloud", "cloud_low": 2}}

- `overcast` (`thin`, `summer_haze`, `thick`): an even layer that is darker toward the horizon and a little brighter around
  the hidden sun. There is no sunlight and no shadow unless `sun_left` lets some through. Greens are deepest under it, and a
  meadow or a wood shows its forms without glitter. It is as bright as the height of the sun makes it.
- `dusk` (`streaks`, `clear`, `heavy_cloud`): the sun is down, and `sun_azimuth` says where it went. A band of light stands
  low in the sky there and everything else is nearly dark, so look toward it and let things stand against it. Its clouds are drawn on
  the sky. Move them with `cloud_shift` until they lie well. The sun is put 3 degrees under the horizon unless you give a lower one.
- Both change the light a lot, so let the exposure be metered: `"render": {"exposure": "meter"}`. A meter makes
  a white sky gray: under an overcast give the look half a stop to a stop more (`"look": {"preset": "natural", "compensation": 0.7}`).
- `high_clouds` and `sun_disc` belong to the clear sky and are left out. Modeled `clouds` get their light from this
  sky alone, without a sun.

Painted haze takes its color from the sky in use, in every direction: white under an overcast, orange toward the sunset and
gray behind you. Which air to give them:

| Sky | `terrain.visibility` | `air` |
| --- | --- | --- |
| clear | for a view with the sun behind or beside you, and for speed | for a view toward the light, shafts, mist |
| `overcast` | the first choice: 5 to 20. Far things fade into the sky exactly | for mist that lies in hollows or between trunks. Air of a whole day works too, but takes about half the light and grays the sky |
| `dusk` | the first choice: 10 to 30 | only as a low layer, `ground_mist`, with `visibility` beside it. Air of a whole day swallows the band of light, for one looks at it through many kilometers; the report warns of that |

The reason: these two skies are painted as one sees them from the ground, with the air already in them.

### Fields

`grass` covers the ground with one mixture. Three keys in it grow more on top:

    "grass": {"preset": "lush",
              "plants": [{"species": "cow_parsley", "density": 0.5, "height": 0.7, "patchiness": 0.35, "patch_size": 14},
                         {"species": "cow_parsley", "density": 0.9, "height": 0.6, "patchiness": 0.75, "patch_size": 2.6},
                         {"species": "charlock", "density": 0.5, "patchiness": 0.85, "patch_size": 5, "range": [3, 40]},
                         "dock"],
              "stand": [{"species": "cow_parsley", "across": 0.3, "top": 0.25, "distance": 2.4, "tilt": 8},
                        {"species": "hedge_mustard", "across": 0.8, "top": 0.4, "distance": 3.5}]}
    "grass": {"preset": "grain_field", "crop": {"ears": 420, "height": 0.9, "droop": 0.7, "row_direction": 20},
              "stand": [{"species": "wheat", "across": 0.62, "top": 0.2, "distance": 0.7, "hang": 120, "turn": 180}]}

- `plants` is a list of sowings. Each has its own number per square meter, size, patches and distance from the camera, and keeps
  its color to the horizon. Sow one kind twice, in wide loose patches and in small dense ones: that is how real ones stand. An entry may
  be just the name. The short `flowers` of the grass stay as they are, with one density for all of them.
- Tall kinds: `cow_parsley` (loose white umbels, 1 m), `charlock` (yellow spikes, 0.6), `hedge_mustard` (a bolted, branching
  stem, 1.5), `dock` (large leaves and a rusty spike, 0.75), `goosefoot` (leafy ground cover, 0.6). `height` is a factor of that. Words of
  single kinds: `seeding`, `fullness`, `head_size`, `stoutness`. The small flowers of `flowers` can be sown here as well.
- `stand` is for what the eye lands on. `across` and `top` are where the top of the plant comes in the picture of the first camera (0, 0
  is the upper left corner), `distance` is how far from it the plant stands. It grows from the ground there and gets the
  height it needs; the notes say so when that is not a height for its kind. Or give `at`, a place on the ground, and `height`. `turn`
  is the way it faces (for an ear the way it bends: 0 to the right of the picture, 180 to the left), `tilt` its lean, `seed` another
  one of its kind. A few, each looked at, do more than a hundred sown ones. They hold still in wind. See `examples/spring_meadow.json`
  and `examples/wheat_at_dusk.json`.
- `crop` is a cereal in drill rows (`wheat`, `green_wheat`, `short_wheat`): bearded ears of two rows of spikelets on stems that end in a
  hook. `droop` mixes ears that stand, nod and hang, `ripeness` goes from green to gold, `row_direction` is the bearing of the rows:
  look along them and they open into lanes, look across and they close. With a low camera in the crop give `clearing` 1 or so, or a stem stands on the lens.
- A wheat in `stand` takes `hang`, `neck`, `crook` and `lean` in degrees, the length of its `ear`, its `awns`, and `dew`, a number of drops on the stem.
- `dryness: 0` is a field without one dead leaf. Any other number keeps some. `broad` is the share of tufts with blades 2.4
  times as wide as `blade_width`: this, more than density, is the difference between juicy and wiry.
- `grazing_sheen` 1 (on in `lush`) lets leaves shine as real ones do, weak from the front and strong at a flat angle: the pale
  gleam of a field against the light. It needs `natural_leaf_light`. A tree's `foliage` has the same key.

| You see | Change |
| --- | --- |
| The field is a flat carpet with dots | two sowings of each kind, `patchiness` 0.3 with `patch_size` 10 to 20 and 0.8 with 2 to 5 |
| Everything yellow and dry | `lush` in place of `meadow`, or `stalks` 0, `dryness` 0 and `thatch` 0 |
| A plant at the lens fills the picture | `range` from 3 meters on, or a larger `clearing`; then set the near ones with `stand` |
| A placed plant has balls or plates in place of heads | `distance` up: it is then drawn smaller, for its size follows from `top`. `fullness` 0.4 to 0.6, `head_size` 1, a little `seeding` |
| A white field turns green far off | `far_heads` up; end no `range` before the horizon |
| The crop is a brush: all ears at one height | `uneven` 0.12 and more, `droop` 0.5 |

### A sheet of cloud

`altostratus` is a stack of thin soft veils, drawn into threads by the wind, that a camera can stand above, below or
inside of. It covers an ellipse as wide as `size` says, finely within `detail_radius` of its `position` and coarser
beyond, so put `position` where the camera goes through it.

| You see | Change |
| --- | --- |
| An even gray or white, like fog | lower `edge_softness` to 0.15, raise `wispiness` to 0.9 and `undulation` to 0.15: the veils come apart and fold |
| Combed hair or fleece | lower `wispiness` to 0.7, widen `streak_width` |
| Nothing passes by the camera inside it | `streak_width` 100 to 200, so that several threads fit in the picture |
| Land too dark under it, or no land to be seen | lower `optical_depth` and `coverage` |
| It ends below like a floor | raise `trails`, lower `base_water` |
| A thin sheet that runs to the horizon ends there in a line | set `fade` to 1.5 to 2 times the distance of its far side: it thins away into the sky behind it |
| The camera comes out in the wrong place | another `seed`, or move `position` by a few hundred meters: the pattern goes with it |

How to film a camera inside it without grain, bands or steps is in the docstring of `geosky/sky/clouds.py`.

### Water

A body of water lies where the land is low. You say where, and the outline and the depth come from the heights of the land:

    "water": {"preset": "pond", "at": [0, 2]}                    digs a basin there, because the preset has a radius
    "water": {"preset": "lake", "at": [40, 250], "depth": 9}     fills the hollow that is there
    "water": {"preset": "lake", "level": -3}                     floods all ground below that height
    "water": "sea"                                               on the terrain preset coast, or without any land
    "water": "surf_beach"                                        the same coast with waves that break; also steep_beach, rocky_shore
    "water": "mountain_river"                                    the river of a land that has one; also glacier_river, lowland_river

- Trees that a `count` would have put into the water are left out, grass stops at the edge, and the camera stands on the
  water where there is no land.
- The surface is made for the first camera: fine where it looks, coarse elsewhere. Other cameras near it are well served, one on the far
  shore is not.
- `parts.water` in the report has the level, the greatest depth and where it is, the area, the height of the waves, how
  many meters one can see down, and for a sea where the surf is and how far it runs up.
- What is in the water gives its color: `peat` makes it brown, `algae` green, `silt` pale and cloudy. With none of them it is
  blue, and the bed shows.
- What is mirrored in it is the scene itself, so give it something to mirror: a sky with `high_clouds`, trees on the far shore, a slope. From a low
  camera water is a mirror, and one sees the bed only by looking down steeply.

| You see | Change |
| --- | --- |
| "is no hollow, so water runs off it" | give `radius` to dig a basin, or move `at` to the hollow that the message names |
| The hollow runs over before it is as deep as asked | the report says so; `radius` digs it deeper |
| The mirror image is torn to streaks | lower `wind_speed` to 1 or less; `patchiness` 0 for one even surface. A large lake is a perfect mirror at 0.3 to 0.5 and smears the far shore downward, as calm water does in photographs, at about 0.7 |
| Flat and dull, like paint | turn the camera toward the sun or a dark far shore; raise `wind_speed` to 3 |
| The bed does not show | lower `silt`, `algae` and `peat`; raise the camera |
| Outline too round, or too ragged | `irregularity` |
| A bare brown rim | `beach` 0 brings the grass down to the water; `mud` and `bed` say what the rim is made of |
| Shallows are brown, should be turquoise | `pale_sand` 1, with little `peat` and `silt` |
| Too much white along a beach | lower `foam` or `swell`; raise `beach_slope`, which leaves room for fewer lines of breakers |
| Waves come from the wrong side | `swell_direction` for the surf, `wind_direction` for the rest: both are the bearing they run toward |
| Steps along the waterline | lower `fine_cell` of the terrain, or raise its `resolution` |

**Surf.** `"surf": "breaking"` (set in `surf_beach`, `steep_beach` and `rocky_shore`) makes every wave its own: they come in sets
(`sets`), break first where they are high and the bed is shallow, spill on a gentle beach and plunge with a hollow front on a steep one
(`beach_slope`, or `curl` by hand), leave foam that opens into lace, and run up the sand in tongues. `bars` of sand under the water decide where they
break. Look along the beach or down from a headland; straight out to sea from a low camera each wave is a line. 9 to 12 seconds
of `swell_period` give clean, separate waves. `"surf": "even"`, the default of the older presets, is a softer, regular surf.

**Things in the water.** `"wakes": 1` lets rocks, trunks and stems act on it: rings and a calm lee on a lake, surge, splashes and skirts of foam in
the sea, water piled up in front and a wake behind in a river, and stone that is wet and dark above the waterline. Sink rocks well
(`"sink": 0.3`), so that they stand in the bed.

**Rivers.** A river preset takes over the river of the terrain (`river_valley`, or `river_width` on hills or mountains) and makes it run: its bed rises to
shallow riffles between deep pools (`riffles`), the current goes where it is deep and around rocks, and waves stand over the shallows while swirls and foam go
along (`liveliness`). Without such a preset the river of a terrain is a still surface, as before. For a view from the bank put the stage by the
water with `"shore_distance": 26`, a `river_width` of 10 to 20, a `fine_cell` of 0.1 and `resolution` 1025, and let the camera look along the river
toward bright sky, where its waves show.

**A natural edge.** `"margin": 1` (set in `natural_pond`) gives a pond or lake a wet shelf and a waterline that runs in and out around tussocks. Close to it
the terrain needs `"fine_cell": 0.05` and its `stage_x`, `stage_y` near that shore.

To stand something in the water yourself, `geosky.water.water_over(sampler, x, y)` gives the height of the surface and the depth at any place, with
the `sampler` that `terrain.build` returns.

## Steering a tree

A tree lives through its years. Each spring the buds that had enough light break into shoots;
through the summer every leaf shades the ones behind it and wood is laid down; branches left in
deep shade die back and fall, and limbs settle under the weight they have gained. You do not
model a shape; you set the rules and the age, and look at what grows. The same seed and age always give the same tree, and
the same seed at a lower age is the same tree when it was younger.

Start from the nearest species and override under `"params"`. Use `geosky skeletons` while
tuning: it draws the wood in seconds.

| You see | Change |
| --- | --- |
| Too small or too large for its age | `shoot_length` (meters a strong shoot grows per year) |
| Too tall or too short when mature | `max_height` |
| Crown too wide or too narrow | `reach` (crown radius, about) |
| One straight leader, short side branches (spruce, alder) | lower `side_vigor` to 0.3 to 0.5 |
| Round crown, heavy limbs, trunk that divides (oak) | raise `side_vigor_mature` toward 1.1 |
| Outline too smooth, like a clipped dome | raise `irregularity` |
| Branches too upright or too level | `branch_angle`, then `upward` (turns them up as they grow) and `horizontal` |
| Stiff and straight, should be crooked | `crook` |
| Shoots should hang | `weeping` (and `weeping_order` for which branches) |
| Branches sag too much or too little | `sag`, `stiffness`, `leaf_load` |
| Crown too dense, no sky showing through | raise `shed_threshold`, lower `budbreak` |
| Crown too thin | lower `shed_threshold` and `break_threshold`, raise `budbreak` |
| Bare inside, leaves only on the outside | lower `shade_cast` |
| Old tree too thin or too dense in the crown | `renewal`, which comes by itself with old age: 1 for a closed crown, 0.3 for one that opens up, 0 for a wreck |
| Old tree too even, or too ragged in outline | `broken_crown` up or down (see "Old trees") |
| Old tree should have dead limbs, a dead top, bare twigs | `dead_wood` 0.3 to 1, with `lost_limbs` 4 to 10 |
| Branches too low on the trunk | `clear_trunk`, in an old tree also `clear_bole`; `ground_clearance` trims what hangs low |
| Trunk too thin or too thick | `pipe_exponent` (lower is stouter), `girth_gain`, `tip_radius`; in an old tree `ring_width` |
| Thin twigs look like bent wire when the camera is a few meters away | under `"mesh"` `bends` 4 to 6 and `twig_sides` 6; in `foliage` `detail` high |
| Bare thin whips with a few leaves at the end, in a crown that is not old yet | under `"mesh"` `shed` 1 to 1.5 leaves out the barest twigs; in `foliage` `short_shoots` 0.3 to 0.6 puts leaves along the wood behind the tips. Both act when the tree is drawn, so its trunk and limbs stay as they are |
| Dead twigs and branches vanish from one picture to the next, seen up close through a year | under `"mesh"` `wither` 0.1 to 0.3: they shrink away over that share of the year |
| Bark too old for the trunk, or it should grow old in front of the camera | under `"bark"` `age` in years, 15 to 140: smooth skin first, then furrows, lichen and moss |
| Too many triangles | raise `node_spacing`; under `"mesh"` lower `trunk_sides` or set `min_radius` |
| Twigs in pairs or in flat sprays | `phyllotaxis` (opposite, distichous), `lateral_planar` |
| Regular tiers (pine, fir) | `phyllotaxis: whorled`, `acrotony: 1`, `twig_vigor` |
| Should change character with age (a spire when young, a flat top when old) | `stages`: a list of `{"from_age": 40, "over": 15, "params": {...}}` |
| Should have grown up in a wood, whatever its species: bare straight trunk, small high crown | `"grown_in": "forest"` in the tree's entry, with `rank` 0 to 1; `params` still override it |
| Trunk of a conifer has a kink where the leader changed | `tip_abortion` 0, `leader_upward` 4 |
| Conifer shows bare rods from below or from within | in `foliage` `sprays` (24 per meter on spruce, fir and redwood), `spray_years` higher carries them in toward the trunk, `spray_length` |
| Conifer is one flat green | in `foliage` `spray_variation` 0.5 to 0.8 and `dying` 0.03 to 0.08, a few sprays turning brown |
| Too heavy to repeat by the hundred | `"foliage": {"detail": "far"}`: plain blades in one mesh, for trees 20 m off and more |
| Drawn up thin among other trees | `shade_avoidance` |
| Lower branches should lie flat in the shade (beech, fir) | `shade_plagiotropy` |
| Crowns of neighbors grow into each other, should keep apart with sky between them | `crown_shyness` 0.8, on every tree of the stand (see below) |
| Narrow foot and strong top, or a low bushy tree | `apical_control` above or below 0 |
| Branch ends should turn up while the limb sags (spruce: `sag` 5 with this at 0.6) | `reaction_wood` |
| Should stand at a slant with a curved butt | `lean`, `lean_azimuth` |
| Should sprout from the trunk after a cut or when a neighbor falls | `epicormic` |
| Leafs out, turns or sheds at the wrong time | `calendar` (temperate, temperate_oak, conifer, larch, mediterranean, ...) |

A different `seed` gives another individual of the same kind. Look at three or four seeds
before deciding a parameter is wrong: single trees vary, as real ones do.

### Old trees

`{"species": "english_oak", "age": 220}` is all an old tree needs. From the age at which a species is `full_grown` (27
years for a rowan, 45 for an oak, 80 for a redwood) its crown stops spreading, and growing old sets in over the next
twenty years or so. The same tree at a lower age is not touched by any of it. Good to about 250 years for oak and beech, 150 for
ash and maple, 80 for birch and rowan, 200 for spruce and pine, 400 for redwood.

- The crown breaks up into the crowns of its limbs, each a mound of its own with gaps between: `broken_crown` (1; 0 for
  an even dome, 1.5 for the pads of an old pine).
- Every tree is a person: taller or broader, heavier on one side, leaning a little. Its `seed` decides, `character` says how
  much (1; 0 makes them alike). Take another seed before you change a parameter.
- Storms take a limb now and then: `lost_limbs`, in a hundred years (2).
- Twigs are renewed in place, so the crown stays in leaf to its foot; `renewal` sets it by hand.
- What dies falls, and so do long thin twigs with next to no leaves. `dead_wood` keeps a share of it standing.
- The lower limbs of pines, redwoods and eucalypts go, up to a share `clear_bole` of the height.
- The trunk grows by narrow rings (`ring_width`), and a kink from its youth swings out as it thickens.
- A species with one leader (redwood, spruce, fir, larch) keeps it, and its bole straightens. An old pine stays crooked.
- Short leafy shoots sit along its thin old wood (`short_shoots`, 0.3). They fill the crown in depth, so that an old oak has as many
  leaves over every square meter of ground as a young one. Conifers have none, nor trees that are dense without: ash, maples,
  horse chestnut, plane, Lombardy poplar.
- Its leaves differ by where they grew: darker and shinier in the sun, thin and pale in the shade (`sun_leaves`, 0.7), and from
  August on, when `season` is a time of year, some boughs yellow early (`worn_leaves`, up to 0.1). These three stand under
  `"foliage"` and can be set for a tree of any age.

Set `full_grown` above the age of a tree to have it grow on as a young one: that is how trees of any age grew before.

### Keeping grown trees

An old tree takes half a minute to five to grow, and a scene is built many times. Name a folder and every tree is grown once:
`"keep_trees": "grown"` in the spec, `--keep-trees grown` on the command line, or `GEOSKY_TREES` in the environment. Trees are
found again by what their growth depends on (species and `params`, seed, age, place, `events`, the ground, obstacles and
trees around them, geosky's own growth code), so change what you like: season, leaves, bark and camera grow nothing anew. An old
oak takes 5 to 8 MB, and twice that when `season` is a time of year, since the start of its last year is kept as well. The folder can be copied to another machine, and emptied at any time.

### Pruning and surroundings

`events` cut the tree at given ages; it answers by regrowing (see `geosky/trees/pruning.py`):

    {"year": 8, "type": "lift", "height": 2.5}                 a clear stem
    {"year": 12, "type": "top", "height": 4}                   topped once
    {"year": 10, "type": "pollard", "height": 3, "every": 3}   cut back to the same heads
    {"year": 3, "type": "coppice"}                             several stems from the ground
    {"year": 6, "type": "shape", "shape": {"type": "sphere", "center": [0, 0, 3], "radius": 1.5}, "every": 1}
    {"year": 9, "type": "clear", "shape": {"type": "box", "center": [4, 0, 3], "size": [3, 30, 6]}, "every": 1}

Trees closer than 30 m to each other are grown together and shade each other, so a group
looks like a group: taller, narrower, bare on the inside. `neighbors` does the same for a single
tree. An obstacle blocks and shades; a wall to the south makes a tree lean north.

Crowns that meet grow into each other unless you ask for crown shyness: twigs of neighbors that knock
together in the wind lose their buds, and channels of sky stay open between the crowns. It is off by
default for every species. A stand of one age, 36 trees about 6 m apart:

    "trees": [{"species": "english_oak", "age": 60, "count": 36, "spacing": 5,
               "area": {"center": [0, 0], "radius": 20},
               "params": {"crown_shyness": 0.8, "shyness_gap": 1.3}}]

- `crown_shyness` is the yearly chance that a tip, bud or new shoot in reach of a neighbor is lost: 0.8
  to 1 for clean channels, 0.3 to 0.5 for narrower, ragged ones. It is best documented for pines and
  eucalyptus; beech, hornbeam and linden wear at each other too. A stand loses 5 to 10% of its shoot tips
  by it (15% at 100 years), most of them on small trees hemmed in by large ones; a low value costs them
  more, not less.
- `shyness_gap` is the distance kept between shoot tips, in meters. Leaves fill part of it: where crowns
  come closest, 0.9 leaves about 0.2 m of open sky, 1.3 about 0.4 m and 1.8 about 0.7 m. Between their
  rounded tops the channels look wider.
- Only a tree that has it gives way, so give it to every tree, also when species are mixed.
- It comes with height: nothing below 5 m, half the gap at 10 m, all of it from 15 m.
- Trees at the edge of a stand spread outward: plant a few rows more than the picture shows. Look steeply
  down on trees of about one height, since a tall tree hides the gap behind it.

### Time

A tree can be built at any moment of any year. A season given as a time of year shows one moment.
`geosky film` shows many: it grows the trees once and renders them at six moments of every year
(more with `--per-year`), placed where the trees change and not at even dates, so the film reads
as years passing: leaves open, turn and fall, dead branches come down, and the trees are a little
larger each time. Each species keeps its own calendar, so an evergreen beside a deciduous tree
changes slowly while its neighbor goes through its year. `--steps` gives the plain view instead,
one picture a year in full leaf, which is the one to use for comparing ages.

A stand of dozens of trees fills the memory if every year of it is kept. From Python,
`film.Growth(specs, {"years": 45, "times": [...]}, part=(1, 8))` grows the same stand and keeps only the
years of pictures 1 to 8, so the film is made a few pictures at a time. The trees and their twigs are the
same in every part; you set the camera, and there is no `litter`.

Everything else that has a time is filmed from the spec itself, with a `sequence`:

    "clouds": [{"preset": "mediocris", "time": 33}],
    "sequence": {"frames": 24, "vary": {"clouds.0.time": [33, 48]}}

`vary` names values in the spec by their path and gives each the list it passes through from the
first picture to the last: two numbers run from one to the other, more numbers are passed at even
steps, positions and colors move part by part, and words need one entry for every picture. What can
be filmed this way:

| Path | What moves |
| --- | --- |
| `clouds.0.time` | minutes of a cloud's life: turrets rise, roll over, fray and are replaced (`lifetime`, `turret_life`, `shear`, `drift` set the pace). A sheet drifts and its veils slide over each other (`drift`, `shear`, `renewal`) |
| `grass.wind_time` | seconds of wind: a gust crosses the field and the grass springs back (`gust_strength`, `gust_speed`, `gust_length`, `wind_sway`) |
| `plants.0.age` | years, with fractions: ribs are added, arms bud and turn up, pads grow on pads, an agave shoots up its mast, ivy climbs its tree |
| `plants.0.season` | 0 to 1: pleats fill after rain, flowers open and wither, fruit ripens, a creeper turns red and sheds |
| `rocks.0.age` | 0 to 1: a fresh break, blunt and stained edges, then lichen and moss |
| `rocks.0.wear` | 0 to 1: the rock loses its corners, then its edges, until it is a ball |
| `rocks.0.greenery` | 0 to 1: moss takes hold in the hollows, spreads and thickens until only crags are bare |
| `terrain.age` | 0 to 1, for `river_valley`: the river cuts its valley (the erosion is worked out once for the whole sequence) |
| `trees.0.bark.age` | 15 to 140: the bark of a trunk through its life, every ridge in its place |
| `season` | 0 to 1: one year of every tree and of the grass, with `litter` for the leaves that fall |
| `water.time` | seconds: waves run, break and run up the beach, a river runs, and the lanes of wind drift (`wind_speed` and the others may change with it). 0.04 from picture to picture is real time |
| `water.drop.time` | seconds since a drop landed: the report lists where it is in every picture (the drop itself is not drawn) |
| `sky.sun_azimuth`, `sky.sun_elevation` | the light through a day |
| `cameras.0.azimuth`, `cameras.0.location` | a camera that moves |

Pictures are named `main_0001.png` and so on, and `sheet.png` shows twelve of them side by side:
look at it first. `geosky build film.json --frames 1,12,24 --quality draft` builds a few moments
before you pay for all. Every picture is built from nothing with the same seed, so only what you
vary changes; a sequence costs its number of pictures times one build. The cameras stay where the
first picture put them, so a subject that changes size does not shift the view; to move a camera,
vary it.

### A small world

A boulder that weathers until it is a ball, greens over and gathers its own clouds, in one film:

    {
      "rocks": [{"preset": "boulder", "age": 0.3, "wear": 0, "greenery": 0, "lift": 0, "debris": 0, "moss": 0}],
      "clouds": [{"preset": "small_world", "around": "rocks.0", "time": 0, "coverage": 0}],
      "cameras": [{"azimuth": 180, "elevation": 14, "margin": 2}],
      "sequence": {"frames": 24, "vary": {
        "rocks.0.age": [0.3, 1, 1, 1], "rocks.0.wear": [0, 0.4, 0.8, 1], "rocks.0.lift": [0, 0.2, 0.5, 0.5],
        "rocks.0.greenery": [0, 0.2, 0.6, 0.9],
        "clouds.0.time": [0, 20], "clouds.0.coverage": [0, 0, 0.15, 0.35], "clouds.0.gap": [0.1, 0.1, 0.08, 0.04]}}
    }

The ball is about as wide as the boulder was high, since stone is only lost. `greenery` is the share of the stone that
is covered, `greenery_height` how tall the moss gets in the hollows (0.03 m on a boulder of 1.5 m; keep it near 1/30 of
the ball), and it wants a `detail` of 200 or more. The clouds are fitted to the ball: their sizes in the preset are for a ball 1 m
across, and any length you give yourself is taken as it is. Film `coverage` from 0 and they gather. While the rock still
has corners, a larger `gap` keeps the clouds clear of them. To let the world turn, change `turn` of the rock and `rotation` of the
clouds alike. With `gather` the clouds keep to the side that faces the camera, so that the edge of the ball stays clear, and
a sun in front and to one side (30 to 70 degrees from the camera's bearing) makes them white and lays their shadows beside
them; with the sun behind the ball they are gray. A camera can go into the clouds: `near` puts a finer grid where it does, and the camera then wants a
`clip_start` far below 0.05 (from Python). The report gives the middle and radius of the ball under `parts.rocks`.

| You see | Change |
| --- | --- |
| A glass ball, a ring all around the world, or a white edge that melts into a white page | `gather` toward the camera, such as [15, 180, 55, 0]; the eye looks along the clouds at the rim, so everything counts many times there |
| Clouds like paint, with nothing to be seen through them | lower `optical_depth` to 0.4, raise `unevenness` and `wispiness` |
| Dark knobs of stone in the white | raise `gap` |
| Marble, or ink in water | lower `curl` to 0.2 |
| Clouds with an outline | raise `edge_softness` to 1, lower `optical_depth` |
| A pebble with fog on it instead of a world | lower `streak_width` and `streak_length` together, and raise `resolution` |
| Grain where thin cloud stands in front of a clear page | `render.configure(transparent=True, clean_alpha=True)` from Python |

### A world to stand on

`world_radius` makes a ball of any land: the ground falls away from the origin on every side and closes far below.

    {"trees": [{"species": "english_oak", "age": 140}],
     "terrain": {"preset": "flat", "world_radius": 250, "relief": 1.5, "feature_size": 90, "horizon_relief": 0},
     "grass": {"preset": "meadow", "normal_align": 1}}

With 250 the skyline of someone standing on it is 28 m away, and from 500 m off the whole ball is in a 35 mm picture. A
camera beside the ball at the height of its top sees whatever stands at the origin on the skyline. Trees and rocks
are placed by `x` and `y` on the upper half, and trees stand upright, so keep them near the top. Clouds are not bent.

## Environments

Every preset of the species, woods, plants, grass, terrain, rocks, water, clouds, snow, frost, paving, walls and floor names the environments it belongs to. `geosky environments`
lists them all; this is the short form. The terrain and the ground cover are what a spec gets that names the environment.

| `environment` | Terrain | Ground cover | Trees and plants, for example | Water |
| --- | --- | --- | --- | --- |
| `forest` | `flat` | floor `leaf_litter` with `woodland` grass; a `wood` brings its own floor | `english_oak`, `beech`, `norway_spruce`, `scots_pine`, `ivy` | `lake`, `pond`, `natural_pond` |
| `meadow` | `meadow` | `meadow` | `english_oak`, `silver_birch`, `ash` | `pond`, `natural_pond`, `lowland_river` |
| `mountain` | `mountains` | `wild` | `larch`, `silver_fir`, `rowan` | `mountain_lake`, `glacier_lake`, `stony_lake`, `mountain_river` |
| `desert` | `stony_desert`; also `desert_range`, `sand_sea` | `desert_tufts` | `saguaro`, `organ_pipe`, `prickly_pear`, `umbrella_thorn` | `waterhole` |
| `tundra` | `tundra` | `tundra` | none: no tree grows there | `bog_pool` |
| `wetland` | `flat` with more hollows, flooded | `wild` | `black_alder` | `bog_pool` (added), `pond` |
| `coast` | `coast` | `wild` | `stone_pine`, `live_oak`, `century_plant` | `sea` (added), `surf_beach`, `rocky_shore` |
| `ocean` | none | none | none | `sea` (added) |
| `city` | `flat` | paving `square`, no grass | `plane`, `linden`, `golden_barrel`, `virginia_creeper`, `wisteria` | `park_lake` |

    {"environment": "desert",
     "plants": [{"species": "saguaro", "age": 130}, {"species": "prickly_pear", "position": [3, 2]}]}

- It adds only what is missing. A `terrain`, `grass` or `sky` setting of your own stays as it is, `"grass": false` keeps grass away, and
  `"terrain": {"washes": 0.8}` without a preset changes one number of the land that is chosen.
- The first of the `notes` in the report says what it chose. Copy that into the spec once you want to change it.
- Trees, plants, rocks and ponds need a place, so they are never added. A sea, or the flooded ground of a wetland, comes only with the
  land that goes with it.
- On the `coast` the sea lies to the north. A camera with `"azimuth": 200` looks over it; the default camera looks inland.
- A `city` with `grass`, `terrain` or `paving` of its own in the spec is a park: lawn round whatever you pave. A `forest` with its own
  `terrain` or `grass` gets no floor unless you ask for one. There are no buildings yet.
- A sky that the spec leaves empty gets thin high cloud (`high_clouds` 0.12 to 0.3 by environment), because a bare sky is rare. It
  costs no time. Say `"clouds"` in any way, `"high_clouds": 0`, an overcast or a dusk, and the sky is yours.
- Snow, frost and walls are never added: `"snow": "windblown"` makes a winter tundra.

### Snow and frost

    {"season": "winter", "sky": {"sun_elevation": 12, "sun_azimuth": 225, "match_sun": true}, "terrain": "meadow",
     "rocks": [{"preset": "boulder", "size": 2.6, "position": [-3, 1]}], "grass": {"preset": "meadow", "natural_leaf_light": true},
     "snow": {"preset": "fresh", "depth": 0.25}}

| You want | Set |
| --- | --- |
| Grass standing through | `"dusting"`, or `depth` 0.02 to 0.06; from 0.3 only the stalks show |
| Snow by the time of year | `"by_season"`, with `snow_line` the height in the scene where it ends in midwinter |
| Long drifts and bare crests; still, even snow | `wind` 1 with `drifts` 1.5; `wind` 0. It blows toward `wind_direction` |
| Wide bare rings round trunks and rocks | `melt` 0.8, or `"thaw"` |
| Glitter | `sparkle`, a sun lower than 20 degrees in front of the camera, and no denoiser set too strong |
| White grass on a clear morning | `"frost": "hoar"`; `minutes` is how long the sun needs to melt it, so shade stays white |

Snow lies deepest near the first camera: give that camera the picture. It has a real depth within `reach` and is paint beyond. Exposure: a
snow field in the sun should stay just below white. Rocks and walls carry caps and gather drifts in their lee; the branches of trees stay bare. For grass closer
than a meter set `"smooth": 3` on `grass`, so that blades bend without corners.

### Paving and walls

    {"paving": {"preset": "flagstones", "size": [30, 24], "position": [0, 6], "wet": 0.3},
     "walls": [{"preset": "brick", "size": [22, 2.8], "position": [0, 15], "bearing": 180}],
     "trees": [{"species": "plane", "age": 35, "position": [3, 8]}],
     "plants": [{"species": "ivy", "age": 14, "on": "walls.0", "position": [-5, 15]}]}

- Paving: `setts`, `setts_arcs`, `flagstones`, `slabs`, `asphalt`, `street` (a `road` with gutters, curbs and footways) and `square`. `size` is
  length and width, `bearing` the way the length runs. A tree inside it stands in a pit of `pit` meters by itself.
- People wear it: `use` is how busy it is, `path` a list of points most of them follow. Where nobody treads `green` grows moss and `weeds`
  grass in the joints. `wet` 0.3 leaves puddles where the ground is low, 0.8 a street after rain.
- Walls: `brick`, `yellow_brick`, `ashlar`, `coursed_stone`, `rubble`, `dry_stone`, `concrete`. `position` is the middle of the foot, `bearing` the way the
  front faces, `window` a hole with a reveal. `streaks`, `damp`, `green` and `lichen` weather it, `coping` tops it.
- Put the camera within a few meters to see joints: both are drawn for the first camera.

### The floor of a wood

    {"season": 0.82, "trees": [{"species": "beech", "age": 60, "count": 14, "area": {"center": [0, 10], "radius": 16}, "spacing": 5}],
     "terrain": "flat", "floor": {"preset": "beech_wood"}, "grass": "woodland"}

- `leaf_litter`, `beech_wood`, `mossy`, `needles`, `redwood`. The leaves are those of the trees that stand there, each kind round its own trees; `species` names them where
  there are none. In autumn bright new ones lie on the brown mat of the year before; `fresh` sets their share by hand.
- `leaves`, `moss`, `bare`, `roots`, `twigs` and `branches` say how much of each; `path` treads a track. `wet` darkens it all.
- `branchlets` are the brown sprays that conifers shed (60 under redwoods), `ferns` stand in drifts (`fern_drifts` is the share of ground they
  take), and `logs` are fallen trunks per hectare. Lay one yourself with `"fallen": [{"at": [3, 9], "bearing": 70, "length": 14, "radius": 0.4}]`.
- Trees in a wood shape each other: one tree more or less moves every limb, so look again at a camera among them after such a change.
- Leaves are real within `reach` meters of a camera (16), fewer beyond, painted after. Look from 0.3 to 2 m up. Leave `litter` away: it is the same
  leaves on a lawn.

### A wood

    {"wood": {"preset": "redwood", "gaps": 0, "crown": 1, "sun_lanes": 5}, "terrain": {"preset": "flat", "rim": 50}, "air": "mist", "keep_trees": "grown",
     "sky": {"sun_elevation": 27, "sun_azimuth": 15, "match_sun": true, "sun_disc": true},
     "cameras": [{"location": [0, 0], "eye_height": 1.5, "look_at": [0, 30, 7], "lens": 28}], "render": {"exposure": "meter"}}

That is `examples/sunlit_wood.json` in short. `{"wood": "beech"}` alone is a picture too: the camera then stands in the wood.

- `redwood`, `spruce`, `pine`, `beech`, `mixed`. `species` takes shares of your own, `{"beech": 3, "english_oak": 1}`; any species will do. `age`, `spacing`,
  `crown` (how far crowns reach into each other) and `understory` shape it. The floor of the preset lies under it unless the spec names a `floor`; `"floor": false` leaves it away.
- The trees have sorted themselves: a few dominate, most hold their place, some hang on thin. `unequal` 0 makes them alike, which reads as a plantation.
- `gaps` is the share of ground where a tree or two came down. Daylight comes in there from above. Under dark conifers a closed roof is night, in the picture as in life: give them 0.15 or more,
  `crown` 0.85, or a glade beside the camera.
- A few dozen trees are grown (`sources`) and repeated everywhere, turned and sized differently. Growing them takes minutes, so name a folder in `keep_trees`; it is
  found again for any other layout of the same wood. Trees within `near` meters of a camera are drawn in full, with bark in real relief.
- It is dark in a wood. Against open ground in the same sun the presets came out about 2 stops darker (beech, pine, mixed) to 4 or 6 (spruce, redwood): write `"render": {"exposure": "meter"}`.
- Give the camera a `location`. Compose with `trunks`: put the three or four that make the picture where you want them, `[x, y, rank]`, and the wood fills in around them.
- Glades and cameras take trees out and move none of the others, so a picture changes only where you change it.
- In a `sequence` that moves the camera, name the `center`, open the wood with `glades` (`sun_lanes` would travel with the camera) and keep the way free with one of them.
  A tree that comes within `near` changes from its light model to the full one, so choose `near` such that this happens far off or out of the picture.

**Closing the view.** A level view into a wood on flat ground ends in a bright slit of sky under the far crowns. Close it with land that rises behind (`rim` of the terrain: 50 m,
from 170 to 420 m off, worked behind trees 50 to 65 m tall), or with a wood that goes on for 60 times its spacing, or with the far edge of a wood across a field. Mist alone does not do it: the slit
is the brightest thing in it.

**Letting the sun in.** Shafts of light need four things: mist (`"air": "mist"`), the sun 20 to 40 degrees high and ahead of the camera, a closed roof (`gaps` 0, `crown` 1), and openings that run
*toward the sun*. A round hole does nothing under a low sun, since the next crowns shade it. `sun_lanes` opens such lanes by itself, and a glade with `"bearing": "sun"` is one where you want it.
As a guide, from one wood 45 to 65 m tall with the sun at 27 degrees: lanes 60 to 90 m long that begin 50 m ahead; 10 m wide they gave separate shafts, 13 m and more a plain glow, and
under 8 m next to nothing came through. A single tree can close a lane, so look before you render:

    geosky light scene.json light.png

It reckons in a minute or so, without Blender, once the trees are grown (and grows them into `keep_trees` if they are not). The upper picture is the camera's view of the air that the sun reaches,
with the trunks before it. The lower one is the ground from above, white where the sun gets down, with the openings in green and the camera in red. `lit_air` is the share of sun in the air of the
view. Between 0.03 and 0.2 there were shafts; near 0 it is dark, and above 0.3 it is haze in the sun. `sun_reaches_camera`
near 1 means that it shines into the lens, and the mist before it washes the picture out: leave a trunk or a crown in front of the sun. It looks 170 m far on level ground:
blue low between the trunks is what it has not looked at.

`leaf_layers` counts the leaves over each square meter of ground: 3 to 6 in a broad-leaved wood, 2 to 3 under pines, 7 to 12 under redwood or spruce. Above 14 a view up is black but for the gap. `open_roof` is the
share of ground with open sky straight above.

### Desert and tundra ground

| You want | Set |
| --- | --- |
| Bare desert hills or mountains | `"cover": "desert"` on any terrain preset, with `heath` and `scrub` 0 |
| A pavement of stones; bare earth | `stones` 0.8; 0.1 |
| A black, old plain; a red one | `varnish` 0.8; `soil_color` [0.36, 0.15, 0.07] |
| Wider dry stream beds, or none | `washes` 0.9, or 0; `relief` is how deep they are cut |
| A real range with gullies, spurs and fans | `"preset": "desert_range"`, or `range_cell` 9 on `stony_desert` (16 for drafts); best with the sun to the side |
| Lower mountains, or an open horizon | `horizon_relief`; 0 for none. `peaks_distance` is how far off they stand |
| Dunes in long ridges; star-shaped ones | `dune_crossing` 0; 1. The wind blows toward `wind_direction`, and ripples and crests lie across it |
| Ripples that show | a sun 10 to 20 degrees high and off to the side; the camera at eye height |
| White or red dunes | `sand_color` |
| The net of frost cracks | a camera 20 m up or more, a low sun, no grass; `polygon_size`, `polygons` |
| Pools in the tundra | `"water": {"preset": "bog_pool", "at": [-3, 12]}`, or `"radius": 0, "level": -1.1` to flood all low ground |
| Paler ground, more lichen | `lichen` 0.8, and grass of lower `density` |

In the desert the stones near the cameras are real ones, and their number is in the report under `parts.terrain.stones`. Farther
off they are painted. A long lens has real ones farther out. The camera at the origin stands on a dune crest in a sand
sea, beside a dry wash on the stony plain, and on a low rise in the tundra.

## Plants that are neither trees nor grass

`plants` holds reeds and water lilies, ferns, desert shrubs, cacti, rosette succulents and climbers. An entry is written like one in `trees`: `species`, `age`, `position`, `seed`,
`season`, `params`, `count` with `area`, `lineup`, `copies`, or a JSON file of your own with `based_on`. A climber also takes `on`,
what it grows over: see "Plants that climb" below. A water plant takes `in`, the water it lives in, and a scatter a `pattern`.

    {
      "season": 0.39,
      "plants": [
        {"species": "saguaro", "age": 130},
        {"species": "prickly_pear", "count": 6, "age_range": [6, 20], "area": {"center": [4, 5], "radius": 12}, "spacing": 4},
        {"species": "saguaro", "lineup": {"ages": [10, 36, 78, 160], "spacing": 3}, "position": [0, 20]}]
    }

`geosky plant saguaro --age 75` shows one from four sides and `geosky presets plants` lists the species. Every species names its
`form`, which is how it is built, and the `environments` it belongs to. `geosky params plants` explains the parameters, one
list for each form:

- `ribbed`: stems with ribs. Columns with or without arms, clusters of columns, barrels and globes.
- `pads`: flat pads that grow on pads.
- `rosette`: thick leaves in a spiral around a short stem.
- `climber`: shoots that hold on to a trunk, a rock, a wall or the ground, or wind round a stem.
- `reeds`, `lily`: stands in and beside still water.
- `fern`: fronds around one crown, or one by one from a creeping root.
- `shrub`, `wands`: bushes of dry land, and ocotillo.

`age` is in years and may have a fraction. Cacti and succulents are slow, and most of what you see is age: a saguaro is 3 cm
high at 10 years, a meter at 30, and has its first arms after 60. To get a larger plant, raise `age` before you touch a
parameter. The same seed at another age is the same plant, so an arm at 80 years is the bud that broke through at 70.

`season` works as it does for trees, and does more than flowers. After winter and summer rain the pleats of a cactus fill
and its stem swells; at 0.5, in the dry early summer, it is at its thinnest with the deepest grooves. `water` from 0 to 1 sets it by hand.
Saguaros flower around 0.39, prickly pears at 0.37, a golden barrel at 0.42 and an aloe at 0.2. Fruit follows.

How finely a plant is built follows from the cameras: a rib gets as many points as there are pixels to show them. Within a few
meters every spine is there. Farther off, clusters are drawn with fewer and thicker spines, and where a spine would be
far below a pixel only its color is left on the ribs. You set nothing for this, but a plant close to one camera is fine in all
pictures of the build, so give a close view of a large scene a build of its own.

| You see | Change |
| --- | --- |
| Too small or too large | `age` first, then `growth_rate` and `max_height`; `leaf_length` for a rosette |
| Arms too few, too many or too low | `arms`, `arm_age` and `arm_every` (years), `arm_low` and `arm_high` (share of the height) |
| Arms pressed to the stem, or too far out | `arm_out` (meters) |
| All arms alike | `arm_spread`, `drooping` |
| A single column should be a cluster from the ground | `arm_low` 0 and `arm_high` 0.04 |
| Stem like a smooth green pipe | `rib_depth` up; `rib_round` near 1 for sharp ribs, 2 for round ones |
| Ribs swerve on a barrel where new ones come in | lower `rib_height`, so that they come while it is small |
| Too few spines to give the plant its color | shorter `areole_spacing`, more `radials`, wider `spine_width` |
| Plant too green or like plastic | `wax`, then `blemish`; `cork_height` for a brown foot |
| Pads in one long chain, or flat on the ground | more `trunks`, less `droop` |
| Too many pads | lower `budding`; `height` and `reach` are where new ones stop |
| Rosette like a star with an empty middle | more `spear` (rolled leaves in the middle) and `leaves`, lower `inner` |
| Leaves too stiff and even | `unruly`, `recurve`, `folded` |
| Saguaros that all look drawn by one hand | `wild_saguaro`, or `arm_variety` 1 on `saguaro`: number, height, length and way of the arms differ, and so do the stems |
| An old prickly pear on thin green pads | `tree_prickly_pear`, or `trunk` 1 with `trunks` 1 or 2 on `prickly_pear` at 25 years or more |
| An agave that is only a dry stump | it has flowered: lower `age`, raise `flower_age`, or set `flowering` to `none` |

### Plants in and beside water

`common_reed`, `bulrush` and `white_water_lily` live in still water of the depth that their kind stands: reed from 0.2 m above the water to
1 m deep, bulrush to 0.75 m, lilies from 0.4 to 1.9 m. With `in` one entry fills all such ground along a water and leaves gaps (`examples/reed_pond.json`).

    "water": {"preset": "pond", "at": [0, 4], "radius": 12, "depth": 1.9},
    "plants": [
      {"species": "bulrush", "in": "water.0", "exclude": [{"x": 0, "y": -9, "radius": 6}]},
      {"species": "common_reed", "in": "water.0", "exclude": [{"x": 0, "y": -9, "radius": 6}]},
      {"species": "white_water_lily", "in": "water.0"}]

- `water.0` is the first entry of `water`. `exclude` keeps places open: put one where the camera stands and looks out, or it looks into reeds.
  `area` limits the plant to a part of the shore, and is needed for a water without an end, such as a flooded plain.
- The first entry takes its places first, and the next ones stand between them. `cover` is the share of the shore a plant takes, `patch` the
  size of its patches.
- Without `in`, `position` is the middle of one stand of some meters. If its species cannot live there the notes say how deep the water is. `count` with
  `area` sets several stands where the depth fits.
- A pond 1 m deep or less grows over from bank to bank. Give it 1.8 m or more for open water in the middle.
- Reeds and ferns bend in the wind of the scene's `grass`, gusts included. For a wind of their own set `wind_lean`, `gust_strength` and the rest in
  `params`; film `plants.0.params.wind_time` along with `grass.wind_time`, or only the latter if the plants have no wind of their own.
- Reeds come up in April, have plumes from August and are straw from November on; storms break some, and last year's stand among the green ones until
  June. The brown spike of a bulrush bursts into down from January on. Lilies float from May to October and flower from June to September, at
  midday: `open` 0 shuts them for the evening.

### Ferns and desert shrubs

`male_fern` and `bracken` belong under trees. Both unroll in spring, at 0.30 to 0.40; bracken is yellow at 0.75, rust brown at 0.82 and lies flat from 0.95 to
May. One `bracken` is a colony: `spread` is its radius in meters. Scatter several for a slope.

`creosote_bush`, `big_sagebrush`, `brittlebush` and `ocotillo` fill the plain between the cacti. Brittlebush flowers at 0.2, creosote and ocotillo at 0.3, sagebrush
in September.

A scatter of these follows its species' `pattern`: `even`, as roots that keep neighbors away give it; `clumped`, young ones around old ones; `random`.
Old species have none unless the entry names one. With a pattern, `spacing` is the mean distance and may be left out: then the size of each plant decides, and
small ones fit between large ones. `area` may also be what a camera sees: `{"from": [0, -10], "bearing": 0, "angle": 70, "near": 4, "far": 60}`.

    {"species": "creosote_bush", "count": 120, "age_range": [5, 70], "area": {"from": [0, 0], "bearing": 0, "angle": 80, "near": 5, "far": 70}},
    {"species": "prickly_pear", "pattern": "clumped", "count": 14, "age_range": [3, 18], "area": {"center": [0, 20], "radius": 18}}

Scattered plants of the land never stand in water, and those that would have are left out, with a note.

### Plants that climb

`ivy`, `virginia_creeper` and `wisteria` start in the ground at the foot of what they grow `on` and cover it year by year. Shoots
follow the surface, head up, turn to the light, keep apart from each other and branch where there is room; where the support ends
they hang. Leaves fill the gaps between leaves. The support is the real one: the wood of the tree as it is drawn, the mesh of the rock,
the land.

    "plants": [
      {"species": "ivy", "on": "trees.0", "age": 25, "position": [0, -1], "params": {"rooted": 3}},
      {"species": "virginia_creeper", "age": 8, "params": {"rooted": 2},
       "on": {"type": "wall", "size": [6, 3.2], "position": [8, 0], "bearing": 180,
              "window": {"x": 1, "sill": 1, "width": 0.9, "height": 1.3}}},
      {"species": "wisteria", "on": "trees.1", "age": 14, "season": 0.345},
      {"species": "ivy", "position": [3, -2], "age": 5}]

- `on` is `trees.0`, `rocks.0`, `ground` (the default) or a wall written out. Trees and rocks are counted from 0 in the order
  they are placed; of a scatter of rocks, `rocks.0` is the first. `plants.1`, counted the same way, means what that earlier plant grows on:
  use it for a second climber on the same wall.
- `position` is where it comes up: the foot of the support nearest to that point. Leave it out and the plants stand all around a trunk or
  spread along a wall. On the ground it is the place itself, as for every plant. The parameter `rooted` is how many come up
  together; use it instead of `count` on a tree, a rock or a wall.
- A wall is drawn for you: `size` is width and height, `position` the middle of the foot of its front, `bearing` the way the front
  looks, `face` is `brick` or `plaster`.
- How a species holds on decides what it can climb. Ivy and Virginia creeper stick to anything. Wisteria winds, so it needs a stem that
  it can reach round: up to 17 cm in radius unless you change `grasp`. On a wall or an old trunk it stands up knee-high and falls
  over, as a real one does. Give it a tree of 15 to 25 years.
- Ivy keeps its leaves. Virginia creeper is red around 0.8 and bare at 0.92. Wisteria flowers from 0.30 to 0.42, fullest at 0.345,
  just before its leaves.
- In a `sequence` with `plants.0.age` the support has to stay the same. A tree that gets older in the same film gives the climber other
  ground each time, and it jumps.
- On a tree with deep bark seen from close by, give the tree `trunk_relief` as usual: the stems lie on its ridges.

| You see | Change |
| --- | --- |
| Too little of the support is covered | a higher `age`, more `rooted`, then `branching`; lower `spacing` if gaps stay between the shoots |
| It has not got far enough up | `shoot_length` (meters a year), `max_height`; under a dense crown `shade_tolerance` |
| Straight ropes side by side | raise `wander`, lower `climb` |
| The outline is too flat, like wallpaper | `loose` 0.1 to 0.3 and `loose_length`; `stand` 0.3 lifts the leaves; for old ivy `bush` |
| Too shaggy, threads hanging everywhere | lower `loose`, `loose_length` |
| Leaves lie in rows or look combed | `disorder` 0.5, lower `hang` |
| Bark or brick shows through the leaves | raise `spurs` and `spur_leaves`, then lower `spacing` |
| Old stems look like string | raise `girth` |
| It runs out along every branch of the crown | raise `thinnest` |
| Wisteria lies on the ground | its support is too thick: a younger tree, or a higher `grasp` |
| No flowers | `flowers_from` (years), and a season near 0.345 |

## From render to photograph

A render is light. A photograph is what a lens and a film make of that light, and a picture that skips this step looks
computed however good the scene is: every edge equally sharp, corners as bright as the middle, highlights that end hard,
no grain. So every build keeps the render as light, `main.exr` beside `main.png`, and develops the picture from it:

| Step | What it does |
| --- | --- |
| exposure | `render.exposure` in stops, or `"meter"` to expose for the middle of what is in the frame |
| lens | softness that grows toward the corners, a little light scattered across the frame, darker corners, optional distortion and color fringes |
| film | halation around bright things, white balance, a response curve with a toe and a shoulder, color, grain |

`"look"` picks the settings by name: `plain` (the curve alone), `natural` (a good modern camera: the default),
`print` (a film print: more contrast, fine grain), `seventies` (softer, warmer, coarser), `slide`, `soft_day`,
`black_and_white`. `geosky looks` describes them. Change single settings on top of one:

    "look": {"preset": "print", "compensation": -0.3, "film": {"saturation": 0.85, "grain": 0.01}}

- The EXR stays, so trying another look costs a second: `geosky develop out/main.exr --look seventies`.
- For a visible sun try `"lens": {"glare": 0.015, "spread": 0.15}` for a faint veil, or `glare` 0.025
  for more. The sun must be bright in the EXR. This spreads its light in a circle and makes no star rays.
- To turn a cyan sky toward violet try `"film": {"blue_hue": 22.8}`. Start with less if the picture also
  has blue water. Negative values turn blue toward cyan. The shift acts on light before the film curve.
- When you work toward a reference picture, do not tune by eye alone. `geosky match out/main.png reference.jpg` says
  what differs most and estimates which settings may reach a limit, assuming the first picture used `natural`.
  `geosky match --fit out/main.exr reference.jpg` fits a look and reports the limits it actually reached.
  It needs smooth areas in both pictures to judge grain. A JPEG can hide fine grain even in a clear sky.
  Check the mix of colors in the scene if one color covers much more of the picture than in the reference.
- Blur by distance belongs to the scene, not to the look: `depth_of_field` on the camera. A person with a 50 mm lens at f/4
  who looks at something 3 meters off has a soft background; a landscape from 10 meters on is sharp all through.
- A look cannot add what the scene lacks. Air, the shape of a tree and the mix of plants come first.
- A transparent picture is not developed.

## Reading the report

`report.json` in the output folder has everything: per-tree height, crown width, trunk
diameter and triangle counts, what each part built and how long it took, image statistics
(mean brightness, share of blown-out pixels) and `notes`. Read the notes first: a parameter
out of range is clamped and reported there, not silently accepted.
`advice` is what the spec is likely to give away as a picture (see "What makes it look real").

## Cost

With the compiled core (`geosky native`) a 45-year oak grows in about a second, and without it in eight or more.
A river valley takes 1 to 4 seconds instead of 5 to 25, and a cumulus cloud 3 instead of 9. `geosky doctor` says
under `compiled_core` whether it is in use; the results are the same either way. Building and rendering one
tree takes one to two minutes at preview quality. A full scene with terrain, grass and clouds
takes under a minute at `draft` quality and five to ten at `preview`. A stand of 48 oaks with crown
shyness takes 3 seconds to grow to 20 years, half a minute to 40, one minute to 60 and under three to
100; the younger ages come up on the way. Trees over 60 years are slow: about ten seconds for an oak of 80, a minute
or two for one of 220, three for a beech or a spruce. Keep them (`keep_trees`, see "Keeping grown trees"), use `copies` to repeat a few grown trees in a
large scatter, and `draft` quality until the layout is right.

A cactus or succulent grows in well under a second and is drawn in one to six. An old saguaro or organ pipe with the camera
a meter away takes 5 to 20 seconds and up to 9 million triangles, before its spines, which are copies. At 100 m any of
them costs less than 60,000. An ivy of 20 years has 150,000 leaves, which are copies of a few dozen; growing it takes two to three
seconds, and the tree under it costs more.
