# geosky

Trees, cacti, ivy, clouds, grass, terrain and rocks for Blender, grown from a text file.

There is no interface. A person or an AI agent writes down what the scene should hold, geosky
builds it in Blender, renders it, and reports back what it made. The agent looks at the picture
and the numbers, changes the file, and runs it again.

![An old oak turning russet in golden grass, with yellow birches, boulders and small clouds over blue hills](docs/img/meadow.jpg)

That picture is [`examples/meadow.json`](examples/meadow.json):

```json
{
  "name": "meadow", "seed": 5, "season": 0.825,
  "sky": {"sun_elevation": 16, "sun_azimuth": 65,
          "high_clouds": 0.3},
  "terrain": {"preset": "hills", "visibility": 14},
  "trees": [
    {"species": "english_oak", "age": 80, "seed": 6,
     "position": [8, 5], "foliage": {"glow": 3.2},
     "params": {"shed_threshold": 0.6}},
    {"species": "silver_birch", "count": 5,
     "age_range": [24, 36],
     "area": {"center": [-21, 28], "radius": 9},
     "foliage": {"autumn_colors": ["#ccb237"]}}],
  "grass": {"preset": "wild", "clumpiness": 0.6},
  "rocks": {"preset": "boulder", "count": 6,
    "size_min": 1, "radius": 9, "x": -4, "y": -21},
  "clouds": {"preset": "cumulus_field",
    "cloud_width": [400, 1600], "coverage": 0.1,
    "size": [12000, 12000, 650], "resolution": 300,
    "position": [1300, 11200, 2500]},
  "cameras": {"location": [0, -38], "lens": 28,
              "look_at": [0, 5, 9]},
  "render": {"resolution": [1800, 1200],
             "exposure": 0.9, "quality": "final",
             "look": "AgX - High Contrast"}
}
```

[geosky.org](https://geosky.org) shows every part in motion: a cloud through fifteen minutes of
its life, an oak through a year, a valley being cut by its river.

## Start

You need Blender 5.0 or later (tested with 5.3) on your path, and Python 3.10 or later with NumPy.

```
git clone https://github.com/andmimey/geosky
cd geosky && pip install -e .

geosky doctor                        # finds Blender and says which version
geosky tree english_oak --age 30     # one tree, four views and a report
geosky plant saguaro --age 130       # one cactus
geosky build examples/meadow.json    # a whole scene
```

A build writes its pictures, a `.blend` file and `report.json` into `out/<name>/`. The report holds
what was made (heights, trunk diameters, counts, timings, image brightness) and notes in plain
words about anything that looks off. If Blender is somewhere else, set `GEOSKY_BLENDER` to it.

### The compiled core

The slowest loops also exist in Rust, in `native/`. They are optional: geosky does everything
without them except sewing clothes, and gives the same trees, land, rocks, grass and clouds, number
for number. To build them, install [Rust](https://rustup.rs) 1.88 or later (on Windows it asks for the
C++ build tools of Visual Studio as well: say yes) and run

```
geosky native                        # about 20 seconds; the first time it downloads the crates it needs
```

One build serves your own Python and Blender's on the same system; Windows and Linux (WSL too) each
need their own. Clothes are draped outside Blender, by the Python that runs `geosky`, so where geosky runs in
WSL the core built there is enough and Blender on Windows only opens the finished file. (The build on
Windows itself has not been tried.) `geosky doctor` says whether the core is in use, and
`GEOSKY_NATIVE=0` switches it off. Build again after you update geosky. The build is tuned to the
processor it runs on; add `--portable` for a file that also runs on other machines with the same system.

| Work, on a desktop with 8 cores | NumPy | Compiled |
| --- | --- | --- |
| English oak grown to 45 years | 8.1 s | 1.2 s |
| Six trees of 25 to 30 years, grown together | 5.2 s | 1.0 s |
| River valley, whole history, 257 points across | 5.4 s | 1.4 s |
| The same at 513 points | 25 s | 4.0 s |
| Hills | 10 s | 1.7 s |
| One cumulus cloud | 9.4 s | 2.6 s |
| One moment of a cloud that changes with time | 5.1 s | 4.3 s |
| One boulder | 2.8 s | 0.9 s |
| Models for a meadow's grass and flowers | 1.5 s | 0.8 s |

These are the times to work the shapes out. Rendering takes as long as before.

## What it makes

| Part | Presets | Where |
| --- | --- | --- |
| Trees | 32 species, from English oak to umbrella thorn | `geosky/trees/` |
| Bark | 22 kinds | `geosky/trees/bark*.py` |
| Leaves, needles, flowers | 25 kinds, in four seasons | `geosky/trees/foliage.py`, `leaf_*.py` |
| Skies | the clear sky of any hour, an overcast, a dusk | `geosky/sky/states.py` |
| Clouds | fair weather to thunderhead, fields, layers, cirrus, silky sheets to fly through, the weather around a small world | `geosky/sky/` |
| Cacti and succulents | saguaro, organ pipe, prickly pear, golden barrel, century plant, aloe | `geosky/plants/` |
| Water plants | common reed, bulrush, white water lily, each in the depth of water it lives in | `geosky/plants/` |
| Ferns and desert shrubs | male fern, bracken; creosote bush, big sagebrush, brittlebush, ocotillo | `geosky/plants/` |
| Climbers | ivy, Virginia creeper, wisteria, on a tree, a rock, a wall or the ground | `geosky/plants/climber/` |
| Grass and wildflowers | lawn, park, meadow, lush spring growth, dry field, wild, desert tufts, tundra; ten small flowers and five tall field plants, each sown in its own patches or set at a place in the picture | `geosky/ground/grass*.py`, `field*.py` |
| Cereals | bearded wheat in drill rows, green to ripe, from the ear at the lens to the horizon | `geosky/ground/cereals.py` |
| Terrain | flat, meadow, hills, mountains, river valley, dunes, stony desert, sand sea, tundra, lakeside, coast; any of them bent into a ball | `geosky/ground/terrain*.py` |
| Desert ranges | ridges that branch into spurs, gullies, beds of hard rock and fans of gravel behind a desert plain | `geosky/ground/terrain_range.py` |
| Snow and frost | fresh, dusting, deep, windblown, thaw, by the season and a snow line; hoar frost that the morning sun melts | `geosky/ground/snow*.py`, `frost*.py` |
| Paving | setts in rows and arcs, flagstones, slabs, asphalt, a street with curbs and gutters, a square; moss, weeds and puddles where they belong | `geosky/ground/paving*.py` |
| Walls | brick in real bonds, ashlar, coursed stone, rubble, dry stone, board-marked concrete; climbers grow on them | `geosky/ground/walls*.py` |
| Woods | redwood, spruce, pine, beech, mixed: tall and suppressed trees, glades and lanes for the sun, small trees below | `geosky/trees/wood*.py` |
| Forest floor | leaf litter of the trees that stand there, by the season; needles, moss, roots, twigs and bare earth; fallen trunks, shed branchlets, drifts of ferns | `geosky/ground/forest_floor.py`, `fallen.py` |
| Floating island | turf on soil on a keel of rock, for a subject that stands on a page | `geosky/ground/island*.py` |
| Rocks | boulder, granite, sandstone, slate, pebble, outcrop | `geosky/ground/rock*.py` |
| Moss | cushions, leafy tufts and branching shoots that stand on a rock | `geosky/ground/greenery.py` |
| Ponds, lakes, rivers, the sea | pond, bog pool, mountain and glacier lake, waterhole, park lake, calm to rough sea, lagoon, surf on a beach or among rocks; rivers that run over riffles and pools; all of it moves with time | `geosky/water/` |
| Drops of water | the way of a drop over wood, bark, rock and land, and the wet trail it leaves | `geosky/water/`, `geosky/wet.py` |

`geosky environments` lists them by where they belong: forest, meadow, mountain, desert, tundra, wetland, coast, ocean, city.
`"environment": "desert"` in a scene file fills in the ground, the sky and the ground cover you leave out.

`geosky presets` lists them, `geosky params <part>` explains every parameter, and
[`docs/reference.md`](docs/reference.md) has all of it on one page.

No photographs are used. Leaves, bark, rock and ground are all made by the program.

![Every species at its preset age, as a silhouette beside a 2 m rod](docs/img/species.png)

Every species at its preset age, drawn in seconds by `geosky skeletons` without Blender.

![One Norway maple in spring, summer and autumn](docs/img/seasons.jpg)

![One oak twig](docs/img/twig_oak.jpg)

## How a tree grows

Nothing is modeled by hand. A tree starts as one bud and lives through its years, and each year
has its seasons:

- **Spring.** Buds that saw enough sky last summer break. Shoots lengthen, and leaves open along
  them as they go.
- **Summer.** Every leaf shades the ones behind it. Each bud reads how much open sky it can still
  see, through its own crown and its neighbors, and that decides what it can do next year. Wood is
  laid down, so trunk and limbs thicken, and branches settle under the weight they have gained.
- **Autumn.** A deciduous tree turns and sheds, over weeks, in bunches as the wind takes the
  leaves. An evergreen lets go of its oldest leaves only.
- **Winter.** Branches that spent too long in deep shade have died back. They break off and come
  down.

When these things happen depends on where the tree is from, so each species keeps a calendar. An
oak leafs out late, makes its shoot in a few weeks and a second, shorter one in high summer. A
birch grows for as long as the weather holds. A spruce pushes one flush of pale shoots in early
summer and is never bare. An olive grows in spring and again with the autumn rain. A tree can be
built at any moment of any year, so a film of it growing shows time passing and not a jump a year.

A tree also answers its surroundings. Next to a wall it grows away from the wall. In a wood it
reaches up and loses its lower branches. Where crowns meet they can keep apart, as they do in many
woods: twigs that knock together in the wind lose their buds, and channels of sky stay open between
the trees (`crown_shyness`, off unless you ask for it). Pruning is an event in the file: lift, top, pollard,
coppice, clip to a shape, thin. Each cut wakes buds below it, as it does on a real tree.

## Everything has a time

Each part can be built at one moment and filmed through many.

| Part | Its clock |
| --- | --- |
| Trees | `age` is the year and `season`, from 0 to 1, the day of the year, by each species' own calendar. `litter` shows the leaves and dead branches that came down |
| Clouds | `time`, in minutes of the cloud's life: turrets rise, roll over, fray and are replaced; high sheets drift and slide over themselves |
| Grass | `wind_time`, in seconds: a gust crosses the field and the grass springs back |
| Cacti and succulents | `age`, in years, and `season`: arms bud, pads grow on pads, pleats fill after rain, flowers open |
| Water plants and ferns | `season`: reeds come up green, flower, turn to straw and break; fronds unroll, rust and fall over; lilies open. They bend in the wind of the grass (`grass.wind_time`) |
| Climbers | `age`, in years: shoots find their way over what they grow on, hold on and thicken. `season`: leaves come, turn and fall, wisteria flowers |
| Rocks | `age`, from a fresh break to blunt, stained edges under lichen and moss. `wear` goes on from there until the rock is a ball, and `greenery` covers it |
| Terrain | `age` of a `river_valley`: the river cuts its valley, worked out by erosion |

A `sequence` in the scene file names the values that move, and geosky builds one picture for each
step:

```json
"clouds": [{"preset": "mediocris", "time": 33}],
"sequence": {"frames": 24, "vary": {"clouds.0.time": [33, 48]}}
```

`geosky film english_oak norway_spruce` grows trees side by side through their years, with every
season in each year. `--steps` gives one picture a year in full leaf, for comparing ages.

## People (experimental)

A start on people, to stand beside the trees: a body with computed skin, eyes, lips, brows, lashes, hair,
nails and toes. The seed picks a haircut, color, beard, outfit, palette and shoes. Keep any of them fixed and the other draws stay put.
Use `--clothes none` for the plain dark suit or `--bare` to leave it and the shoes off.

```
geosky people fetch                  # once: downloads the body (76 MB), converts it and builds its levels
geosky person woman                  # a portrait in sewn clothes; set GEOSKY_DEVICE=GPU to draw on the graphics card (about a minute)
geosky person woman --expression laugh
geosky person woman --seed 12 --hair coily --hair-color "soft black"
geosky person man --hair '{"bob":2,"long":1}' --beard stubble --clothes formal --colors blue
geosky person man --age 70           # the same man, older: face, skin and hair
geosky person man --seed 8 --skin 0.55 --views front,side,eye --traits '{"jaw_width": 1}'
geosky person man --sculpt '{"lean": 0.7, "nose_bump": 0.6}'      # hollow cheeks, a clear jaw, a bent nose
geosky person woman --views hand,palm,foot --hands '{"nail_length": 0.004}'
geosky person man --views figure     # from head to foot, the weight on one leg
geosky person woman --clothes --views figure   # sewn and draped: 1 to 6 minutes the first time, then kept; needs `geosky native`
geosky person man --views figure,foot --shoes leather          # or sneaker, or JSON with a color and a sole height
geosky person man --clothes --shoes sneaker --views figure      # trousers cut to the ground under the soles, and falling over the shoe
geosky person woman --clothes streetwear --shoes sneaker --pose walk      # in the middle of a step; all classes but the suit
```

```python
from geosky import people
m = people.Model()
person = people.Deformer(m, m.sample_identity(seed=3))
rotations = np.zeros((64, 3)); rotations[m.J["right_knee"], 1] = np.radians(140)
vertices, joints = person(rotations)
```

The shape of the body, its 352 numbers for who someone is and 383 for what the face does, are Google's
[GNM](https://github.com/google/GNM) v4 body model (Apache-2.0), which was learned from 3D scans of people. This is
the one part of geosky that is not worked out from rules, and the file is downloaded from them, not kept here.
Only `skin_flat_*.npz`, the body's skin unrolled flat, and the means of heads in `population_stats.npz` are derived from it and shipped (Apache-2.0 as well).
The code is geosky's own. `geosky/people/model.py` gives the same vertices as GNM's to a thousandth of a millimeter
and poses a body in half the time with NumPy. `geosky/people/deform.py` goes on where GNM stops: GNM has no pose
correctives, and a knee bent to 150 degrees puts 5 cm of thigh through the calf. Here the flesh meets at a crease,
and what is pressed flat comes out beside it: nine in ten of the vertices that were inside the other limb are out
of it. A thigh meets the belly in the same way, and the shoulder blade takes its third of an arm's turn, so shoulders slope when
the arms hang.

`geosky/people/traits.py` finds a person by what they look like, in place of 352 unnamed numbers:
`traits.design(m, {"eye_height": 1, "jaw_width": -1.5, "shoulder_width": 0.5}, seed=3)`. There are 44 traits, from height to the bend of the nose, measured
on the body and counted in standard deviations from the average, and `"woman"` and `"man"` are two sets to start from.

`geosky/people/population.py` decides who somebody is, by weights in place of fixed kinds:

```
geosky person --who '{"sex": "woman", "ancestry": {"south_asian": 1}, "age": 60}'
geosky person --who large_city --seed 12       # anybody from a mix; `geosky presets population` lists the mixes
```

```python
who = population.draw(m, {"sex": {"woman": 1, "man": 1}, "ancestry": {"east_asian": 2, "west_african": 1}, "age": [25, 60]}, seed=4)
someone = person.build(m, **who.settings())                       # who.note says in words who was drawn
people = population.draw_group(m, "world", count=30, seed=4)      # fifteen women and fifteen men, nobody twice
```

Sex, ancestry (13 broad groups, blends of them, and people of several), age and build are tendencies: they move means and chances, and people within a
group differ more than groups do. What you give as a number is kept. A slim build is a body mass index near 20, average near 24 and heavy near 29. `bias` says how much the groups count, from 0 (not at all) over 1 (as measured) to
1.5. Body measures vary together as they do in ANSUR II, a survey of 6,068 people; height is that of people born in 1996 and weight that of national surveys (a guess for northern and southern Europe), weight and waist over the years
those of NHANES; heads start from the sampler that comes with GNM. Nose and mouth follow published means. Much about hair, eyes and lids is a guess, and
`geosky/people/population_groups.json` says of every field whether it is measured or guessed, with the sources. `tools/population_tables.py` works the numbers out again
from the public files.

Everything on the body is worked out, with no photographs. The skin is pores with furrows between them, laid over the body
at true scale, and its color is pigment and blood; `melanin` runs evenly from very pale to very dark, set by published
measurements of faces. The eyes have a cornea, a hollow iris, a strip of tears and a fitted lid; hair is grown strand by
strand, from a buzz to long layers, with optional beard. Skin is divided until its edges are a pixel long and hair is thinned with distance, so the same
person serves for a close-up of an eye and for a figure far off. The face has 24 controls with plain
names, such as `smile`, `blink_left` and `brow_lower`, and whole expressions made of them; lids slide over the eye, and
lashes, brows and hair go along (`geosky/people/expression.py`). For a film, `geosky/people/motion.py` gives all of it as functions of time: blinks, gaze,
breath, small movements at rest, a smile, a laugh, with timings from published measurements. Hands have nails, tendons, veins and the folds of the palm;
the body has no toes, so they are cut into its feet when a picture is made. `people.hand_pose.standing` lets the arms hang
with the palms to the thighs, and `weight="right"` puts the weight on one leg. Shoes are drafted for the foot that wears them and bend where its toes do (`geosky/people/shoes.py`). `geosky params skin`, `eyes`, `hair`, `hands`, `shoes`, `motion` and `sculpt` list what can be
changed (`sculpt` is bones, lids, lips and nose: `"lean"` alone makes a face lean or full), and `person.build` in `geosky/people/person.py` puts a person into a scene of your own.

People stand in scenes like trees and rocks, near by or far off, alone or as a crowd:

```json
"people": [{"look": "woman", "pose": "walk", "position": [0, 0], "facing": 210},
           {"count": 30, "area": {"view": "main", "near": 8, "far": 150}}],
"cameras": [{"name": "main", "location": [0, -9], "look_at": [0, 0, 1.5]},
            {"name": "face", "look_at": "people.0", "distance": 0.8}]
```

Use `hair`, `hair_color`, `beard`, `clothes`, `colors`, `shoes` and `occasion` in a scene or a Python mix.
Each takes a name, a list, weights or settings. For example, try
`{"count": 8, "occasion": "office", "hair": ["lob", "crop"], "hair_color": {"brown": 2, "gray": 1}, "clothes": {"class": "formal", "colors": {"shirt": "stripe"}}}`.
`geosky params style` lists the choices. Try `geosky presets hair_color`, `hair`, `clothes`, `colors` or `occasion` for one list.
In Python, `person.build(m, seed=12, hair_color="copper", clothes="formal")` uses the colored plain shapes.
Without a style request, the low-level builder keeps its old defaults.
The five outfits are everyday, streetwear, athletic, formal and suit. A suit jacket needs a standing pose.

The person command sews for every view in which clothes show, portraits included; only eye, hand and palm go without.
An explicit `--clothes` asks for sewing in any view. The first sewing of a person takes 1 to 6 minutes and is kept; `--bare` or `--clothes none` skips it.
In a scene, `"sewing": {"pixels": 480, "limit": 2}` at the top level gives the defaults.
Standing and walking people qualify by their height in the closest view. Single people given clothes directly go first, even below the threshold.
Then the largest go first. Set the limit to zero to skip sewing. Groups, distant people and failed fittings use the outfit's
colors and lengths on the plain suit. A `suit` color still asks for one solid color.

Sewing needs the compiled core. Where Blender has none, sew ahead and copy the files it lists to the `wardrobe` folder of the other side.
Give the camera a location and target for automatic choices, or use the list written during the build.

```
geosky sew scene.json               # a scene without trees, rocks or plants
geosky sew out/scene/sew.json       # any other: build it once, and it writes down what is missing
```

They walk, stand, sit on the ground or on a rock, look up or lean on a trunk, with their feet on the slope they stand on
(`geosky/people/poses.py`), and each is drawn as finely as the nearest camera needs. Everybody wears shoes
unless the entry says `"shoes": false`: sneakers and leather shoes in quiet colors, or what it asks for. `geosky params people` lists what can be set.

`geosky/people/lod.py` has the same body at five sizes, from all 37,105 vertices on 88 joints down to 400 on 20,
for one of a crowd. One identity and one pose drive every level, and `LodModel(level=4).batch(...)` poses two
hundred different people in 75 ms. Its docstring says what each level gives up and from what distance that
cannot be seen.

## Sources

geosky is written from the published work on how trees grow and how to compute it. The main ones:

- K. Shinozaki, K. Yoda, K. Hozumi and T. Kira, "A quantitative analysis of plant form: the pipe
  model theory", Japanese Journal of Ecology 14, 1964. How branch cross-sections add up.
- H. Honda, "Description of the form of trees by the parameters of the tree-like body", Journal of
  Theoretical Biology 31, 1971. Branch angles and length ratios as the description of a tree.
- F. Hallé, R. A. A. Oldeman and P. B. Tomlinson, Tropical Trees and Forests: An Architectural
  Analysis, Springer, 1978. Leaders and laterals, rhythmic growth, reiteration after damage.
- R. Borchert and H. Honda, "Control of development in the bifurcating branch system of Tabebuia
  rosea", Botanical Gazette 145, 1984. Sharing growth between a leader and its side branches.
- P. Prusinkiewicz and A. Lindenmayer, The Algorithmic Beauty of Plants, Springer, 1990.
- A. Takenaka, "A simulation model of tree architecture development based on growth response to
  local light environment", Journal of Plant Research 107, 1994. Growth and branch death from the
  light each shoot gets.
- P. Prusinkiewicz, M. James and R. Měch, "Synthetic topiary", SIGGRAPH 1994. Pruning to a shape.
- C. Jirasek, P. Prusinkiewicz and B. Moulia, "Integrating biomechanics into developmental plant
  models expressed using L-systems", Plant Biomechanics 2000. Bending under weight.
- W. Pałubicki and others, "Self-organizing tree models for image synthesis", ACM Transactions on
  Graphics 28(3), 2009. Trees that find their form by competing for light and space.

- F. E. Putz, G. G. Parker and R. M. Archibald, "Mechanical abrasion and intercrown spacing", American
  Midland Naturalist 112, 1984. Why neighboring crowns keep apart.

The cloud, terrain, grass, rock and plant modules name their sources in their own files.

## For agents

[`AGENTS.md`](AGENTS.md) is the working method: the loop, the commands, a table from "what looks
wrong" to "which parameter to change", and what things cost. Unknown keys are refused with the list
of valid ones, and out-of-range values are clamped with a note, so a mistake is reported rather
than silently drawn.

## Files

| Path | What it is |
| --- | --- |
| `AGENTS.md` | How to drive geosky, written for an AI agent |
| `docs/reference.md` | Every parameter and preset, generated by `geosky reference` |
| `examples/` | A scene file, and one demo script for each part |
| `geosky/cli.py` | The `geosky` command; starts Blender for anything that needs it |
| `geosky/environments.py` | The environments, and what a scene gets that names one |
| `geosky/spec.py` | The scene file: its keys, defaults, how trees are scattered, and sequences |
| `geosky/builder.py` | Builds a scene in Blender from a spec, renders it, writes the report |
| `geosky/scene.py`, `render.py` | Sky, cameras, a scale rod; render settings, image checks, contact sheets |
| `geosky/paramset.py` | Parameters that carry their own range and description |
| `geosky/trees/sim.py` | The growth simulation |
| `geosky/trees/light.py`, `contact.py`, `pruning.py` | Shade between trees; twigs that knock together; pruning events |
| `geosky/trees/phenology.py`, `litter.py`, `film.py` | The calendar of each species; what a tree has shed; trees filmed through their years |
| `geosky/trees/species.py` | The species presets |
| `geosky/trees/mesh.py`, `build.py` | Skeleton to mesh; mesh and twigs into Blender |
| `geosky/trees/bark*.py`, `foliage.py`, `leaf_*.py` | Bark and foliage |
| `geosky/plants/` | Cacti, succulents, water plants, ferns, shrubs and climbers: `species.py` names them, `forms.py` lists the ways to build one and how to add another |
| `geosky/sky/`, `geosky/ground/` | Clouds and their life; terrain, rivers, islands, grass and rocks |
| `geosky/sky/daylight.py`, `geosky/leaf_optics.py` | How strong the sun is against its sky, read from a white card; how much light green leaves send back and let through |
| `geosky/water/body.py`, `basin.py` | Ponds, lakes and the sea: parameters and presets; where they lie on the land |
| `geosky/water/waves.py`, `surf.py`, `optics.py`, `sheet.py`, `look.py` | Wind waves; breakers on a beach; the color of water; the mesh; the material of all water |
| `geosky/water/breakers.py`, `profile.py`, `spray.py` | Unequal waves that curl over, spill and run up the sand; the drops they throw up |
| `geosky/water/river.py`, `stream.py`, `current.py`, `things.py` | A river that runs: its bed, its flow, its waves; what rocks and trunks do to water |
| The rest of `geosky/water/`, `geosky/wet.py` | Where a drop of rain goes once it lands; wet bark in Blender |
| `geosky/people/` | People: a body that is evaluated, posed and deformed with NumPy, and its skin, eyes, hair and hands (experimental) |
| `tools/` | A sheet of tree skeletons without Blender; the film of trees growing |
| `geosky/people/cloth.py` | Sews and drapes clothes on a body: patterns in, resting cloth and a verdict out (needs the compiled core) |
| `native/` | The compiled core in Rust; `geosky/native.py` finds and builds it |
| `tests/` | `python -m pytest tests` |

The growth of trees and plants, meshing, the ways of water, its waves and the scene spec need only NumPy, so they also run outside Blender.

## License

GPL-3.0-or-later.
