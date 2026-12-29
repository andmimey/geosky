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

## Commands

    geosky doctor                              is Blender found and new enough
    geosky tree english_oak --age 45           one tree from four sides (add --rod for a 2 m rod to read its size against)
    geosky build scene.json [--quality draft]  a whole scene
    geosky presets [part]                      species, bark, foliage, clouds, terrain, grass, rocks
    geosky params [part]                       every parameter: default, range, meaning
    geosky skeletons out.png beech ash         growth previews in seconds, no Blender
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

- `trees`: a list. Each tree has `species`, `age`, `position`, `seed`, `season`, and optional
  `params` (growth), `mesh`, `bark`, `foliage` overrides, and `events` (pruning). With `count`
  and `area` it becomes a scatter. With `lineup` you get the same tree at several ages or in
  several seasons side by side. With `copies` the grown tree is repeated as cheap instances.
  `trunk_relief` (meters, for example 3) gives that much of the lower trunk real relief instead
  of shaded relief: use it when the camera stands within a few meters of the bark, and expect
  the render to take several times longer.
- `terrain`: the land. Trees, rocks and the camera stand on it. The ground at the origin can be
  steep in `hills` and `mountains`: set `stage_radius` to level a spot for the subject.
- `grass`: sown on the terrain, or on its own ground if there is no terrain. It is limited to
  what the main camera sees and thins out with distance. Trunks are kept clear for you. It
  follows the scene's season (browner in autumn and winter, no flowers in winter) unless you
  set `dryness` or `flower_density` yourself.
- `rocks`: a list of single rocks or scatters.
- `clouds`: a list. A single cloud without a `position` is put in the main camera's view;
  `distance` and `side` (-1 left edge, 1 right edge) move it.
- `obstacles`: solid shapes (see `geosky/shapes.py`) that trees grow around and are shaded by.
- `neighbors`: shade as if the trees stood in a wood. `wind`: a prevailing wind they lean from.
- `cameras`: a list; each gives one picture. `azimuth`, `lens`, `margin` (1.15 fills the frame
  with the subject, 2 leaves room around it), `eye_height`, or `elevation` for a raised view,
  or an explicit `location` and `look_at`.
- `export`: `["usd"]`, `glb`, `fbx`, `obj` or `abc`, written next to the .blend file.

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
| Branches too low on the trunk | `clear_trunk`; `ground_clearance` trims what hangs low |
| Trunk too thin or too thick | `pipe_exponent` (lower is stouter), `girth_gain`, `tip_radius` |
| Too many triangles | raise `node_spacing`; under `"mesh"` lower `trunk_sides` or set `min_radius` |
| Twigs in pairs or in flat sprays | `phyllotaxis` (opposite, distichous), `lateral_planar` |
| Regular tiers (pine, fir) | `phyllotaxis: whorled`, `acrotony: 1`, `twig_vigor` |

A different `seed` gives another individual of the same kind. Look at three or four seeds
before deciding a parameter is wrong: single trees vary, as real ones do.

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

## Reading the report

`report.json` in the output folder has everything: per-tree height, crown width, trunk
diameter and triangle counts, what each part built and how long it took, image statistics
(mean brightness, share of blown-out pixels) and `notes`. Read the notes first: a parameter
out of range is clamped and reported there, not silently accepted.

## Cost

A 25-year tree grows in about a second and a 45-year oak in ten; building and rendering one
tree takes one to two minutes at preview quality. A full scene with terrain, grass and clouds
takes under a minute at `draft` quality and five to ten at `preview`. Trees over 60 years, and scatters of dozens of old trees, are slow: use
`copies` to repeat a few grown trees instead, and `draft` quality until the layout is right.
