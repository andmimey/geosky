"""Film trees as they grow, as numbered pictures.

    blender --background --factory-startup --python tools/growth_film.py -- '{"species": "english_oak", "age": 20}' out_dir [options as JSON]

Time passes through the seasons: every tree leafs out, makes its shoots, turns, sheds and drops its
dead branches by its own calendar, and is a little larger each year. Give a list of tree specs to film
several side by side; they are grown as one stand and shade each other. ``age`` is a tree's age at the
end of the film.

Options for the film (all of them, with their meaning: geosky.trees.film.FilmParams):

    per_year   pictures a year, 6 by default. They are placed where the trees change, not at even dates.
    moments    the times of year of those pictures if you want to choose them yourself, 0 for the first of
               January to 1: [0.12, 0.35, 0.6, 0.84, 0.9, 0.97] is late winter, leaves half out, high
               summer, turning, half shed, bare. The same in every year.
    years      growing seasons to film, the last ones; 0 films from the first year.
    steps      true for the plain view, one picture a year in full leaf and no seasons. With it, moments
               can name another time of year ([0.85] for autumn color), and every takes only each nth year.
    litter     {} for leaves that are seen falling and lying on the ground.
    azimuth, eye_height, lens, fill, foot, side, pull_back    the camera

Options for the picture: {"resolution": [1280, 960], "samples": 48, "exposure": 0.0, "sky": {...}, "threads": 0,
"transparent": false, "frames": [first, last]}. Pictures that exist are skipped, so a film that was cut
off can be taken up again; {"force": true} makes them anew. With "transparent" there is no ground.

Pictures are written as frame_0001.png and up; join them with
    ffmpeg -framerate 12 -i out_dir/frame_%04d.png -pix_fmt yuv420p growth.mp4
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geosky import render, scene  # noqa: E402
from geosky.trees import film  # noqa: E402

PICTURE = {"resolution": [1280, 960], "samples": 48, "exposure": 0.0, "sky": {"sun_elevation": 35, "sun_azimuth": 140}, "threads": 0,
           "transparent": False, "frames": None, "force": False}


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    if len(argv) < 2:
        raise SystemExit(__doc__)
    specs, out = json.loads(argv[0]), argv[1]
    options = json.loads(argv[2]) if len(argv) > 2 else {}
    picture = {key: options.pop(key, value) for key, value in PICTURE.items()}
    scene.reset()
    scene.set_sky(**picture["sky"])
    if not picture["transparent"]:
        scene.add_ground()
    grown = film.Growth(specs, options)
    render.configure(resolution=tuple(picture["resolution"]), samples=int(picture["samples"]), exposure=float(picture["exposure"]),
                     transparent=picture["transparent"], threads=int(picture["threads"]))
    first, last = picture["frames"] or (1, len(grown.times))
    paths = {n: os.path.join(out, f"frame_{n:04d}.png") for n in range(first, last + 1)}
    grown.shoot(paths, force=picture["force"])


if __name__ == "__main__":
    main()
