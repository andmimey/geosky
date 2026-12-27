"""Render one tree at every age from the same camera, as frames for a film of its growth.

    blender --background --factory-startup --python tools/growth_film.py -- '{"species": "english_oak", "age": 45}' out_dir [options as JSON]

Options: {"step": 1, "resolution": [1280, 960], "samples": 48, "azimuth": 20, "season": "summer",
          "sky": {...}, "seed": 1, "threads": 0}
The same seed grown for fewer years gives the same tree when it was younger, so the frames
join into one continuous growth. Frames are written as frame_0001.png and up; join them with
    ffmpeg -framerate 12 -i out_dir/frame_%04d.png -pix_fmt yuv420p growth.mp4
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402

from geosky import render, scene  # noqa: E402
from geosky.trees import sim, tree  # noqa: E402


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    spec = json.loads(argv[0])
    out = argv[1]
    opt = json.loads(argv[2]) if len(argv) > 2 else {}
    os.makedirs(out, exist_ok=True)
    final_age = int(spec.get("age", 30))
    ages = list(range(1, final_age + 1, int(opt.get("step", 1))))
    if ages[-1] != final_age:
        ages.append(final_age)
    seed = int(opt.get("seed", spec.get("seed", 1)))
    season = opt.get("season", "summer")

    # grow once and keep a snapshot of every year
    res = tree.resolve(spec)
    t = sim.Tree(res["params"], seed=seed)
    t.events = list(spec.get("events", []))
    shots = {}
    sim.Stand([t]).grow(final_age, on_year=lambda st, year: shots.__setitem__(year, t.skeleton()) if year in ages else None)

    scene.reset()
    scene.set_sky(**opt.get("sky", {"sun_elevation": 35, "sun_azimuth": 140}))
    scene.add_ground()
    render.configure(resolution=tuple(opt.get("resolution", (1280, 960))), samples=int(opt.get("samples", 48)),
                     **({"threads": opt["threads"]} if opt.get("threads") else {}))
    # frame the camera on the grown tree
    last = shots[final_age]
    lo, hi = last.pos.min(axis=0), last.pos.max(axis=0)
    cam = scene.frame((tuple(lo - 0.5), tuple(hi + 0.8)), azimuth=float(opt.get("azimuth", 20.0)), lens=float(opt.get("lens", 50.0)),
                      margin=float(opt.get("margin", 1.2)))
    scene.add_scale_figure(location=(float(hi[0]) + 1.5, float(lo[1]) - 1.0, 0.0), facing=float(opt.get("azimuth", 20.0)))
    cache: dict = {}
    for n, age in enumerate(ages, start=1):
        built = tree.build_skeleton(shots[age], res, "tree", seed=seed, season=season, twig_cache=cache)
        path = os.path.join(out, f"frame_{n:04d}.png")
        render.still(path, camera=cam)
        print(f"FRAME {n}/{len(ages)} age {age} {built['report']['height_m']} m", flush=True)
        for obj in built["objects"] + [built["root"]]:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0 and isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)


if __name__ == "__main__":
    main()
