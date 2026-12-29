"""Draw quick skeleton previews of species presets, without Blender.

    python3 tools/species_sheet.py out.png                      # every species at its preset age
    python3 tools/species_sheet.py out.png english_oak beech    # some of them
    python3 tools/species_sheet.py out.png beech --age 60 --seed 3 --extent 30

Each tile shows the tree from the front beside a 2 m rod for scale, and its name, age,
height and crown width. All tiles have one scale, except a tree too large for its tile, which is
drawn smaller: its rod is shorter too. This is the fast way to tune growth parameters: a tile takes seconds.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geosky.text import draw_text  # noqa: E402
from geosky.trees import preview, tree  # noqa: E402
from geosky.trees import species as kinds  # noqa: E402
from geosky.trees.species import SPECIES  # noqa: E402


def _one(job):
    name, age, seed, extent, size = job
    spec = {"species": name, "age": age or kinds.get(name).get("age", 25), "seed": seed}
    grown, _, _ = tree.grow(spec)
    sk = grown.skeleton()
    m = sk.metrics()
    # a tree too large for its tile is drawn smaller, so that it does not run under its own label
    extent = max(extent, m["height_m"] * size / (size - 64), 1.05 * m["crown_width_m"])   # the label is 40 pixels high
    img = preview.draw(sk, extent=extent, size=size)
    rgb = np.repeat(img[:, :, None], 3, axis=2).astype(np.float32)
    draw_text(rgb, kinds.title(name).replace("_", " "), 8, 8, scale=2)
    draw_text(rgb, f"{m['age_years']} y  {m['height_m']:.1f} x {m['crown_width_m']:.1f} m  d {m['trunk_diameter_cm']:.0f} cm  {m['nodes'] // 1000}k", 8, 28, scale=1)
    return name, m, rgb[:, :, 0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("species", nargs="*")
    ap.add_argument("--age", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--extent", type=float, default=34.0, help="width and height of each tile in meters")
    ap.add_argument("--size", type=int, default=420, help="tile size in pixels")
    ap.add_argument("--columns", type=int, default=7)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    names = args.species or list(SPECIES)
    jobs = [(n, args.age, args.seed, args.extent, args.size) for n in names]
    with ProcessPoolExecutor(args.jobs) as ex:
        results = list(ex.map(_one, jobs))
    for name, m, _ in results:
        print(f"{name:18s} {m['age_years']:3d} y  h {m['height_m']:5.1f}  w {m['crown_width_m']:5.1f}  dbh {m['trunk_diameter_cm']:5.1f}  "
              f"first branch {m['first_branch_height_m']:4.1f}  nodes {m['nodes']:7d}  tips {m['branch_tips']:6d}")
    preview.sheet([r[2] for r in results], args.out, columns=min(args.columns, len(results)))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
