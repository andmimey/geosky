"""The geosky command line. It starts Blender in the background and reports back as JSON.

    geosky build scene.json                 build, render every camera, save the .blend, write report.json
    geosky build scene.json --quality draft quick look at half size
    geosky tree english_oak --age 45        one tree by itself, from four sides
    geosky presets [part]                   list presets (species, bark, foliage, clouds, terrain, grass, rocks)
    geosky params [part]                    list parameters with ranges and meanings
    geosky reference                        write docs/reference.md
    geosky skeletons out.png [species ...]  fast growth previews without Blender
    geosky doctor                           check that Blender is found and new enough
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY = os.path.join(ROOT, "geosky", "blender_entry.py")
MIN_BLENDER = (4, 2)


def find_blender() -> str:
    path = os.environ.get("GEOSKY_BLENDER") or shutil.which("blender")
    if not path:
        sys.exit("geosky: Blender not found. Install Blender 4.2 or newer, or set GEOSKY_BLENDER to its path.")
    return path


def run_blender(command: str, args: dict, quiet: bool = True) -> dict:
    """Run one command inside Blender and return its result."""
    with tempfile.TemporaryDirectory() as tmp:
        result_path = os.path.join(tmp, "result.json")
        cmd = [find_blender(), "--background", "--factory-startup", "--python-exit-code", "1", "--python", ENTRY,
               "--", command, json.dumps({**args, "result": result_path})]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE if quiet else None, stderr=subprocess.STDOUT if quiet else None, text=True)
        if os.path.exists(result_path):
            with open(result_path) as f:
                return json.load(f)
        tail = "\n".join((proc.stdout or "").splitlines()[-25:])
        return {"error": f"Blender exited with code {proc.returncode} and wrote no result", "log": tail}


def cmd_build(a) -> int:
    with open(a.spec) as f:
        spec = json.load(f)
    out = a.out or os.path.join("out", str(spec.get("name", os.path.splitext(os.path.basename(a.spec))[0])))
    result = run_blender("build", {"spec": os.path.abspath(a.spec), "out": os.path.abspath(out), "render": not a.no_render,
                                   "base": getattr(a, "base", None) or os.path.dirname(os.path.abspath(a.spec)),
                                   "blend": not a.no_blend, "quality": a.quality}, quiet=not a.verbose)
    print(json.dumps(result if a.full else _brief(result), indent=1))
    return 1 if "error" in result else 0


def _brief(report: dict) -> dict:
    """The part of a report worth reading first."""
    if "error" in report:
        return report
    brief = {"name": report["name"], "images": {k: v["path"] for k, v in report["images"].items()},
             "blend": report.get("blend"), "seconds": report["seconds"].get("total"), "notes": report["notes"]}
    trees = report["parts"].get("trees") or []
    if trees:
        brief["trees"] = [{k: t.get(k) for k in ("species", "age_years", "height_m", "crown_width_m", "trunk_diameter_cm",
                                                  "wood_triangles", "twig_instances")} for t in trees]
    brief["report"] = os.path.join(os.path.dirname(next(iter(brief["images"].values()), report.get("blend") or "")), "report.json")
    return brief


def cmd_tree(a) -> int:
    from .trees.species import title
    spec = {"name": a.name or title(a.species), "seed": a.seed, "season": a.season, "scale_rod": a.rod,
            "trees": [{"species": a.species, **({"age": a.age} if a.age else {})}],
            "cameras": [{"name": f"az{az}", "azimuth": az} for az in ((20, 110, 200, 290) if a.views == 4 else (20,))],
            "render": {"quality": a.quality or "preview", "resolution": [960, 960]}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(spec, f)
    a.spec, a.no_render, a.no_blend, a.full, a.verbose = f.name, False, a.no_blend, False, False
    a.base = os.getcwd()  # a species file is named from where the command is run, not from the temporary spec
    a.out = a.out or os.path.join("out", spec["name"])
    try:
        return cmd_build(a)
    finally:
        os.unlink(f.name)


def _catalog() -> dict:
    return run_blender("catalog", {})


def cmd_presets(a) -> int:
    cat = _catalog()
    out = {k: v.get("presets") for k, v in cat.items() if isinstance(v, dict) and v.get("presets") and (not a.part or k == a.part)}
    print(json.dumps(out or cat, indent=1))
    return 0


def cmd_params(a) -> int:
    cat = _catalog()
    out = {k: v.get("params") for k, v in cat.items() if isinstance(v, dict) and v.get("params") and (not a.part or k == a.part)}
    print(json.dumps(out or cat, indent=1))
    return 0


def cmd_reference(a) -> int:
    from . import catalog
    path = a.out or os.path.join(ROOT, "docs", "reference.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(catalog.markdown(_catalog()))
    print(path)
    return 0


def cmd_skeletons(a) -> int:
    script = os.path.join(ROOT, "tools", "species_sheet.py")
    return subprocess.call([sys.executable, script, a.out, *a.rest])


def cmd_doctor(a) -> int:
    path = find_blender()
    text = subprocess.run([path, "--version"], capture_output=True, text=True).stdout
    line = text.splitlines()[0] if text else "?"
    try:
        version = tuple(int(x) for x in line.split()[1].split(".")[:2])
    except (IndexError, ValueError):
        version = (0, 0)
    ok = version >= MIN_BLENDER
    print(json.dumps({"blender": path, "version": line, "ok": ok,
                      "note": "" if ok else f"geosky needs Blender {MIN_BLENDER[0]}.{MIN_BLENDER[1]} or newer"}, indent=1))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="geosky", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build a scene from a spec")
    b.add_argument("spec")
    b.add_argument("--out", help="output folder (default out/<name>)")
    b.add_argument("--quality", choices=["draft", "preview", "final"])
    b.add_argument("--no-render", action="store_true", help="build and save the .blend only")
    b.add_argument("--no-blend", action="store_true", help="do not save a .blend file")
    b.add_argument("--full", action="store_true", help="print the whole report instead of the short one")
    b.add_argument("--verbose", action="store_true", help="show Blender's own output")
    b.set_defaults(fn=cmd_build)
    t = sub.add_parser("tree", help="one tree by itself")
    t.add_argument("species")
    t.add_argument("--age", type=int)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--season", default="summer")
    t.add_argument("--views", type=int, default=4, choices=[1, 4])
    t.add_argument("--quality", choices=["draft", "preview", "final"])
    t.add_argument("--name")
    t.add_argument("--out")
    t.add_argument("--no-blend", action="store_true")
    t.add_argument("--rod", action="store_true", help="stand a 2 m surveyor's rod beside the tree, to read its size against")
    t.set_defaults(fn=cmd_tree)
    for name, fn in (("presets", cmd_presets), ("params", cmd_params)):
        p = sub.add_parser(name, help=f"list {name}")
        p.add_argument("part", nargs="?")
        p.set_defaults(fn=fn)
    r = sub.add_parser("reference", help="write docs/reference.md")
    r.add_argument("--out")
    r.set_defaults(fn=cmd_reference)
    s = sub.add_parser("skeletons", help="fast growth previews without Blender")
    s.add_argument("out")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_skeletons)
    d = sub.add_parser("doctor", help="check the Blender install")
    d.set_defaults(fn=cmd_doctor)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
