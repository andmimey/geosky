"""The geosky command line. It starts Blender in the background and reports back as JSON.

    geosky sew scene.json                   sew the clothes of a scene without Blender
    geosky build scene.json                 build, render every camera, save the .blend, write report.json
    geosky build scene.json --quality draft quick look at half size
    geosky develop render.exr --look print  make a PNG from a finished render
    geosky light scene.json light.png       where the sun gets in between the trees of a spec, in a minute and without Blender
    geosky looks                            list lenses and films
    geosky match picture.png reference.jpg  compare two pictures, or --fit a look from an EXR
    geosky tree english_oak --age 45        one tree by itself, from four sides
    geosky plant saguaro --age 130          one cactus, succulent or climber by itself, from four sides
    geosky person woman --skin 0.4          the head of a computed person (experimental; needs `geosky people fetch` once)
    geosky presets [part]                   list presets (species, bark, foliage, clouds, terrain, grass, rocks, water, plants)
    geosky presets grass --environment desert   only those that belong to an environment
    geosky environments                     list the environments, what a scene gets that names one, and the presets of each
    geosky params [part]                    list parameters with ranges and meanings
    geosky advise scene.json                what the picture is likely to give away, read off the spec
    geosky reference                        write docs/reference.md
    geosky skeletons out.png [species ...]  fast growth previews without Blender
    geosky doctor                           check that Blender is found and new enough, and whether the compiled core is in use
    geosky native                           build the compiled core, which makes the slow parts faster (needs Rust)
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
MIN_BLENDER = (5, 0)


def find_blender() -> str:
    path = os.environ.get("GEOSKY_BLENDER") or shutil.which("blender")
    if not path:
        sys.exit("geosky: Blender not found. Install Blender 5.0 or newer, or set GEOSKY_BLENDER to its path.")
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


def cmd_sew(a) -> int:
    from .people.dressing import sew
    try:
        sew.run(a.spec)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"geosky: {error}", file=sys.stderr)
        return 1
    return 0


def cmd_build(a) -> int:
    with open(a.spec) as f:
        spec = json.load(f)
    out = a.out or os.path.join("out", str(spec.get("name", os.path.splitext(os.path.basename(a.spec))[0])))
    frames = _frame_list(getattr(a, "frames", None))
    if getattr(a, "keep_trees", None):
        from .trees.keep import FOLDER
        os.environ[FOLDER] = os.path.abspath(a.keep_trees)
    if frames and not spec.get("sequence"):
        print("geosky: --frames is for a spec with a sequence; this one has none", file=sys.stderr)
        return 2
    result = run_blender("build", {"spec": os.path.abspath(a.spec), "out": os.path.abspath(out), "render": not a.no_render,
                                   "base": getattr(a, "base", None) or os.path.dirname(os.path.abspath(a.spec)),
                                   "blend": not a.no_blend, "quality": a.quality, "frames": frames}, quiet=not a.verbose)
    print(json.dumps(result if a.full else _brief(result), indent=1))
    return 1 if "error" in result else 0


def _frame_list(text: str | None) -> list[int] | None:
    """Frames named as ``1-12``, ``1,5,9`` or a mix of both."""
    if not text:
        return None
    frames = []
    for piece in text.split(","):
        first, _, last = piece.strip().partition("-")
        frames += list(range(int(first), int(last or first) + 1))
    return frames


def _brief(report: dict) -> dict:
    """The part of a report worth reading first."""
    if "error" in report:
        return report
    brief = {"name": report["name"], "images": {k: v["path"] for k, v in report["images"].items()},
             "blend": report.get("blend"), "seconds": report["seconds"].get("total"), "notes": report["notes"]}
    if report.get("advice"):
        brief["advice"] = report["advice"]
    if "sequence" in report:
        brief["pictures"] = {k: v["pictures"] for k, v in report["images"].items() if "pictures" in v}
        brief["built"] = report["sequence"]["built"]
    trees = report["parts"].get("trees") or []
    if trees:
        brief["trees"] = [{k: t.get(k) for k in ("species", "age_years", "height_m", "crown_width_m", "trunk_diameter_cm",
                                                  "wood_triangles", "twig_instances")} for t in trees]
    plants = report["parts"].get("plants") or []
    if plants:
        brief["plants"] = [{k: v for k, v in p.items() if k not in ("position", "seconds", "notes")} for p in plants[:12]]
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


def cmd_plant(a) -> int:
    from .plants.scatter import lives_in_water
    from .plants.species import find, resolve, title
    kind = find(a.species)
    season = float(a.season) if a.season.replace(".", "", 1).isdigit() else a.season
    on, trees, azimuths, above = a.on, [], (200, 290, 20, 110), {}
    if kind["form"] != "climber":
        if on:
            raise SystemExit(f"--on is for climbers, and {title(a.species)} stands on the ground")
    elif on == "wall":
        on, azimuths = {"type": "wall", "size": [6.0, 4.0], "bearing": 180}, (180, 225, 135, 205)
    elif on == "ground":                                                  # it is wide and low, so seen from above
        above = {"elevation": 30}
    else:                                                                 # what winds needs a stem that it can reach round
        on, trees = "trees.0", [{"species": "english_oak", "age": 18 if kind["params"].get("hold") == "twine" else 45, "seed": a.seed}]
    spec = {"name": a.name or title(a.species), "seed": a.seed, "season": season, "scale_rod": a.rod, "trees": trees,
            "plants": [{"species": os.path.abspath(a.species) if a.species.endswith(".json") else a.species, "seed": a.seed,
                        **({"age": a.age} if a.age is not None else {}), **({"on": on} if on else {})}],
            "cameras": [{"name": f"az{az}", "azimuth": az, **above} for az in azimuths[:a.views]],
            "render": {"quality": a.quality or "preview", "resolution": [960, 960]}}
    if "desert" in kind["environments"]:
        spec["ground"] = {"color": [0.33, 0.24, 0.16]}
    if lives_in_water(resolve({"species": a.species})):                   # it needs a pond, and is looked at from its bank
        spec.update(terrain={"preset": "meadow"}, water={"preset": "pond", "at": [0, 0], "radius": 5.0, "depth": 1.5}, grass={"preset": "park", "flower_density": 4.0, "natural_leaf_light": True})
        spec["plants"][0]["in"] = "water.0"
        spec["cameras"] = [{**camera, "elevation": 12 if kind["form"] == "reeds" else 28} for camera in spec["cameras"]]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(spec, f)
    a.spec, a.no_render, a.full, a.verbose = f.name, False, False, False
    a.out = a.out or os.path.join("out", spec["name"])
    try:
        return cmd_build(a)
    finally:
        os.unlink(f.name)


def cmd_film(a) -> int:
    """Film trees as they grow: numbered pictures in which time passes through each tree's seasons."""
    from .trees.species import title
    trees = [{"species": name, "seed": a.seed + i, "position": [i * a.spacing, 0.0], **({"age": a.age} if a.age else {})}
             for i, name in enumerate(a.species)]
    options = {"years": a.years, "per_year": a.per_year, "steps": a.steps, "transparent": a.transparent,
               "resolution": list(a.resolution), "samples": a.samples, "force": a.force}
    if a.litter:
        options["litter"] = {}
    out = os.path.abspath(a.out or os.path.join("out", "film_" + "_".join(title(n) for n in a.species)))
    cmd = [find_blender(), "--background", "--factory-startup", "--python-exit-code", "1", "--python",
           os.path.join(ROOT, "tools", "growth_film.py"), "--", json.dumps(trees), out, json.dumps(options)]
    proc = subprocess.run(cmd, stdout=None if a.verbose else subprocess.PIPE, stderr=None if a.verbose else subprocess.STDOUT, text=True)
    made = sorted(n for n in os.listdir(out) if n.endswith(".png")) if os.path.isdir(out) else []
    result = {"folder": out, "pictures": len(made), "first": made[0] if made else None, "last": made[-1] if made else None}
    if proc.returncode:
        result["error"] = f"Blender exited with code {proc.returncode}"
        result["log"] = "\n".join((proc.stdout or "").splitlines()[-25:])
    print(json.dumps(result, indent=1))
    return 1 if proc.returncode else 0


#: parts of the catalog that are listed without Blender
PEOPLE = ("people", "population", "style", "hair", "hair_color", "clothes", "colors", "occasion", "shoes", "sewing")


def _catalog() -> dict:
    return run_blender("catalog", {})


def _part(part) -> dict:
    """The catalog, or only what it says of people when that is all that is asked for."""
    from . import catalog
    return catalog.collect(part) if part in PEOPLE else _catalog()


def cmd_presets(a) -> int:
    cat = _part(a.part)
    out = {k: v.get("presets") for k, v in cat.items() if isinstance(v, dict) and v.get("presets") and (not a.part or k == a.part)}
    if a.environment and "error" not in cat:
        out = {k: {name: about for name, about in presets.items() if a.environment in cat[k].get("environments", {}).get(name, ())}
               for k, presets in out.items()}
        out = {k: presets for k, presets in out.items() if presets or k == a.part}
        if not out:
            print(f"geosky: {a.part!r} has no presets", file=sys.stderr)
            return 1
    print(json.dumps(out or cat, indent=1))
    return 0


def cmd_advise(a) -> int:
    """What a spec is likely to give away as a picture, read off the spec alone."""
    from . import advice, spec as specs
    with open(a.spec) as f:
        lines = advice.advise(specs.normalize(json.load(f), os.path.dirname(os.path.abspath(a.spec))))
    print("\n".join(lines) if lines else "nothing to say: see \"What makes it look real\" in AGENTS.md for what a spec cannot show")
    return 0


def cmd_light(a) -> int:
    """Where the sun gets in between the trees of a spec."""
    from . import spec as specs
    from .develop.finish import save_png
    from .trees import sunlight
    with open(a.spec) as f:
        spec = specs.normalize(json.load(f), os.path.dirname(os.path.abspath(a.spec)))
    if a.keep_trees:
        spec["keep_trees"] = os.path.abspath(a.keep_trees)
    try:
        picture, facts = sunlight.look(spec)
    except ValueError as err:
        print(f"geosky: {err}", file=sys.stderr)
        return 2
    save_png(a.out, picture)
    print(json.dumps({"picture": os.path.abspath(a.out), **facts}, indent=1))
    return 0


def cmd_environments(a) -> int:
    from . import environments
    cat = _catalog()
    print(json.dumps(cat if "error" in cat else environments.table(cat), indent=1))
    return 1 if "error" in cat else 0


def cmd_params(a) -> int:
    cat = _part(a.part)
    out = {k: v.get("params") for k, v in cat.items() if isinstance(v, dict) and v.get("params") and (not a.part or a.part in (k, k.split(".")[0]))}
    print(json.dumps(out or cat, indent=1))
    return 0


def cmd_reference(a) -> int:
    from . import catalog
    path = a.out or os.path.join(ROOT, "docs", "reference.md")
    text = catalog.markdown(_catalog())                                # first, so that the page survives when there is no Blender
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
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
    from . import native
    print(json.dumps({"blender": path, "version": line, "ok": ok,
                      "note": "" if ok else f"geosky needs Blender {MIN_BLENDER[0]}.{MIN_BLENDER[1]} or newer",
                      "compiled_core": native.report()}, indent=1))
    return 0 if ok else 1


def cmd_native(a) -> int:
    from . import native
    try:
        path = native.build(a.portable)
    except (RuntimeError, subprocess.CalledProcessError) as err:
        print(f"geosky: {err}", file=sys.stderr)
        return 1
    # Asked of a new Python, since this one looked for the core before it was built.
    check = "import json; from geosky import native; print(json.dumps(native.report()))"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH")) if p)}
    result = json.loads(subprocess.run([sys.executable, "-c", check], env=env, capture_output=True, text=True, check=True).stdout)
    print(json.dumps({"built": path, "compiled_core": result}, indent=1))
    return 0 if result["in_use"] or "GEOSKY_NATIVE" in os.environ else 1


def cmd_people(a) -> int:
    from . import people
    if a.action == "fetch":
        print(json.dumps(people.fetch(source=a.source), indent=1))
        return 0
    path = people.model_path()
    print(json.dumps({"file": path, "there": os.path.exists(path)}, indent=1))
    return 0


def _dress(who: dict, outfit="everyday") -> str | None:
    """The garment file for the person that ``person.portrait`` will make of ``who``; None, and a word why, if there can be none."""
    from .people import Model, age as years, dressing, hand_pose, population, traits
    what = dressing.wardrobe.OUTFITS[outfit]
    model, age = Model(), who["age"]
    if who.get("who") is not None:
        mix = {"preset": who["who"]} if isinstance(who["who"], str) else dict(who["who"])
        mix["traits"] = {**(mix.get("traits") or {}), **who["traits"]}
        drawn = population.draw(model, {**mix, **({"age": age} if age is not None else {})}, seed=who["seed"])
        identity, age = drawn.identity, drawn.age
    else:
        identity = traits.design(model, {**traits.LOOKS[who["look"]], **who["traits"]}, seed=who["seed"], variety=who["variety"])
    step = {}
    if who.get("pose") == "walk":
        from .people.dressing import walk
        turns = walk.turns(model, identity, who["seed"], who.get("shoes"), who.get("moment"))
        step["walking"] = True
    else:
        turns = hand_pose.standing(model, identity, forward=(90.0 if "palm" in who["views"] else 0.0, 0.0), weight=who["weight"])
    if age is not None:
        identity = years.older(model, identity, age)                # as person.build does it, after the stance is worked out
    try:
        if dressing.find(identity, turns, what=what, **step, **dressing.in_shoes(who.get("shoes"))) is None and dressing.available():
            print("geosky: sewing clothes for the first time (about 1 to 6 minutes)", file=sys.stderr)
        return os.path.abspath(dressing.wear(identity, turns, what=what, shoes=who.get("shoes"), **step))
    except (dressing.MissingSolver, dressing.NotWorn) as err:
        from .people.style import fallback
        print(f"geosky: {fallback(outfit, err)}", file=sys.stderr)
        return None


def cmd_person(a) -> int:
    from .people import cast, style
    given = lambda text: json.loads(text) if text else {}
    views = a.views or ("figure" if a.pose == "walk" else "front")
    args = {"out": os.path.abspath(a.out or os.path.join("out", "person")), "look": a.look, "seed": a.seed, "traits": given(a.traits),
            "variety": a.variety, "skin_params": {**({"melanin": a.skin} if a.skin is not None else {}), **given(a.skin_params)},
            "eyes": given(a.eyes), "hands": given(a.hands), "sculpt": given(a.sculpt) if a.sculpt else None,
            "weight": None if a.weight == "both" else a.weight,
            "expression": given(a.expression) if a.expression.startswith("{") else a.expression, "views": views.split(","), "scale": a.scale, "samples": a.samples, "age": a.age}
    if a.pose == "walk":
        if a.clothes == "suit":
            from .people.dressing.wardrobe import NO_JACKET
            print(f"geosky: {NO_JACKET}", file=sys.stderr)
            return 2
        args.update(pose=a.pose, moment=a.moment)
    try:
        asked = {k: json.loads(v) if v.startswith(("{", "[")) or v == "false" else v
                 for k in style.PARTS if (v := getattr(a, k))}
        if a.beard and a.beard.replace(".", "", 1).isdigit():
            asked["beard"] = float(a.beard)
        if a.hair_params:
            cut = asked.get("hair")
            asked["hair"] = {**(cut if isinstance(cut, dict) and not set(cut) <= set(style.STYLES) else {"style": cut}), **given(a.hair_params)}
        entry = dict(asked, age=a.age)
        if args["skin_params"]:
            entry["skin"] = args["skin_params"]
        if a.who:
            mix = given(a.who) if a.who.startswith("{") else {"preset": a.who}
            args["who"] = entry["who"] = {**mix, **asked}
        else:
            entry["look"] = a.look
        wear = cast.draw_who(entry, [a.seed], False)[0]
    except (TypeError, ValueError) as err:
        print(f"geosky: {err}", file=sys.stderr)
        return 2
    outfit, shoes = wear["clothes"], wear["shoes"]
    args["hair"] = wear["hair"]
    if not a.who and a.skin is None and "melanin" not in args["skin_params"]:
        args["skin_params"]["melanin"] = wear["skin"]["melanin"]               # the skin this number has in a scene, which the hair was drawn for
    args["suit"] = False if a.bare else style.plain(outfit, wear["colors"])
    args["shoes"] = None if a.bare and a.shoes is None else shoes
    visible = any(v not in ("eye", "hand", "palm") for v in args["views"])        # a portrait shows the collar
    if not a.bare and outfit != "none" and (a.clothes or visible):
        if a.pose == "walk" and outfit == "suit":
            print(f"geosky: {style.fallback(outfit, 'a jacket needs a standing pose')}", file=sys.stderr)
        else:
            fit = shoes["model"] if isinstance(shoes, dict) and set(shoes) == {"model", "color"} else shoes
            args["clothes"] = _dress(dict(args, shoes=fit), outfit)
            args["clothes_colors"] = wear["colors"]
    result = run_blender("person", args, quiet=not a.verbose)
    print(json.dumps(result, indent=1))
    return 1 if "error" in result else 0


def cmd_develop(a) -> int:
    from .develop import develop_file, exr, looks, match

    try:
        if a.command == "looks":
            for name, look in looks.LOOKS.items():
                print(f"{name:16} {look['description']}")
            return 0
        if a.command == "match":
            reference = match._load(a.reference)
            if a.fit:
                look, before, after = match.fit(exr.color(exr.read(a.picture)), reference)
                with open(a.out or "look.json", "w") as f:
                    json.dump(look, f, indent=2)
                    f.write("\n")
                report = {"look": a.out or "look.json", "before": before, "after": after}
            else:
                report = match.compare(match._load(a.picture), reference)
                if a.out:
                    with open(a.out, "w") as f:
                        json.dump(report, f, indent=2)
                        f.write("\n")
            if not a.json:
                if a.fit:
                    print(f"Saved the look to {report['look']}.")
                    print(f"At {after['width']} pixels wide the score went from {before['score']:.2f} to {after['score']:.2f}.")
                    print(f"Exposure compensation is {look['compensation']:+.2f} stops.")
                    print(f"Temperature is {look['film']['temperature']:+.0f} mired and saturation is {look['film']['saturation']:.2f}.")
                    shadows, highlights = look["film"]["shadows"], look["film"]["highlights"]
                    print(f"Split tones are [{shadows[0]:+.3f}, {shadows[1]:+.3f}] in shadows "
                          f"and [{highlights[0]:+.3f}, {highlights[1]:+.3f}] in highlights.")
                    print(f"Grain is {look['film']['grain']:.4f} and blue hue is {look['film']['blue_hue']:+.1f} degrees.")
                    for note in after["notes"]:
                        print(note)
                    hue = match._hue_difference(after["picture"], after["reference"])
                    if hue:
                        print(hue)
                    print(f"At the limit are {', '.join(after['limits'])}." if after["limits"] else "No setting reached its limit.")
                else:
                    print(match.summary(report))
                return 0
        else:
            look = a.look
            if look.endswith(".json"):
                with open(look) as f:
                    look = json.load(f)
            elif look.lstrip().startswith("{"):
                look = json.loads(look)               # a look written out on the command line
            look = looks.resolve(look)
            if a.exposure is not None:
                look["exposure"] = "meter" if a.exposure == "meter" else float(a.exposure)
            for setting in a.set:
                path, sep, text = setting.partition("=")
                if not sep or not text:
                    raise ValueError("--set needs a setting such as film.grain=0.02")
                try:
                    value = json.loads(text)
                except json.JSONDecodeError:
                    value = text
                for name in reversed(path.split(".")):
                    value = {name: value}
                look = looks._merge(look, value)
            path = a.out or os.path.splitext(a.exr)[0] + ".png"
            report = {"path": path, **develop_file(a.exr, path, look, seed=a.seed, frame=a.frame)}
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, TypeError) as err:
        print(f"geosky: {err}", file=sys.stderr)
        return 2


def main(argv=None) -> int:
    from . import environments
    ap = argparse.ArgumentParser(prog="geosky", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    adv = sub.add_parser("advise", help="what a spec is likely to give away as a picture, before anything is built")
    adv.add_argument("spec")
    adv.set_defaults(fn=cmd_advise)
    light = sub.add_parser("light", help="where the sun gets in between the trees of a spec, without Blender")
    light.add_argument("spec")
    light.add_argument("out", nargs="?", default="light.png", help="the picture: the first camera's view of lit air above, the ground from above below it")
    light.add_argument("--keep-trees", metavar="FOLDER", help="keep the grown trees in this folder: a build that names it then finds them there")
    light.set_defaults(fn=cmd_light)
    sub.add_parser("looks", help="list the looks for developing a render").set_defaults(fn=cmd_develop)
    dev = sub.add_parser("develop", help="develop a scene-linear EXR into a PNG")
    dev.add_argument("exr")
    dev.add_argument("--look", default="natural", help="look name, JSON file or inline JSON object")
    dev.add_argument("--exposure", help="stops before compensation, or meter")
    dev.add_argument("--seed", type=int, default=0, help="seed for grain and dither")
    dev.add_argument("--frame", type=int, default=0, help="frame number for grain and dither")
    dev.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE")
    dev.add_argument("--out", help="PNG path (by default beside the EXR)")
    dev.set_defaults(fn=cmd_develop)
    match = sub.add_parser("match", help="compare display pictures or fit a look to a reference")
    match.add_argument("picture")
    match.add_argument("reference")
    match.add_argument("--fit", action="store_true", help="take an EXR as the first picture and fit a look")
    match.add_argument("--out", help="save the comparison as JSON, or with --fit save the look (default look.json)")
    match.add_argument("--json", action="store_true", help="print the full measurements as JSON")
    match.set_defaults(fn=cmd_develop)
    sew = sub.add_parser("sew", help="sew clothes from a scene or a build's sew.json")
    sew.add_argument("spec")
    sew.set_defaults(fn=cmd_sew)
    b = sub.add_parser("build", help="build a scene from a spec")
    b.add_argument("spec")
    b.add_argument("--out", help="output folder (default out/<name>)")
    b.add_argument("--quality", choices=["draft", "preview", "final"])
    b.add_argument("--no-render", action="store_true", help="build and save the .blend only")
    b.add_argument("--no-blend", action="store_true", help="do not save a .blend file")
    b.add_argument("--frames", help="for a spec with a sequence: build only these pictures, as 1-12 or 1,5,9")
    b.add_argument("--keep-trees", metavar="FOLDER", help="keep grown trees in this folder, so that the next build need not grow them again")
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
    t.add_argument("--keep-trees", metavar="FOLDER", help="keep grown trees in this folder, so that the next build need not grow them again")
    t.add_argument("--rod", action="store_true", help="stand a 2 m surveyor's rod beside the tree, to read its size against")
    t.set_defaults(fn=cmd_tree)
    pl = sub.add_parser("plant", help="one plant that is neither tree nor grass by itself: `geosky presets plants` lists them")
    pl.add_argument("species")
    pl.add_argument("--age", type=float, help="in years, with a fraction if you like")
    pl.add_argument("--seed", type=int, default=1)
    pl.add_argument("--season", default="summer", help="a season, or a time of year from 0 to 1")
    pl.add_argument("--on", choices=["tree", "wall", "ground"], help="what a climber grows on (default: a tree)")
    pl.add_argument("--views", type=int, default=4, choices=[1, 4])
    pl.add_argument("--quality", choices=["draft", "preview", "final"])
    pl.add_argument("--name")
    pl.add_argument("--out")
    pl.add_argument("--no-blend", action="store_true")
    pl.add_argument("--rod", action="store_true", help="stand a 2 m surveyor's rod beside the plant, to read its size against")
    pl.set_defaults(fn=cmd_plant)
    f = sub.add_parser("film", help="trees growing through the seasons, as numbered pictures")
    f.add_argument("species", nargs="+", help="one or more species, filmed side by side as one stand")
    f.add_argument("--age", type=int, help="age at the end of the film (default: each species' own)")
    f.add_argument("--years", type=int, default=0, help="growing seasons to film, the last ones (default: the whole life)")
    f.add_argument("--per-year", type=int, default=6, help="pictures a year, placed where the trees change (default 6)")
    f.add_argument("--steps", action="store_true", help="the plain view: one picture a year in full leaf, no seasons")
    f.add_argument("--litter", action="store_true", help="show leaves falling and lying, and the dead branches that came down")
    f.add_argument("--transparent", action="store_true", help="no ground and no sky behind the trees")
    f.add_argument("--spacing", type=float, default=7.0, help="meters between the trees (default 7)")
    f.add_argument("--seed", type=int, default=1)
    f.add_argument("--resolution", type=int, nargs=2, default=[1280, 960], metavar=("WIDTH", "HEIGHT"))
    f.add_argument("--samples", type=int, default=48)
    f.add_argument("--force", action="store_true", help="render pictures that exist already")
    f.add_argument("--out", help="output folder (default out/film_<species>)")
    f.add_argument("--verbose", action="store_true", help="show Blender's own output")
    f.set_defaults(fn=cmd_film)
    for name, fn in (("presets", cmd_presets), ("params", cmd_params)):
        p = sub.add_parser(name, help=f"list {name}")
        p.add_argument("part", nargs="?")
        if name == "presets":
            p.add_argument("--environment", choices=environments.ENVIRONMENTS, help="only those that belong to it")
        p.set_defaults(fn=fn)
    en = sub.add_parser("environments", help="list the environments and what each has, by part")
    en.set_defaults(fn=cmd_environments)
    r = sub.add_parser("reference", help="write docs/reference.md")
    r.add_argument("--out")
    r.set_defaults(fn=cmd_reference)
    s = sub.add_parser("skeletons", help="fast growth previews without Blender")
    s.add_argument("out")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_skeletons)
    d = sub.add_parser("doctor", help="check the Blender install and the compiled core")
    d.set_defaults(fn=cmd_doctor)
    n = sub.add_parser("native", help="build the compiled core (needs Rust)")
    n.add_argument("--portable", action="store_true", help="for any processor of this kind, not only this one; somewhat slower")
    n.set_defaults(fn=cmd_native)
    pe = sub.add_parser("people", help="the body for people (experimental): fetch downloads and converts it")
    pe.add_argument("action", choices=["fetch", "where"])
    pe.add_argument("--source", help="a gnm_body.npz you have already, instead of downloading it")
    pe.set_defaults(fn=cmd_people)
    po = sub.add_parser("person", help="the head of a computed person (experimental)")
    po.add_argument("look", nargs="?", choices=["woman", "man"], default="woman", help="where to start from; --traits changes it")
    po.add_argument("--who", help='draw the person by weights instead: \'{"sex": "woman", "ancestry": {"south_asian": 1}, "age": 60}\' or a preset such as large_city '
                    '(`geosky params population` and `geosky presets population` list what there is)')
    po.add_argument("--seed", type=int, default=3, help="another person with the same traits")
    po.add_argument("--traits", help='changes, in standard deviations: \'{"jaw_width": 1}\' (geosky/people/traits.py lists them)')
    po.add_argument("--variety", type=float, default=0.5, help="how far everything not named by a trait may be from the average")
    po.add_argument("--age", type=float, help="years, 20 to 85: changes the face, and the skin and hair where nothing else is asked for")
    po.add_argument("--skin", type=float, help="0 very pale to 1 very dark")
    po.add_argument("--hair", help="cut, JSON list, weights or details (geosky params style)")
    po.add_argument("--hair-color", help="shade or dye, JSON list, weights or details")
    po.add_argument("--beard", help="none, stubble, short, full or JSON")
    po.add_argument("--occasion", help="street, office, sport or evening")
    po.add_argument("--skin-params", help="JSON; `geosky params skin` lists them")
    po.add_argument("--hair-params", help="JSON; `geosky params hair` lists them")
    po.add_argument("--eyes", help="JSON; `geosky params eyes` lists them")
    po.add_argument("--expression", default="relaxed", help='rest, relaxed, slight_smile, laugh, sad, angry, surprised, disgust, concentrating, asleep; '
                    'or controls from 0 to 1: \'{"smile": 0.6, "blink_left": 1}\' (geosky/people/expression.py lists them)')
    po.add_argument("--sculpt", help='JSON, bones, lids, lips and nose beyond the traits: \'{"lean": 0.5}\'; `geosky params sculpt` lists them')
    po.add_argument("--hands", help="JSON; `geosky params hands` lists them")
    po.add_argument("--pose", choices=["stand", "walk"], default="stand")
    po.add_argument("--moment", type=int, choices=range(6), help="moment in the walk, otherwise drawn by seed")
    po.add_argument("--views", help="any of front,side,back,eye,hand,palm,foot,figure,figure_side,figure_back")
    po.add_argument("--weight", choices=["left", "right", "both"], default="right", help="the leg the person stands on")
    po.add_argument("--clothes", nargs="?", const="everyday", help="sew an outfit, or none for the dark suit (geosky params style)")
    po.add_argument("--colors", help='palette for sewn clothes (e.g. navy for suit) or JSON such as {"shirt":"stripe","trousers":"gray","shoes":"black"}')
    po.add_argument("--shoes", help='sneaker, leather, or JSON: \'{"model": "sneaker", "color": [0.03, 0.05, 0.12]}\'; `geosky params shoes` lists them')
    po.add_argument("--bare", action="store_true", help="without the plain suit")
    po.add_argument("--scale", type=float, default=1.0, help="size of the pictures; 0.5 for a quick look")
    po.add_argument("--samples", type=int, default=192)
    po.add_argument("--out", help="output folder (default out/person)")
    po.add_argument("--verbose", action="store_true")
    po.set_defaults(fn=cmd_person)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
