"""Finished clothes, kept. A person is dressed once; the same body in the same pose and clothes gets the same file again.

    path = wear(identity, rotations, ("trousers", "tee"))              # an npz: cloth, seams, and the body as the cloth pressed it

geosky's own solver gives the same folds every time; ZOZO's does not (runs differ by up to 2 cm in places), and there a picture
is only repeatable from a kept file. Raises ``solver.MissingSolver`` if the file is not there and nothing can make it.
"""
import ast
from dataclasses import dataclass
import hashlib
import os
import re
from pathlib import Path
import zipfile
import zlib
import numpy as np

from geosky.people import shoes as footwear
from geosky.people.shoes import chosen

from . import shod

OUTFITS = {"everyday": ("trousers", "tee"), "streetwear": ("wide", "oversized"),
           "athletic": ("shorts", "tank"), "formal": ("tailored", "shirt"), "suit": ("tailored", "shirt", "jacket")}

CLASSES = tuple(OUTFITS)
ORIGINAL = {"tee": "everyday", "oversized": "streetwear", "tank": "athletic", "shirt": "formal", "jacket": "suit"}
OUTFITS.update(tracksuit=("track_pants", "tracksuit"),
               sweater=("trousers", "sweater"), hoodie=("wide", "hoodie"),
               shirt_dress=("dress_skirt", "shirt_dress"), skirt=("skirt", "shirt"))

NO_JACKET = "A suit jacket is cut for standing. For a walk choose formal, everyday, streetwear or athletic."


@dataclass
class Sewn:
    """What to wear in place of a scene's plain suit, once the feet and hands are placed."""
    outfit: str
    seed: int
    walking: bool


SOURCES = ("body.py", "geometry.py", "measure.py", "pattern.py", "timeline.py", "dress.py", "simulate.py")     # what shapes a result
HERE = os.path.dirname(os.path.abspath(__file__))


def shapes_a_body(folder=None):
    """The files of geosky.people that a body's shape depends on: model.py and deform.py, and whatever they import from beside them, and so
    on. Found and not listed, so that nobody has to think of the wardrobe who gives bodies another shape in a new file."""
    folder = folder or os.path.dirname(footwear.__file__)
    found, ask = {}, ["model", "deform"]
    while ask:
        path = os.path.join(folder, ask.pop() + ".py")
        if path in found or not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            found[path] = f.read().replace(b"\r\n", b"\n")
        for node in ast.walk(ast.parse(found[path])):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                ask += [node.module.split(".")[0]] if node.module else [one.name for one in node.names]
    return [found[path] for path in sorted(found)]


def version(source=False, expanded=False):
    """Changes with any change to the code that shapes a garment, geosky's own body and cloth solver included."""
    from geosky import native
    h = hashlib.sha256()
    for path in [os.path.join(HERE, n) for n in SOURCES] + [os.path.join(os.path.dirname(footwear.__file__), "cloth.py")]:
        with open(path, "rb") as f:
            data = f.read().replace(b"\r\n", b"\n")
            if not expanded:
                # These additions only run for the new cuts. Keep the original files usable.
                data = re.sub(rb"(?ms)^ *# New cuts\n.*?^ *# End cuts\n", b"", data)
            h.update(data)
    for text in shapes_a_body():
        h.update(text)
    if source:
        # A second name for taking the file to a Python without the compiled solver.
        root = Path(native.SOURCE)
        for path in [Path(HERE) / "solver.py", root / "Cargo.toml", root / "Cargo.lock",
                     *(root / "src" / name for name in ("lib.rs", "cloth.rs", "crew.rs", "near.rs"))]:
            h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    elif native.core is not None and hasattr(native.core, "cloth_run"):   # the solver itself: another build, other folds
        with open(native.FILE, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def expanded(what):
    return any(piece in ("track_pants", "tracksuit", "sweater", "hoodie", "skirt", "dress_skirt", "shirt_dress") for piece in what)


def key(identity, rotations, what=("trousers", "tee"), h=0.014, code=None, **more):
    """Name of the garment file: body, pose, clothes, mesh size and code. Numbers count to 1e-5."""
    d = hashlib.sha256()
    if more.get("walking"):
        from .. import hand_pose
        for path in (os.path.join(HERE, "walk.py"), hand_pose.__file__):
            with open(path, "rb") as f:
                d.update(f.read().replace(b"\r\n", b"\n"))
    for a in (identity, rotations):
        a = np.round(np.asarray(a, np.float64), 5) + 0.0                # no minus zero
        d.update(repr(a.shape).encode() + a.astype("<f8").tobytes())
    d.update(repr((tuple(what), round(float(h), 6), sorted(more.items()), code or version(expanded=expanded(what)))).encode())
    return d.hexdigest()[:20]


def in_shoes(shoes):
    """What the shoes add to a garment's key: the model, the sole and the code that draws them. Nothing for the barefoot."""
    shoes = chosen(shoes)
    if not shoes:
        return {}
    d = hashlib.sha256()
    for path in (footwear.__file__, shod.__file__):
        with open(path, "rb") as f:
            d.update(f.read().replace(b"\r\n", b"\n"))
    return {"shoes": shod.worn_with(shoes) + " " + d.hexdigest()[:12]}


def folder(cache=None):
    """The same place as geosky.people.skin.cache_dir, which only Blender can import."""
    return os.path.join(cache or os.environ.get("GEOSKY_CACHE") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "geosky"), "wardrobe")


def _names(identity, rotations, what, h, cache, more):
    """The original build key, and a key shared by builds of the same source."""
    old = Path(folder(cache)) / key(identity, rotations, what, h, **more)
    try:
        source = version(source=True, expanded=expanded(what))
    except FileNotFoundError:                     # installed without the Rust source: only exact matches
        return old, None
    return old, key(identity, rotations, what, h, code=source, **more)


def _sound(path):
    try:
        with np.load(path) as z:
            return all(len(z[name]) for name in ("body_v", "push", "identity", "rotations")) and z.zip.testzip() is None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return False


def find(identity, rotations, what=("trousers", "tee"), h=0.014, cache=None, **more):
    """Prefer this build. Without a core, also take a sound file from the same solver source."""
    from geosky import native
    old, source = _names(identity, rotations, what, h, cache, more)
    if source:
        if hasattr(native.core, "cloth_run"):
            paths = [old.with_suffix(f".{source}.npz")]
        else:
            paths = sorted(old.parent.glob(f"*.{source}.npz"))
        for path in paths:
            if _sound(path):
                return str(path)
    # A legacy file may have been copied under its portable name. Never use it to bypass a later source change.
    path = old.with_suffix(".npz")
    if path.exists() and not any(old.parent.glob(f"{old.name}.*.npz")) and _sound(path):
        return str(path)
    return None


class NotWorn(RuntimeError):
    """The solver ran, and its result is not fit to be seen. The message says why."""


def why(log):
    """What is wrong with a dressing, in words."""
    if log.get("error"):
        return str(log["error"]).rstrip(".")
    for pose, garments in log["poses"].items():
        if not isinstance(garments, dict):
            return f"{pose}: {garments}"
        for name, r in garments.items():
            if r["seam_gap_mm_max"] > 1.0:
                return f"a seam of the {name} is {r['seam_gap_mm_max']} mm open"
            if name == "trousers" and "band_slid_mm" not in r:
                return "nobody measured where the waistband sits"
            if r.get("band_slid_mm", 0.0) > 35.0:
                return f"the {name} slid {r['band_slid_mm']:.0f} mm down"
            if r.get("folded_over_cm2", 0.0) > 5.0:
                return f"a fold got stuck across the back of the {name}"
    return "cloth passes through cloth or skin" if log["finished"] else "the solver could not go on"


def wear(identity, rotations, what=("trousers", "tee"), h=0.014, cache=None, seated=False, shoes=None, walking=False, portable=False):
    """The garment file for this person, from the wardrobe or newly made (some minutes). ``shoes`` as for ``person.build``: the trousers
    are cut to the ground under them and fall over them. With ``walking`` the given turns follow a standing pose.
    ``portable`` gives an older file from this build a second name for copying to a machine without the core."""
    from . import solver
    more = {**({"seated": True} if seated else {}), **in_shoes(shoes)}
    if walking:
        if "jacket" in what:
            raise ValueError(NO_JACKET)
        if seated:
            raise ValueError("Choose either walking or sitting.")
        more["walking"] = True
    path = find(identity, rotations, what, h, cache, **more)
    if path:
        if portable and len(Path(path).suffixes) == 1:
            import shutil
            old, source = _names(identity, rotations, what, h, cache, more)
            if source:
                return str(shutil.copyfile(path, old.with_suffix(f".{source}.npz")))
        return path
    if not solver.available():
        raise solver.MissingSolver()
    from .body import Person
    from .dress import dress
    if walking:
        from .walk import DRAPE, Walker
        person, name = Walker(identity, rotations), "walk"
    else:
        person, name = Person(identity=identity), "sit" if seated else "given"
        person.poses[name] = np.asarray(rotations, float)
    old, source = _names(identity, rotations, what, h, cache, more)
    path = str(old.with_suffix(f".{source}.npz" if source else ".npz"))
    work = os.path.join(folder(cache), "work", os.path.basename(path)[:-4])
    poses = ("given", name) if walking else (name,)
    log = dress(person, poses, work, what, h=h, shoes=chosen(shoes), **(DRAPE if walking else {}))[0]
    if not log["tries"][-1]["worn"]:                                    # never kept as if it were good
        raise NotWorn(f"the clothes did not go on in {len(log['tries'])} tries, each with the arms a little further out: {why(log)}. "
                      f"The same person will end the same way again; another --seed or other traits may not. What came of it is in {work}_{name}.npz")
    if walking:
        # Keep the draped hems on a moving foot. The standing finish presses them down over the shoe.
        with zipfile.ZipFile(f"{work}_walk.npz", "a") as made, made.open("walking.npy", "w") as tag:
            np.lib.format.write_array(tag, np.array(True))
    os.replace(f"{work}_{name}.npz", path)
    return path
