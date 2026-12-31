"""The compiled core: the package's slowest loops in Rust, used when they have been built.

geosky runs without it. Every function that has a compiled twin asks here first::

    if native.core:
        return native.core.path_sum(parent, values)

and goes on in NumPy otherwise. Both give the same numbers to the last bit, so a tree, a valley or a
rock does not depend on whether the core was there (tests/test_native.py compares them).

Clothes are the exception: people/cloth.py has no NumPy twin and says so when the core is missing.

``geosky native`` builds the core from ``native/`` and puts it beside this file, as ``_core.abi3.so`` or
``_core.pyd``. One file serves every Python from 3.10 on, Blender's own included. ``GEOSKY_NATIVE=0`` in the
environment keeps to NumPy, and ``geosky doctor`` says which of the two is in use.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

#: goes up with ``INTERFACE`` in native/src/lib.rs when a compiled function changes its arguments or meaning
INTERFACE = 4

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "native")
FILE = os.path.join(HERE, "_core.pyd" if os.name == "nt" else "_core.abi3.so")
BUILD = "geosky native builds it (it needs Rust, from https://rustup.rs)"


def _load():
    """The compiled module or None, and one sentence on why."""
    if os.environ.get("GEOSKY_NATIVE", "").strip().lower() in ("0", "off", "no", "false"):
        return None, "switched off by GEOSKY_NATIVE"
    if not os.path.exists(FILE):
        return None, "not built; " + BUILD
    try:
        from . import _core
    except ImportError as err:
        return None, f"built but cannot be loaded: {err}"
    if getattr(_core, "INTERFACE", None) != INTERFACE:
        return None, "built from an older version of its source; run geosky native again"
    return _core, "in use"


#: the compiled module, or None where the NumPy versions do the work
core, state = _load()


def report() -> dict:
    """What ``geosky doctor`` says about the core."""
    if core is None:
        return {"in_use": False, "note": state}
    return {"in_use": True, "version": core.VERSION, "threads": core.threads(), "file": FILE}


def build(portable: bool = False) -> str:
    """Compile the core with cargo and put it where :func:`_load` looks. Returns the path of the file.

    The result is made for the processor it is built on. With ``portable`` it runs on every processor of the
    same family, somewhat slower.
    """
    cargo = shutil.which("cargo") or os.path.expanduser(os.path.join("~", ".cargo", "bin", "cargo"))
    if not os.path.exists(cargo):
        raise RuntimeError("Rust is not installed. Get it from https://rustup.rs and run geosky native again; "
                           "without it geosky works as before, only slower.")
    if not os.path.isdir(SOURCE):
        raise RuntimeError(f"The source of the compiled core is not at {SOURCE}. Install geosky from a clone of its repository.")
    env = {**os.environ, "PYO3_PYTHON": sys.executable}
    if not portable:
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
    target = os.path.join(SOURCE, "target")
    subprocess.run([cargo, "build", "--release", "--locked", "--manifest-path", os.path.join(SOURCE, "Cargo.toml"),
                    "--target-dir", target], env=env, check=True)
    name = {"nt": "_core.dll"}.get(os.name, "lib_core.dylib" if sys.platform == "darwin" else "lib_core.so")
    # Put in place in one step, so that a geosky that is running keeps the file it has loaded.
    partial = f"{FILE}.{os.getpid()}"
    shutil.copyfile(os.path.join(target, "release", name), partial)
    os.replace(partial, FILE)
    return FILE
