"""Runs inside Blender. Started by the ``geosky`` command; not meant to be run by hand.

    blender --background --factory-startup --python geosky/blender_entry.py -- <command> <json arguments>
"""

from __future__ import annotations

import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        print("geosky: no command given", file=sys.stderr)
        return 2
    command, args = argv[0], json.loads(argv[1]) if len(argv) > 1 else {}
    result_path = args.get("result")
    try:
        if command == "build":
            from geosky import builder
            with open(args["spec"]) as f:
                spec = json.load(f)
            common = {"out_dir": args.get("out"), "do_render": args.get("render", True), "save_blend": args.get("blend", True),
                      "quality": args.get("quality"),
                      "base_dir": args.get("base") or os.path.dirname(os.path.abspath(args["spec"]))}
            if spec.get("sequence"):
                result = builder.build_sequence(spec, frames=args.get("frames"), **common)
            else:
                result = builder.build_scene(spec, **common)
        elif command == "person":
            from geosky.people import person
            result = person.portrait(**{k: v for k, v in args.items() if k != "result"})
        elif command == "catalog":
            from geosky import catalog
            result = catalog.collect()
        else:
            raise ValueError(f"unknown command {command!r}")
        status = 0
    except Exception as exc:  # the caller reads the error from the result file
        traceback.print_exc()
        result = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        status = 1
    if result_path:
        with open(result_path, "w") as f:
            json.dump(result, f, indent=1, default=str)
    return status


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)
