"""Make geosky/people/hair_shells.npz again, the hair of distant people: python tools/hair_shells.py (needs `geosky people fetch`; a few minutes)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geosky.people import hair_shell                            # noqa: E402
from geosky.people.model import Model                            # noqa: E402
from geosky.people.surface import Figure                         # noqa: E402

made = hair_shell.save(Figure.from_model(Model()))
print(f"{len(made) // 4} shells, {os.path.getsize(hair_shell.FILE) / 1024:.0f} kB: {hair_shell.FILE}")
