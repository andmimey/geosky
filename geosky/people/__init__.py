"""People: a body that is evaluated, posed and deformed with NumPy alone. Experimental.

The shape of the body comes from Google's GNM v4 body model (Apache-2.0, https://github.com/google/GNM), which
``geosky people fetch`` downloads and converts once. Everything after that is geosky's own: the evaluator in
``model.py`` and the deformers in ``deform.py``, which keep a knee or an elbow that is bent far from passing
through itself. ``lod.py`` has the same body at five sizes, down to 400 vertices for one of a crowd. ``traits.py`` finds a person
by what they look like: a narrow jaw, wide shoulders.
"""

from .model import Model, fetch, model_path  # noqa: F401
from .deform import Deformer  # noqa: F401
from .lod import LodModel  # noqa: F401
