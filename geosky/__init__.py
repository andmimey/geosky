"""geosky: procedural trees, clouds, grass and terrain for Blender, driven by a JSON spec.

The package has two halves. Modules that only need numpy (the growth simulation, cloud
density fields, mesh generation) import anywhere. Modules that touch ``bpy`` run inside
Blender, either headless through ``geosky build`` or from Blender's own Python console.
"""

__version__ = "0.1.0"
