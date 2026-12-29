"""A thin helper for writing shader node trees as formulas.

``Graph`` wraps a material's node tree. Its methods add one node each and return the output
socket, so a shader reads like the math it does. Inputs may be sockets or plain values.
"""

from __future__ import annotations


class Graph:
    """Node tree of ``material``, emptied first unless ``keep`` is set."""

    def __init__(self, material, keep: bool = False):
        if material.node_tree is None:
            material.use_nodes = True
        self.material = material
        self.tree = material.node_tree
        if not keep:
            self.tree.nodes.clear()

    def node(self, kind: str, **settings):
        n = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(n, key, value)
        return n

    def plug(self, socket, value) -> None:
        """Connect a socket, or set a constant, on an input socket."""
        if hasattr(value, "links") or hasattr(value, "is_output"):
            self.tree.links.new(value, socket)
        elif hasattr(socket.default_value, "__len__") and not hasattr(value, "__len__"):
            socket.default_value = [value] * len(socket.default_value)
        elif hasattr(value, "__len__") and len(value) == 3 and len(socket.default_value) == 4:
            socket.default_value = (*value, 1.0)
        else:
            socket.default_value = value

    # ------------------------------------------------------------------------ inputs
    def attribute(self, name: str):
        return self.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=name).outputs["Fac"]

    def geometry(self, output: str = "Position"):
        return self.node("ShaderNodeNewGeometry").outputs[output]

    def coords(self, output: str = "Object"):
        return self.node("ShaderNodeTexCoord").outputs[output]

    def object_info(self, output: str = "Random"):
        return self.node("ShaderNodeObjectInfo").outputs[output]

    # -------------------------------------------------------------------------- math
    def math(self, op: str, a, b=None, c=None, clamp: bool = False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.plug(n.inputs[i], v)
        return n.outputs[0]

    def add(self, *terms):
        out = terms[0]
        for t in terms[1:]:
            out = self.math("ADD", out, t)
        return out

    def mul(self, *terms):
        out = terms[0]
        for t in terms[1:]:
            out = self.math("MULTIPLY", out, t)
        return out

    def sub(self, a, b):
        return self.math("SUBTRACT", a, b)

    def invert(self, a):
        return self.math("SUBTRACT", 1.0, a)

    def step(self, value, lo: float, hi: float, out_lo: float = 0.0, out_hi: float = 1.0, smooth: bool = True):
        """Smooth ramp of ``value`` from ``lo`` to ``hi``."""
        n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR", clamp=True)
        for name, v in (("Value", value), ("From Min", lo), ("From Max", hi), ("To Min", out_lo), ("To Max", out_hi)):
            self.plug(n.inputs[name], v)
        return n.outputs[0]

    # ----------------------------------------------------------------------- vectors
    def split(self, vector):
        n = self.node("ShaderNodeSeparateXYZ")
        self.plug(n.inputs[0], vector)
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def combine(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.plug(n.inputs[i], v)
        return n.outputs[0]

    def vector(self, op: str, a, b=None, scale=None, output: int = 0):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.plug(n.inputs[0], a)
        if b is not None:
            self.plug(n.inputs[1], b)
        if scale is not None:
            self.plug(n.inputs["Scale"], scale)
        return n.outputs[output]

    # ---------------------------------------------------------------------- textures
    def noise(self, vector, scale, detail: float = 3.0, roughness: float = 0.5, distortion: float = 0.0,
              kind: str = "FBM", color: bool = False):
        """Noise around 0.5 at ``scale`` features per unit length."""
        n = self.node("ShaderNodeTexNoise", noise_dimensions="3D", noise_type=kind)
        if hasattr(n, "normalize") and kind == "FBM":
            n.normalize = True
        self.plug(n.inputs["Vector"], vector)
        self.plug(n.inputs["Scale"], scale)
        self.plug(n.inputs["Detail"], detail)
        self.plug(n.inputs["Roughness"], roughness)
        self.plug(n.inputs["Distortion"], distortion)
        return n.outputs["Color" if color else 0]

    def voronoi(self, vector, scale, feature: str = "F1", output: str = "Distance", randomness: float = 1.0):
        n = self.node("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature=feature)
        self.plug(n.inputs["Vector"], vector)
        self.plug(n.inputs["Scale"], scale)
        self.plug(n.inputs["Randomness"], randomness)
        return n.outputs[output]

    # ------------------------------------------------------------------------ colors
    def mix(self, factor, a, b, blend: str = "MIX"):
        """Mix two colors."""
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend, clamp_factor=True)
        self.plug(n.inputs["Factor"], factor)
        sockets = [s for s in n.inputs if s.type == "RGBA"]
        self.plug(sockets[0], a)
        self.plug(sockets[1], b)
        return next(s for s in n.outputs if s.type == "RGBA")

    def mix_value(self, factor, a, b):
        """Mix two numbers."""
        n = self.node("ShaderNodeMix", data_type="FLOAT", clamp_factor=True)
        self.plug(n.inputs["Factor"], factor)
        self.plug(n.inputs["A"], a)
        self.plug(n.inputs["B"], b)
        return n.outputs[0]

    def scale_color(self, color, factor):
        """Color times a brightness factor."""
        return self.vector("SCALE", color, scale=factor)

    # ----------------------------------------------------------------------- shading
    def bump(self, height, distance: float, strength=1.0, normal=None):
        """Bent normal from a height in units of ``distance`` meters."""
        n = self.node("ShaderNodeBump")
        self.plug(n.inputs["Height"], height)
        self.plug(n.inputs["Distance"], distance)
        self.plug(n.inputs["Strength"], strength)
        if normal is not None:
            self.plug(n.inputs["Normal"], normal)
        return n.outputs[0]

    def principled(self, **inputs):
        n = self.node("ShaderNodeBsdfPrincipled")
        for name, v in inputs.items():
            self.plug(n.inputs[name.replace("_", " ")], v)
        return n.outputs[0]

    def mix_shader(self, factor, a, b):
        n = self.node("ShaderNodeMixShader")
        self.plug(n.inputs[0], factor)
        self.tree.links.new(a, n.inputs[1])
        self.tree.links.new(b, n.inputs[2])
        return n.outputs[0]

    def output(self, surface) -> None:
        out = self.node("ShaderNodeOutputMaterial")
        self.tree.links.new(surface, out.inputs["Surface"])
