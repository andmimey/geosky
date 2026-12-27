"""A small expression layer over Blender shader nodes, used to write the bark shaders as formulas.

``Graph`` owns a node tree and makes nodes; ``S`` wraps an output socket and overloads the
arithmetic operators, so a height field reads as ``(edge * 4.0 + grain * 0.2).clamp()`` instead
of a page of node wiring. Arithmetic between plain numbers stays in Python and makes no nodes.
"""

from __future__ import annotations

import bpy

Number = (int, float)


class S:
    """An output socket with a kind: ``"f"`` for a number, ``"v"`` for a vector or a color."""

    __slots__ = ("g", "sock", "kind")

    def __init__(self, g: "Graph", sock, kind: str = "f"):
        self.g, self.sock, self.kind = g, sock, kind

    def __add__(self, o):
        return self.g.op("ADD", self, o)

    __radd__ = __add__

    def __sub__(self, o):
        return self.g.op("SUBTRACT", self, o)

    def __rsub__(self, o):
        return self.g.op("SUBTRACT", o, self)

    def __mul__(self, o):
        return self.g.op("MULTIPLY", self, o)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self.g.op("DIVIDE", self, o)

    def __rtruediv__(self, o):
        return self.g.op("DIVIDE", o, self)

    def __neg__(self):
        return self * -1.0

    def __pow__(self, o):
        return self.g.op("POWER", self, o)

    def abs(self):
        return self.g.op("ABSOLUTE", self)

    def floor(self):
        return self.g.op("FLOOR", self)

    def fract(self):
        return self.g.op("FRACT", self)

    def clamp(self):
        return self.g.op("ADD", self, 0.0, clamp=True)

    def min(self, o):
        return self.g.op("MINIMUM", self, o)

    def max(self, o):
        return self.g.op("MAXIMUM", self, o)

    def smooth_min(self, o, width):
        return self.g.op("SMOOTH_MIN", self, o, width)

    def step(self, lo, hi):
        """0 below ``lo``, 1 above ``hi``, eased in between. ``lo`` may be the larger one."""
        return self.g.ramp(self, lo, hi, smooth=True)

    def linear(self, lo, hi, a=0.0, b=1.0):
        """Map ``lo..hi`` to ``a..b`` in a straight line, clamped."""
        return self.g.ramp(self, lo, hi, a, b, smooth=False)


class Graph:
    """Creates nodes in ``tree`` and returns their outputs as :class:`S`."""

    def __init__(self, tree: bpy.types.NodeTree):
        self.tree = tree
        self.nodes, self.links = tree.nodes, tree.links
        self._split: dict = {}

    # ---- wiring
    def new(self, kind: str, **props):
        node = self.nodes.new(kind)
        for key, value in props.items():
            setattr(node, key, value)
        node.hide = True
        return node

    def put(self, socket, value) -> None:
        """Connect a wrapped socket to an input, or set the input to a constant."""
        if isinstance(value, S):
            self.links.new(value.sock, socket)
        elif isinstance(value, Number):
            if socket.type in {"VECTOR", "RGBA"}:
                socket.default_value = (value,) * len(socket.default_value)
            else:
                socket.default_value = float(value)
        else:
            value = tuple(float(c) for c in value)
            socket.default_value = (*value[:3], 1.0) if socket.type == "RGBA" else value[:3]

    # ---- arithmetic
    def op(self, name: str, a, b=0.0, c=0.0, clamp: bool = False):
        vector = any((isinstance(x, S) and x.kind == "v") or isinstance(x, (tuple, list)) for x in (a, b))
        if vector:
            if name in {"MULTIPLY", "DIVIDE"} and isinstance(b, (S, *Number)) and getattr(b, "kind", "f") == "f":
                node = self.new("ShaderNodeVectorMath", operation="SCALE")
                self.put(node.inputs[0], a)
                self.put(node.inputs[3], b if name == "MULTIPLY" else 1.0 / b)
            else:
                node = self.new("ShaderNodeVectorMath", operation=name)
                self.put(node.inputs[0], a)
                self.put(node.inputs[1], b)
            return S(self, node.outputs[0], "v")
        node = self.new("ShaderNodeMath", operation=name, use_clamp=clamp)
        for i, x in enumerate((a, b, c)):
            self.put(node.inputs[i], x)
        return S(self, node.outputs[0])

    def ramp(self, x, lo, hi, a=0.0, b=1.0, smooth: bool = True):
        node = self.new("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR", clamp=True)
        for i, value in enumerate((x, lo, hi, a, b)):
            self.put(node.inputs[i], value)
        return S(self, node.outputs[0])

    def vec(self, x=0.0, y=0.0, z=0.0):
        node = self.new("ShaderNodeCombineXYZ")
        for i, value in enumerate((x, y, z)):
            self.put(node.inputs[i], value)
        return S(self, node.outputs[0], "v")

    def split(self, v: S):
        key = v.sock.as_pointer()
        if key not in self._split:
            node = self.new("ShaderNodeSeparateXYZ")
            self.put(node.inputs[0], v)
            self._split[key] = tuple(S(self, o) for o in node.outputs)
        return self._split[key]

    def dot(self, a, b):
        node = self.new("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        self.put(node.inputs[0], a)
        self.put(node.inputs[1], b)
        return S(self, node.outputs["Value"])

    def length(self, a):
        node = self.new("ShaderNodeVectorMath", operation="LENGTH")
        self.put(node.inputs[0], a)
        return S(self, node.outputs["Value"])

    def normalize(self, a):
        node = self.new("ShaderNodeVectorMath", operation="NORMALIZE")
        self.put(node.inputs[0], a)
        return S(self, node.outputs[0], "v")

    def rotate_z(self, v, angle):
        node = self.new("ShaderNodeVectorRotate", rotation_type="Z_AXIS")
        self.put(node.inputs["Vector"], v)
        self.put(node.inputs["Angle"], angle)
        return S(self, node.outputs[0], "v")

    def lerp(self, a, b, t):
        """Number or color ``a`` where ``t`` is 0, ``b`` where ``t`` is 1."""
        vector = any((isinstance(x, S) and x.kind == "v") or isinstance(x, (tuple, list)) for x in (a, b))
        node = self.new("ShaderNodeMix", data_type="RGBA" if vector else "FLOAT")
        ia, ib, out = (6, 7, 2) if vector else (2, 3, 0)
        self.put(node.inputs[0], t)
        self.put(node.inputs[ia], a)
        self.put(node.inputs[ib], b)
        return S(self, node.outputs[out], "v" if vector else "f")

    # ---- inputs and textures
    def attribute(self, name: str, kind: str = "f"):
        node = self.new("ShaderNodeAttribute", attribute_name=name)
        return S(self, node.outputs["Vector" if kind == "v" else "Factor"], kind)

    def color(self, rgb):
        """A constant color, for use in formulas."""
        node = self.new("ShaderNodeRGB")
        node.outputs[0].default_value = (*rgb[:3], 1.0)
        return S(self, node.outputs[0], "v")

    def noise(self, p, detail: float = 2.0, rough: float = 0.5, color: bool = False, distortion: float = 0.0):
        """Layered noise, about 0.25 to 0.75 around 0.5. ``color`` gives three independent ones."""
        node = self.new("ShaderNodeTexNoise", noise_dimensions="3D")
        self.put(node.inputs["Vector"], p)
        self.put(node.inputs["Scale"], 1.0)
        self.put(node.inputs["Detail"], detail)
        self.put(node.inputs["Roughness"], rough)
        self.put(node.inputs["Distortion"], distortion)
        return S(self, node.outputs[1 if color else 0], "v" if color else "f")

    def voronoi(self, p, feature: str = "F1", randomness: float = 1.0):
        """Cells around scattered points, spaced about 1 apart. Returns the node's outputs by name."""
        node = self.new("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature=feature)
        self.put(node.inputs["Vector"], p)
        self.put(node.inputs["Scale"], 1.0)
        self.put(node.inputs["Randomness"], randomness)
        kinds = {"Distance": "f", "Color": "v", "Position": "v"}
        return {o.name: S(self, o, kinds[o.name]) for o in node.outputs if o.name in kinds and o.enabled}

    def random(self, x):
        """A random number 0 to 1 for each distinct value of ``x`` (a number or a vector)."""
        vector = x.kind == "v"
        node = self.new("ShaderNodeTexWhiteNoise", noise_dimensions="3D" if vector else "1D")
        self.put(node.inputs["Vector" if vector else "W"], x)
        return S(self, node.outputs["Value"])

    def layout(self, dx: float = 190.0, dy: float = 46.0) -> None:
        """Place nodes in columns by their distance from the output, so the tree can be read."""
        depth = {n: 0 for n in self.nodes}
        users: dict = {n: [] for n in self.nodes}
        waiting = {n: 0 for n in self.nodes}
        for link in self.links:
            users[link.to_node].append(link.from_node)
            waiting[link.from_node] += 1
        ready = [n for n in self.nodes if waiting[n] == 0]
        while ready:
            node = ready.pop()
            for src in users[node]:
                depth[src] = max(depth[src], depth[node] + 1)
                waiting[src] -= 1
                if waiting[src] == 0:
                    ready.append(src)
        rows: dict = {}
        for node in self.nodes:
            col = depth[node]
            node.location = (-col * dx, -rows.get(col, 0) * dy)
            rows[col] = rows.get(col, 0) + 1
