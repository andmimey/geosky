"""Node trees for the grass module, written entirely from Python.

:class:`Net` is a thin helper that lets node math be written like ordinary function calls. It works
for geometry and shader trees alike. :func:`scatter_group` builds the reusable scattering group: it
takes a carrier mesh, sows points on it, drops them onto the ground, thins them, and puts a plant
on each. :func:`grass_tree` strings one scatter node per layer (tufts, stalks, each flower) together.
"""

from __future__ import annotations

from statistics import NormalDist

import bpy

# Mean and spread of the two-octave noise used for patchiness, measured once, so that a wanted
# share of the ground can be turned into a noise threshold.
NOISE_MEAN, NOISE_SPREAD = 0.5, 0.10


def noise_threshold(share: float) -> float:
    """Noise value that is exceeded on ``share`` of the ground."""
    share = min(max(share, 0.001), 0.999)
    return NOISE_MEAN + NOISE_SPREAD * NormalDist().inv_cdf(1.0 - share)


class Net:
    """Write node graphs as expressions. Arguments may be sockets or plain values."""

    def __init__(self, tree):
        self.tree = tree

    def node(self, kind: str, inputs=None, **props):
        n = self.tree.nodes.new(kind)
        for key, value in props.items():
            setattr(n, key, value)
        for key, value in (inputs or {}).items():
            self.plug(value, n.inputs[key])
        return n

    def plug(self, value, socket) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif value is not None:
            socket.default_value = value

    def math(self, op: str, a, b=None, c=None, clamp=False):
        return self.node("ShaderNodeMath", {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]

    def add(self, a, b): return self.math("ADD", a, b)
    def sub(self, a, b): return self.math("SUBTRACT", a, b)
    def mul(self, a, b): return self.math("MULTIPLY", a, b)
    def div(self, a, b): return self.math("DIVIDE", a, b)

    def lerp(self, a, b, f):
        return self.add(a, self.mul(self.sub(b, a), f))

    def vec(self, op: str, a, b=None, out: int = 0):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self.plug(a, n.inputs[0])
        if op == "SCALE":
            self.plug(b, n.inputs["Scale"])
        elif b is not None:
            self.plug(b, n.inputs[1])
        return n.outputs[out]

    def dot(self, a, b): return self.vec("DOT_PRODUCT", a, b, 1)
    def length(self, a): return self.vec("LENGTH", a, None, 1)

    def split(self, v):
        return self.node("ShaderNodeSeparateXYZ", {0: v}).outputs

    def join(self, x=0.0, y=0.0, z=0.0):
        return self.node("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z}).outputs[0]

    def smooth(self, x, lo, hi, a=0.0, b=1.0):
        n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for socket, value in zip(n.inputs[:5], (x, lo, hi, a, b)):
            self.plug(value, socket)
        return n.outputs[0]

    def noise(self, vector, scale, detail: float = 1.0, roughness: float = 0.5):
        return self.node("ShaderNodeTexNoise", {"Vector": vector, "Scale": scale, "Detail": detail, "Roughness": roughness}).outputs[0]

    def color(self, a, b, f, blend: str = "MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for i, value in ((0, f), (6, a), (7, b)):
            self.plug((*value, 1.0) if isinstance(value, (tuple, list)) and len(value) == 3 else value, n.inputs[i])
        return n.outputs[2]

    def attribute(self, name: str, kind: str = "GEOMETRY"):
        return self.node("ShaderNodeAttribute", attribute_name=name, attribute_type=kind).outputs

    # ----------------------------------------------------------------- geometry trees only
    def named(self, name: str, data_type: str = "FLOAT"):
        return self.node("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=data_type).outputs[0]

    def store(self, geometry, name: str, value, data_type: str = "FLOAT", domain: str = "POINT"):
        n = self.node("GeometryNodeStoreNamedAttribute", data_type=data_type, domain=domain)
        for key, item in (("Geometry", geometry), ("Name", name), ("Value", value)):
            self.plug(item, n.inputs[key])
        return n.outputs[0]

    def random(self, lo, hi, seed):
        return self.node("FunctionNodeRandomValue", {0: lo, 1: hi, "Seed": seed}, data_type="FLOAT").outputs[0]

    def random_index(self, seed):
        return self.node("FunctionNodeRandomValue", {0: 0, 1: 1000000, "Seed": seed}, data_type="INT").outputs[0]

    def delete(self, geometry, selection, domain="POINT"):
        n = self.node("GeometryNodeDeleteGeometry", domain=domain)
        self.plug(geometry, n.inputs[0])
        self.plug(selection, n.inputs[1])
        return n.outputs[0]

    def compare(self, op: str, a, b):
        return self.node("FunctionNodeCompare", {0: a, 1: b}, data_type="FLOAT", operation=op).outputs[0]


SCATTER_SOCKETS = [
    # name, socket type, default, description
    ("Carrier", "NodeSocketGeometry", None, "Mesh that covers the area to sow, one set of faces per level"),
    ("Ground", "NodeSocketObject", None, "Mesh object the plants stand on"),
    ("Zones", "NodeSocketObject", None, "Exclusion circles and path segments, one vertex each"),
    ("Variants", "NodeSocketCollection", None, "Plant variants to pick from"),
    ("Level", "NodeSocketInt", 0, "Which faces of the carrier to sow"),
    ("Density", "NodeSocketFloat", 10.0, "Plants per square meter before thinning"),
    ("Seed", "NodeSocketInt", 0, "Random seed of this layer"),
    ("Focus", "NodeSocketVector", (0, 0, 0), "Point that level distances are measured from"),
    ("Start", "NodeSocketFloat", 0.0, "Distance where this layer begins"),
    ("Start Fade", "NodeSocketFloat", 0.0, "Half width of the blend at the start"),
    ("End", "NodeSocketFloat", 1e6, "Distance where this layer ends"),
    ("End Fade", "NodeSocketFloat", 0.0, "Half width of the blend at the end"),
    ("Clumping", "NodeSocketFloat", 0.0, "How much density follows the shared clump pattern"),
    ("Clump Size", "NodeSocketFloat", 1.0, "Size of clumps in meters"),
    ("Clump Shift", "NodeSocketFloat", 0.0, "Offset of the shared clump pattern"),
    ("Drift Threshold", "NodeSocketFloat", -1.0, "This plant grows only where its own noise exceeds this"),
    ("Drift Size", "NodeSocketFloat", 3.0, "Size of this plant's own drifts in meters"),
    ("Drift Shift", "NodeSocketFloat", 0.0, "Offset of this plant's own drifts"),
    ("Bare Threshold", "NodeSocketFloat", -1.0, "Bare ground where the bare-spot noise is below this"),
    ("Footprint", "NodeSocketFloat", 0.0, "Radius of the plant or patch, kept clear of zones"),
    ("Width Min", "NodeSocketFloat", 0.8, "Smallest horizontal scale"),
    ("Width Max", "NodeSocketFloat", 1.2, "Largest horizontal scale"),
    ("Height Min", "NodeSocketFloat", 0.8, "Smallest vertical scale"),
    ("Height Max", "NodeSocketFloat", 1.2, "Largest vertical scale"),
    ("Height Patches", "NodeSocketFloat", 0.0, "How much height follows the clump pattern"),
    ("Normal Align", "NodeSocketFloat", 0.15, "0 grows straight up, 1 along the ground normal"),
    ("Max Slope", "NodeSocketFloat", 0.9, "Steepest ground that carries grass, radians"),
    ("Lean", "NodeSocketVector", (0, 0, 0), "Shared lean: horizontal shift per unit height"),
    ("Lean Random", "NodeSocketFloat", 0.1, "Largest random lean"),
    ("Stripe Width", "NodeSocketFloat", 0.0, "Width of mowing stripes in meters, 0 for none"),
    ("Stripe Heading", "NodeSocketVector", (0, 1, 0), "Direction the mower drove"),
    ("Stripe Lean", "NodeSocketFloat", 0.0, "Lean given by the mower"),
    ("Dryness", "NodeSocketFloat", 0.1, "Overall dryness, for dry patches"),
    ("Use Map", "NodeSocketBool", False, "Multiply density by an attribute of the ground"),
    ("Map Name", "NodeSocketString", "", "Name of that attribute, values 0 to 1"),
]


def scatter_group(name: str, sway: float = 0.0, wind=(0.0, 0.0)):
    """The scattering group. With ``sway`` the lean also moves with scene time, in gusts along ``wind``."""
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    for label, kind, default, text in SCATTER_SOCKETS:
        s = tree.interface.new_socket(label, in_out="INPUT", socket_type=kind, description=text)
        if default is not None:
            s.default_value = default
    tree.interface.new_socket("Plants", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    net = Net(tree)
    g = net.node("NodeGroupInput").outputs
    out = net.node("NodeGroupOutput")

    # Sow on the faces of this level only.
    level = net.named("level", "INT")
    other = net.node("FunctionNodeCompare", {0: level, 1: g["Level"]}, data_type="INT", operation="NOT_EQUAL").outputs[0]
    faces = net.delete(g["Carrier"], other, "FACE")
    sow = net.node("GeometryNodeDistributePointsOnFaces", {"Mesh": faces, "Seed": g["Seed"]}, distribute_method="RANDOM")
    net.plug(g["Density"], sow.inputs["Density"])
    points = sow.outputs["Points"]

    pos = net.node("GeometryNodeInputPosition").outputs[0]
    flat = net.vec("MULTIPLY", pos, (1, 1, 0))
    points = _zones(net, points, g, flat)
    zone = net.named("tmp_zone")

    def pattern(size, shift, detail=1.0):
        lifted = net.vec("ADD", flat, net.join(0.0, 0.0, net.mul(shift, size)))
        return net.noise(lifted, net.div(1.0, size), detail)

    clump = pattern(g["Clump Size"], g["Clump Shift"])
    points = net.store(points, "tmp_clump", clump)
    clump = net.named("tmp_clump")

    # Chance that a point survives: level blend, clumps, own drifts, bare spots and zones.
    distance = net.length(net.vec("SUBTRACT", flat, g["Focus"]))
    begin = net.math("ADD", 0.5, net.div(net.sub(distance, g["Start"]), net.math("MAXIMUM", net.mul(2.0, g["Start Fade"]), 1e-4)), clamp=True)
    end = net.math("SUBTRACT", 0.5, net.div(net.sub(distance, g["End"]), net.math("MAXIMUM", net.mul(2.0, g["End Fade"]), 1e-4)), clamp=True)
    swing = net.smooth(clump, NOISE_MEAN - 1.3 * NOISE_SPREAD, NOISE_MEAN + 1.3 * NOISE_SPREAD, -1.0, 1.0)
    clumped = net.div(net.add(1.0, net.mul(g["Clumping"], swing)), net.add(1.0, g["Clumping"]))
    own = pattern(g["Drift Size"], g["Drift Shift"])
    drift = net.smooth(own, net.sub(g["Drift Threshold"], 0.05), net.add(g["Drift Threshold"], 0.05))
    bare_noise = net.noise(net.vec("ADD", flat, net.join(17.3, 5.1, net.mul(g["Clump Shift"], 3.0))), net.div(1.4, g["Clump Size"]), 2.0, 0.6)
    bare = net.smooth(bare_noise, net.sub(g["Bare Threshold"], 0.035), net.add(g["Bare Threshold"], 0.035))
    chance = begin
    for factor in (end, clumped, drift, bare, zone):
        chance = net.mul(chance, factor)
    points = net.delete(points, net.compare("GREATER_EQUAL", net.random(0.0, 1.0, 11), chance))

    # Drop the survivors onto the ground.
    ground = net.node("GeometryNodeObjectInfo", {"Object": g["Ground"]}, transform_space="RELATIVE").outputs["Geometry"]
    ray = net.node("GeometryNodeRaycast", data_type="FLOAT")
    for key, value in (("Target Geometry", ground), ("Source Position", pos), ("Ray Direction", (0, 0, -1)), ("Ray Length", 1e5)):
        net.plug(value, ray.inputs[key])
    net.plug(net.node("GeometryNodeInputNamedAttribute", {"Name": g["Map Name"]}, data_type="FLOAT").outputs[0], ray.inputs["Attribute"])
    hit = net.node("GeometryNodeSwitch", {0: ray.outputs["Is Hit"], 1: 0.0, 2: 1.0}, input_type="FLOAT").outputs[0]
    mapped = net.node("GeometryNodeSwitch", {0: g["Use Map"], 1: 1.0, 2: ray.outputs["Attribute"]}, input_type="FLOAT").outputs[0]
    normal = ray.outputs["Hit Normal"]
    steep = net.math("COSINE", g["Max Slope"])
    gentle = net.math("COSINE", net.mul(g["Max Slope"], 0.75))
    up = net.math("ABSOLUTE", net.split(normal)[2])
    keep = net.mul(net.mul(hit, mapped), net.smooth(up, steep, gentle))
    points = net.store(points, "tmp_normal", normal, "FLOAT_VECTOR")
    points = net.store(points, "tmp_keep", keep)
    points = net.store(points, "tmp_hit", ray.outputs["Hit Position"], "FLOAT_VECTOR")
    points = net.delete(points, net.compare("GREATER_EQUAL", net.random(0.0, 1.0, 12), net.named("tmp_keep")))
    points = net.node("GeometryNodeSetPosition", {"Geometry": points, "Position": net.named("tmp_hit", "FLOAT_VECTOR")}).outputs[0]

    # Values the shaders read from each plant.
    big = net.noise(net.vec("ADD", flat, net.join(31.7, 8.9, g["Clump Shift"])), 0.16, 2.0)
    points = net.store(points, "plant_tint", net.random(0.0, 1.0, 13))
    points = net.store(points, "plant_patch", net.lerp(clump, big, 0.6))
    dry_noise = net.noise(net.vec("ADD", flat, net.join(3.3, 44.1, g["Clump Shift"])), net.div(0.8, g["Clump Size"]), 2.0)
    dry = net.mul(net.math("MAXIMUM", net.sub(dry_noise, 0.52), 0.0), net.add(0.5, net.mul(2.5, g["Dryness"])))
    points = net.store(points, "plant_dry", net.math("ADD", dry, net.mul(0.12, net.sub(1.0, zone)), clamp=True))

    points = net.store(points, "tmp_matrix", _matrix(net, g, flat, zone, clump, sway, wind), "FLOAT4X4")
    variants = net.node("GeometryNodeCollectionInfo", {"Collection": g["Variants"], "Separate Children": True, "Reset Children": True}).outputs[0]
    placed = net.node("GeometryNodeInstanceOnPoints", {"Points": points, "Instance": variants, "Pick Instance": True, "Instance Index": net.random_index(14)}).outputs[0]
    placed = net.node("GeometryNodeSetInstanceTransform", {"Instances": placed, "Transform": net.named("tmp_matrix", "FLOAT4X4")}).outputs[0]
    clean = net.node("GeometryNodeRemoveAttribute", {"Geometry": placed, "Pattern Mode": "Wildcard", "Name": "tmp_*"}).outputs[0]
    net.plug(clean, out.inputs[0])
    return tree


def _zones(net: Net, points, g, flat):
    """Store ``tmp_zone`` on the points: 1 in open grass, falling to 0 inside zones and on paths.

    Every zone is a capsule: a segment from the vertex to ``end`` (a circle when both coincide)
    with ``shape`` = (radius, falloff, strength). A repeat zone takes the minimum over all of them.
    """
    table = net.node("GeometryNodeObjectInfo", {"Object": g["Zones"]}, transform_space="RELATIVE").outputs["Geometry"]
    count = net.node("GeometryNodeAttributeDomainSize", {0: table}, component="MESH").outputs["Point Count"]
    points = net.store(points, "tmp_zone", 1.0)
    start = net.node("GeometryNodeRepeatInput")
    stop = net.node("GeometryNodeRepeatOutput")
    start.pair_with_output(stop)
    net.plug(count, start.inputs["Iterations"])
    net.plug(points, start.inputs["Geometry"])
    index = start.outputs["Iteration"]

    def sample(value):
        n = net.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
        net.plug(table, n.inputs["Geometry"])
        net.plug(value, n.inputs["Value"])
        net.plug(index, n.inputs["Index"])
        return n.outputs[0]

    a = net.vec("MULTIPLY", sample(net.node("GeometryNodeInputPosition").outputs[0]), (1, 1, 0))
    b = sample(net.named("end", "FLOAT_VECTOR"))
    radius, falloff, strength = net.split(sample(net.named("shape", "FLOAT_VECTOR")))[:3]
    ab, ap = net.vec("SUBTRACT", b, a), net.vec("SUBTRACT", flat, a)
    t = net.math("DIVIDE", net.dot(ap, ab), net.math("MAXIMUM", net.dot(ab, ab), 1e-9), clamp=True)
    distance = net.length(net.vec("SUBTRACT", ap, net.vec("SCALE", ab, t)))
    ragged = net.mul(net.sub(net.noise(flat, 1.1, 4.0, 0.65), 0.5), net.add(net.mul(falloff, 1.6), net.mul(radius, 0.8)))
    distance = net.add(net.sub(distance, g["Footprint"]), ragged)
    open_ground = net.smooth(distance, radius, net.add(radius, net.math("MAXIMUM", falloff, 1e-3)))
    value = net.sub(1.0, net.mul(strength, net.sub(1.0, open_ground)))
    body = net.store(start.outputs["Geometry"], "tmp_zone", net.math("MINIMUM", net.named("tmp_zone"), value))
    net.plug(body, stop.inputs["Geometry"])
    return stop.outputs["Geometry"]


def _matrix(net: Net, g, flat, zone, clump, sway: float, wind):
    """Placement of each plant as a shear, so roots follow the slope while blades still grow upward."""
    n = net.split(net.named("tmp_normal", "FLOAT_VECTOR"))
    nz = net.math("MAXIMUM", net.math("ABSOLUTE", n[2]), 0.2)
    slope_x, slope_y = net.div(net.mul(n[0], -1.0), nz), net.div(net.mul(n[1], -1.0), nz)
    align = g["Normal Align"]

    heading = net.random(0.0, 6.28318, 15)
    amount = net.mul(net.random(0.0, 1.0, 16), g["Lean Random"])
    lean = net.split(g["Lean"])
    lean_x = net.add(lean[0], net.mul(net.math("COSINE", heading), amount))
    lean_y = net.add(lean[1], net.mul(net.math("SINE", heading), amount))
    # Neighboring mowing stripes lean in opposite directions along the mower's heading.
    mow = net.split(g["Stripe Heading"])
    across = net.sub(net.mul(net.split(flat)[0], mow[1]), net.mul(net.split(flat)[1], mow[0]))
    wave = net.math("PINGPONG", net.div(across, net.math("MAXIMUM", g["Stripe Width"], 1e-3)), 1.0)
    sign = net.math("MAXIMUM", net.math("MINIMUM", net.mul(net.sub(wave, 0.5), 14.0), 1.0), -1.0)
    push = net.mul(net.mul(sign, g["Stripe Lean"]), net.math("GREATER_THAN", g["Stripe Width"], 0.01))
    lean_x, lean_y = net.add(lean_x, net.mul(push, mow[0])), net.add(lean_y, net.mul(push, mow[1]))
    if sway > 0:
        time = net.node("GeometryNodeInputSceneTime").outputs["Seconds"]
        drift = net.join(net.mul(time, -2.2 * wind[0]), net.mul(time, -2.2 * wind[1]), net.mul(time, 0.25))
        gust = net.sub(net.noise(net.vec("ADD", flat, drift), 0.35, 1.0), 0.38)
        flutter = net.math("SINE", net.add(net.mul(time, 9.0), net.mul(heading, 3.0)))
        move = net.mul(sway, net.add(net.mul(gust, 1.6), net.mul(flutter, 0.06)))
        lean_x, lean_y = net.add(lean_x, net.mul(move, wind[0])), net.add(lean_y, net.mul(move, wind[1]))
    lean_x = net.add(lean_x, net.mul(align, n[0]))
    lean_y = net.add(lean_y, net.mul(align, n[1]))

    ground = net.node("FunctionNodeCombineMatrix")
    at = net.split(net.named("tmp_hit", "FLOAT_VECTOR"))
    for index, value in ((2, slope_x), (6, slope_y), (8, lean_x), (9, lean_y), (12, at[0]), (13, at[1]), (14, at[2])):
        net.plug(value, ground.inputs[index])

    wide = net.random(g["Width Min"], g["Width Max"], 17)
    mirror = net.sub(net.mul(net.math("GREATER_THAN", net.random(0.0, 1.0, 18), 0.5), 2.0), 1.0)
    patches = net.mul(g["Height Patches"], net.smooth(clump, NOISE_MEAN - 1.8 * NOISE_SPREAD, NOISE_MEAN + 1.8 * NOISE_SPREAD, -1.0, 1.0))
    tall = net.mul(net.mul(net.random(g["Height Min"], g["Height Max"], 19), net.add(1.0, patches)), net.lerp(0.35, 1.0, zone))
    turn = net.node("FunctionNodeAxisAngleToRotation", {0: (0, 0, 1), 1: net.random(0.0, 6.28318, 20)}).outputs[0]
    spin = net.node("FunctionNodeCombineTransform", {"Rotation": turn, "Scale": net.join(net.mul(wide, mirror), wide, tall)}).outputs[0]
    return net.node("FunctionNodeMatrixMultiply", {0: ground.outputs[0], 1: spin}).outputs[0]


def grass_tree(name: str, group, layers: list[dict]):
    """Main tree: one scatter node per layer, joined. Each layer is a dict of socket values."""
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    net = Net(tree)
    source = net.node("NodeGroupInput")
    joined = net.node("GeometryNodeJoinGeometry")
    for i, layer in enumerate(layers):
        n = tree.nodes.new("GeometryNodeGroup")
        n.node_tree = group
        n.label = n.name = layer["name"]
        n.location = (200, -i * 220)
        for key, value in layer["sockets"].items():
            n.inputs[key].default_value = value
        net.plug(source.outputs[0], n.inputs["Carrier"])
        net.plug(n.outputs[0], joined.inputs[0])
    out = net.node("NodeGroupOutput")
    net.plug(joined.outputs[0], out.inputs[0])
    source.location, joined.location, out.location = (-200, 0), (600, 0), (800, 0)
    return tree
