"""How much light green leaves send back and let through, in red, green and blue.

The numbers are rounded estimates for broad bands, guided by the spectra of healthy leaves in D. M. Gates,
H. J. Keegan, J. C. Schleter and V. R. Weidner, "Spectral Properties of Plants", Applied Optics 4 (1), 11-20, 1965.
They are not measurements of any particular species. Each pair is the share of the incoming light that is reflected
and the share that passes through.
"""

from .ground.terrain_nodes import Graph

LEAF = ((0.055, 0.120, 0.045), (0.030, 0.080, 0.015))            # leaves of trees and herbs
BLADE = ((0.080, 0.160, 0.050), (0.055, 0.125, 0.020))           # blades of grass
GLOSS = 0.02                                                     # share of the light that the waxy skin mirrors, part of what is reflected
VARIATION = 0.25                                                 # how far a single leaf may depart from these numbers


def tissue(material, shares, color, usual, roughness, normal=None):
    """Shader of living green tissue, added to the nodes of ``material``. Returns its output socket.

    ``shares`` is ``LEAF`` or ``BLADE``. ``color`` is the painted color at each point and ``usual`` the one it varies
    around: where the paint is lighter or darker than usual, so is the leaf, by a quarter at most.
    """
    g = Graph(material, keep=True)
    reflected, passed = shares
    ratio = g.vector("DIVIDE", color, tuple(usual))
    ratio = g.vector("MINIMUM", g.vector("MAXIMUM", ratio, (1.0 - VARIATION,) * 3), (1.0 + VARIATION,) * 3)
    gloss = (GLOSS,) * 3
    matte = g.vector("SUBTRACT", g.vector("MULTIPLY", ratio, reflected), gloss)

    def layer(kind, tint):
        node = g.node(kind)
        g.plug(node.inputs["Color"], tint)
        if normal is not None:
            g.plug(node.inputs["Normal"], normal)
        return node

    skin = layer("ShaderNodeBsdfAnisotropic", gloss)
    g.plug(skin.inputs["Roughness"], roughness)
    # The layers are added, not mixed: their colors are shares of the incoming light already.
    result = layer("ShaderNodeBsdfDiffuse", matte).outputs[0]
    for part in (skin, layer("ShaderNodeBsdfTranslucent", passed)):
        both = g.node("ShaderNodeAddShader")
        g.plug(both.inputs[0], result)
        g.plug(both.inputs[1], part.outputs[0])
        result = both.outputs[0]
    return result
