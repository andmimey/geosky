"""How much light green leaves send back and let through, in red, green and blue.

The numbers are rounded estimates for broad bands, guided by the spectra of healthy leaves in D. M. Gates,
H. J. Keegan, J. C. Schleter and V. R. Weidner, "Spectral Properties of Plants", Applied Optics 4 (1), 11-20, 1965.
They are not measurements of any particular species. Each pair is the share of the incoming light that is reflected
and the share that passes through.
"""

from .ground.terrain_nodes import Graph

LEAF = ((0.055, 0.120, 0.045), (0.030, 0.080, 0.015))            # leaves of trees and herbs
BLADE = ((0.080, 0.160, 0.050), (0.055, 0.125, 0.020))           # blades of grass
# A leaf that has just opened. It holds less of the green pigment than a grown one and is thinner and paler for it. These are the
# shares of LEAF worked out again with about 60 percent of its pigment (Kubelka and Munk's two streams of light, with the same
# scattering), in rounded numbers. Less blue passes than that gives, 4.5 percent in place of 7, as the yellow pigments take it too.
# They are estimates, like the others.
YOUNG = ((0.080, 0.165, 0.055), (0.110, 0.180, 0.045))
# A leaf that yellows before its time: half of its green pigment is gone and the yellow ones show. An estimate too.
WORN = ((0.150, 0.190, 0.050), (0.140, 0.165, 0.025))
GLOSS = 0.02                                                     # share of the light that the waxy skin mirrors, part of what is reflected
# Wax mirrors as all smooth skins do, after Fresnel's law: 2 percent face on, a tenth at 60 degrees from that, and far more where the
# light skims along the leaf. The skin is not smooth, so it never comes to a mirror: this is the most it sends back.
SHEEN_MOST = 0.45
VARIATION = 0.25                                                 # how far a single leaf may depart from these numbers
# A leaf that has turned and dried. It keeps its painted color in front and lets little through, least of all along the veins.
# Shares of that color, and the most that any leaf sends back or lets through in one band. These are estimates too.
DRY_FRONT, DRY_THROUGH, DRY_VEIN = 0.81, 0.20, 0.10
DRY_MOST, DRY_GLOSS = (0.46, 0.09), 0.015


def skin_share(facing: float, sheen: float = 1.0) -> float:
    """Share of the light that the waxy skin mirrors, where ``facing`` is the cosine between the line of sight and the leaf's normal.
    With ``sheen`` 0 it is the same from every side. This is Schlick's form of Fresnel's law, as the shader has it."""
    return min(GLOSS + sheen * (1.0 - GLOSS) * (1.0 - min(abs(facing), 1.0)) ** 5, max(SHEEN_MOST, GLOSS))


def tissue(material, shares, color, usual, roughness, normal=None, sheen: float = 0.0):
    """Shader of living green tissue, added to the nodes of ``material``. Returns its output socket.

    ``shares`` is ``LEAF`` or ``BLADE``, or two sockets with such colors. ``color`` is the painted color at each point and
    ``usual`` the one it varies around: where the paint is lighter or darker than usual, so is the leaf, by a quarter at most.
    ``sheen`` above 0 lets the skin mirror more where it is seen at a slant (see :func:`skin_share`), and the tissue below it gets less.
    """
    g = Graph(material, keep=True)
    reflected, passed = shares
    ratio = g.vector("DIVIDE", color, usual if hasattr(usual, "is_output") else tuple(usual))
    ratio = g.vector("MINIMUM", g.vector("MAXIMUM", ratio, (1.0 - VARIATION,) * 3), (1.0 + VARIATION,) * 3)
    gloss = (GLOSS,) * 3
    matte = g.vector("SUBTRACT", g.vector("MULTIPLY", ratio, reflected), gloss)
    if sheen > 0:
        facing = g.math("ABSOLUTE", g.vector("DOT_PRODUCT", g.geometry("Incoming"), g.geometry("Normal") if normal is None else normal, output=1))
        more = g.mul(g.math("POWER", g.invert(g.math("MINIMUM", facing, 1.0)), 5.0), sheen * (1.0 - GLOSS))
        more = g.math("MINIMUM", more, SHEEN_MOST - GLOSS)
        share = g.add(more, GLOSS)
        gloss, left = g.combine(share, share, share), g.invert(more)
        matte, passed = g.scale_color(matte, left), g.scale_color(passed, left)
    return _layers(g, matte, gloss, passed, roughness, normal)


def dried(material, front, blade, vein, roughness):
    """Shader of a leaf that has turned and dried, added to the nodes of ``material``. Returns its output socket.

    ``front`` is the painted color of the side that is seen and ``blade`` that of the leaf itself. ``vein`` is 1 on the veins
    and 0 between them.
    """
    g = Graph(material, keep=True)
    matte = g.vector("MINIMUM", g.scale_color(front, DRY_FRONT), (DRY_MOST[0],) * 3)
    passed = g.vector("MINIMUM", g.scale_color(blade, g.step(vein, 0.0, 1.0, DRY_THROUGH, DRY_VEIN)), (DRY_MOST[1],) * 3)
    return _layers(g, matte, (DRY_GLOSS,) * 3, passed, roughness, None)


def _layers(g, matte, gloss, passed, roughness, normal):
    """Light sent back by the leaf and by its skin, and light let through: three shares of what comes in."""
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
