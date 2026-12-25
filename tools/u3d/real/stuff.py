"""Materials for real people, made of shader nodes. Sizes in cm; UNIT = scene units per cm (set it before making materials)."""
import bpy
import numpy as np
UNIT = 1.0


def lin(c):
    """#rrggbb or sRGB 0..255 -> linear"""
    if isinstance(c, str):
        c = [int(c.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    c = np.asarray(c, float) / 255
    return tuple(np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4))


class Net:
    """short words for shader nodes: numbers or sockets go in, sockets come out"""

    def __init__(s, name):
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()
        s.out = s.t.nodes.new("ShaderNodeOutputMaterial")

    def node(s, kind, inputs=None, **attr):
        n = s.t.nodes.new(kind if kind.startswith("ShaderNode") else "ShaderNode" + kind)
        for k, v in attr.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            s.put(n.inputs[k], v)
        return n

    def put(s, sock, v):
        if hasattr(v, "is_output") or isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            s.t.links.new(v.outputs[0], sock)
        else:
            if hasattr(sock.default_value, "__len__"):
                v = (v,) * len(sock.default_value) if not hasattr(v, "__len__") else v
                v = tuple(v) + (1.0,) * (len(sock.default_value) - len(v))
            sock.default_value = v

    def math(s, op, a, b=None, c=None, clamp=False):
        n = s.node("Math", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                s.put(n.inputs[i], v)
        return n.outputs[0]

    def add(s, a, b): return s.math("ADD", a, b)
    def sub(s, a, b): return s.math("SUBTRACT", a, b)
    def mul(s, a, b): return s.math("MULTIPLY", a, b)

    def sum(s, *v):
        r = v[0]
        for x in v[1:]:
            r = s.add(r, x)
        return r

    def attr(s, name):
        n = s.node("Attribute", attribute_name=name)
        return n.outputs["Vector"]

    def split(s, v):
        n = s.node("SeparateXYZ", {0: v})
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def join(s, a, b, c):
        return s.node("CombineXYZ", {0: a, 1: b, 2: c}).outputs[0]

    def scale(s, v, k):
        n = s.node("VectorMath", operation="SCALE" if not isinstance(k, (tuple, list)) else "MULTIPLY")
        s.put(n.inputs[0], v)
        s.put(n.inputs["Scale"] if not isinstance(k, (tuple, list)) else n.inputs[1], k)
        return n.outputs[0]

    def noise(s, v, size, detail=2, rough=.5, dist=0.0):
        """about 0..1, middle .5; size in cm"""
        return s.node("TexNoise", {"Vector": v, "Scale": 1.0 / size, "Detail": detail, "Roughness": rough, "Distortion": dist}).outputs[0]

    def cells(s, v, size, feature="F1", rand=1.0, smooth=.0, out="Distance"):
        n = s.node("TexVoronoi", feature=feature)
        s.put(n.inputs["Vector"], v)
        s.put(n.inputs["Scale"], 1.0 / size)
        s.put(n.inputs["Randomness"], rand)
        if feature == "SMOOTH_F1":
            s.put(n.inputs["Smoothness"], smooth)
        return n.outputs[out]

    def ramp(s, x, a, b, y0=0.0, y1=1.0, soft=True):
        n = s.node("MapRange", interpolation_type="SMOOTHSTEP" if soft else "LINEAR")
        for i, v in enumerate((x, a, b, y0, y1)):
            s.put(n.inputs[i], v)
        return n.outputs[0]

    def mix(s, f, a, b, mode="MIX"):
        n = s.node("Mix", data_type="RGBA", blend_type=mode)
        s.put(n.inputs[0], f)
        s.put(n.inputs[6], a)
        s.put(n.inputs[7], b)
        return n.outputs[2]

    def color(s, stops, x):
        n = s.node("ValToRGB")
        e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(.5)
        for i, (p, c) in enumerate(stops):
            e[i].position, e[i].color = p, tuple(c) + (1,)
        s.put(n.inputs[0], x)
        return n.outputs[0]

    def bump(s, h, k=1.0, normal=None):
        """h in cm"""
        n = s.node("Bump", {"Height": h, "Strength": k, "Distance": UNIT})
        if normal is not None:
            s.put(n.inputs["Normal"], normal)
        return n.outputs[0]

    def done(s, shader):
        s.t.links.new(shader if isinstance(shader, bpy.types.NodeSocket) else shader.outputs[0], s.out.inputs[0])
        return s.m


MELANIN, BLOOD = (.62, 1.0, 1.32), (.10, 1.0, .72)              # how brown and red take away red, green and blue light


def skin(tone, blood=.5, brown=.5, shave=.0, freckles=.0, oil=.5, hair_tone=(.05, .035, .025), depth=1.0, pores=2.0, name="skin", lip=None, sweat=0.0, veins=.0, under=.32):
    """tone: the plain skin colour (light reflected, sRGB or linear). blood, brown: strength of redness and of tan differences; shave: dark shadow of the shaved beard; under: how much the skin below the hair takes the colour of the hair"""
    n = Net(name)
    P = n.attr("rest")
    red, dark, lipm = n.split(n.attr("z1"))
    beard, pore, oily = n.split(n.attr("z2"))
    tan, scalp, brow = n.split(n.attr("z3"))
    crease, palm, nail = n.split(n.attr("z4"))
    a, b, c, d = n.noise(P, 3.2, 3, .55), n.noise(P, 1.05, 4, .6), n.noise(P, .32, 3, .6), n.noise(P, .09, 2, .6)
    mott = n.sum(n.mul(n.sub(a, .5), 1.1), n.mul(n.sub(b, .5), 1.5), n.mul(n.sub(c, .5), 1.0), n.mul(n.sub(d, .5), .5))
    # small blood vessels: thin lines where the skin is red
    v = n.math("ABSOLUTE", n.sub(n.noise(P, .55, 3, .55, .8), .5))
    ves = n.mul(n.ramp(v, 0, .028, 1, 0), n.ramp(red, .25, .8))
    H = n.sum(n.mul(red, .62 * blood), n.mul(mott, .50 * blood), n.mul(ves, .16 * blood), n.mul(crease, .38), n.mul(dark, .12 * blood))
    spots = n.cells(P, .62, out="Color")
    sr = n.split(spots)[0]
    fr = n.mul(n.ramp(n.cells(P, .62), .16, .02), n.ramp(sr, .62, .66))
    fr = n.add(fr, n.mul(n.mul(n.ramp(n.cells(P, 2.9), .055, .035), n.ramp(n.split(n.cells(P, 2.9, out="Color"))[1], .60, .62)), 1.6))         # a few moles
    M = n.sum(n.mul(tan, .42 * brown), n.mul(dark, .40 * brown), n.mul(n.sub(b, .5), .28 * brown), n.mul(n.sub(c, .5), .22 * brown), n.mul(fr, .30 * freckles + .12), n.mul(crease, .22))
    tone = lin(tone) if isinstance(tone, str) else tone
    ch = [n.mul(tone[i], n.math("EXPONENT", n.sub(0.0, n.add(n.mul(M, MELANIN[i]), n.mul(H, BLOOD[i]))))) for i in range(3)]
    col = n.join(*ch)
    lum = .3 * tone[0] + .6 * tone[1] + .1 * tone[2]                                                     # palms and nails are light on every skin
    q = float(np.clip((.42 - lum) / .34, 0, 1))
    pal = tuple(t * (1 - .62 * q) + g * .62 * q for t, g in zip((tone[0] * 1.02, tone[1] * .94, tone[2] * .92), (.50, .30, .21)))
    k = n.math("EXPONENT", n.mul(H, -.8))
    col = n.mix(n.mul(palm, .9), col, n.node("VectorMath", {0: pal, 1: n.join(1.0, k, k)}, operation="MULTIPLY").outputs[0])
    col = n.mix(n.mul(nail, .85), col, tuple(t * (1 - .5 * q) * .97 + g * .5 * q for t, g in zip((tone[0] * 1.06, tone[1] * .97, tone[2] * .93), (.45, .27, .20))))
    lip = lip or tuple(t * float(np.exp(-(.22 * m + .40 * h))) * k for t, m, h, k in zip(tone, MELANIN, BLOOD, (.92, 1.0, 1.02)))
    lc = n.mix(n.ramp(n.noise(P, .16, 2), .3, .75), tuple(x * .80 for x in lip), tuple(x * 1.12 for x in lip))
    lc = n.mix(n.mul(crease, .8), lc, tuple(x * .55 for x in lip))
    col = n.mix(n.mul(lipm, .92), col, lc)
    # shaved hair stands in the skin as grey-blue dots, blurred by the skin over it
    dot = n.ramp(n.cells(P, .115), .05, .032)
    far = n.mul(beard, n.add(.62, n.mul(n.sub(b, .5), .8)))
    shade = n.mix(1.0, col, tuple(.55 * h + .45 * t * k for h, t, k in zip(hair_tone, tone, (.62, .74, .86))), "MIX")
    col = n.mix(n.math("MULTIPLY", far, .55 * shave, clamp=True), col, shade)
    col = n.mix(n.mul(n.mul(dot, beard), .75 * min(1, shave * 1.6)), col, hair_tone)
    col = n.mix(n.mul(scalp, under), col, tuple(.4 * h + (.3 if under < .7 else .12) * t for h, t in zip(hair_tone, tone)))
    # relief: cells of the skin, pores, fine lines
    warp = n.node("VectorMath", {0: P, 1: n.scale(n.node("TexNoise", {"Vector": P, "Scale": 3.0, "Detail": 2}).outputs[1], .05)}, operation="ADD").outputs[0]
    cell = n.cells(warp, .085, "DISTANCE_TO_EDGE")
    cell2 = n.cells(warp, .19, "DISTANCE_TO_EDGE")
    pit = n.ramp(n.cells(warp, .135), .26, .04)
    pr = n.split(n.cells(warp, .135, out="Color"))[0]
    pit = n.mul(pit, n.ramp(pr, .15, .8))
    h = n.sum(n.mul(n.math("MINIMUM", cell, .22), .012 * pores), n.mul(n.math("MINIMUM", cell2, .16), .013 * pores), n.mul(pit, n.mul(n.add(n.mul(pore, .0062), .0009), -pores)), n.mul(d, .0030 * pores), n.mul(c, .0110 * pores), n.mul(n.noise(P, .17, 2), .0075 * pores))
    h = n.mul(h, n.mul(n.sub(1.0, n.mul(lipm, .72)), n.sub(1.0, n.mul(nail, .85))))
    col = n.mix(n.mul(n.mul(pit, pore), .22), col, n.mix(1.0, col, (.72, .55, .5), "MULTIPLY"))
    nor = n.bump(h, 1.0)
    rough = n.sum(.50 + .06 * q, n.mul(oily, -.12 * oil * 2), n.mul(n.sub(c, .5), .16), n.mul(lipm, -.06), n.mul(nail, -.20))
    r = .62 * depth
    p = n.node("BsdfPrincipled", {"Base Color": col, "Roughness": rough, "IOR": 1.42, "Subsurface Weight": 1.0, "Subsurface Radius": (.36 * r * UNIT, .135 * r * UNIT, .07 * r * UNIT), "Subsurface Scale": 1.0, "Normal": nor,
                                  "Coat Weight": n.sum(n.mul(oily, .22 * oil * 2), n.mul(lipm, .16), n.mul(nail, .35)), "Coat Roughness": .27 + .05 * q - .12 * sweat, "Coat IOR": 1.38, "Specular IOR Level": .46 - .10 * q, "Coat Normal": nor})      # on dark skin the same gloss is seen much more
    p.subsurface_method = "RANDOM_WALK_SKIN"
    n.put(p.inputs["Subsurface IOR"], 1.4)
    n.put(p.inputs["Subsurface Anisotropy"], .8)
    return n.done(p)


IRIS = dict(brown=("#3d2314", "#6a4022", "#120a06"), dark=("#24150d", "#3f2615", "#0c0704"), hazel=("#54472a", "#7d5a2c", "#1c1a12"), blue=("#5a7488", "#8f9a92", "#1c2833"), grey=("#66716f", "#8d8c7c", "#23292b"), green=("#5a6647", "#86733f", "#20261b"), steel=("#46575f", "#6f7263", "#12181c"))


def eye_white(name="eye white", red=.4, yellow=.2):
    n = Net(name)
    P = n.attr("rest")
    ax, side, up = n.split(n.attr("eye"))                       # 1 at the iris rim .. 0 at the back; inner corner; height
    v = n.math("ABSOLUTE", n.sub(n.noise(P, .30, 4, .55, 1.4), .5))
    v2 = n.math("ABSOLUTE", n.sub(n.noise(n.scale(P, (1, 1, 1.7)), .16, 3, .55, 1.0), .5))
    ves = n.add(n.mul(n.ramp(v, 0, .02, 1, 0), .8), n.mul(n.ramp(v2, 0, .02, 1, 0), .45))
    far = n.ramp(ax, .92, .55)
    base = (.47 - .03 * yellow, .42 - .05 * yellow, .375 - .11 * yellow)
    col = n.mix(n.mul(far, .45 * red + .1), base, (.55, .27, .21))
    col = n.mix(n.mul(n.mul(ves, n.add(.25, n.mul(far, .75))), .75 * red), col, (.45, .085, .06))
    col = n.mix(n.ramp(ax, .955, 1.0), col, (.20, .17, .15))    # soft dark edge of the iris
    h = n.mul(n.noise(P, .25, 3), .006)
    p = n.node("BsdfPrincipled", {"Base Color": col, "Roughness": .34, "IOR": 1.36, "Subsurface Weight": .6, "Subsurface Radius": (.10 * UNIT, .05 * UNIT, .04 * UNIT), "Subsurface Scale": 1.0, "Coat Weight": 1.0, "Coat Roughness": .035, "Coat IOR": 1.34, "Normal": n.bump(h, .6)})
    return n.done(p)


def eye_iris(color="brown", name="iris"):
    n = Net(name)
    mid, inner, rim = [lin(c) for c in IRIS[color]] if isinstance(color, str) else color
    x, y, r = n.split(n.attr("eye"))                            # direction on the disc and distance from the pupil 0..1
    q = n.join(n.mul(x, 2.2), n.mul(y, 2.2), n.mul(r, .22))
    f = n.noise(q, .16, 5, .62, .25)
    f2 = n.noise(q, .5, 3, .6)
    c = n.mix(n.ramp(r, .05, .48), inner, mid)
    c = n.mix(n.ramp(f, .32, .70), n.mix(1.0, c, (.34, .32, .30), "MULTIPLY"), n.mix(1.0, c, (1.75, 1.7, 1.6), "MULTIPLY"))
    c = n.mix(n.mul(n.ramp(f2, .42, .62), .35), c, inner)
    c = n.mix(n.ramp(r, .76, 1.0), c, rim)
    c = n.mix(n.ramp(r, .07, .0), c, (.004, .003, .003))
    h = n.sum(n.mul(f, .035), n.mul(n.ramp(r, .28, .44), -.012))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .62, "Specular IOR Level": .25, "Normal": n.bump(h, .8)})
    return n.done(p)


def eye_pupil():
    n = Net("pupil")
    return n.done(n.node("BsdfDiffuse", {"Color": (.0015, .0012, .0012)}))


def eye_cornea():
    """clear: only reflections are seen; light passes straight through"""
    n = Net("cornea")
    g = n.node("BsdfGlossy", {"Color": (1, 1, 1), "Roughness": .012})
    fr = n.node("Fresnel", {"IOR": 1.376}).outputs[0]
    lp = n.node("LightPath")
    f = n.mul(fr, n.sub(1.0, lp.outputs["Is Shadow Ray"]))
    x = n.node("MixShader", {0: f, 1: n.node("BsdfTransparent").outputs[0], 2: g.outputs[0]})
    return n.done(x)


def wet(color=(.62, .33, .28), name="wet", rough=.08):
    n = Net(name)
    P = n.attr("rest")
    p = n.node("BsdfPrincipled", {"Base Color": color, "Roughness": .35, "Subsurface Weight": .7, "Subsurface Radius": (.12 * UNIT, .05 * UNIT, .04 * UNIT), "Subsurface Scale": 1.0, "Coat Weight": 1.0, "Coat Roughness": rough, "Coat IOR": 1.34})
    return n.done(p)


def hair(melanin=.8, red=.3, gray=.0, rough=.30, radial=.36, coat=.05, name="hair", tint=(1, 1, 1), vary=.12):
    """melanin 0 white .. 1 black, red 0..1; gray: share of white hairs"""
    n = Net(name)
    i = n.node("HairInfo")
    r = i.outputs["Random"]
    m = n.add(melanin, n.mul(n.sub(r, .5), vary * 2))
    if gray:
        m = n.mul(m, n.ramp(n.math("FRACT", n.mul(r, 7.31)), gray - .02, gray + .02))
    m = n.sub(m, n.mul(i.outputs["Intercept"], .10))
    p = n.node("BsdfHairPrincipled", {"Melanin": m, "Melanin Redness": red, "Tint": tint, "Roughness": rough, "Radial Roughness": radial, "Coat": coat, "IOR": 1.55, "Random Color": .05, "Random Roughness": .25}, model="CHIANG", parametrization="MELANIN")
    return n.done(p)
