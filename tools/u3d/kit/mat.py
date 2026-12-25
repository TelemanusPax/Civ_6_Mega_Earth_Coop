"""Materials by description: "wool #7a1f22", "steel wear=.4", "wood #5a3a22 gloss=.5". make(text) returns the Blender material.
Every pattern sticks to the model while it moves: it uses the stored attributes rest (rest position), edge and cav (sharp edges / hollows), tint (colour painted on vertices).
Kinds: see KINDS at the end. Common options: wear (0-1 bright worn edges), dirt (0-1), rough (0-1), seed, scale."""
import os
import bpy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
DEFINED = {}


def rgb(h):
    """'#a02030' or (r, g, b) 0-1 as seen on screen -> linear"""
    if isinstance(h, str):
        h = h.lstrip("#")
        h = "".join(c * 2 for c in h) if len(h) == 3 else h
        h = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in h[:3])


class Net:
    """small helper to write node trees: every call returns an output socket"""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.t.nodes.clear()
        self.out = self.t.nodes.new("ShaderNodeOutputMaterial")
        self.memo = {}

    def put(self, ty, props=None, out=0, **inp):
        n = self.t.nodes.new(ty)
        for k, v in (props or {}).items():
            setattr(n, k, v)
        for k, v in inp.items():
            s = n.inputs[int(k[1:])] if k[0] == "i" and k[1:].isdigit() else n.inputs[k.replace("_", " ")]
            self.set(s, v)
        return n.outputs[out]

    def set(self, s, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, s)
        elif hasattr(s, "default_value"):
            d = s.default_value
            if hasattr(d, "__len__"):
                v = (v,) * len(d) if np.isscalar(v) else tuple(v) + (1,) * (len(d) - len(v))
            s.default_value = v

    def attr(self, name, kind="Vector"):
        if (name, kind) not in self.memo:
            n = self.t.nodes.new("ShaderNodeAttribute")
            n.attribute_name = name
            self.memo[name, kind] = n.outputs[kind]
        return self.memo[name, kind]

    def rest(self, scale=1.0, seed=0):
        k = ("rest", scale if np.isscalar(scale) else tuple(scale), seed)
        if k not in self.memo:
            s = (scale,) * 3 if np.isscalar(scale) else scale
            self.memo[k] = self.put("ShaderNodeMapping", Vector=self.attr("rest"), Scale=s, Location=(seed * 7.13, seed * 3.7, seed * 5.1))
        return self.memo[k]

    def uv(self, scale=1.0, turn=0.0):
        k = ("uv", scale if np.isscalar(scale) else tuple(scale), turn)
        if k not in self.memo:
            u = self.put("ShaderNodeUVMap", {"uv_map": "UVMap"})
            s = (scale,) * 3 if np.isscalar(scale) else tuple(scale) + (1,)
            self.memo[k] = self.put("ShaderNodeMapping", Vector=u, Scale=s, Rotation=(0, 0, turn))
        return self.memo[k]

    def noise(self, scale=5.0, detail=3.0, rough=0.5, vec=None, dist=0.0, seed=0):
        return self.put("ShaderNodeTexNoise", Vector=vec if vec is not None else self.rest(1, seed), Scale=scale, Detail=detail, Roughness=rough, Distortion=dist)

    def wave(self, scale, vec, axis="X", dist=0.0, profile="SIN", detail=2.0):
        return self.put("ShaderNodeTexWave", {"bands_direction": axis, "wave_profile": profile}, 1, Vector=vec, Scale=scale, Distortion=dist, Detail=detail)

    def voronoi(self, scale, vec=None, feature="F1", out=0, rand=1.0):
        return self.put("ShaderNodeTexVoronoi", {"feature": feature}, out, Vector=vec if vec is not None else self.rest(), Scale=scale, Randomness=rand)

    def math(self, op, a, b=0.0, c=None, clamp=False):
        n = self.t.nodes.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        if c is not None:
            self.set(n.inputs[2], c)
        return n.outputs[0]

    def ramp(self, x, lo, hi, a=0.0, b=1.0, smooth=True):
        """x from lo..hi becomes a..b"""
        n = self.t.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        for i, v in enumerate((x, lo, hi, a, b)):
            self.set(n.inputs[i], v)
        return n.outputs[0]

    def mix(self, f, a, b, mode="MIX"):
        n = self.t.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type, n.clamp_factor = "RGBA", mode, True
        self.set(n.inputs[0], f)
        self.set(n.inputs[6], a)
        self.set(n.inputs[7], b)
        return n.outputs[2]

    def bump(self, h, strength=0.3, dist=0.02, normal=None):
        n = self.t.nodes.new("ShaderNodeBump")
        self.set(n.inputs["Height"], h)
        self.set(n.inputs["Strength"], strength)
        self.set(n.inputs["Distance"], dist)
        if normal is not None:
            self.t.links.new(normal, n.inputs["Normal"])
        return n.outputs[0]

    def finish(self, color, rough=0.5, metal=0.0, normal=None, tint=True, **kw):
        n = self.t.nodes.new("ShaderNodeBsdfPrincipled")
        if tint:                                                # painted vertex colour, stored as (tint - 1) so that "nothing painted" = 0
            t = self.put("ShaderNodeVectorMath", {"operation": "ADD"}, Vector=self.attr("tint"), i1=(1, 1, 1))
            color = self.mix(1.0, color, t, "MULTIPLY")
        for k, v in dict(Base_Color=color, Roughness=rough, Metallic=metal, **kw).items():
            self.set(n.inputs[k.replace("_", " ")], v)
        if normal is not None:
            self.t.links.new(normal, n.inputs["Normal"])
        self.t.links.new(n.outputs[0], self.out.inputs[0])
        self.shader = n
        return self.m


def shade(c, f):
    return tuple(max(0, min(1, x * f)) for x in c)


def toward(c, d, f):
    return tuple(x + (y - x) * f for x, y in zip(c, d))


def grime(n, col, dirt, seed=0, tone="#4a3a28"):
    """dirt in the hollows, in blotches and towards the ground"""
    if dirt <= 0:
        return col
    z = n.put("ShaderNodeSeparateXYZ", None, 2, Vector=n.attr("rest"))
    low = n.ramp(z, 3.2, .2, 0, 1)
    b = n.noise(1.7, 5, .65, seed=seed + 3)
    f = n.math("ADD", n.math("MULTIPLY", low, .75), n.math("MULTIPLY", n.attr("cav", "Fac"), .9))
    f = n.math("MULTIPLY", n.math("MULTIPLY", f, n.ramp(b, .3, .7, .35, 1)), dirt, clamp=True)
    return n.mix(f, col, rgb(tone))


# ---------------------------------------------------------------- cloth
def cloth(name, c, kind="wool", wear=.25, dirt=.25, rough=None, seed=0, scale=1.0, **kw):
    S = dict(broadcloth=(.93, .35, 220, .12, .35), brocade=(.55, .25, 200, .3, .15), hide=(.8, .15, 90, .2, .8), wool=(.95, .5, 170, .25, .5), felt=(.97, .45, 120, .3, .7), linen=(.85, .12, 120, .35, .3), cotton=(.85, .15, 150, .25, .3), canvas=(.88, .1, 60, .6, .25),
             silk=(.47, .35, 220, .05, .1), velvet=(.8, 1.0, 200, .1, .4), knit=(.95, .4, 34, 1.0, .6), sack=(.95, .1, 36, 1.0, .5), quilt=(.8, .2, 140, .25, .3))[kind]
    n = Net(name)
    r, sheen, dens, wb, fz = S
    r = r if rough is None else rough
    big = n.noise(.55 * scale, 4, .6, seed=seed)
    fine = n.noise(9 * scale, 4, .7, seed=seed + 1)
    col = n.mix(n.ramp(big, .3, .7), shade(c, .82), shade(c, 1.12))
    col = n.mix(n.math("MULTIPLY", n.ramp(fine, .35, .75), .22), col, shade(c, .7))
    if wear:                                                    # sun-bleached folds and rubbed edges
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .5), wear), col, toward(shade(c, 1.35), (.5, .46, .4), .25))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .45), col, shade(c, .5))
    col = grime(n, col, dirt, seed)
    u = n.uv(1.0)
    wa = n.wave(dens / 20, u, "X", .6)
    wb2 = n.wave(dens / 20, u, "Y", .6)
    weave = n.math("MULTIPLY", wa, wb2)
    h = n.math("ADD", n.math("MULTIPLY", weave, .35 * wb), n.math("MULTIPLY", n.noise(60 * scale, 3, .7, seed=seed), .5 * fz))
    nm = n.bump(h, .35, .012)
    if kind == "quilt":
        q = float(kw.get("size", .45))
        a = n.wave(1 / q / 6.283 * 3.1416, n.uv(1.0, .785), "X")
        b = n.wave(1 / q / 6.283 * 3.1416, n.uv(1.0, .785), "Y")
        nm = n.bump(n.math("POWER", n.math("MULTIPLY", a, b), .35), .9, .09, nm)
    wr = n.noise(2.2 * scale, 5, .55, dist=.6, seed=seed + 5)
    nm = n.bump(wr, .25 if kind != "silk" else .12, .1, nm)
    ro = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", fine, .5), .15), r, clamp=True)
    return n.finish(col, ro, 0, nm, Sheen_Weight=sheen * .5, Sheen_Roughness=.45, Sheen_Tint=toward(shade(c, 1.4), (.8, .8, .8), .35), Specular_IOR_Level=.25 if kind != "silk" else .55)


def leather(name, c, wear=.4, dirt=.2, rough=.5, seed=0, scale=1.0, grain=1.0, suede=0, **kw):
    n = Net(name)
    big = n.noise(1.1 * scale, 5, .6, seed=seed)
    col = n.mix(n.ramp(big, .3, .7), shade(c, .7), shade(c, 1.2))
    sc = n.noise(7 * scale, 6, .75, dist=1.2, seed=seed + 2)
    col = n.mix(n.math("MULTIPLY", n.ramp(sc, .55, .8), .35 * (wear + .3)), col, shade(c, 1.9))
    if wear:
        e = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .03, .4), n.ramp(sc, .25, .6, .3, 1))
        col = n.mix(n.math("MULTIPLY", e, wear), col, toward(shade(c, 2.2), (.35, .22, .12), .5))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .5), .6), col, shade(c, .35))
    col = grime(n, col, dirt, seed)
    g = n.voronoi(120 * scale, feature="DISTANCE_TO_EDGE")
    nm = n.bump(n.ramp(g, 0, .25), .16 * grain, .003)
    nm = n.bump(sc, .22, .05, nm)
    ro = n.math("ADD", rough - .12, n.math("MULTIPLY", big, .24), clamp=True)
    return n.finish(col, .95 if suede else ro, 0, nm, Sheen_Weight=.5 if suede else 0.02, Specular_IOR_Level=.2 if suede else .5)


# ---------------------------------------------------------------- metal
def metal(name, c, wear=.35, dirt=.15, rough=.32, seed=0, scale=1.0, hammered=0.0, tarnish=.3, dark=None, brushed=0.0, **kw):
    n = Net(name)
    sm = n.noise(3.2 * scale, 6, .7, dist=.4, seed=seed)
    fi = n.noise(24 * scale, 4, .7, seed=seed + 1)
    dk = rgb(dark) if isinstance(dark, str) else dark or shade(c, .35)
    col = n.mix(n.math("MULTIPLY", n.ramp(sm, .38, .72), tarnish), c, dk)
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), min(1, .45 + dirt)), col, shade(dk, .45))
    if wear:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .06, .5), wear), col, toward(shade(c, 1.5), (.9, .9, .9), .15))
    ro = n.math("ADD", n.math("MULTIPLY", sm, .3), n.math("ADD", rough - .17, n.math("MULTIPLY", n.math("SUBTRACT", fi, .5), .12)), clamp=True)
    nm = n.bump(fi, .06, .01)
    if hammered:
        nm = n.bump(n.voronoi(3.5 * scale, feature="SMOOTH_F1"), .5 * hammered, .06, nm)
    return n.finish(col, ro, 1.0, nm, Specular_IOR_Level=.5)


def rust(name, c="#5b3018", rough=.85, seed=0, scale=1.0, bare=.25, **kw):
    n = Net(name)
    c = rgb(c) if isinstance(c, str) else c
    a, b = n.noise(2.5 * scale, 8, .7, seed=seed), n.noise(14 * scale, 5, .8, seed=seed + 1)
    col = n.mix(n.ramp(a, .3, .7), shade(c, .45), shade(c, 1.3))
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .5, .75), .6), col, rgb("#a5673a"))
    m = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .05, .4), bare)
    col = n.mix(m, col, (.4, .38, .36))
    return n.finish(col, n.math("SUBTRACT", rough, n.math("MULTIPLY", m, .4)), m, n.bump(b, .5, .03))


# ---------------------------------------------------------------- wood, paint
def wood(name, c, rough=.45, gloss=0.0, wear=.3, dirt=.2, seed=0, scale=1.0, grain=1.0, axis="u", planks=0.0, **kw):
    """grain runs along the u direction of the uv (or x/y/z of the rest position). planks: plank width in units"""
    n = Net(name)
    ax = dict(u=None, x=(.12, 1, 1), y=(1, .12, 1), z=(1, 1, .12))[axis]
    v = n.uv((.12 * scale, 1 * scale)) if ax is None else n.rest(tuple(a * scale for a in ax), seed)
    ring_ = n.noise(6, 6, .65, vec=v, dist=1.6)
    fib = n.noise(38, 3, .6, vec=v)
    col = n.mix(n.ramp(ring_, .3, .7), shade(c, .55), shade(c, 1.25))
    col = n.mix(n.math("MULTIPLY", n.ramp(fib, .45, .7), .4 * grain), col, shade(c, .4))
    nm = n.bump(fib, .18 * grain, .012)
    if planks:
        b = n.put("ShaderNodeTexBrick", {"offset": .5, "squash": 1.0}, 1, Vector=n.uv(1.0), Scale=1.0, Mortar_Size=.012 * max(1, planks * 2), Mortar_Smooth=.4, Brick_Width=planks * 11, Row_Height=planks)
        cb = n.put("ShaderNodeTexBrick", {"offset": .5, "squash": 1.0}, 0, Vector=n.uv(1.0), Scale=1.0, Mortar_Size=0, Brick_Width=planks * 11, Row_Height=planks, Color1=shade(c, .72) + (1,), Color2=shade(c, 1.22) + (1,), Bias=0)
        col = n.mix(.45, col, cb)
        col = n.mix(n.math("MULTIPLY", b, .85), col, shade(c, .12))
        nm = n.bump(n.math("SUBTRACT", 1, b), .8, .05, nm)
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .5), .55), col, shade(c, .22))
    if wear:
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .5), wear), col, toward(shade(c, 1.9), (.55, .42, .28), .4))
    col = grime(n, col, dirt, seed)
    return n.finish(col, n.math("ADD", rough - .1, n.math("MULTIPLY", ring_, .2), clamp=True), 0, nm, Coat_Weight=gloss, Coat_Roughness=.15)


def paint(name, c, under="steel", wear=.35, dirt=.3, rough=.6, seed=0, scale=1.0, camo=None, streak=.3, size=1.0, soft=.02, planks=0.0, rivets=0, metal=0.0, **kw):
    """painted metal or wood with chips and streaks. camo: list of more colours laid over in blotches (size = blotch size in units, soft = edge softness)"""
    n = Net(name)
    col = c if not camo else None
    if camo:
        col = n.mix(0.0, c, c)
        for i, k in enumerate(camo.split(",") if isinstance(camo, str) else camo):
            m = n.noise(1 / size, 1.5, .4, seed=seed + 11 * (i + 1), dist=.4)
            col = n.mix(n.ramp(m, .53 - soft, .53 + soft), col, rgb(k))
    a = n.noise(1.3 * scale, 6, .65, seed=seed)
    col = n.mix(n.math("MULTIPLY", n.ramp(a, .35, .7), .3), col, shade(c, .6) if not camo else n.mix(.45, col, (.02, .02, .02)))
    if streak:
        s = n.noise(3.2, 5, .7, vec=n.rest((1.4, 1.4, .12), seed))
        col = n.mix(n.math("MULTIPLY", n.ramp(s, .52, .75), streak), col, rgb("#6d5a48") if under != "steel" else rgb("#7a5a42"))
    ch = n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .08, .45), n.ramp(n.noise(9 * scale, 6, .75, seed=seed + 4), .38, .56))
    ch = n.math("MULTIPLY", ch, wear, clamp=True)
    base = {"steel": rgb("#6b6660"), "wood": rgb("#7a5a3a"), "brass": rgb("#a5843c")}[under]
    col = n.mix(ch, col, base)
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .4), .6), col, (.015, .013, .011))
    col = grime(n, col, dirt, seed)
    nm = n.bump(n.math("SUBTRACT", n.noise(30 * scale, 3, .6), n.math("MULTIPLY", ch, 2)), .12, .015)
    if planks:
        b = n.put("ShaderNodeTexBrick", {"offset": .5}, 1, Vector=n.uv(1.0), Scale=1.0, Mortar_Size=.012 * max(1, planks * 2), Mortar_Smooth=.4, Brick_Width=planks * 11, Row_Height=planks)
        col = n.mix(n.math("MULTIPLY", b, .6), col, (.012, .01, .008))
        nm = n.bump(n.math("SUBTRACT", 1, b), .6, .04, nm)
    return n.finish(col, n.math("ADD", rough - .1, n.math("MULTIPLY", a, .2), clamp=True), n.math("MULTIPLY", ch, .8 if under != "wood" else 0) if not metal else metal, nm, Specular_IOR_Level=.4)


# ---------------------------------------------------------------- body
def skin(name, c="#b98463", rough=.56, seed=0, sweat=.05, paint=None, **kw):
    n = Net(name)
    c = rgb(c) if isinstance(c, str) else c
    a, b = n.noise(1.6, 4, .6, seed=seed), n.noise(16, 4, .7, seed=seed + 1)
    col = n.mix(n.ramp(a, .3, .7), shade(c, .9), toward(shade(c, 1.08), (c[0] * 1.15, c[1] * .92, c[2] * .85), .5))
    col = n.mix(n.math("MULTIPLY", n.ramp(b, .52, .78), .22), col, shade(c, .72))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .4), col, (c[0] * .5, c[1] * .3, c[2] * .25))
    po = n.voronoi(30, feature="F1")
    nm = n.bump(n.ramp(po, 0, .5), .12, .01)
    nm = n.bump(b, .12, .02, nm)
    ro = n.math("ADD", rough - .08, n.math("MULTIPLY", b, .16), clamp=True)
    return n.finish(col, n.math("SUBTRACT", ro, n.math("MULTIPLY", n.attr("oil", "Fac"), .2), clamp=True), 0, nm, Subsurface_Weight=.22, Subsurface_Radius=(1.0, .32, .16), Subsurface_Scale=.04, Specular_IOR_Level=.36, Coat_Weight=sweat * .3, Coat_Roughness=.35)


def eye(name, c="#4a2f1b", **kw):
    """for the eyeball made by the head builder: attribute er = distance from the pupil centre in eyeball radii"""
    n = Net(name)
    r = n.attr("er", "Fac")
    ir = rgb(c) if isinstance(c, str) else c
    th = n.noise(30, 3, .7, vec=n.attr("ev"))
    iris = n.mix(n.ramp(th, .35, .65), shade(ir, .5), shade(ir, 1.7))
    iris = n.mix(n.ramp(r, .40, .47), iris, shade(ir, .15))
    iris = n.mix(n.ramp(r, .185, .165), iris, (.002, .002, .002))
    ve = n.noise(7, 6, .75, vec=n.attr("ev"), dist=2)
    white = n.mix(n.ramp(ve, .55, .75, 0, .35), (.50, .45, .40), (.38, .14, .10))
    white = n.mix(n.ramp(r, .6, 1.4), white, (.40, .24, .2))
    col = n.mix(n.ramp(r, .455, .50), iris, white)
    return n.finish(col, .12, 0, None, tint=False, Specular_IOR_Level=.5, Coat_Weight=1.0, Coat_Roughness=.02, Subsurface_Weight=.08, Subsurface_Scale=.02)


def hair(name, c="#1c1410", grey=0.0, rough=.45, **kw):
    """for hair strands (Cycles hair shader) and for solid hair parts"""
    n = Net(name)
    c = rgb(c) if isinstance(c, str) else c
    rnd = n.put("ShaderNodeHairInfo", None, 4)
    a = n.math("ADD", n.math("MULTIPLY", rnd, .7), n.math("MULTIPLY", n.noise(8, 3), .3))
    col = n.mix(a, shade(c, .6), shade(c, 1.5))
    if grey:
        col = n.mix(n.ramp(rnd, 1 - grey - .12, 1 - grey + .12), col, (.42, .40, .37))
    return n.finish(col, rough, 0, n.bump(n.noise(40, 2, .6, vec=n.uv((.6, 6))), .5, .02), tint=False, Specular_IOR_Level=.55, Anisotropic=.6)


def feather(name, c="#d8d2c4", tip=None, bars=None, rough=.6, **kw):
    """uv: u along the quill 0-1, v across -1..1"""
    n = Net(name)
    c = rgb(c) if isinstance(c, str) else c
    u = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(1.0))
    v = n.put("ShaderNodeSeparateXYZ", None, 1, Vector=n.uv(1.0))
    col = n.mix(n.noise(5, 3), shade(c, .8), shade(c, 1.15))
    if bars:
        w = n.wave(1.1, n.uv((1.0, .06)), "X", 1.2)
        col = n.mix(n.ramp(w, .55, .7), col, rgb(bars))
    if tip:
        col = n.mix(n.ramp(n.math("ADD", u, n.math("MULTIPLY", n.noise(9, 2), .08)), .70, .78), col, rgb(tip))
    q = n.ramp(n.math("ABSOLUTE", v), .05, .0)
    col = n.mix(q, col, (.6, .52, .4))
    d = n.math("SUBTRACT", u, n.math("MULTIPLY", n.math("ABSOLUTE", v), .16))
    return n.finish(col, rough, 0, n.bump(n.wave(26, n.put("ShaderNodeCombineXYZ", X=d), "X"), .4, .01), Sheen_Weight=.3, Subsurface_Weight=.1, Subsurface_Scale=.05)


# ---------------------------------------------------------------- the rest
def plain(name, c, rough=.6, metal=0.0, coat=0.0, bumpy=.1, var=.15, scale=1.0, seed=0, sss=0.0, emit=0.0, alpha=1.0, **kw):
    n = Net(name)
    a = n.noise(4 * scale, 5, .65, seed=seed)
    col = n.mix(n.ramp(a, .3, .7), shade(c, 1 - var), shade(c, 1 + var))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .5), .5), col, shade(c, .35))
    k = dict(Coat_Weight=coat, Coat_Roughness=.08)
    if sss:
        k.update(Subsurface_Weight=sss, Subsurface_Scale=.06)
    if emit:
        k.update(Emission_Color=c + (1,), Emission_Strength=emit)
    if alpha < 1:
        k.update(Alpha=alpha)
    return n.finish(col, rough, metal, n.bump(n.noise(22 * scale, 4, .7, seed=seed), bumpy, .03), **k)


def glass(name, c="#c8d8d8", rough=.05, tint=.25, **kw):
    n = Net(name)
    c = rgb(c) if isinstance(c, str) else c
    a = n.put("ShaderNodeBsdfPrincipled", Base_Color=toward((1, 1, 1), c, tint), Roughness=rough, Transmission_Weight=1.0, IOR=1.2)
    n.t.links.new(a, n.out.inputs[0])
    return n.m


def picture(name, file="", rough=.8, wear=.2, dirt=.15, bumpy=.2, back=None, **kw):
    """a drawn picture on the uv (0-1), e.g. a flag or badge; alpha is respected"""
    n = Net(name)
    f = file if os.path.isabs(file) else os.path.join(os.path.dirname(HERE), "art", file)
    im = bpy.data.images.load(f, check_existing=True)
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension = im, "EXTEND"
    n.t.links.new(n.uv(1.0), t.inputs[0])
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(1.5, 5, .6), .35, .7), .25), t.outputs[0], (.03, .025, .02))
    col = grime(n, col, dirt)
    m = n.finish(col, rough, 0, n.bump(n.noise(40, 3, .7), bumpy, .012), Alpha=t.outputs[1])
    return m


def ground(name, kind="grass", seed=0, **kw):
    n = Net(name)
    P = dict(grass=("#4d4a26", "#6d6a35", "#5a4530"), dry=("#8d7748", "#a89160", "#6b5638"), sand=("#b89466", "#c9a878", "#9c7a50"), snow=("#d8dee6", "#eef2f6", "#a8b2c0"), mud=("#3f3023", "#5a4531", "#2b2019"),
             red=("#7e4327", "#9b5836", "#5d2f1c"), stone=("#6f6a62", "#8b857b", "#4c4842"), jungle=("#2f331b", "#4a4d25", "#3a2a1c"), ice=("#9fb4c2", "#dfe9ef", "#7d95a6"), beach=("#a89a80", "#c4b698", "#8a7a60"))[kind]
    a, b = n.noise(.35, 6, .65, seed=seed), n.noise(3, 7, .75, seed=seed + 1)
    col = n.mix(n.ramp(a, .35, .65), rgb(P[0]), rgb(P[1]))
    col = n.mix(n.ramp(b, .5, .72), col, rgb(P[2]))
    nm = n.bump(b, .6, .12)
    nm = n.bump(n.noise(18, 5, .8, seed=seed + 2), .4, .03, nm)
    return n.finish(col, .55 if kind in ("ice",) else .95, 0, nm, tint=False, Subsurface_Weight=.2 if kind == "snow" else 0, Subsurface_Scale=.1)


M = dict(steel=("#a9a8a4", dict(rough=.3)), iron=("#6e6b67", dict(rough=.48, tarnish=.6)), blued=("#26262a", dict(rough=.28, tarnish=.35)), gunmetal=("#3b3c3e", dict(rough=.42)), park=("#2c2e2b", dict(rough=.55, tarnish=.2)),
         brass=("#c79a45", dict(rough=.28, dark="#4a3216")), bronze=("#9a6a38", dict(rough=.36, dark="#2e2a1c", tarnish=.5)), oldbronze=("#6b5a3c", dict(rough=.5, dark="#2f4a40", tarnish=.75)), copper=("#b86b45", dict(rough=.3, dark="#3b1d12")),
         gold=("#e0ae4a", dict(rough=.22, dark="#6b4310", tarnish=.25)), silver=("#d6d3cb", dict(rough=.2, dark="#3a3733")), tin=("#8f8e8a", dict(rough=.4)), castiron=("#35332f", dict(rough=.62, tarnish=.5)), alu=("#b9bcbf", dict(rough=.34, tarnish=.12)))
W = dict(walnut=("#4a2c1a", dict(rough=.4, gloss=.25)), oak=("#8a6540", dict(rough=.6)), ash=("#a98a5e", dict(rough=.55)), birch=("#b9935c", dict(rough=.5)), ebony=("#1c1512", dict(rough=.35, gloss=.2)), mahogany=("#5a2417", dict(rough=.35, gloss=.35)),
         bamboo=("#a8925a", dict(rough=.45, grain=.6)), oldwood=("#6d6253", dict(rough=.85, wear=.5)), pine=("#b08a58", dict(rough=.65)), wood=("#6b4a2e", dict(rough=.55)), teak=("#8a5c34", dict(rough=.6)))
P = dict(bone=("#cfc3a4", dict(rough=.5, sss=.1)), horn=("#3a2c20", dict(rough=.35, var=.35)), ivory=("#dcd0b2", dict(rough=.35, sss=.1)), rubber=("#1b1a19", dict(rough=.75)), lacquer=("#7a1512", dict(rough=.25, coat=.8)), stone=("#77726a", dict(rough=.9, bumpy=.5)),
         rope=("#9c8560", dict(rough=.95, bumpy=.5, scale=3)), straw=("#b99a5c", dict(rough=.8, bumpy=.6, scale=4, var=.3)), paper=("#d9cdb0", dict(rough=.9)), wax=("#7d1a16", dict(rough=.4, sss=.2)), mudbrick=("#a07a54", dict(rough=1, bumpy=.8)),
         earth=("#5a4330", dict(rough=1, bumpy=.8, var=.3)), leaf=("#3f5424", dict(rough=.6, var=.35)), clay=("#a0593a", dict(rough=.85)), shell=("#e4ddcd", dict(rough=.25, coat=.4)), jade=("#4c7a5a", dict(rough=.2, sss=.3, coat=.4)),
         turquoise=("#3f9c98", dict(rough=.35, coat=.3)), coral=("#b03a2a", dict(rough=.4)), light=("#ffe2b0", dict(emit=3.0)), fire=("#ff8a30", dict(emit=9.0)), smoke=("#8a8a8a", dict(alpha=.3)), pearl=("#e8e2d6", dict(rough=.15, coat=.8)), plain=("#808080", {}))
C = ("broadcloth", "brocade", "hide", "wool", "felt", "linen", "cotton", "canvas", "silk", "velvet", "knit", "sack", "quilt")
KINDS = list(C) + ["leather", "suede"] + list(M) + ["rust"] + list(W) + ["paint", "skin", "eye", "hair", "feather", "glass", "picture", "ground"] + list(P)


def make(text):
    """material from its description; the same text gives the same material"""
    if text in DEFINED:
        d = DEFINED[text]
        if isinstance(d, str):
            return make(d)
        if text not in bpy.data.materials or not bpy.data.materials[text].get("kit"):
            m = d(text)
            if m.name != text:
                m.name = text
            m["kit"] = 1
        return bpy.data.materials[text]
    if text in bpy.data.materials and bpy.data.materials[text].get("kit"):
        return bpy.data.materials[text]
    w = text.split()
    kind, c, kw = w[0], None, {}
    for x in w[1:]:
        if x[0] == "#":
            c = x
        elif "=" in x:
            k, v = x.split("=", 1)
            try:
                v = float(v)
            except ValueError:
                pass
            kw[k] = v
        else:
            raise ValueError("material '%s': cannot read '%s'" % (text, x))
    old = bpy.data.materials.get(text)
    if old:
        old.name = "old"
    if kind in C:
        m = cloth(text, rgb(c or "#8a7a62"), kind, **kw)
    elif kind in ("leather", "suede"):
        m = leather(text, rgb(c or "#4a2f1c"), suede=kind == "suede", **kw)
    elif kind in M:
        d = M[kind]
        m = metal(text, rgb(c or d[0]), **{**d[1], **kw})
    elif kind in W:
        d = W[kind]
        m = wood(text, rgb(c or d[0]), **{**d[1], **kw})
    elif kind in P:
        d = P[kind]
        m = plain(text, rgb(c or d[0]), **{**d[1], **kw})
    elif kind == "paint":
        m = paint(text, rgb(c or "#5a5f4a"), **kw)
    elif kind in ("rust", "skin", "eye", "hair", "feather", "glass"):
        m = globals()[kind](text, **({"c": c} if c else {}), **kw)
    elif kind in ("picture", "ground"):
        m = globals()[kind](text, **kw)
    else:
        raise ValueError("unknown material kind '%s'; known: %s" % (kind, " ".join(KINDS)))
    if m.name != text:
        m.name = text
    m["kit"] = 1
    if old:
        old.user_remap(m)
        bpy.data.materials.remove(old)
    return m


def define(name, what):
    """own material: define('tartan', fn) with fn(name) -> material (use Net), or define('coat', 'wool #7a1f22')"""
    DEFINED[name] = what
    return name
