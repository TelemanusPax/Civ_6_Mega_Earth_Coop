"""Clothes of China (Qing to 1949), Japan (Sengoku to 1945) and the Kazakh steppe. See GUIDE_east.md.
o = Outfit(Body()); kosode(o, "dyed #26324e"); hakama(o); obi(o); haori(o, mountains="#e8e4d8"); o.dress(f)
wear(o, "xiang brave") dresses a whole man. Every garment is one call and returns its Cloth, so that others can add trims.
East Asian cut: gown() makes straight panels, overlapping fronts (lap), hanging sleeves (sode), sewn seams; pleat() crisp folds.
Lengths and widths in cm, heights as names or units, angles in degrees (0 front, 90 left): as in garment.py."""
import functools, math
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
from . import mat
from . import textile_canvas as tc
from .core import *
from .drape import Cloth, clip, rims, FABRIC
from .drapery import wob
from .garment import Z, lin, thicken, hull2, weld_at
from .mat import rgb, shade, toward
from .sdf import smin, smax, grad
from .skin import neighbours, spread, step
RNG = np.random.default_rng
DOWN = np.array([0, 0, -1.0])


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ================================================================ materials of this module, by description like those of mat.py
OWN, FAB = {}, {}
WEAVE = dict(cotton=(.86, .15, .25, .017), hemp=(.88, .10, .35, .036), silk=(.42, .35, .06, .010), satin=(.30, .40, .05, .008), wool=(.95, .50, .50, .026), canvas=(.90, .08, .30, .036), felt=(.97, .45, .80, 0))   # roughness, sheen, fuzz, thread


def kind(fabric):
    """decorator: material kind m_<name>(blender name, colour, **options) and the cloth it behaves like"""
    def put(fn):
        OWN[fn.__name__[2:]], FAB[fn.__name__[2:]] = fn, fabric
        return fn
    return put


def stuff(text, base="dyed"):
    """makes mat.py know a description such as "dyed #26324e wear=.5" (kinds: OWN). A bare colour gets the kind in base"""
    if text[0] == "#":
        text = base + " " + text
    w = text.split()
    if w[0] not in OWN or text in mat.DEFINED:
        return text
    c, kw = [x for x in w[1:] if x[0] == "#"], {}
    for x in w[1:]:
        if "=" in x:
            k, v = x.split("=", 1)
            try:
                v = float(v)
            except ValueError:
                pass
            kw[k] = v
    return register(text, lambda nm: OWN[w[0]](nm, **({"c": c[0]} if c else {}), **kw))


def register(name, fn):
    """mat.define, but safe when a modifier has already left an empty material of that name"""
    def build(nm):
        old = bpy.data.materials.get(nm)
        if old:
            old.name = "old"
        m = fn(nm)
        if old:
            old.user_remap(m)
            bpy.data.materials.remove(old)
        return m
    return mat.define(name, build)


def fab(text, other="cotton"):
    k = text.split()[0]
    return FAB.get(k) or (k if k in FABRIC else other)


def picture(name, a):
    """numpy picture (rows from the bottom, columns, 1-4) -> Blender image inside the file"""
    old = bpy.data.images.get(name)
    if old:
        return old
    a = np.asarray(a, np.float32)
    a = a[..., None] if a.ndim == 2 else a
    h, w, k = a.shape
    q = np.ones((h, w, 4), np.float32)
    q[..., :max(3, k)] = np.repeat(a, 3, 2) if k == 1 else a
    im = bpy.data.images.new(name, w, h, alpha=k == 4)
    im.pixels.foreach_set(np.clip(q, 0, 1).ravel())
    im.pack()
    return im


def tex(n, im, v, raw=False, ext="REPEAT"):
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension = im, ext
    if raw:
        im.colorspace_settings.name = "Non-Color"
    n.t.links.new(v, t.inputs[0])
    return t.outputs[0], t.outputs[1]


def mul(n, a, b):
    return n.math("MULTIPLY", a, b)


def xyz(n, v):
    s = n.t.nodes.new("ShaderNodeSeparateXYZ")
    n.t.links.new(v, s.inputs[0])
    return s.outputs


def weave(name, c, kind_="cotton", pat=None, size=1.0, turn=0.0, wear=.3, dirt=.25, fade=.35, slub=.4, gap=0.0, run="v", puff=1.0, stitch=None, gold=0.0, crease=1.0, seed=0, rough=None, hand=0.0, **kw):
    """cloth with visible threads. pat=name,#c1,#c2 (see tile), size: its scale; gap: cm between quilting lines (run v upright, h across, x diamonds), puff: how thick they stand, stitch: colour of the
    thread; fade: washed out where it is rubbed; hand: rows of running stitch every so many cm (sashiko)"""
    n = mat.Net(name)
    c = rgb(c) if isinstance(c, str) else c
    ro, sheen, fuzz, th = WEAVE[kind_]
    ro = ro if rough is None else rough
    me, ht = 0.0, None
    if pat:
        t = tile(pat)
        v = n.uv((1 / (t.w * size * CM), 1 / (t.h * size * CM)), math.radians(turn))
        col = tex(n, picture("we_" + pat, t.img), v)[0]
        if t.hi.any():
            ht = tex(n, picture("wh_" + pat, t.hi), v, True)[0]
        if t.me is not None:
            me = mul(n, tex(n, picture("wm_" + pat, t.me), v, True)[0], .85)
            ro = n.math("SUBTRACT", ro, mul(n, me, ro - .34))
    else:
        col = c + (1,)
    M = lambda x, f, k: n.mix(f, x, tuple(k) if hasattr(k, "__len__") else (k,) * 3, "MULTIPLY")
    big, fine = n.noise(.55, 4, .6, seed=seed), n.noise(9, 4, .7, seed=seed + 1)
    col = M(col, n.ramp(big, .3, .7, 1, 0), .80)
    col = n.mix(mul(n, n.ramp(n.noise(1.1, 5, .65, seed=seed + 2), .42, .72), fade * .5), col, toward(c, (.42, .42, .40), .5), "SCREEN" if fade > .8 else "MIX")
    col = M(col, mul(n, n.ramp(fine, .38, .78), .30), .66)
    if wear:                                                    # rubbed and bleached edges and folds
        e = mul(n, n.ramp(n.attr("edge", "Fac"), .015, .45), n.ramp(n.noise(5, 5, .7, seed=seed + 4), .25, .6, .35, 1))
        col = n.mix(mul(n, e, wear), col, toward(shade(c, 1.5), (.50, .47, .42), .45))
    col = M(col, mul(n, n.ramp(n.attr("cav", "Fac"), .03, .55), .75), .40)
    nm = None
    if th:                                                      # threads, some thicker than others
        s = n.noise(1.0, 2, .5, vec=n.uv((.7, 26)), seed=seed) if slub else .5
        s2 = n.noise(1.0, 2, .5, vec=n.uv((26, .7)), seed=seed + 1) if slub else .5
        w = mul(n, n.wave(.314 / th, n.uv(1.0), "X", .5), n.wave(.314 / th, n.uv(1.0), "Y", .5))
        col = M(col, mul(n, n.math("SUBTRACT", 1, w), .25), .55)
        if slub:
            g = n.math("ADD", n.ramp(s, .56, .74), n.ramp(s2, .56, .74))
            col = n.mix(mul(n, g, .09 * slub), col, toward(shade(c, 1.7), (.6, .58, .52), .25))
            w = n.math("ADD", w, mul(n, g, .6 * slub))
        nm = n.bump(w, .30, th * .4)
    nm = n.bump(n.noise(75, 3, .7, seed=seed), .30 * fuzz, .014, nm)
    if ht:
        nm = n.bump(ht, .7, .03, nm)
    u = xyz(n, n.uv(1 / CM))
    if gap:                                                     # quilting: puffed channels and stitched lines
        ln = []
        for ax in dict(v=(0,), h=(1,), x=(2, 3))[run]:
            a = u[ax] if ax < 2 else n.math("ADD", u[0], mul(n, u[1], 1 if ax == 2 else -1))
            f = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("DIVIDE", a, gap)), .5))    # .5 on the line
            along = u[1] if ax == 0 else u[0]
            ln.append((f, along))
        f = ln[0][0] if len(ln) == 1 else n.math("MAXIMUM", ln[0][0], ln[1][0])
        nm = n.bump(n.math("POWER", n.math("SUBTRACT", .5, f), .45), min(1, .8 * puff), .10 * puff, nm)
        nm = n.bump(n.noise(1.0, 3, .6, vec=n.uv((3.2, 9) if run == "h" else (9, 3.2)), dist=.6, seed=seed), .35 * puff, .06, nm)
        col = M(col, mul(n, n.ramp(f, .40, .5), .55), .45)
        if stitch:
            for g, a in ln:
                d = mul(n, n.ramp(g, .5 - .10 / gap, .5 - .06 / gap), n.ramp(n.math("FRACT", n.math("DIVIDE", a, .8)), .52, .58, 1, 0))
                col = n.mix(mul(n, d, .85), col, rgb(stitch))
    if hand:                                                    # rows of running stitch
        r = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("DIVIDE", u[1], hand)), .5))
        k = n.math("FLOOR", n.math("DIVIDE", u[1], hand))
        d = mul(n, n.ramp(r, .06 / hand, .09 / hand, 1, 0), n.ramp(n.math("FRACT", n.math("ADD", n.math("DIVIDE", u[0], .9), mul(n, k, .5))), .55, .6, 1, 0))
        col = n.mix(mul(n, d, .9), col, rgb(stitch or "#d8d2c0"))
        nm = n.bump(d, .5, .02, nm)
    nm = n.bump(n.noise(2.4, 5, .55, dist=.7, seed=seed + 5), (.32 if kind_ not in ("silk", "satin") else .16) * crease, .09, nm)
    r_ = n.noise(1.3, 3, .55, dist=.9, seed=seed + 8)            # crumpled lines
    nm = n.bump(n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", r_, .5)), 0, .035), .16 * crease, .03, nm)
    col = mat.grime(n, col, dirt, seed)
    if dirt > .5:
        col = n.mix(mul(n, n.ramp(n.noise(1.5, 6, .7, seed=seed + 9), .52, .72), (dirt - .4) * .9), col, rgb("#54432f"))
    return n.finish(col, ro, me, nm, Sheen_Weight=sheen * .5, Sheen_Roughness=.45, Sheen_Tint=toward(shade(c, 1.4), (.8, .8, .78), .4), Specular_IOR_Level=.25 if kind_ not in ("silk", "satin") else .5)


@kind("cotton")
def m_dyed(name, c="#26324e", **kw):
    """plain dyed cotton, the cloth of the people"""
    return weave(name, c, "cotton", **kw)


@kind("linen")
def m_asa(name, c="#b8a886", **kw):
    """hemp or ramie, coarse threads"""
    return weave(name, c, "hemp", **kw)


@kind("silk")
def m_kinu(name, c="#3a3f55", **kw):
    """silk with a soft shine"""
    return weave(name, c, "silk", **{**dict(wear=.15, dirt=.12, slub=.3), **kw})


@kind("wool")
def m_rasha(name, c="#7a1f22", **kw):
    """imported broadcloth"""
    return weave(name, c, "wool", **{**dict(slub=.1, fade=.2), **kw})


@kind("quilt")
def m_padded(name, c="#3b4a63", **kw):
    """wadded cotton with stitched channels: gap cm, run v h x, stitch colour"""
    return weave(name, c, "cotton", **{**dict(gap=4.5, puff=1.0, crease=1.3), **kw})


@kind("brocade")
def m_kinran(name, c="#5a1f1c", pat="karakusa,#5a1f1c,#d8b45a", **kw):
    """brocade with gold thread"""
    return weave(name, c, "silk", **{**dict(pat=pat, wear=.1, dirt=.12, slub=0, fade=.1), **kw})


@kind("leather")
def m_deer(name, c="#a07a50", rough=.92, wear=.45, dirt=.4, seed=0, **kw):
    """smoked deer or sheep skin, the flesh side: blotches, creases, dark from handling"""
    n = mat.Net(name)
    c = rgb(c)
    a, b = n.noise(.7, 6, .65, seed=seed), n.noise(6, 6, .72, dist=.5, seed=seed + 1)
    col = n.mix(n.ramp(a, .3, .72), shade(c, .72), shade(c, 1.2))
    col = n.mix(mul(n, n.ramp(b, .5, .78), .35), col, shade(c, .55))
    cr = n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(3.2, 5, .6, dist=1.1, seed=seed + 2), .5)), 0, .05, 1, 0)
    col = n.mix(mul(n, cr, .28), col, shade(c, .5))
    col = n.mix(mul(n, n.ramp(n.attr("edge", "Fac"), .02, .45), wear), col, toward(shade(c, 1.5), (.6, .5, .38), .4))
    col = n.mix(mul(n, n.ramp(n.attr("cav", "Fac"), .03, .5), .55), col, shade(c, .35))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(n.noise(60, 3, .75, seed=seed), .35, .012)
    nm = n.bump(b, .35, .05, n.bump(cr, -.35, .03, nm))
    return n.finish(col, rough, 0, nm, Sheen_Weight=.35, Sheen_Roughness=.5, Specular_IOR_Level=.2)


# ================================================================ patterns: tiles that repeat
@functools.lru_cache(None)
def tile(pat):
    """picture of a pattern: "name,#colour,#colour..." -> Canvas. stripe: colour:width pairs"""
    name, *c = pat.split(",")
    c = [x if x[0] == "#" else x for x in c]
    g = lambda i, d: c[i] if len(c) > i else d
    pi = math.pi
    if name == "stripe":
        rows = [(q.split(":")[0], float(q.split(":")[1]) if ":" in q else 1) for q in c]
        w = sum(b for _, b in rows)
        k = tc.Canvas(w, 1, px=max(24, 160 / w), ground=rows[0][0])
        x = 0
        for q, b in rows:
            k.fill(tc.rect(x, -1, x + b, 2), q)
            x += b
        return k
    if name == "check":                                         # two crossing bands, the crossing darker
        a, b, w = g(0, "#d8d0bc"), g(1, "#26324e"), float(g(2, "2.4"))
        k = tc.Canvas(2 * w, px=160 / w / 2, ground=a)
        k.fill(tc.rect(0, -1, w, 2 * w + 1), tc.blend(a, b, .55)).fill(tc.rect(-1, 0, 2 * w + 1, w), tc.blend(a, b, .55))
        return k.fill(tc.rect(0, 0, w, w), b)
    if name == "kasuri":
        k = tc.Canvas(5, 6, px=60, ground=g(0, "#1f2a44"))
        for x, y in ((1.25, 1.5), (3.75, 4.5)):
            for d in (-.45, -.15, .15, .45):
                k.fill(tc.rect(x - .6, y + d - .07, x + .6, y + d + .07), g(1, "#c9cdd2"), a=.8 if abs(d) < .3 else .45)
            k.fill(tc.rect(x - .12, y - .75, x + .12, y + .75), g(1, "#c9cdd2"), a=.7)
        return k
    if name == "komon":
        k = tc.Canvas(1.2, px=140, ground=g(0, "#3a3f4c"))
        return k.dots([(.3, .3), (.9, .9)], .13, g(1, "#c8c4b4"))
    if name == "asanoha":
        s = 3.2
        h = s * math.sqrt(3)
        k = tc.Canvas(2 * s, h * 2 / 2 * 1.0, px=50, ground=g(0, "#2a3a5a"))
        for cx, cy in ((0, 0), (s, h / 2)):
            for a in range(6):
                u = lambda r, t: (cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t)))
                p, q, m = u(s, 60 * a), u(s, 60 * a + 60), u(s / math.sqrt(3), 60 * a + 30)
                for l in ([(cx, cy), p], [p, q], [(cx, cy), m], [m, p], [m, q]):
                    k.line(l, .10, g(1, "#cfd2cc"))
        return k
    if name == "seigaiha":
        r = 2.0
        k = tc.Canvas(2 * r, r, px=70, ground=g(0, "#23365a"))
        for j in range(4, -3, -1):
            for i in range(-1, 3):
                x, y = (i + (j % 2) * .5) * 2 * r, j * r / 2
                for q, m in ((1, 0), (.9, 1), (.72, 0), (.62, 1), (.44, 0), (.34, 1), (.18, 0)):
                    k.fill(tc.circle((x, y), q * r, 48), g(0, "#23365a") if m else g(1, "#c9d2d8"))
        return k
    if name == "shippo":
        k = tc.Canvas(4, px=70, ground=g(0, "#4a2a4a"))
        for x, y in ((0, 0), (2, 0), (0, 2), (2, 2), (1, 1), (3, 1), (1, 3), (3, 3)):
            k.fill(tc.ring((x, y), 1.43, 1.32, 60), g(1, "#c9b98a"), hi=.6)
        return k.dots([(1, 0), (3, 0), (0, 1), (2, 1), (1, 2), (3, 2), (0, 3), (2, 3)], .14, g(1, "#c9b98a"))
    if name == "kikko":
        s = 1.5
        k = tc.Canvas(3 * s, math.sqrt(3) * s, px=70, ground=g(0, "#4a3a2a"))
        for cx, cy in ((0, 0), (1.5 * s, math.sqrt(3) / 2 * s)):
            P = [(cx + s * math.cos(pi / 3 * a), cy + s * math.sin(pi / 3 * a)) for a in range(6)]
            k.line(P, .14, g(1, "#c9a85a"), closed=True, hi=.8)
            k.fill(tc.rosette(tc.ellipse((.34, 0), .24, .15), 6), g(1, "#c9a85a"), hi=.8) if False else k.dots([(cx, cy)], .32, g(1, "#c9a85a"), hi=.8)
        return k
    if name == "igeta":
        k = tc.Canvas(4.4, px=60, ground=g(0, "#23304e"))
        for cx, cy in ((1.1, 1.1), (3.3, 3.3)):
            for d in (-.3, .3):
                k.line([(cx + d - .1, cy - .8), (cx + d + .1, cy + .8)], .13, g(1, "#d0d0c4"))
                k.line([(cx - .8, cy + d), (cx + .8, cy + d)], .13, g(1, "#d0d0c4"))
        return k
    if name in ("karakusa", "clouds", "horn", "roundel"):       # scrolls in gold (metal=1 unless the third entry is flat)
        gold = dict(hi=.9) if g(2, "") == "flat" else dict(hi=.9, metal=1)
        k = tc.Canvas(*(dict(karakusa=(8, 8), clouds=(9, 7), horn=(10, 10), roundel=(22, 22))[name]), px=dict(karakusa=40, clouds=40, horn=36, roundel=22)[name], ground=g(0, "#5a1f1c"))
        ink = g(1, "#d8b45a")
        if name == "karakusa":
            for x, y, s in ((2, 2, 1), (6, 2, -1), (2, 6, -1), (6, 6, 1)):
                k.line(tc.spiral((x, y), 1.55, 1.5, 0 if s > 0 else 180, hand=s), .26, ink, **gold)
                for a in (30, 150, 270):
                    p = (x + 1.9 * math.cos(math.radians(a)), y + 1.9 * math.sin(math.radians(a)))
                    k.fill(tc.ellipse(p, .55, .24, a + 60 * s), ink, **gold)
                k.dots([(x, y)], .3, ink, **gold)
            k.line([(2 + 1.55, 2), (4, 3), (6 - 1.55, 2 + .3)], .22, ink, **gold).line([(2, 2 + 1.55), (3, 4), (2.3, 6 - 1.55)], .22, ink, **gold)
        if name == "clouds":
            for x, y, f in ((2.4, 2, 1), (6.9, 5.4, -1)):
                for dx, dy, r, h in ((-.9, 0, .62, 1), (0, .45, .8, -1), (.95, .05, .62, -1)):
                    k.line(tc.spiral((x + f * dx, y + dy), r, 1.3, 200 if h > 0 else -20, hand=h * f), .17, ink, **gold)
                k.line(tc.curve([(x - f * 2, y - .55), (x - f * .4, y - .75), (x + f * 1.2, y - .5), (x + f * 2.3, y - .95)], 8, False), .20, ink, **gold)
        if name == "horn":                                      # koshkar muiz, the ram's horns of the steppe
            for q in range(4):
                a = math.radians(90 * q)
                R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
                h = tc.curve([(0, 0), (0, 1.9), (.35, 3.2), (1.5, 3.9), (2.5, 3.1), (2.2, 2.1), (1.4, 2.2), (1.45, 2.8)], 10, False)
                for s in (1, -1):
                    k.line(h * (s, 1) @ R + 5, np.interp(np.linspace(0, 1, len(h)), [0, .5, 1], [.7, .55, .3]), ink, **gold)
            k.fill(tc.diamond((5, 5), 1.7), ink, **gold)
            for x, y in ((0, 0),):
                k.fill(tc.diamond((x, y), 2.6), ink, **gold).fill(tc.diamond((x, y), 1.4), g(0, "#5a1f1c"))
        if name == "roundel":
            for x, y in ((5.5, 5.5), (16.5, 16.5)):
                k.fill(tc.ring((x, y), 4.6, 4.3), ink, **gold)
                for a in range(5):
                    t = math.radians(72 * a + 90)
                    k.line(tc.spiral((x + 2.6 * math.cos(t), y + 2.6 * math.sin(t)), 1.15, 1.4, 72 * a), .24, ink, **gold)
                k.line(tc.spiral((x, y), 1.2, 1.5), .26, ink, **gold)
            for x, y in ((16.5, 5.5), (5.5, 16.5)):
                for s in (1, -1):
                    k.line(tc.spiral((x + s, y), .9, 1.3, 0 if s < 0 else 180, hand=s), .2, ink, **gold)
        return k
    if name == "key":                                           # meander, one row
        w = 4.0
        k = tc.Canvas(w, w, px=60, ground=g(0, "#1b1a1c"))
        for l in ([(0, .5), (3.4, .5), (3.4, 3.0), (1.1, 3.0), (1.1, 1.7), (2.2, 1.7)], [(2.2, 1.7), (2.2, 2.0)], [(3.4, .5), (w, .5)], [(0, 3.7), (w, 3.7)], [(0, .1), (w, .1)]):
            k.line(l, .28, g(1, "#c9a85a"), cap="square")
        return k
    if name == "tiger":                                         # stripes across, forked and tapering
        k = tc.Canvas(26, 20, px=20, ground=g(0, "#c98f2e"))
        r = RNG(4)
        k.lay(tc.noise(k.H, k.W, (5, 5), 2, 3), tc.blend(g(0, "#c98f2e"), "#e8c98a", .6))
        for i in range(8):
            y = (i + .5) * 2.5
            for x0, s in ((0, 1), (13, -1)):
                x0 = x0 + r.uniform(-1, 1)
                L = r.uniform(8, 11.5)
                x = np.linspace(0, L, 14)
                P = np.stack([x0 + s * x if s > 0 else x0 + 13 - x, y + s * .5 + .9 * np.sin(x * .55 + r.uniform(0, 6)) + r.normal(0, .06, 14)], 1)
                k.line(P, .15 + r.uniform(.9, 1.3) * np.sin(np.linspace(.35, pi, 14)) ** .8, g(1, "#1c1512"))
                j = r.integers(3, 8)
                k.line([P[j], P[j + 2] + (0, .9), P[j + 4] + (0, 1.0)], [.8, .5, .08], g(1, "#1c1512"))
        return k
    if name == "boro":                                          # old patched indigo
        r = RNG(int(g(1, "3").lstrip("#") or 3) if not g(1, "3").startswith("#") else 3)
        base = g(0, "#2a3852")
        k = tc.Canvas(48, px=12, ground=base)
        for _ in range(15):
            x, y, w, h = r.uniform(0, 48), r.uniform(0, 48), r.uniform(7, 17), r.uniform(6, 15)
            q = tc.blend(base, ("#5f7391", "#141b2c", "#7d7466", "#3f5474", "#4a4238")[r.integers(5)], r.uniform(.35, .85))
            k.fill(tc.rect(x, y, x + w, y + h), q, hi=.8)
            if r.random() < .4:
                for d in np.arange(.6, w, 1.3):
                    k.fill(tc.rect(x + d, y, x + d + .4, y + h), tc.shade(q, 1.35), a=.7)
            E = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            for a, b in zip(E, E[1:] + E[:1]):
                a, b = np.array(a), np.array(b)
                m = max(2, int(np.linalg.norm(b - a) / 1.0))
                for t in range(m):
                    p = a + (b - a) * (t + .2) / m
                    k.line([p, p + (b - a) / m * .5], .16, "#c8c8bc")
        return k
    raise ValueError("no pattern '%s'" % name)


# ================================================================ drawings: characters and crests
HAN = {**tc.HAN,
       "和": ["40,94 14,86|5 3", "6,68 48,68|5 5", "27,88 27,4|6 5", "26,66 16,42 5,28|5 4 2", "30,60 46,42|3 5", "58,72 58,18|5 5", "58,72 92,72 92,18|5 6 5", "58,22 92,22|5 5"],
       "湘": ["10,90 19,79|3 7", "5,64 16,54|3 7", "6,8 20,34|7 2", "28,70 60,70|5 5", "44,94 44,4|6 5", "43,68 36,44 26,28|5 4 2", "46,62 58,44|3 5", "68,88 68,8|5 5", "68,88 94,88 94,8|5 6 5", "68,62 94,62|4 4", "68,38 94,38|4 4", "68,12 94,12|4 4"],
       "親": ["26,97 32,88|3 6", "10,84 48,84|5 5", "18,80 23,70|3 5", "42,80 36,70|5 2", "6,66 52,66|5 5", "10,48 50,48|5 5", "29,64 29,4|6 5", "28,46 18,30 6,20|5 4 2", "32,42 48,26|3 5", "60,92 60,34|5 5", "60,92 90,92 90,34|5 6 5",
              "60,73 90,73|4 4", "60,54 90,54|4 4", "60,36 90,36|4 4", "68,34 64,18 52,4|5 4 2", "82,34 82,10 97,10 98,22|5 5 5 2"],
       "義": ["34,98 40,90|3 5", "66,98 60,90|5 2", "14,86 86,86|5 5", "22,75 78,75|4 4", "10,64 90,64|5 5", "50,86 50,56|5 4", "42,56 16,48|5 2", "6,38 94,38|5 6", "30,52 30,4 20,10|6 5 2", "8,16 46,26|5 2", "58,58 64,34 78,12 94,4 95,18|6 6 6 5 2",
              "84,28 66,12 50,4|5 4 2", "74,54 84,46|3 5"],
       "神": ["22,96 30,88|3 6", "8,76 40,76 24,50 5,34|5 5 4 2", "25,56 25,4|6 5", "30,48 42,36|3 6", "50,80 50,28|5 5", "50,80 92,80 92,28|5 6 5", "50,55 92,55|4 4", "50,32 92,32|4 4", "71,97 71,2|6 5"],
       "壯": ["12,88 12,52 34,52|5 5 4", "36,96 36,2|6 5", "8,36 34,36|5 4", "22,36 18,16 6,6|5 4 2", "46,62 96,62|6 6", "71,94 71,12|6 6", "52,12 92,12|5 6"],
       "中": ["16,74 16,34|6 5", "16,74 84,74 84,34|6 7 5", "16,38 84,38|5 5", "50,98 50,0|7 6"], "十": ["8,52 92,52|7 8", "50,94 50,4|7 7"],
       "左": ["8,76 92,76|6 7", "46,97 36,52 10,12|6 6 2", "36,44 84,44|5 6", "60,44 60,8|6 6", "26,8 94,8|6 7"], "右": ["8,76 92,76|6 7", "46,97 34,52 8,18|6 6 2", "38,46 38,4|6 5", "38,46 84,46 84,4|6 6 5", "38,9 84,9|5 5"],
       "營": ["18,97 24,84|3 5", "38,97 32,84 14,70|5 4 2", "62,97 68,84|3 5", "82,97 76,84 58,70|5 4 2", "10,66 10,54|5 5", "10,66 90,66 86,54|5 6 4", "34,56 34,36|5 4", "34,56 66,56 66,36|5 5 4", "34,38 66,38|4 4", "24,28 24,2|5 5", "24,28 76,28 76,2|5 6 5", "24,5 76,5|5 5"],
       "軍": ["10,94 10,82|5 5", "10,94 90,94 86,82|5 6 4", "24,78 76,78|4 5", "28,66 28,34|5 4", "28,66 72,66 72,34|5 5 4", "28,50 72,50|4 4", "28,36 72,36|4 4", "8,20 92,20|6 7", "50,90 50,0|6 5"]}
tc.HAN.update({k: v for k, v in HAN.items() if k not in tc.HAN})


def drawing(name, make, kind_="cotton", wear=.35, dirt=.3, rough=None):
    """a picture on cloth, uv from 0 to 1; make() -> Canvas (alpha: what is not painted is cut away). Returns the material name"""
    def fn(nm):
        n = mat.Net(nm)
        k = make()
        im = picture("wd_" + name, k.image())
        t, al = tex(n, im, n.uv(1.0), ext="EXTEND")
        col = n.mix(n.ramp(n.noise(.8, 4, .6), .3, .7, .25, 0), t, (.55, .5, .42), "MULTIPLY")
        rub = mul(n, n.ramp(n.noise(4, 6, .75, seed=2), .55 - .25 * wear, .72), wear * .8)
        col = n.mix(rub, col, rgb("#a89c82"), "MIX")
        col = n.mix(mul(n, n.ramp(n.attr("cav", "Fac"), .03, .5), .6), col, (.05, .04, .03))
        col = mat.grime(n, col, dirt)
        r, sheen, fuzz, th = WEAVE[kind_]
        w = mul(n, n.wave(.314 / th, n.rest((1, 1, 1)), "Y", .4), n.wave(.314 / th, n.rest((1, 1, 1)), "Z", .4))
        nm_ = n.bump(n.noise(60, 3, .7), .3 * fuzz, .014, n.bump(w, .25, th * .4))
        nm_ = n.bump(n.noise(2.6, 5, .55, dist=.7), .3, .08, nm_)
        return n.finish(col, r if rough is None else rough, 0, nm_, **(dict(Alpha=al) if k.al is not None else {}))
    return register(name, fn)


def badge(char="勇", ground="#d9cfb4", ink="#17140f", ring="#1f1c1a", edge="#a8281e", size=24, small="", round_=True):
    """soldier's patch: a large character in a ring; small: characters written small down both sides"""
    def make():
        k = tc.Canvas(size, px=22, ground=ground, tile=False, alpha=True)
        k.al[:] = 0
        m = size / 2
        body_ = tc.circle((m, m), m * .985, 90) if round_ else tc.rect(m * .06, m * .06, size - m * .06, size - m * .06, m * .1)
        k.fill(body_, edge or ring)
        inner = (lambda r: tc.circle((m, m), m * r, 90)) if round_ else (lambda r: tc.rect(m - m * r, m - m * r, m + m * r, m + m * r, m * .08))
        k.fill(inner(.90), ground).fill(inner(.83), ring).fill(inner(.79), ground)
        q = 1.20 if len(char) == 1 else .74
        for i, ch in enumerate(char):
            y = m + (len(char) - 1) * m * .40 - i * m * .80
            k.fill(tc.brush(ch, m * q, (m, y), 1.05), ink)
        n = (len(small) + 1) // 2
        for i, ch in enumerate(small):
            s, j = (1, i) if i < n else (-1, i - n)
            k.fill(tc.brush(ch, m * .24, (m + s * m * .66 * (1 if round_ else 1.05), m + ((n - 1) / 2 - j) * m * .28), 1.1), ink)
        return k
    return drawing("badge %s %s %s %s %s %s %d" % (char, ground, ink, ring, edge, small, size), make)


MON = ("jumonji", "mitsudomoe", "takeda", "aoi", "kikyo", "umebachi", "hikiryo", "igeta", "mokko", "tomoe", "hanabishi", "star", "chrysanthemum")


def mon(kind_="jumonji", ink="#e4dfd0", ground=None):
    """Japanese crest as a drawing (white on the cloth); a character of HAN works too. ground: colour of the disc behind it"""
    def make():
        k = tc.Canvas(10, px=26, ground=ground or ink, tile=False, alpha=True)
        k.al[:] = 0
        if ground:
            k.fill(tc.circle((5, 5), 4.95, 80), ground)
        g = ground
        F = lambda s, c=ink: k.fill(s, c)
        at = lambda s, x=5, y=5, sc=1, t=0: tc.place(s, (x, y), sc, t)
        if kind_ in HAN:
            F(tc.brush(kind_, 8.2, (5, 5), 1.1))
        elif kind_ == "jumonji":
            F(tc.ring((5, 5), 4.8, 3.95, 80))
            F([tc.rect(4.55, 1.6, 5.45, 8.4), tc.rect(1.6, 4.55, 8.4, 5.45)])
        elif kind_ in ("mitsudomoe", "tomoe"):
            for i in range(3):
                a = math.radians(120 * i + 90)
                R = np.array([math.cos(a), math.sin(a)])
                b = 5 + 2.1 * R
                F(tc.circle(b, 1.42, 40))
                t = np.linspace(0, 1, 26)
                q = a + t * math.radians(200)
                rr = 2.9 + 1.25 * t
                F(tc.thick(np.stack([5 + rr * np.cos(q), 5 + rr * np.sin(q)], 1), 1.25 * (1 - t) ** .8 + .06))
            if kind_ == "mitsudomoe":
                F(tc.ring((5, 5), 4.9, 4.5, 80))
        elif kind_ == "takeda":
            for x, y in ((5, 7.2), (5, 2.8), (2.3, 5), (7.7, 5)):
                F(tc.diamond((x, y), 4.9, 4.0))
        elif kind_ == "aoi":
            F(tc.ring((5, 5), 4.9, 4.45, 80))
            leaf = tc.curve([(0, .15, 1), (1.0, .1), (1.75, 1.0), (1.55, 2.3), (.75, 3.2), (0, 4.0, 1), (-.75, 3.2), (-1.55, 2.3), (-1.75, 1.0), (-1.0, .1)], 8)
            for i in range(3):
                F(at(leaf, t=120 * i))
                for s in (1, -1):
                    k.fill(at(tc.thick(tc.curve([(0, .5), (s * .5, 1.5), (s * .95, 2.3)], 6, False), .12), t=120 * i), None if not g else g)
                k.fill(at(tc.thick([(0, .5), (0, 3.4)], .12), t=120 * i), None if not g else g)
        elif kind_ in ("kikyo", "umebachi"):
            for i in range(5):
                a = math.radians(72 * i + 90)
                if kind_ == "umebachi":
                    F(tc.circle((5 + 2.9 * math.cos(a), 5 + 2.9 * math.sin(a)), 1.5, 40))
                else:
                    F(at(tc.curve([(0, 0, 1), (1.45, 1.9), (1.35, 2.9), (0, 4.7, 1), (-1.35, 2.9), (-1.45, 1.9)], 8), t=72 * i))
            F(tc.circle((5, 5), .9 if kind_ == "umebachi" else .1, 30))
        elif kind_ == "hikiryo":
            F(tc.ring((5, 5), 4.9, 4.2, 80))
            F([tc.rect(1.2, 5.6, 8.8, 7.0), tc.rect(1.2, 3.0, 8.8, 4.4)])
        elif kind_ == "igeta":
            for d in (-1.35, 1.35):
                F([tc.rect(5 + d - .5, .8, 5 + d + .5, 9.2), tc.rect(.8, 5 + d - .5, 9.2, 5 + d + .5)])
        elif kind_ in ("mokko", "hanabishi"):
            for i in range(4):
                a = math.radians(90 * i + (0 if kind_ == "mokko" else 90))
                p = (5 + 2.5 * math.cos(a), 5 + (2.5 if kind_ == "mokko" else 2.0) * math.sin(a))
                F(tc.circle(p, 2.15, 40))
                k.fill(tc.circle(p, 1.65, 40), g)
                F(tc.circle(p, 1.05, 30))
            F(tc.circle((5, 5), .9, 30))
        elif kind_ == "star":
            F(tc.star(5, 4.8, c=(5, 5)))
        elif kind_ == "chrysanthemum":
            for i in range(16):
                F(at(tc.ellipse((0, 3.1), .72, 1.75), t=22.5 * i))
            F(tc.circle((5, 5), 1.2, 30))
        return k
    return drawing("mon %s %s %s" % (kind_, ink, ground), make)


# ================================================================ lines on a garment, cutting and folding along them
class Line:
    """a line on the smooth shell, from top to bottom. pts: (sideways cm, height) seen from the front (or back), or with turn=True (degrees round the trunk, height).
    line(P) = distance from it (units), below 0 on the wearer's left of a line running down"""

    def __init__(self, o, pts, turn=False, back=False):
        self.o, self.turn, self.back = o, turn, back
        self.R = 1.25
        p = np.array([(a, Z(z)) for a, z in pts], float)
        self.raw = p
        self.p = p * (math.radians(1) * self.R if turn else CM, 1)
        self.zz, self.mid = o.zz, (o._shell[0] + o._shell[1]) / 2 if hasattr(o, "_shell") else (o.g[:, 0] + o.g[:, 1]) / 2

    def flat(self, P):
        m = np.interp(P[:, 2], self.zz, self.mid)
        x = P[:, 0] - m
        if self.turn:
            a = np.arctan2(P[:, 1], x)
            c = np.interp(P[:, 2], self.p[::-1, 1], self.p[::-1, 0]) / self.R
            a = c + (a - c + np.pi) % (2 * np.pi) - np.pi
            return np.stack([a * self.R, P[:, 2]], 1), np.ones(len(P), bool)
        return P[:, 1:3], (x < 0) if self.back else (x > 0)

    def __call__(self, P):
        q, near = self.flat(P)
        A, B = self.p[:-1], self.p[1:]
        A = np.concatenate([[A[0] + (A[0] - B[0]) * 9], A[1:]]) if len(A) > 1 else A + (A - B) * 9
        B = np.concatenate([B[:-1], [B[-1] + (B[-1] - self.p[-2]) * 9]])
        d = B - A
        w = q[:, None] - A[None]
        k = np.clip((w * d).sum(2) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
        r = np.linalg.norm(w - k[..., None] * d, axis=2)
        i = r.argmin(1)
        j = np.arange(len(q))
        s = d[i, 0] * w[j, i, 1] - d[i, 1] * w[j, i, 0]
        f = r[j, i] * np.where(s > 0, 1, -1) * -1.0            # running down: the wearer's left (+y) is below 0
        far = np.where(P[:, 1] > self.p[:, 0].mean() if not self.turn else False, -3.0, 3.0)
        return np.where(near, f, far)

    def on(self, c, n=40, z0=None, z1=None, off=0.0):
        """n places on the shell of c along the line; off: cm to the wearer's left"""
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))])
        t = np.linspace(0, s[-1], 400)
        u = np.stack([np.interp(t, s, self.raw[:, 0]), np.interp(t, s, self.p[:, 1])], 1)
        if z0 is not None:
            u = u[u[:, 1] <= Z(z0) + 1e-6]
        if z1 is not None:
            u = u[u[:, 1] >= Z(z1) - 1e-6]
        u = u[np.linspace(0, len(u) - 1, n).round().astype(int)]
        if self.turn:
            return around(self.o, c, u[:, 0] + math.degrees(off * CM / self.R), u[:, 1])
        return self.o.front(c, (u[:, 0] + off) * CM, u[:, 1], self.back)


def around(o, c, a, z):
    """places on the shell of c at angles a (degrees) and heights z, seen from inside: sleeves are not in the way"""
    tree = c._tree()[0]
    a, z = np.broadcast_arrays(np.radians(np.asarray(a, float)), np.asarray(z, float))
    m = (o._shell[0] + o._shell[1]) / 2
    out = []
    for q, h in zip(a.ravel(), z.ravel()):
        p = np.array([np.interp(h, o.zz, m), 0, h])
        d = np.array([math.cos(q), math.sin(q), 0])
        r = tree.ray_cast(p, d)
        out.append(np.array(r[0]) if r[0] is not None else np.array(tree.find_nearest(p + d * 1.3)[0]))
    return np.array(out).reshape(a.shape + (3,))


def score(q, f, eps=.022):
    """puts an edge of the mesh exactly along f(base) = 0"""
    v = f(q.at["base"])
    m = np.abs(v) < eps
    if m.any() and not m.all():                                 # points close to the line slide onto it, along the edges of the mesh
        nx = np.arange(1, len(q.lv) + 1)
        nx[q.fs[1:] - 1] = q.fs[:-1]
        a, b = np.concatenate([q.lv, q.lv[nx]]), np.concatenate([q.lv[nx], q.lv])
        k = m[a] & (v[a] * v[b] < 0) & (np.abs(v[b]) >= np.abs(v[a]))
        a, b = a[k], b[k]
        t = (v[a] / (v[a] - v[b]))[:, None]
        q = q.copy()
        x, y = q.v.copy(), q.at["base"].copy()
        x[a], y[a] = q.v[a] + (q.v[b] - q.v[a]) * t, y[a] + (y[b] - y[a]) * t
        q.v, q.at = x, {**q.at, "base": y}
        v = v.copy()
        v[a] = 0
    if v.min() >= 0 or v.max() <= 0:
        return q
    return weld_at(clip(q, v) + clip(q, -v))


def together(fs):
    """one function with all the lines of fs, which must not cross"""
    def f(P):
        V = np.stack([g(P) for g in fs])
        return np.abs(V).min(0) * np.prod(np.where(V < 0, -1, 1), 0)
    return f


def pinch(q, lines, depth=.16, width=.9):
    """sewn seams: fine grooves along lines"""
    for f in lines:
        q = score(q, f)
        d = np.abs(f(q.at["base"])) / (width * CM)
        q.v = q.v - q.normals() * (np.clip(1 - d, 0, 1) ** 2 * depth * CM)[:, None]
    return q


def lapped(q, f, under=3.5, up=.45, reach=6.0, below=None, above=None):
    """cuts the cloth along f = 0 and lays the side f < 0 over the other; under: cm the lower layer goes on below it"""
    q = score(q, f)
    c0 = Cloth(q, {})
    v = f(q.at["base"])
    v = np.where(np.abs(v) < 1e-4, 0, v)
    a, b = clip(q, v), clip(q, -v)
    p = a + b
    lower = np.concatenate([np.zeros(len(a.v), bool), np.ones(len(b.v), bool)])
    B = p.at["base"]
    g = f(B)
    true = np.abs(g) < 2e-3
    if below is not None:
        true &= B[:, 2] < below
    if above is not None:                                       # open side below this height: nothing to lay over
        true &= B[:, 2] > above
    k = np.round(p.v / 1e-4).astype(np.int64)                   # joined again, except along the line itself
    k = np.concatenate([k, (lower & true)[:, None]], 1)
    _, first, back = np.unique(k, axis=0, return_index=True, return_inverse=True)
    p.v, p.lv = p.v[first], back.reshape(-1)[p.lv]
    p.w = {n: x[first] for n, x in p.w.items()}
    p.at = {n: x[first] for n, x in p.at.items()}
    B, lower, g, true = p.at["base"], lower[first], g[first], true[first]
    fade = np.ones(len(B)) if below is None else step(B[:, 2], below, below - .35)
    if above is not None:
        fade = fade * step(B[:, 2], above, above + .45)
    N = p.normals()
    s = np.abs(g) / CM
    over = ~lower & (g <= 1e-3)
    h = up * step(s, under + reach, under * .8) * over * fade
    v = p.v + N * (h * CM)[:, None]
    m = (lower | (g > 1e-3)) & (s < reach)
    if m.any():
        d = under * (1 - s[m] / reach) * fade[m]
        nb = B[m] - grad(f, B[m], 1e-3) * (d * CM)[:, None]
        P, _ = c0.at(nb, -.10 * CM)
        v[m] = P
    p.v = v
    return p


def pleat(q, folds, turn=.5):
    """crisp folds. folds: [(Line, side, width cm, (depth at the top, at the bottom), (z top, z bottom), over cm), ...]; the edge looks to side (+1 the wearer's left, -1 right) and stands
    over cm beyond its foot, the cloth slopes away behind it. The lines must not cross"""
    folds = [(*f, None)[:6] for f in folds]
    q = score(q, together([f[0] for f in folds]))
    q = score(q, together([(lambda P, f=f, s=s: f(P) + s * turn * CM) for f, s, *_ in folds]))
    B = q.at["base"]
    N = unit(spread(neighbours(q), q.normals(), 3))
    out, side_ = np.zeros(len(B)), np.zeros((len(B), 3))
    for f, side, w, d, z, over in folds:
        x = -f(B) * side / CM                                   # cm from the edge, > 0 on the open side
        on = step(B[:, 2], Z(z[0]) + .05, Z(z[0]) - .15)
        dep = np.interp(-B[:, 2], [-Z(z[0]), -Z(z[1])], d) * on
        h = np.where(x <= 1e-6, dep * np.clip(1 + x / w, 0, 1) ** .85, dep * np.clip(1 - x / turn, 0, 1))
        new = h > out
        out = np.where(new, h, out)
        m = new & (x < turn) & (x > -3)
        if m.any():
            o_ = np.minimum(dep[m] * .75, 1.5) if over is None else over * np.interp(-B[m, 2], [-Z(z[0]), -Z(z[1])], (.4, 1)) * on[m]
            side_[m] = -grad(f, B[m], 1e-3) * side * (o_ * np.where(x[m] > 0, 1 - x[m] / turn, 1 + x[m] / 3).clip(0, 1))[:, None]
    q = q.copy()
    q.v = q.v + N * (out * CM)[:, None] + side_ * CM
    return q


# ================================================================ the straight-cut gown
class Sleeve:
    """the arms of a gown: a tube round the arm, or (sode) a wide flat sleeve hanging from it"""

    def __init__(self, o, T, reach, arm, sode=None, mouth=None, flat=1.4):
        self.o, self.T, self.reach, self.sode, self.mouth, self.flat = o, T, reach, sode, mouth, flat * CM
        self.ax, self.hoof = o.arm_axis(), 0
        self.L = np.linalg.norm(self.ax[1] - self.ax[0]) + np.linalg.norm(self.ax[2] - self.ax[1])
        s, r = o.arm_r
        self.s = s
        self.r = np.array([min(y, .40 + 1.6 * x) for x, y in zip(s, r)])
        self.R = self.r + lin(s, [(0, arm[0] * .3), (.16, arm[0]), (.47, arm[1]), (max(reach, .5), arm[2])]) * CM

    def frame(self, P):
        """share along the arm, distance, how far below it, how far beside it"""
        Q = self.o.left(P)
        t, r, c, d = self.o.along(Q, self.ax)
        p = unit(DOWN - (d @ DOWN)[:, None] * d)
        q = Q - c
        return t, r, (q * p).sum(1), (q * np.cross(d, p)).sum(1), c, p, q

    def drop(self, t):
        a, b = self.sode
        return lin(t, [(.10, a * .3), (.30, a * .8), (.5, a), (self.reach, b)]) * CM

    def __call__(self, P):
        t, r, v, w, c, p, q = self.frame(P)
        r = np.where(t < 0, np.linalg.norm(q, axis=1), r)
        R = np.interp(t, self.s, self.R) + (np.clip(t - self.reach + .03, 0, .3) * self.L * .32 if self.hoof else 0)
        d = r - R
        if self.sode:
            D = np.maximum(self.drop(t), R)
            k = np.clip(v / np.maximum(D, .1), 0, 1)
            hw = R + (self.flat - R) * k * k * (3 - 2 * k)
            hang_ = smax(np.abs(w) - hw, v - D, .16)
            clear = .36 - self.T(P) - 2 * (1 - step(v, .5 * R, 1.15 * R))
            d = np.where(v < 0, d, smax(hang_, clear, .12))
            d = smax(d, (t - self.reach) * self.L, .06)
        return d

    def on(self, P):
        """0 trunk .. 1 sleeve"""
        return step(self.T(P) - self(P), -.10, .14) * step(self.frame(P)[0], .02, .14)

    def cut(self, P):
        t, r, v, *_ = self.frame(P)
        f = (t - self.reach) * self.L
        if self.hoof:                                           # longer over the back of the hand
            f = f - self.hoof * np.clip(.5 - .5 * v / np.maximum(r, 1e-3), 0, 1) ** 1.3
        if self.sode:
            f = f + .05
            if self.mouth:
                f = np.where(v < self.mouth * CM - np.interp(t, self.s, self.R), f, -1)
        return np.where(self.on(P) > .5, f, -1)

    def root(self, P):
        """places on the arm from which hanging cloth takes its movement"""
        t, r, v, w, c, p, q = self.frame(P)
        ra = np.interp(t, self.s, self.r)
        k = np.where((self.on(P) > .3) & (r > ra * 1.2), ra / np.maximum(r, 1e-6), 1)
        Q = c + q * k[:, None]
        Q[:, 1] *= np.where(P[:, 1] < 0, -1, 1)
        return Q


def put_on(o, c, sl=None, cover=True, soft=True):
    """like Outfit.wear, but hanging sleeves follow the arm above them (not the leg beside them) and skirts blend between the legs"""
    p = c.part.copy()
    B = p.at["base"]
    if soft:
        p.at["skirt"] = np.ones(len(B))
    p = o.weights(p, at=sl.root(B) if sl else B, smooth=5)
    p.at.pop("skirt", None)
    if sl and sl.sode:                                          # far below the arm: no twisting with the wrist, a long soft bend at the elbow
        t, r, v, *_ = sl.frame(B)
        k = step(v, .55, 1.3) * step(sl.on(B), .3, .7)
        bend = np.linalg.norm(sl.ax[1] - sl.ax[0]) / sl.L
        fore = step(t, bend - .04 - .10 * v, bend + .04 + .10 * v)
        for s, m in (("L", B[:, 1] > 0), ("R", B[:, 1] <= 0)):
            for b in list(p.w):
                p.w[b] = np.where(m, p.w[b] * (1 - k), p.w[b])
            for b, x in ((s + "Arm", 1 - fore), (s + "Forearm", fore)):
                p.w[b] = p.w.get(b, np.zeros(len(B))) + np.where(m, k * x, 0)
    c.part = p
    s = thicken(p, c.thick)
    face = p.copy()
    face.v = p.v + p.normals() * c.thick
    o.layer(s, c.label, c, cover, face)
    c.sleeve = sl
    return c


SEAMS = ("back", "side", "sleeve")


def gown(o, label="gown", mat="dyed #26324e", hem="knee", ease=None, flare=2.0, straight=1.0, sleeve=.93, arm=(4, 4, 4), sode=None, mouth=None, neck=(7.5, 0), lap=None, lap_kw=None, front=None, vents=(), full=(1.05, 1.06, 1.08), slack=(1.0, 1.03),
         cinch=(), gather=.10, stiff=0.0, seams=SEAMS, seam=.28, folds=(), areas=(), border=(), border_on=("hem", "cuff", "front", "neck", "lap", "vent0", "vent1", "armhole"), hoof=None, rag=0.0, holes=0, seed=0, cuts=None, pins=("neck", "cuff"), fabric=None, h=.12, frames=36, thick=None, cover=True, shoulder=1.2, armhole=3.0, box=2.5, lines=(), after=None, soft=True, seat=True, **sim):
    """a garment of straight panels: the base of all robes and jackets here.
    ease {height: cm}; straight 1 = hangs from the shoulders; flare: cm wider at the hem; sleeve: share of the arm (None: sleeveless, armhole = cm beyond the shoulder);
    arm = looseness of the sleeve at shoulder, elbow, cuff; sode = (cm, cm) a wide flat sleeve hanging that far below the arm at elbow and cuff, mouth = cm of its opening (None: all open);
    neck = (radius, depth of the V); lap: Line along which the front closes, its left side lies on top; front = [(height, half gap)] open front; vents = [(angle, height, gap)];
    seams: sewn lines (back side sleeve front), seam: share of the arm where the sleeve is sewn on; folds: see pleat(); stiff 0..1 holds the cut shape; areas = [(fn, material)] parts dyed or sewn in another cloth; border = [(material, from cm, to cm), ...] measured from the edges border_on;
    hoof = (cm, material) cuffs that cover the back of the hand; rag 0..1 torn hem and cuffs, holes: number of holes"""
    mat = stuff(mat)
    zh = Z(hem)
    T = o.trunk(ease or dict(chest=3, waist=3, hip=3), zh, flare, straight, box=box, seat=seat)
    xf, xb, yw = o._shell
    mid = lambda z: (np.interp(z, o.zz, xf) + np.interp(z, o.zz, xb)) / 2
    near = lambda P: o.b.sculpt(P) + .45 * step(P[:, 2], 10.95, 11.35)     # without the head: the chin is no shoulder
    sl = Sleeve(o, T, sleeve, arm, sode, mouth) if sleeve is not None else None

    def hull(P):
        d = T(P)
        if sl:
            d = smin(d, sl(P), .2)
        m = P[:, 2] > 9.3
        if m.any():
            d[m] = smin(d[m], near(P[m]) - shoulder * CM - .02, .12)
        return d * .72                                          # careful: the mesher leaves out blocks that seem far away
    nr, nv = neck[0] * CM, neck[1] * CM
    nc = np.array([.16, 0, 11.02])

    def f_neck(P):
        f = nr - np.linalg.norm((P - nc) * (1, 1, .55), axis=1)
        if nv > 0:
            zb = 10.85 - nv
            w = np.clip((P[:, 2] - zb) / nv, 0, 1.3) * nr * .95
            f = np.maximum(f, np.where(P[:, 0] > .12, np.minimum(w - np.abs(P[:, 1]), P[:, 2] - zb), -1))
        y = np.abs(P[:, 1])
        return np.maximum(f, np.where(y < 1.3, P[:, 2] - np.where(y < nr, 11.05, 11.42), -1))
    cut = dict(neck=f_neck, hem=(lambda P: np.where(sl.on(P) > .5, -1, zh - P[:, 2])) if sl else (lambda P: zh - P[:, 2]))
    if sl:
        cut["cuff"] = sl.cut
    else:
        cut["armhole"] = lambda P: np.where((P[:, 2] > 8.6) & (o.b.arm(P) > .05), o.armside(P) - armhole * CM, -1)
    trunk_ = (lambda P: sl.on(P) < .5) if sl else (lambda P: ~o.is_arm(P))
    slits = {}
    if front:
        slits["front"] = lambda P: np.where((P[:, 0] > mid(P[:, 2])) & trunk_(P), lin(P[:, 2], [(Z(a), g * CM) for a, g in front]) - np.abs(P[:, 1]), -1)
    for i, v in enumerate(vents):
        a, zt, gap = np.radians(v[0]), Z(v[1]), (v[2] if len(v) > 2 else 1.0) * CM

        def f_vent(P, a=a, zt=zt, gap=gap):
            x, y = P[:, 0] - mid(P[:, 2]), P[:, 1]
            side, ahead = -x * np.sin(a) + y * np.cos(a), x * np.cos(a) + y * np.sin(a)
            w = np.minimum(zt - P[:, 2], .06 + gap * np.clip((zt - P[:, 2]) / max(zt - zh, .1), 0, 1))
            return np.where((ahead > 0) & trunk_(P), w - np.abs(side), -1)
        slits["vent%d" % i] = f_vent
    cut.update(cuts or {})
    if hoof:
        sl.hoof = hoof[0] * CM
        areas = [*areas, (lambda P: np.where(sl.on(P) > .5, (sl.reach - .05 - sl.frame(P)[0]) * sl.L, 1), hoof[1])]
    if lap is not None:
        lap_ = lap
        lap = lambda P: np.where(trunk_(P), lap_(P), np.where(lap_(P) < 0, -3.0, 3.0))
        lap.on = lap_.on
    edge_ = {**cut, **slits}
    if border:
        fs_ = [edge_[n_] for n_ in border_on if n_ in edge_]

        def rim_(P):
            d = np.min([-f_(P) for f_ in fs_], 0)
            if lap is not None and "lap" in border_on:
                l_ = lap(P)
                d = np.where(l_ < 0, np.minimum(d, -l_), d)
            return d
        areas = [*areas, *((lambda P, a=a, b=b: np.maximum(a * CM - rim_(P), rim_(P) - b * CM), m_, .13) for m_, a, b in border)]
    if rag or holes:
        torn(o, cut, sl, rag, holes, seed, zh)

    def grow(P):
        z = P[:, 2]
        f = np.where(z > 8, 1 + (full[0] - 1) * step(z, 10.3, 9.3), full[0] + (full[2] - full[0]) * np.clip((8 - z) / max(8 - zh, .2), 0, 1))
        for g in cinch:
            f = f + gather * np.exp(-((z - Z(g)) / .55) ** 2)
        c = mid(z)
        A = np.stack([c + (P[:, 0] - c) * f, P[:, 1] * f, np.where(z < 10.4, 10.4 + (z - 10.4) * slack[0], z)], 1)
        if not sl:
            return A
        k = sl.on(P)[:, None]
        t, r, v, w, c, p, q = sl.frame(P)
        d1, d2 = unit(sl.ax[1] - sl.ax[0]), unit(sl.ax[2] - sl.ax[1])
        l1 = np.linalg.norm(sl.ax[1] - sl.ax[0])
        go = np.clip(t, 0, None) * sl.L
        C = c + q * (1 + (full[1] - 1) * step(t, .02, .5))[:, None] + (np.minimum(go, l1)[:, None] * d1 + np.clip(go - l1, 0, None)[:, None] * d2) * (slack[1] - 1)
        C[:, 1] *= np.where(P[:, 1] < 0, -1, 1)
        return A * (1 - k) + C * k
    band_ = dict(neck=.13, cuff=.13, armhole=.1, hem=.1, front=.1)

    def pin(P):
        x = np.full(len(P), float(stiff))
        for n in pins:
            fn = {**cut, **slits}.get(n)
            if fn is not None:
                y = np.abs(fn(P)) < band_.get(n, .1)
                if n == "cuff" and sode:                        # a wide sleeve hangs from its upper edge
                    y &= sl.frame(P)[2] < .15
                x = np.maximum(x, y * 1.0)
        for z in cinch:
            x = np.maximum(x, (np.abs(P[:, 2] - Z(z)) < .16) & trunk_(P))
        return x
    low = 0 if not (sode and sl) else 1.2
    lo, hi = (-3.2 - flare * CM, -5.4, min(zh, 6.6 - low) - .4 if sl else zh - .4), (3.4 + flare * CM, 5.4, 11.7)
    ax = dict(mid=mid, arm=sl.ax if sl else None, R=float(np.interp(9, o.zz, yw)))
    c = o.make(label, mat, fabric or fab(mat), hull, lo, hi, cut, slits, grow, pin, ax, h, frames, thick, cover, 0, wear=False, areas=[(a[0], stuff(a[1])) for a in areas], **sim)
    q = c.part
    for f, _, up in [a for a in areas if len(a) > 2]:
        q.v = q.v + q.normals() * (step(-f(q.at["base"]), -.002, .02) * up * CM)[:, None]
    ln = []
    if seams:
        big = lambda m, f: np.where(m, f, 3.0)
        t_ = lambda P: sl.on(P) if sl else P[:, 0] * 0
        S_ = dict(back=lambda P: big((P[:, 0] < mid(P[:, 2])) & (t_(P) < .5), P[:, 1]), front=lambda P: big((P[:, 0] > mid(P[:, 2])) & (t_(P) < .5), P[:, 1]),
                  side=lambda P: big((np.abs(P[:, 1]) > .5) & (P[:, 2] < 9.0) & (t_(P) < .5), P[:, 0] - mid(P[:, 2])))
        if sl:
            S_["sleeve"] = lambda P: big(t_(P) > .4, (sl.frame(P)[0] - seam) * sl.L)
        ln = [S_[n] for n in seams if n in S_]
    q = pinch(q, ln + list(lines))
    if folds:
        q = pleat(q, folds)
    if lap is not None:
        q = lapped(q, lap, **(lap_kw or {}))
        c.cuts = {**c.cuts, "lap": lap}
    if sl and sode:                                             # pattern on wide sleeves: straight across the arm
        cen = np.add.reduceat(q.at["base"][q.lv], q.fs[:-1]) / np.diff(q.fs)[:, None]
        m = np.repeat(sl.on(cen) > .5, np.diff(q.fs))
        t, r, v, *_ = sl.frame(q.at["base"][q.lv][m])
        q.uv = q.uv.copy()
        q.uv[m] = np.stack([t * sl.L, 10 - v], 1)
    if after:
        q = after(q)
    c.part = q
    c._t = c._rims = c.kd = c.bn = None
    c.lap = lap
    return put_on(o, c, sl, cover, soft)


# ================================================================ sewing things on
def band(o, c, B, width, mat, stand=0.0, thick=.28, lift=.05, label=None, into=None, crown=.12, inner=.0, ends=None):
    """a sewn-on strip along places B on the shell of c: from the edge B into the cloth. stand: cm it goes on beyond the edge (collars); into: a direction into the cloth when the line lies in the middle of it"""
    mat = stuff(mat)
    B = np.array(B, float)
    for _ in range(3):
        B[1:-1] = B[1:-1] * .5 + (B[:-2] + B[2:]) * .25
    T = unit(np.gradient(B, axis=0))
    M = o._shell_normals(c, B)
    for _ in range(4):
        M[1:-1] = M[1:-1] * .5 + (M[:-2] + M[2:]) * .25
    I = unit(np.cross(M, T))
    if into is not None:
        s = 1 if (I @ np.asarray(into, float)).sum() > 0 else -1
    else:
        tree = c._tree()[0]
        far = lambda k: sum(tree.find_nearest(p)[3] for p in B[::3] + I[::3] * k * 1.2 * CM)
        s = 1 if far(1) < far(-1) else -1
    I = I * s
    t0 = c.thick + lift * CM
    m = max(3, int(width / 1.0) + 1)
    rows = []
    w = np.ones(len(B)) if ends is None else np.interp(np.linspace(0, 1, len(B)), *zip(*ends))
    for x in np.linspace(1, 0, m):
        P, n = c.at(B + I * (width * CM * x * w + .012)[:, None], t0 + crown * CM * 4 * x * (1 - x))
        rows.append(P)
    if np.any(stand):
        st = np.broadcast_to(np.asarray(stand, float), (len(B),))
        J = unit(rows[-1] - rows[-2 if m > 3 else 0])
        up = unit(rows[-1] - rows[0])
        J = unit(J + up)
        for x in (.5, 1.0):
            rows.append(rows[m - 1] + J * (st * x * CM)[:, None])
    V = np.stack(rows, 1)
    for _ in range(2):
        V[1:-1] = V[1:-1] * .5 + (V[:-2] + V[2:]) * .25
    g = grid(V, mat=mat)
    N = c.at(B + I * width * .5 * CM)[1]
    k = V.shape[1]
    flip = (g.normals() * np.repeat(N, k, 0)).reshape(-1, k, 3)[:, 1:m - 1].sum() < 0
    g = g.flip() if flip else g
    g.uv = g.uv[:, ::-1]                                        # stripes run along the strip
    g.w = o._from(c, np.repeat(V[:, min(m - 1, 2)][:, None], k, 1).reshape(-1, 3))
    p = thicken(g, thick * CM, 0)
    o.layer(p, label or c.label + "_trim", None, False, grow=False)
    return p


def neckline(c, n=70):
    """the neck edge from the middle of the back: (left half, right half) as places on the shell, each running to the front"""
    P = c.edges("neck", base=True)[0][0]
    d = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0), axis=1)
    if d[-1] < .3 and d.max() < .3:                             # a closed ring: starts at the front
        P = np.roll(P, -np.argmin(P[:, 2]), 0)
        P = np.concatenate([P, P[:1]])
    i = int(np.argmin(P[:, 0] + (np.abs(P[:, 1]) > .3) * 5))
    a, b = P[:i + 1][::-1], P[i:]
    a, b = (a, b) if a[len(a) // 2, 1] > 0 else (b, a)
    out = []
    for q in (a, b):
        for _ in range(5):
            q[1:-1] = q[1:-1] * .5 + (q[:-2] + q[2:]) * .25
        out.append(path(q, n))
    return out


def eri(o, c, mat, width=5.0, end=7.2, layers=(), stand=(3.0, .4), thick=.35):
    """Japanese collar band: round the neck and down the overlap to height end. layers: colours of undercollars that show inside it, from the outside inwards"""
    L, R = neckline(c)
    f = lambda q: np.interp(np.linspace(0, 1, len(q)), [0, .22, .55, 1], [stand[0], stand[0] * .85, stand[1] + .3, stand[1]])
    for i, m in enumerate(layers):                              # undercollars lie on the body
        for q, s in ((L, 1), (R, -1)):
            under(o, c, q, 1.0 + 1.35 * (i + 1), stuff(m), s, .55 - .22 * i, label=c.label + "_collar%d" % i)
    band(o, c, R, width, mat, f(R), thick, label=c.label + "_collar")
    if c.lap is not None and end:
        low = c.lap.on(c, 40, L[-1, 2] - .05, end, off=.05)
        Q = np.concatenate([L[:-1], low])
        st = np.concatenate([f(L)[:-1], np.full(len(low), .12)])
    else:
        Q, st = L, f(L)
    band(o, c, Q, width, mat, st, thick, lift=.16, label=c.label + "_collar", ends=[(0, 1), (.985, 1), (1, .9)])


def under(o, c, B, reach, mat, side, lift, label="undercollar", width=3.0):
    """one edge of an undercollar, reach cm inside the neck edge B, lying on what is worn below"""
    P0 = c.at(B)[0]
    T = unit(np.gradient(P0, axis=0))
    SN = o.b.part.normals()
    Nn = SN[o.b.near(P0)]
    I = unit(np.cross(Nn, T))
    mid = P0.mean(0)
    if (I * (np.array([.2, 0, 10.6]) - P0)).sum() < 0:
        I = -I
    rows = []
    for x in np.linspace(reach, reach - width, 5):
        Q = P0 + I * x * CM
        i = o.b.near(Q)
        n = SN[i]
        d = ((Q - o.b.part.v[i]) * n).sum(1)
        Q = Q + n * (np.maximum(lift * CM + .02, np.minimum(d, .10)) - d)[:, None]
        rows.append(Q)
    V = np.stack(rows, 1)
    for _ in range(6):
        V[1:-1] = V[1:-1] * .5 + (V[:-2] + V[2:]) * .25
    g = grid(V, mat=mat)
    if (g.normals() * np.repeat(Nn, 5, 0)).sum() < 0:
        g = g.flip()
    g = o.weights(g, smooth=2)
    p = thicken(g, .22 * CM, 0)
    o.layer(p, label, None, False, grow=False)
    return p


def patch(o, c, y, z, w, h=None, mat="badge", back=False, round_=False, thick=.14, lift=.05, stitch=None, turn=0.0, label=None, at=None):
    """a piece sewn on, seen from the front or back: centre y (cm), z; drawings fill it (uv 0-1). at: centre as a place on the shell instead. stitch: colour of the thread round it"""
    mat = stuff(mat)
    h = h or w
    k = math.radians(turn)
    if round_:
        r, a = np.linspace(0, 1, max(5, int(w / 1.8))), np.linspace(0, 2 * np.pi, 48, endpoint=False)
        U, V = r[:, None] * np.cos(a) * w / 2, r[:, None] * np.sin(a) * h / 2
    else:
        U, V = np.meshgrid(np.linspace(-w / 2, w / 2, max(5, int(w / 1.3))), np.linspace(-h / 2, h / 2, max(5, int(h / 1.3))))
    A, C = U * math.cos(k) - V * math.sin(k), U * math.sin(k) + V * math.cos(k)
    if at is None:
        B = o.front(c, (y + A * (-1 if back else 1)) * CM, Z(z) + C * CM, back)
    else:
        n = o._shell_normals(c, np.array([at]))[0]
        s = unit(np.cross((0, 0, 1.0), n))
        B = np.asarray(at) + (A[..., None] * s + C[..., None] * np.cross(n, s)) * CM
    P, N = c.at(B.reshape(-1, 3), c.thick + lift * CM)
    g = grid(P.reshape(B.shape), wrap=round_, mat=mat)
    uv = np.stack([U.ravel() * 0, .5 + V.ravel() / h], 1)
    if (g.normals() * N).sum() < 0:
        g = g.flip()
    # writing must be readable from outside
    e = P.reshape(B.shape)
    iu = (e[-1, 0] - e[-1, len(e[0]) // 2]) if round_ else (e[0, -1] - e[0, 0])
    nn, upv = N.mean(0), np.array([0, 0, 1.0])
    seen = np.cross(upv, nn)                                   # to the right for one who looks at it
    want = 1 if iu @ seen > 0 else -1
    uv[:, 0] = .5 + want * U.ravel() / w
    g.uv = uv[g.lv] if mat.startswith(("badge", "mon")) or "picture" in mat else g.uv
    g.w = o._from(c, P)
    p = thicken(g, thick * CM, 0) if thick else g
    o.layer(p, label or c.label + "_patch", None, False, grow=False)
    if stitch:
        t = np.linspace(0, 1, 200, endpoint=False) * 2 * np.pi
        K = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * (w / 2 - .35, h / 2 - .35)
        E = np.stack([np.cos(t) * w * .485, np.sin(t) * h * .485], 1) if round_ else np.concatenate([np.linspace(a_, b_, 50, endpoint=False) for a_, b_ in zip(K, np.roll(K, -1, 0))])
        X, Y = E[:, 0] * math.cos(k) - E[:, 1] * math.sin(k), E[:, 0] * math.sin(k) + E[:, 1] * math.cos(k)
        B = o.front(c, (y + X * (-1 if back else 1)) * CM, Z(z) + Y * CM, back) if at is None else np.asarray(at) + (X[:, None] * s + Y[:, None] * np.cross(n, s)) * CM
        stitches(o, c, B, stitch, lift=thick + lift, closed=True)
    return p


def stitches(o, c, B, color="#c8c0a8", long=.55, gap=.45, r=.07, lift=.0, closed=False, label=None):
    """a row of stitches along places B on the shell"""
    P, N = c.at(B, c.thick + (lift + r * .4) * CM)
    if closed:
        P, N = np.concatenate([P, P[:1]]), np.concatenate([N, N[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) / CM
    a = np.arange(.1, s[-1] - long, long + gap)
    at = lambda x: np.stack([np.interp(x, s, P[:, k]) for k in range(3)], 1)
    p0, p1, n = at(a), at(a + long), unit(np.stack([np.interp(a, s, N[:, k]) for k in range(3)], 1))
    side = unit(np.cross(n, p1 - p0)) * r * CM
    n = n * r * CM * 1.3
    m = (p0 + p1) / 2 + n
    V = np.stack([p0 - side * .4, p0 + side * .4, m - side, m + side, p1 - side * .4, p1 + side * .4], 1).reshape(-1, 3)
    k = np.arange(len(a))[:, None] * 6
    F = np.concatenate([k + (0, 1, 3, 2), k + (2, 3, 5, 4)])
    g = Part(V, F, mat=stuff(color if " " in color else "cotton " + color))
    g = g if (g.normals() * np.repeat(n, 6, 0)).sum() > 0 else g.flip()
    g.w = o._from(c, V)
    o.layer(g, label or c.label + "_stitches", None, False, grow=False)
    return g


def pankou(o, c, B, along=None, length=4.5, mat="cotton #17171a", r=.24, knot=.62, label=None, tilt=0.0):
    """Chinese fastenings: a ball knot in a loop between two bars of double cord. B: places on the shell (n, 3) on the closing line; along: directions across it (n, 3)"""
    mat = stuff(mat)
    B = np.asarray(B, float).reshape(-1, 3)
    M = o._shell_normals(c, B)
    D = unit(np.cross((0, 0, 1.0), M)) if along is None else unit(np.broadcast_to(np.asarray(along, float), B.shape))
    q = []
    for b, d, m in zip(B, D, M):
        e = unit(np.cross(m, d))
        for s in (1, -1):
            for k in (.5, -.5):
                x = np.linspace(.0 if s < 0 else .6, length, 9)
                Q = b + d * (s * x * CM)[:, None] + e * (k * 2.0 * r * CM * np.where(x < .8, .9, 1))[:, None]
                P, N = c.at(Q, c.thick + (r * .8) * CM)
                q.append(tube(P, r * CM, 6, mat))
        P, N = c.at(b[None], c.thick)
        q.append(ball(knot * CM, mat, 10, (1, 1, .85)).xf(frame_at(P[0] + N[0] * (knot * .8 + r) * CM, N[0])))
        a = np.linspace(0, 2 * np.pi, 14)
        Q = b + d * ((np.cos(a) * knot * 1.35 + .2) * CM)[:, None] + e * (np.sin(a) * knot * 1.25 * CM)[:, None]
        q.append(tube(c.at(Q, c.thick + r * CM)[0], r * .9 * CM, 6, mat))
    g = join(q)
    g.w = o._from(c, g.v)
    o.layer(g, label or c.label + "_knots", None, False, grow=False)
    return g


def frame_at(p, n, up=(0, 0, 1)):
    """4x4: x outwards along n, z up"""
    n = unit(n)
    y = unit(np.cross(up if abs(n[2]) < .95 else (1.0, 0, 0), n))
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([n, y, np.cross(n, y)], 1), p
    return m


def hug(o, c, places, mat, r=.3, twist=True, lift=.05, label="cords", closed=False):
    """a cord on the garment c along places on its shell"""
    P, N = c.at(path(places, max(8, int(np.linalg.norm(np.diff(places, axis=0), axis=1).sum() / (r * CM * 1.1))), closed), c.thick + (lift + r * .8) * CM)
    n = len(P)
    T = unit(np.gradient(P, axis=0))
    S = np.cross(N, T)
    a = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    R = r * CM * (1 + (.18 * np.cos(3 * a[None] - np.arange(n)[:, None] * .9) if twist else 0 * a[None]))
    g = grid(P[:, None] + S[:, None] * (R * np.cos(a))[..., None] + N[:, None] * (R * np.sin(a))[..., None], wrap=True, mat=stuff(mat), caps=True)
    g = g if (g.normals()[:n * 9] * (g.v[:n * 9] - np.repeat(P, 9, 0))).sum() > 0 else g.flip()
    g.w = o._from(c, g.v)
    o.layer(g, label, None, False, grow=False)
    return g


def ribbon(P, w, t=.2, mat="cotton #17171a", up=None, bow=0.0):
    """a flat band along a line in cm (free part): for knots and ends"""
    P = path(P, max(8, len(P) * 5))
    o_ = [(-w / 2, -t / 2), (w / 2, -t / 2), (w / 2, t / 2), (0, t / 2 + bow), (-w / 2, t / 2)]
    return sweep(P, o_, mat, up=up)


def torn(o, cut, sl, rag, holes, seed, zh):
    """ragged edges and holes, as changes of the cuts of a garment"""
    r = RNG(seed + 77)
    ph = r.uniform(0, 6.28, 8)
    jag = lambda x: (np.sin(x * 3 + ph[0]) * .35 + np.sin(x * 7 + ph[1]) * .3 + np.abs(np.sin(x * 13 + ph[2])) * .35 + (np.abs((x * 5.3 + ph[3]) % 1 - .5) * 2) ** 3 * .8 + np.abs((x * 17.1 + ph[4]) % 1 - .5) * .4) * rag * 4.5 * CM
    if rag:
        h0 = cut["hem"]
        cut["hem"] = lambda P: h0(P) + jag(np.radians(o.angle(P)))
        if "cuff" in cut:
            c0 = cut["cuff"]
            cut["cuff"] = lambda P: c0(P) + .6 * jag(np.arctan2(P[:, 0], np.abs(P[:, 2]) - 7) * 2 + np.where(P[:, 1] > 0, 1, 4))
    for i in range(holes):
        a, z, w, h, t = r.uniform(-180, 180), r.uniform(zh + .6, 9.6), r.uniform(.5, 1.6) * CM, r.uniform(.8, 3.2) * CM, r.uniform(-.6, .6)

        def f(P, a=a, z=z, w=w, h=h, t=t, q=r.uniform(0, 6, 3)):
            x = ((o.angle(P) - a + 180) % 360 - 180) / 57.3 * 1.25
            y = P[:, 2] - z
            x, y = x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)
            k = np.hypot(x / w, y / h) + .25 * np.sin(5 * np.arctan2(y, x) + q[0]) + .15 * np.sin(9 * np.arctan2(y, x) + q[1])
            return np.where(o.b.arm(P) < .5, np.clip((1 - k) * w, -.5, 1), -.5)
        cut["hole%d" % i] = f


def mend(o, c, n=5, mats=("dyed #4a5a74", "dyed #6d6350", "dyed #39424f"), seed=0, z=("thigh", "chest"), size=(6, 12), stitch="#b8b09a"):
    """n patches sewn on at random, with coarse stitches"""
    r = RNG(seed)
    zl = max(Z(z[0]), c.part.at["base"][:, 2].min() + .5)
    for i in range(n):
        a = r.uniform(-75, 75) + (180 if r.random() < .4 else 0)
        at = around(o, c, np.array([a]), np.array([r.uniform(zl, Z(z[1]))]))[0]
        patch(o, c, 0, 0, r.uniform(*size), r.uniform(*size), mats[i % len(mats)], at=at, turn=r.uniform(-12, 12), stitch=stitch)


# borders as areas of another colour: functions of places on the shell, < 0 inside
def along_hem(hem, w):
    """area: w cm above the hem"""
    zh = Z(hem)
    return lambda P: P[:, 2] - zh - w * CM


def mountains(o, hem, base=6, high=9, n=14, on_sleeve=None, sleeve=.93):
    """areas: white mountain teeth along the hem and the sleeve ends (Shinsengumi): base cm of plain colour, teeth high cm, n round the body"""
    zh = Z(hem)
    tri = lambda x: np.abs((x % 1) * 2 - 1)

    def hem_(P):
        a = o.angle(P) / 360 * n
        return np.where(o.b.arm(P) < .5, (P[:, 2] - zh) - (base + high * tri(a)) * CM, 1)
    return hem_


def blades(R, D, N, L, w=.25, mat="straw", seg=3, sag=.35, seed=0, tint=.25, curl=.15, tip=.25):
    """many thin blades (straw, fur) from roots R along D: L cm long, w cm wide, bending down by sag. Free part without weights; .roots gives the row of each point"""
    r = RNG(seed)
    n = len(R)
    L = np.broadcast_to(np.asarray(L, float), (n,)) * r.uniform(.8, 1.12, n) * CM
    D, N = unit(D), unit(N)
    S = unit(np.cross(D, N))
    b = r.normal(0, curl, (n, 1)) * S + r.normal(0, curl * .5, (n, 1)) * N
    rows = []
    for i in range(seg + 1):
        t = i / seg
        c = R + (D * t + b * t * t + DOWN * sag * t * t) * L[:, None]
        h = w * CM / 2 * (1 - (1 - tip) * t ** 2)
        rows.append(np.stack([c - S * h, c + S * h], 1))
    V = np.stack(rows, 1).reshape(-1, 3)                       # n x (seg+1) x 2
    k = np.arange(n)[:, None, None] * (seg + 1) * 2 + np.arange(seg)[None, :, None] * 2
    F = (k + np.array([0, 1, 3, 2])).reshape(-1, 4)
    p = Part(V, F, mat=stuff(mat))
    m = 2 * (seg + 1)
    p.at["tint"] = np.repeat(r.normal(0, tint, n)[:, None] * np.ones(3) + r.normal(0, tint * .15, (n, 3)), m, 0) + np.tile(np.repeat(np.linspace(-.25, .05, seg + 1), 2), n)[:, None]
    p.uv = np.tile([(0, 0), (.1, 0), (.1, 1), (0, 1)], (len(F), 1)).astype(float)
    p.roots = np.repeat(np.arange(n), m)
    return p


# ================================================================ JAPAN
def kosode(o, mat="dyed #2c3a5a", hem=6.3, collar=None, layers=("asa #e4dfd0",), sode=(13, 24), sleeve=.90, mouth=26, v=11, lap=True, ease=None, eri_width=5.0, eri_end=7.6, arm=(5, 5, 4), flare=1, label="kosode", areas=(), **kw):
    """the basic Japanese robe: straight panels, V collar band with undercollars (layers), left side over right, square hanging sleeves. sode = how far they hang below the arm at elbow and cuff (cm), None = narrow work sleeves;
    hem: ends hidden in the hakama (6.3), short for work (5.6), "calf" for a long robe"""
    r = 7.3
    zb = 10.85 - v * CM
    k = r * .95 / v
    pts = [(r * .95, 10.85), (0, zb), (-(zb - 7.9) / CM * k * .95, 7.9), (-13.5, 7.2), (-14.2, 5.0), (-14.5, 0)]
    L = Line(o, pts)
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=2.6, waist=1.2, navel=.5, hip=2.0), straight=.45, flare=flare, sleeve=sleeve, sode=sode, mouth=mouth if sode else None, arm=arm, neck=(r, v), lap=L if lap else None, cinch=("navel",), areas=areas, **kw)
    if collar is not False:
        eri(o, c, collar or mat, eri_width, max(eri_end, Z(hem) + .1), layers)
    return c


def obi(o, mat="kinu #2b2a30", z=7.65, height=7.5, tilt=5.0, turns=2, knot="kai", at=176, thick=.32, label="obi"):
    """men's stiff sash, low in front and high at the back. knot: kai (flat, folded up), tate (loop and tail), bow, None (ends tucked in)"""
    mat = stuff(mat)
    r = None
    for i in range(turns):
        r = o.belt(Z(z) + (.25 * CM if i else 0), height - .35 * i, mat, tilt, thick=thick, lift=.12, label=label)
    if knot:
        h = height
        t = .45
        q = dict(
            kai=[ribbon([(1.0, -1, -.5), (1.6, 3.5, 2.0), (1.7, 7.5, 5.8)], h * .82, t, mat, up=(1, 0, 0)), ribbon([(1.0, 1, .5), (1.5, -3.5, 1.5), (1.4, -7.2, 4.8)], h * .82, t, mat, up=(1, 0, 0)),
                 ribbon([(.6, -1.5, -4.2), (2.1, -.8, -2.5), (2.6, 0, .4), (2.0, .8, 3.4), (.7, 1.4, 4.6)], h * .72, t, mat, up=(1, 0, 0))],
            tate=[ribbon([(1.2, 0, 7.5), (2.8, 0, 4), (2.8, 0, -3), (1.4, 0, -7.5)], h * .9, t, mat, up=(1, 0, 0)), ribbon([(1.0, 1, -1), (1.8, 1.4, -8), (1.2, 1.8, -14)], h * .8, t, mat, up=(1, 0, 0)),
                  ribbon([(.6, -h * .55, .2), (2.9, -h * .3, .3), (3.4, 0, .3), (2.9, h * .3, .3), (.6, h * .55, .2)], h * .45, t, mat, up=(0, 0, 1))],
            bow=[ribbon([(1, 0, 0), (2.6, 4, 2.6), (2.4, 9, 2.4), (1.4, 9.4, .2), (1.6, 4, -.5), (1.2, 0, 0)], h * .6, t * .7, mat, up=(0, 0, 1)), ribbon([(1, 0, 0), (2.6, -4, 2.6), (2.4, -9, 2.2), (1.4, -9.4, 0), (1.6, -4, -.6), (1.2, 0, 0)], h * .6, t * .7, mat, up=(0, 0, 1)),
                 ribbon([(1.4, .8, -1), (1.6, 2.4, -8), (.9, 3.4, -15)], h * .6, t, mat, up=(1, 0, 0)), ribbon([(1.4, -.8, -1), (1.6, -2.4, -7), (.9, -3.8, -13)], h * .6, t, mat, up=(1, 0, 0)),
                 ribbon([(.6, -.4, -2.6), (2.8, 0, -1), (3.0, 0, 1), (.8, .4, 2.8)], h * .45, t, mat, up=(1, 0, 0))])[knot]
        q = join(q).scale(CM)
        o.put(q, at, Z(z) + tilt * CM * .5, lift=.2, label=label, upright=.6)
    return r


def himo(o, z=7.9, width=3.2, mat="dyed #3a3d46", tilt=2.0, knot="cross", label="himo", thick=.22):
    """the ties of a hakama: two turns of a flat band, knotted in front. knot: cross, bow, None"""
    mat = stuff(mat)
    for dz in (0, -1.0):
        o.belt(Z(z) + dz * CM, width, mat, tilt, thick=thick, lift=.10, label=label)
    if knot:
        w = width
        q = [ribbon([(.5, -5.0, .2), (1.3, -2, .1), (1.5, 2, .1), (.6, 5.0, .2)], w, .3, mat, up=(1, 0, 0)), ribbon([(.6, 0, 5.2), (1.7, 0, 2), (1.9, 0, -2), (.9, 0, -5.4)], w * .95, .3, mat, up=(1, 0, 0))] if knot == "cross" else \
            [ribbon([(1, 0, 0), (2.0, s * 3.5, 1.6), (1.8, s * 7.5, .8), (1.2, s * 7.6, -.6), (1.3, s * 3.5, -.5), (1, 0, 0)], w * .8, .22, mat, up=(0, 0, 1)) for s in (1, -1)] + \
            [ribbon([(1.2, s * .5, -.5), (1.5, s * 2.2, -8), (.9, s * 3.0, -17)], w * .85, .25, mat, up=(1, 0, 0)) for s in (1, -1)] + [ribbon([(.8, 0, -1.8), (2.2, 0, 0), (.8, 0, 1.8)], w * .7, .3, mat, up=(1, 0, 0))]
        o.put(join(q).scale(CM), 0, Z(z) - tilt * CM * .5 - .5 * CM, lift=.1, label=label, upright=.7)


def hakama(o, mat="dyed #3a3d46", hem=.62, waist=8.0, width=(15, 8), crotch=4.7, slit=17, pleats=True, ties=None, board=True, knot="cross", stiff=.12, label="hakama", areas=(), depth=(.9, 3.0), frames=30, **sim):
    """wide divided trousers with five sharp pleats in front and one behind, two wide legs, open at the hips, stiff board at the back (koshi-ita) and ties. width = cm the hem stands out sideways and to the front;
    hem in units (.62 on the instep, 2.6 for a short one), slit: cm the sides are open below the waist, depth: cm of the pleats at waist and hem"""
    mat = stuff(mat)
    zw, zh, zz, g = Z(waist), Z(hem), o.zz, o.g
    top = (zz > 6.3) & (zz < zw)
    F0, B0, W0 = g[top, 0].max(), g[top, 1].min(), g[top, 2].max()
    f = np.clip((7.3 - zz) / (7.3 - zh), 0, 1.15)
    k_ = step(zz, 6.7, zw - .1)
    a = (F0 + 1.2 * CM) * (1 - k_) + (g[:, 0] + .8 * CM) * k_ + width[1] * CM * f
    b = (B0 - 1.2 * CM) * (1 - k_) + (g[:, 1] - .8 * CM) * k_ - width[1] * .75 * CM * f
    w = (W0 + 1.5 * CM) * (1 - k_) + (g[:, 2] + .8 * CM) * k_ + width[0] * CM * f ** .9
    o._shell = (a, b, w)
    mid = lambda z: (np.interp(z, zz, a) + np.interp(z, zz, b)) / 2

    def hull(P):
        z = P[:, 2]
        A, B, Y = np.interp(z, zz, a), np.interp(z, zz, b), np.interp(z, zz, w)
        c, hh = (A + B) / 2, (A - B) / 2
        u, v = np.abs(P[:, 0] - c) / hh, np.abs(P[:, 1]) / Y
        r = np.maximum((u ** 3 + v ** 3) ** (1 / 3), 1e-3)
        d = np.maximum(np.hypot(P[:, 0] - c, P[:, 1]) * (r - 1) / r, -np.minimum(hh, Y))
        d = smax(d, z - zw - .4, .2) * .65
        return np.maximum(d, np.minimum(crotch - z, .115 - np.abs(P[:, 1])))    # two legs
    cut = dict(waist=lambda P: P[:, 2] - zw, hem=lambda P: zh + .10 * step(P[:, 0], .2, 1.6) - P[:, 2],
               slit=lambda P: np.where((np.abs(P[:, 1]) > .5) & (P[:, 2] > zw - (slit + 2) * CM), np.clip(P[:, 2] - (zw - slit * CM), -1, 1) * .22 - np.abs(P[:, 0] - mid(P[:, 2])), -1))
    m = max(width) * CM + 2.4
    c = o.make(label, mat, sim.pop("fabric", None) or "canvas", hull, (-m, -m, zh - .4), (m, m, zw + .5), cut, {}, lambda P: P, lambda P: np.maximum((P[:, 2] > zw - .22) * 1.0, stiff),
               dict(mid=mid, R=1.3), sim.pop("h", .13), frames, .22, True, 0, wear=False, areas=[(q, stuff(n)) for q, n in areas], **sim)
    q = c.part
    W1 = np.interp(zh + .3, zz, w) / CM
    if pleats:
        P_ = lambda t, h_, **k: Line(o, [(t, zw + .1), (t + (h_ - t) * .25, 6.9), (h_, zh)], **k)
        z_ = (zw + .05, zh)
        q = pleat(q, [(P_(s * a_, s * b_), -s, W1 * .27, depth, z_, 2.0) for s in (1, -1) for a_, b_ in ((1.6, 3.4), (4.6, W1 * .36), (7.6, W1 * .66))])
        q = pleat(q, [(P_(s * 1.8, s * 3.6, back=True), s, W1 * .4, depth, z_, 1.5) for s in (1, -1)])
    c.part = q
    c._t = c._rims = c.kd = c.bn = None
    c.lap = None
    put_on(o, c, None, True, soft=False)
    tie = stuff(ties or mat)
    if board:                                                   # koshi-ita: a stiff trapeze in the small of the back
        n, k = 9, 13
        u, t = np.linspace(-1, 1, k), np.linspace(0, 1, n)
        half = 11.5 - 3.6 * t
        ang = np.degrees(np.arcsin(np.clip(u[None] * half[:, None] * CM / 1.35, -1, 1)))
        P, N = o.spot(180 + ang, np.repeat((zw - 1.5 * CM + t * 9.5 * CM)[:, None], k, 1))
        P = np.stack([np.minimum(P[..., 0], P[..., 0].min() + .10) - .8 * CM, P[..., 1], P[..., 2]], 2)
        s = grid(P, mat=mat)
        s = s if s.normals()[:, 0].sum() < 0 else s.flip()
        o.layer(thicken(o.weights(s, smooth=3), .7 * CM, 0), label, None, False, grow=True)
    himo(o, zw - .06, 3.0, tie, 2.0, knot, label=label)
    return c


def haori(o, mat="dyed #6f9ab8", hem=5.0, sode=(20, 34), sleeve=.88, mouth=24, collar=None, open_=((10.6, 4.5), ("chest", 5), ("waist", 6.5), ("thigh", 9)), mountains_=None, teeth=(5, 11, 13), crest=None, cords="cotton #e8e4d6", lining=None, label="haori", ease=None, arm=(6, 6, 5), flare=3, areas=(), **kw):
    """coat worn open over robe and hakama, with a collar band down both edges and a tied cord on the chest. mountains_: colour of the zigzag at hem and sleeve ends (Shinsengumi), teeth = (plain cm, height, number);
    crest: a mon on the back, sleeves and breast (see mon())"""
    ar = list(areas)
    if mountains_:
        ar.append((mountains(o, hem, *teeth), mountains_))
        S = {}

        def cuff_(P):
            sl = S.get("s")
            if sl is None:
                sl = S["s"] = Sleeve(o, o.trunk(ease or dict(chest=4, waist=4.5, hip=5), Z(hem), flare, 1.0, box=2.5), sleeve, arm, sode, mouth)
            t, r, v, w, *_ = sl.frame(P)
            x = np.where(v > .2, v / CM, (np.degrees(np.arctan2(np.abs(w), -v + .2)) - 90) * .10) / (teeth[1] * 1.0)
            return np.where(sl.on(P) > .5, (sl.reach - t) * sl.L - (teeth[0] * .7 + teeth[1] * .8 * np.abs((x % 1) * 2 - 1)) * CM, 1)
        ar.append((cuff_, mountains_))
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=4, waist=4.5, hip=5), flare=flare, sleeve=sleeve, sode=sode, mouth=mouth, arm=arm, neck=(8.2, 0), front=list(open_), areas=ar, shoulder=2.0, **{**dict(h=.14), **kw})
    m = collar or mat
    facing(o, c, m, label=label + "_collar")
    if cords:
        h = 9.0
        a, b = (o.front(c, np.array([s * lin(h, [(Z(z), g) for z, g in open_]) * CM + s * .1]), np.array([h]))[0] for s in (1, -1))
        P = c.at(np.array([a, b]), c.thick + .5 * CM)[0]
        k = (P[0] + P[1]) / 2 + (.12, 0, -.28)
        q = [tube([P[i], P[i] * .5 + k * .5 + (.05, 0, -.10), k], .28 * CM, 7, stuff(cords)) for i in (0, 1)]
        q.append(ball(1.0 * CM, stuff(cords), 10, (.8, 1.3, 1)).move(*k))
        for s in (1, -1):
            q.append(tube([k, k + (.05, s * .05, -.25), k + (.02, s * .09, -.62)], .26 * CM, 7, stuff(cords)))
            q.append(join([tube([k + (.02, s * .09, -.60), k + (.02 + .02 * math.cos(i), s * .09 + .03 * math.sin(i), -.88)], .06 * CM, 4, stuff(cords)) for i in range(9)]))
        q = join(q)
        q.w = o._from(c, q.v)
        o.layer(q, label + "_cords", None, False, grow=False)
    if crest:
        crests(o, c, crest)
    return c


def facing(o, c, mat, width=5.0, ends=None, stand=1.6, thick=.35, label=None):
    """strip round the neck and down both edges of an open front (haori collar, lapels). ends = [(share of the way 0 neck .. 1 hem, share of the width), ...]"""
    for s in (1, -1):
        L, R = neckline(c)
        q = L if s > 0 else R
        E = [e[0] for e in c.edges("front", s, base=True)]
        if not E:
            continue
        E = E[0] if E[0][0, 2] > E[0][-1, 2] else E[0][::-1]
        k = q[:, 2] > E[0, 2] - .02
        q = q[k] if k.sum() > 4 else q
        B = path(np.concatenate([q[:-1:2], E[2::3], E[-1:]]), 120)
        band(o, c, B, width, mat, np.interp(B[:, 2], [9.8, 10.8], [.3, stand]), thick, label=label, into=(0, s, 0), ends=ends)


def crests(o, c, kind_="jumonji", ink="#e4dfd0", size=4.6, places=("back", "sleeves", "breast"), ground=None, big=None):
    """family crests: on the back below the collar, behind on the sleeves, on both breasts. big: size of the one on the back"""
    m = mon(kind_, ink, ground)
    if "back" in places:
        patch(o, c, 0, 9.95 if not big else 9.3, big or size, mat=m, back=True, thick=0)
    if "breast" in places:
        for s in (1, -1):
            patch(o, c, s * 10.5, 9.75, size * .85, mat=m, thick=0)
    if "sleeves" in places and getattr(c, "sleeve", None):
        for s in (1, -1):
            b = o.on_arm(c, .36, 185, s)
            patch(o, c, 0, 0, size, mat=m, at=b, thick=0)


def kobakama(o, mat="dyed #3a3d46", shin=None, ease=9, knee=.55, crotch=8, tie=None, waist=8.0, knot="cross", label="hakama", **kw):
    """hakama for work and war, wide over the thigh, gathered and tied below the knee. shin: None = ends there (gaiters, bare legs); a material (True: same cloth) = close-fitting down to the ankle (tattsuke, igabakama)"""
    mat = stuff(mat)
    e = {0: 4, .2: ease, .42: ease * 1.05, knee - .03: ease * .75, knee + .015: .7}
    ar = []
    if shin:
        e.update({.75: 1.1, 1: .9})
        ar = [] if shin is True else [(o.below("leg", knee + .015), stuff(shin))]
    c = o.legs(label, mat, fab(mat), waist, .95 if shin else knee + .03, e, crotch, full=(1.06, 1.2), slack=1.08, areas=ar, **kw)
    for b in ("LLeg", "RLeg"):
        for x in (knee + .015,) + ((.80, .93) if shin else ()):
            o.band(b, x, 1.5, stuff(tie or mat), label=label + "_ties", thick=.2)
    himo(o, Z(waist) - .06, 3.0, tie or mat, 2.0, knot, label=label)
    return c


def momohiki(o, mat="dyed #2b3c5c", length=.94, ease=1.8, tie=True, label="trousers", **kw):
    """close cotton trousers of farmers, craftsmen and foot soldiers, tied at the ankle"""
    m = stuff(mat)
    c = o.legs(label, m, fab(m), 7.95, length, {0: 1.6, .25: ease + .6, .5: ease, .75: ease, 1: .6}, 1.5, full=(1.02, 1.06), slack=1.05, **kw)
    if tie:
        for b in ("LLeg", "RLeg"):
            o.band(b, length - .03, 1.2, m, label=label + "_ties", thick=.16)
    return c


def monpe(o, mat="dyed pat=kasuri,#2c3448,#b8b4a4", ease=7, label="trousers", **kw):
    """wide working trousers gathered at waist and ankle (home front 1940-45, farm women)"""
    m = stuff(mat)
    return o.legs(label, m, fab(m), 8.1, .93, {0: 4, .2: ease, .5: ease, .8: ease * .9, .88: ease * .55, .93: .6, 1: .6}, 4, full=(1.06, 1.18), slack=1.07, **kw)


def hanten(o, mat="dyed #26344f", hem=5.9, crest=None, text=None, collar="dyed #18203a", ink="#e4dfd0", sode=(8, 12), label="coat", **kw):
    """short work coat with a collar band (hanten, happi) of craftsmen, farmers and firemen; a sash holds it. crest: large crest or character on the back, text: characters down both sides of the collar"""
    c = haori(o, mat, hem, sode, **{**dict(sleeve=.86, mouth=None, collar=collar, open_=((10.6, 3.5), ("chest", 3), ("navel", 1.5), (hem, 2)), cords=None, label=label, arm=(5, 5, 5), flare=1, ease=dict(chest=3, waist=3, hip=3.5)), **kw})
    if crest:
        patch(o, c, 0, 9.15, 20, mat=mon(crest, ink), back=True, thick=0)
    for s in (1, -1):
        for i, ch in enumerate(text or ""):
            patch(o, c, s * 5.6, 9.75 - i * .40, 4.2, mat=mon(ch, ink), thick=0, lift=.55)
    return c


def jinbaori(o, mat="rasha #7a1f22", lapel="kinran", hem=5.9, crest="mitsudomoe", big=17, ink="#d8b45a", trim_="gold", armhole=3.5, open_=((10.6, 4), ("chest", 5), ("waist", 6.5), (5, 9)), label="jinbaori", ease=None, flare=7, **kw):
    """sleeveless surcoat of samurai and officers over armour or robe: open front with turned-back lapels, slit up the back, large crest"""
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=4.5, waist=5.5, hip=6), flare=flare, sleeve=None, armhole=armhole, neck=(8.2, 0), front=list(open_), vents=[(180, "navel", 2.5)], shoulder=2.2, seams=("back", "side"), **{**dict(h=.14, stiff=.08), **kw})
    if trim_:
        for e in ("hem", "armhole", "vent0"):
            o.trim(c, e, stuff(trim_), 1.1, thick=.2)
    facing(o, c, lapel, 7.0, [(0, .5), (.28, .6), (.42, 1.25), (.72, .9), (1, .25)], 2.2, .4, label + "_lapels")
    if crest:
        patch(o, c, 0, 9.35, big, mat=mon(crest, ink), back=True, thick=0)
    return c


def tekko(o, mat="dyed #26304a", t=(.58, 1.03), ties="cotton #c8c2b0", label="tekko"):
    """cloth guards on the forearms and the backs of the hands, with ties"""
    o.tight(label, stuff(mat), "arm", t=t, thick=.3, lift=.10, fabric="cotton", sag=.1)
    for b in ("LArm", "RArm"):
        for x in (t[0] + .05, .93):
            o.band(b, x, 1.0, stuff(ties), label=label, thick=.16)


def tasuki(o, mat="cotton #e8e4d6", width=2.2, label="tasuki"):
    """the cord that holds up the sleeves of a fighter: round both shoulders, crossed on the back"""
    S, T, P = (lambda a, z: o.spot(a, z)[0]), (lambda x, y, z: o.core.near([[x, y, z]])[0][0]), []
    for s in (1, -1):
        P += [S(s * 62, 9.15), T(.55, s * .98, 10.5), T(-.05, s * .95, 11.1), T(-.50, s * .62, 10.5), S(180, 9.75), S(180 + s * 62, 9.1), S(-s * 100, 8.95)]
    return o.lay(path(np.array(P, float), 90, True), width, stuff(mat), closed=True, label=label, thick=.3)


def kingire(o, c, side=1, mat="kinran #8c2a24", w=5.5, h=13):
    """strip of brocade on the shoulder: badge of the imperial army in the Boshin war (1868)"""
    return patch(o, c, side * 12.5, 10.12, w, h, mat, turn=-8 * side, stitch="#d8cfb0", lift=.2, thick=.2)


def fundoshi(o, mat="asa #e4dccb", z=7.35, flap=26, label="loincloth"):
    """loincloth with a hanging front flap (bare-legged foot soldiers, sailors, pirates)"""
    m = stuff(mat)
    o.tight(label, m, "trunk", z=(5.9, 7.5), thick=.3, lift=.1, fabric="cotton")
    o.belt(z, 3.4, m, 1.0, thick=.5, label=label)
    o.hang(0, z + .05, flap, 17, m, folds=3, depth=.5, label=label)


# ================================================================ CHINA
def zhanqun(o, mat="deer #b8986a", hem="calf", gap=5, waist="navel", tie="cotton #2a2420", trim_=None, label="apron", **kw):
    """war skirt of guards, riders and hunters: two halves of deer skin or quilted silk from belt to calf, open in front and behind, over the robe"""
    m = stuff(mat)
    zw = Z(waist)
    c = o.skirt(label, m, waist=zw, hem=hem, ease=2.5, flare=9, full=(1.0, 1.08), vents=[(0, zw - .1, gap), (180, zw - .1, 2)], **kw)
    if trim_:
        for e in ("vent0", "vent1", "hem"):
            o.trim(c, e, stuff(trim_), 1.6)
    o.belt(zw - .05, 3.4, stuff(tie), label=label + "_belt")
    return c


def dudou(o, c, ground="#a3201c", char="神", ink="#e0b64a", z=(10.30, 7.85), width=27, edge="cotton #1d1a18", label="apron"):
    """chest apron (Boxers, sailors) over the shirt c: hung from the neck by a cord, tied round the waist, with a painted character"""
    def make():
        k = tc.Canvas(width, px=20, ground=ground, tile=False)
        return k.fill(tc.brush(char, width * .52, (width / 2, width / 2), 1.05), ink)
    m = drawing("dudou %s %s %s %d" % (ground, char, ink, width), make)
    t, u = np.linspace(0, 1, 22), np.linspace(-1, 1, 17)
    zz = z[0] + (z[1] - z[0]) * t
    w = np.interp(t, [0, .30, .62, .86, 1], [.34, .74, 1, .74, .16]) * width / 2
    Y, H = u[None] * w[:, None], np.repeat(zz[:, None], 17, 1)
    B = np.asarray(o.front(c, Y * CM, H)).reshape(-1, 3)
    P = c.at(B, c.thick + .5 * CM)[0].reshape(22, 17, 3)
    for _ in range(4):
        P[1:-1, 1:-1] = P[1:-1, 1:-1] * .5 + (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) * .125
    g = grid(P, mat=m)
    g = g if g.normals()[:, 0].sum() > 0 else g.flip()
    uv = np.stack([.5 + Y.ravel() / width, .5 + (H.ravel() - (zz[0] * .42 + zz[-1] * .58)) / (width * CM)], 1)
    g.uv = uv[g.lv]
    g.w = o._from(c, P.reshape(-1, 3))
    o.layer(thicken(g, .22 * CM, 0), label, None, False, grow=True)
    rim_ = np.concatenate([P[:, 0], P[-1, 1:-1], P[::-1, -1], P[0, ::-1][1:-1]])
    o.cord(rim_, .34, stuff(edge), twist=False, closed=True, label=label + "_ties", lift=.1)
    T = lambda x, y, h: o.core.near([[x, y, h]])[0][0]
    a, b = (P[0, 0], P[0, -1]) if P[0, 0, 1] > 0 else (P[0, -1], P[0, 0])
    o.cord(np.array([a, T(.25, .66, 11.0), T(-.42, 0, 11.25), T(.25, -.66, 11.0), b]), .3, stuff(edge), label=label + "_ties")
    k = int(np.abs(w - w.max()).argmin())
    an = np.degrees(np.arcsin(np.clip(w[k] * CM / 1.35, 0, 1)))
    o.lay(o.spot(np.linspace(an, 360 - an, 40), zz[k])[0], 1.5, stuff(edge), label=label + "_ties", thick=.2)
    return m


def side_lap(o, hem="shin", deep=-88):
    """closing line of a Chinese robe: from the middle of the neck over the right breast to the armpit and down the right side"""
    return Line(o, [(0, 11.0), (-3, 10.74), (-22, 10.52), (-48, 10.18), (-70, 9.68), (deep + 5, 9.2), (deep, 8.6), (deep, Z(hem) - .3)], turn=True)


def loops(o, c, z=(10.72, 10.3, 9.3, 8.5, 7.6), mat="cotton #17171a", length=4.5, line=None, **kw):
    """loops and ball knots on the closing line of c (or on another Line) at heights z"""
    q = (line or c.lap).on(c, 300)
    T = unit(np.gradient(q, axis=0))
    i = [int(np.abs(q[:, 2] - Z(a)).argmin()) for a in z]
    M = o._shell_normals(c, q[i])
    pankou(o, c, q[i], np.cross(M, T[i]), length, mat, **kw)


def changpao(o, mat="dyed #2b3f66", hem="shin", sleeve=1.0, arm=(4, 4, 3), hoof=None, collar=None, border=(), slits=(90, -90), slit="hip", knots=(10.72, 10.3, 9.35, 8.6, 7.9), knot_mat="cotton #17171a", ease=None, flare=7, lap=True, belt=None, label="robe", **kw):
    """the long Chinese gown: closes over the right breast and down the right side with loops and ball knots, slit from the hip. hoof: material of horse-hoof cuffs (True = same cloth), collar: cm of a
    standing collar (after 1850), slits: angles (90 -90 sides, 0 180 front and back for riders), slit: height where they begin; belt: height of a belt that will be worn over it"""
    top_ = Z(slit)
    L = side_lap(o, hem) if lap else None
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=3, waist=3, hip=3.5), straight=.8, flare=flare, sleeve=sleeve, arm=arm, neck=(6.6, 0), lap=L, lap_kw=dict(above=top_ if -90 in slits else None), vents=[(a, slit, 1.6) for a in slits],
             cinch=(belt,) if belt else (), border=border, hoof=(7.5, mat if hoof is True else hoof) if hoof else None, seams=("back", "sleeve"), **{**dict(h=.14, full=(1.05, 1.06, 1.10)), **kw})
    if collar:
        o.collar(c, collar, mat=stuff(mat), lean=.10, thick=.35, open_=.4)
    else:
        for q in neckline(c):
            band(o, c, q, 1.3, border[0][0] if border else mat, .15, .22, label=label + "_collar")
    if knots and lap:
        loops(o, c, [z for z in knots if z > (top_ if -90 in slits else 0)], knot_mat, 4.2)
    return c


def magua(o, mat="dyed #22242c", hem="seat", sleeve=.80, arm=(6, 7, 8), collar=None, border=(), knots=5, knot_mat="cotton #17171a", closing="front", ease=None, flare=3, slits=((90, "hip", 1.2), (-90, "hip", 1.2), (180, "hip", 1.0)), label="jacket", **kw):
    """riding jacket worn over the gown: wide, to the hips, sleeves to the elbow (.55) or wrist, closed in front (or closing="side") with loops and knots"""
    zh = Z(hem)
    line = Line(o, [(0, 11.0), (0, zh)]) if closing == "front" else side_lap(o, hem)
    sl = [v for v in slits if Z(v[1]) > zh + .1]
    side = any(v[0] == -90 for v in sl) and closing == "side"
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=4, waist=4.5, hip=4.5), straight=.9, flare=flare, sleeve=sleeve, arm=arm, neck=(6.8, 0), lap=line, lap_kw=dict(under=2.5, above=Z("hip") if side else None), vents=sl, border=border, **{**dict(seams=("back", "sleeve")), **kw})
    if collar:
        o.collar(c, collar, mat=stuff(mat), lean=.10, thick=.35, open_=.4)
    else:
        for q in neckline(c):
            band(o, c, q, 1.3, border[0][0] if border else mat, .15, .22, label=label + "_collar")
    if knots:
        z1 = max(zh + .35, Z("hip") + .1 if side else 0)
        loops(o, c, np.linspace(10.70, z1, knots) if closing == "front" else [z for z in (10.72, 10.3, 9.35, 8.6, 7.9) if z > z1], knot_mat, 4.6)
    return c


def brave(o, mat="dyed #2c4a72", border="dyed #9c2f26", badge_="勇", small="", hem="seat", sleeve=None, arm=(6, 8, 10), width=4.5, lines=(), closing="side", ground="#d9cfb4", ink="#17140f", ring="#1f1c1a", edge="#a8281e", size=23, places=("front", "back"), square=False, armhole=3.5, label="surcoat", **kw):
    """soldier's surcoat of the Green Standard and the regional armies: sleeveless (sleeve=None) or with short wide sleeves (.5), broad coloured borders, a round (or square) badge on chest and back.
    lines = [(material, from cm, to cm)] more lines beside the border. badge_: one or two characters of HAN, small: characters round them"""
    b = ([(border, 0, width)] if border else []) + list(lines)
    c = magua(o, mat, hem, sleeve, arm, border=b, closing=closing, label=label, armhole=armhole, **{**dict(slits=((90, "hip", 1.4), (-90, "hip", 1.4))), **kw})
    if badge_:
        m = badge(badge_, ground, ink, ring, edge, size, small, not square)
        for s in places:
            patch(o, c, 0, 9.12 if s == "front" else 9.25, size, mat=m, back=s == "back", round_=not square, thick=.15, stitch=None, lift=.35 if s == "front" else .08)
    return c


def kuzi(o, mat="dyed #3a4a66", ease=5.0, length=.95, tie="cotton #17171a", crotch=5, tuck=None, rolled=None, label="trousers", **kw):
    """loose Chinese trousers with a low crotch. tie: ribbon round the ankles (None: open ends), tuck = share of the leg from where they are in boots or leggings, rolled: length when rolled up (.62)"""
    if rolled:
        length = rolled
    e = {0: 3, .2: ease, .5: ease, .8: ease * .95, .9: ease * (.6 if tie else 1), 1: 1.0 if tie else ease}
    if rolled:
        e = {0: 3, .2: ease, .5: ease * .9, 1: ease}
    length = min(length, tuck + .13) if tuck else length
    c = o.legs(label, stuff(mat), fab(stuff(mat)), length=length, ease=e, crotch=crotch, full=(1.05, 1.18), slack=1.07 if tie or tuck else 1.03, tuck=tuck, **kw)
    if tie and not tuck and not rolled:
        for b in ("LLeg", "RLeg"):
            for t in (.905, .925):
                o.band(b, t, 1.6, stuff(tie), label=label + "_ties", thick=.18)
    if rolled:
        o.trim(c, "ends", stuff(mat), 3.4, thick=.5, lift=.1)
    return c


def taoku(o, mat="dyed #2f5a86", t=(.16, .955), tie="cotton #17171a", label="leggings", strap=True):
    """leggings: two separate tubes over the trousers, tied below the knee and at the ankle, hung from the belt"""
    m = stuff(mat)
    o.tight(label, m, "leg", t=t, thick=.4, lift=.12, fabric="cotton", sag=.55)
    for b in ("LLeg", "RLeg"):
        for x in (.60, .93):
            o.band(b, x, 1.6, stuff(tie), label=label, thick=.2)
    if strap:
        for s in (1, -1):
            p, q = o.spot(s * 62, 7.95)[0], o.spot(s * 68, 6.35)[0]
            o.lay([p, (p + q) / 2, q], 1.8, m, thick=.2, label=label, wear=False)


def padded(o, mat="padded #3b4a5c gap=4.5", hem="seat", collar=3.2, closing="front", knots=5, sleeve=.98, arm=(5, 5, 4), cuff=None, label="jacket", knot_mat="cotton #2a2f38", **kw):
    """wadded winter jacket with stitched channels, standing collar, loops and knots (or buttons=material)"""
    b = kw.pop("buttons", None)
    c = magua(o, mat, hem, sleeve, arm, collar, (), 0 if b else knots, knot_mat, closing, label=label, ease=kw.pop("ease", None) or dict(chest=4.5, waist=4.5, hip=4.5), **{**dict(full=(1.01, 1.03, 1.02), slack=(1.0, 1.015), thick=.7, frames=26), **kw})
    if b:
        o.row(c, -.4, 10.45, Z(hem) + .7, knots, b, .85, kind="flat")
    if cuff:
        o.cuffs(c, 5, stuff(cuff), out=.5, flare=.2)
    return c


def straw(o, hem="hip", mat="straw #b39a5e", arm=.50, long=24, dense=1.0, under="straw #7d6a3a", corner=6, drop=16, ease=2.5, collar=True, skirt=None, label="straw", seed=0):
    """straw raincoat (mino, suoyi): a thatch of long grass hanging from the neck over shoulders, arms (to the share arm) and trunk to the height hem; skirt: height of a second straw skirt tied at the waist"""
    mat, under = stuff(mat), stuff(under)
    r = RNG(seed)

    def thatch(c, n, L, w, far=.45):
        """n blades on the cloth c, rooted anywhere but near its lower edge, running downhill"""
        q = c.part.tri() if hasattr(c.part, "tri") else c.part
        a, b = q.v[q.lv[q.fs[:-1]]], q.v[q.lv[q.fs[:-1] + 1]]
        k = np.diff(q.fs)
        d = q.v[q.lv[q.fs[:-1] + 2]]
        e = q.v[q.lv[q.fs[1:] - 1]]
        area = np.linalg.norm(np.cross(b - a, d - a), axis=1) + np.where(k > 3, np.linalg.norm(np.cross(d - a, e - a), axis=1), 0)
        f = r.choice(len(area), n, p=area / area.sum())
        u, v = r.random(n)[:, None], r.random(n)[:, None]
        R = a[f] * (1 - u) * (1 - v) + b[f] * u * (1 - v) + d[f] * u * v + e[f] * (1 - u) * v
        N = np.cross(b - a, d - a)[f]
        N = unit(N) * np.sign((unit(N) * q.normals()[q.lv[q.fs[:-1]]][f]).sum(1))[:, None]
        out = unit((R - (.15, 0, 0)) * (1, 1, 0))
        D = DOWN + out * .30
        D = unit(D - (D * N).sum(1)[:, None] * N)
        R0 = q.v[np.concatenate(rims(q))]
        R0 = R0[R0[:, 2] < 10.4]                                # the lower edge
        if len(R0):
            m = np.array([np.min(((R0 - x) ** 2).sum(1)) for x in R]) > (L * far * CM) ** 2
            R, N, D = R[m], N[m], D[m]
        o_ = np.argsort(R[:, 2])
        R, N, D = R[o_], N[o_], D[o_]
        lift = r.uniform(.2, 1.3, len(R))[:, None] * CM
        g = blades(R + N * (c.thick + lift), unit(D + N * .10 + r.normal(0, .06, (len(R), 3))), N, L, w, mat, 3, .10, seed, .30, .10, .35)
        g.w = {j: x[g.roots] for j, x in o._from(c, R).items()}
        o.layer(g, label, None, False)
    c = o.poncho(label, under, hem=hem, arm=arm, ease=ease, full=(1.02, 1.10), neck=8.4, slit=0, drop=drop, corner=corner, h=.16, frames=30, thick=.6)
    thatch(c, int(3400 * dense), long, .55)
    if skirt:
        z = Z("navel")
        k = o.skirt(label + "_skirt", under, waist=z, hem=skirt, ease=2.5, flare=12, full=(1.0, 1.12), h=.16, frames=26, thick=.6)
        thatch(k, int(2600 * dense), long, .55, .35)
        o.belt(z - .02, 2.2, "rope", label=label)
    if collar:                                                  # plaited neck rope with its ends tied on the chest
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        P = np.stack([.17 + .60 * np.cos(a), .62 * np.sin(a), 11.0 - .20 * np.cos(a)], 1)
        o.cord(P, .85, mat, closed=True, label=label)
        p = o.spot(0, 10.55)[0]
        for t in (1, -1):
            o.cord(np.array([p + (.0, .02 * t, .22), p + (.05, t * .10, -.05), p + (.02, t * .16, -.55), p + (.0, t * .20, -1.05)]), .45, "rope", label=label)
        o.put(ball(1.1 * CM, "rope", 10, (.8, 1.2, 1)), 0, 10.72, lift=.3, label=label)
    return c


def tail(o, mat="dyed pat=tiger,#c98f2e,#1c1512", length=62, r=2.2, tip="#1c1512", label="tail"):
    """a stuffed tail on the back of the belt"""
    p = o.spot(180, 7.35)[0]
    L = length * CM
    P = path([p + (.02, 0, 0), p + (-.35, .05, -.15), p + (-.62, .12, -.35 * L), p + (-.55, .30, -.75 * L), p + (-.75, .55, -L)], 40)
    k = np.linspace(0, 1, 40)
    g = tube(P, r * CM * (1 - .35 * k) * np.sqrt(np.clip((1.03 - k) * 14, 0, 1)), 14, stuff(mat))
    g.w = {"Pelvis": np.ones(len(g.v))}
    o.layer(g, label, None, False)


# ================================================================ uniforms of straight cut (Japan 1860-1945, China 1911-1949)
def tunic(o, mat="wool #2a3350", hem="seat", collar="stand", height=4.2, collar_mat=None, buttons=5, button="brass", br=.85, pockets=None, pocket=(12, 13, 5), cuff=None, piping=None, straps=None, tabs=None, sleeve=.97, arm=(3, 2.6, 2.2), ease=None, straight=.35, flare=2, belt=None,
          frogs=None, side=0.0, label="tunic", vents=(), **kw):
    """soldier's jacket with a closed front. collar: stand, fall (turned down), None; pockets: heights of the pairs, e.g. ("chest", "hip"); pocket = (width, height, flap) cm; cuff: material of cuffs (or (material, cm)),
    piping: colour of cords along front, collar and cuffs; straps: shoulder straps; tabs: collar patches; frogs = dict(rows, width, mat) braid across the chest; side = cm the buttons sit to the right; belt: height of the belt"""
    zh = Z(hem)
    L = Line(o, [(-1.6 - side, 11.0), (-1.6 - side, zh)])
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=2.0, waist=1.6, hip=2.4), straight=straight, flare=flare, sleeve=sleeve, arm=arm, neck=(6.6, 0), lap=L, lap_kw=dict(under=2.2, up=.35, reach=5), cinch=(belt,) if belt else (), vents=vents,
             **{**dict(full=(1.05, 1.10, 1.05), slack=(1.0, 1.05), shoulder=1.0, box=2.3, seams=("back", "side", "sleeve"), seam=.10, armhole=0), **kw})
    m = stuff(collar_mat or mat)
    if collar == "stand":
        o.collar(c, height, mat=m, lean=.10, thick=.38, open_=.2, edge="neck")
    elif collar == "fall":
        o.collar(c, height * .72, fall=height * 1.15, mat=m, lean=.12, thick=.32, open_=.4, point=1.0, spread=.5)
    for z in pockets or ():
        for s in (1, -1):
            o.pocket(c, s * (8.2 if Z(z) > 8.3 else 9.5), z, *pocket, mat=stuff(mat), button=button, swell=.35)
    if buttons:
        o.row(c, -side, 10.50, (Z(belt) - .55 if belt and zh > 6.4 and False else zh + (.9 if zh < 7.2 else .3)), buttons, button, br)
    if cuff:
        m_, h_ = cuff if isinstance(cuff, tuple) else (cuff, 6)
        o.cuffs(c, h_, stuff(m_), out=.35, flare=.15, thick=.25)
    if piping:
        q = L.on(c, 60, 10.75, zh + .02)
        hug(o, c, q, piping, .16, False, .3, label + "_piping")
    if frogs is not None and frogs is not False:
        o.frogs(c, **{**dict(rows=5, z=(10.45, 8.1), width=(11, 7), mat="silk #1a1a1e", r=.34, button=button), **frogs})
    if straps:
        for s in (1, -1):
            B = np.stack([o.on_arm(c, t_, -90 + 0, s) if False else c.at(np.array([[.12, s * y, 10.9]]))[0][0] * 0 + np.array([.10, s * y, np.interp(y, [.55, 1.35], [10.85, 10.45])]) for y in np.linspace(.62, 1.36, 8) for t_ in (0,)])
            A = c._tree()[0]
            B = np.array([np.array(A.find_nearest(b + (0, 0, .15))[0]) for b in B])
            o.lace(c, B, stuff(straps), 4.4, .3, .12, label + "_straps")
    if tabs:
        for s in (1, -1):
            pass
    return c


def breeches(o, mat="wool #2a3350", ease=3.0, length=.97, tuck=None, stripe=None, label="trousers", waist=8.15, crotch=1.5, **kw):
    """plain uniform trousers; tuck = share of the leg from where puttees, leggings or boots begin; stripe: colour down the side"""
    e = {0: 2, .2: ease, .5: ease * .9, .8: ease * .8, 1: ease * .8}
    length = min(length, tuck + .13) if tuck else length
    ar = [(o.stripe(3.0, "leg"), stuff(stripe))] if stripe else []
    return o.legs(label, stuff(mat), fab(stuff(mat)), waist, length, e, crotch, tuck=tuck, areas=ar, **kw)


# ================================================================ KAZAKH STEPPE
def edging(o, c, mat, width=6.0, edges=("front", "hem", "cuff"), thick=.2, stand=.1):
    """patterned strips sewn along edges; the pattern runs along them"""
    for n in edges:
        for s in ((1, -1) if n in ("front", "cuff") else (None,)):
            for P, N, cl in c.edges(n, s, base=True)[:1]:
                q = path(P, max(20, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .10)), cl)
                if cl:
                    q = np.concatenate([q, q[:1]])
                band(o, c, q, width, mat, stand, thick, label=c.label + "_trim")


def fur(o, c, edges=("front", "hem", "cuff"), color="#6a5238", long=3.2, width=3.0, dense=3.0, label=None, seed=0):
    """fur showing along edges: rows of tufts"""
    q = []
    for e, n in enumerate(edges):
        for P, N, cl in c.edges(n, None, base=True)[:4 if n != "neck" else 1]:
            L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / CM
            if L < 6:
                continue
            for k, x in enumerate(np.linspace(0, width, max(2, int(width / 1.1)))):
                r = RNG(seed + e * 10 + k)
                B = path(P, int(L * dense), cl)
                T = unit(np.gradient(B, axis=0))
                M = o._shell_normals(c, B)
                I = unit(np.cross(M, T))
                far = c._tree()[0]
                if sum(far.find_nearest(p)[3] for p in B[::9] + I[::9] * .15) > sum(far.find_nearest(p)[3] for p in B[::9] - I[::9] * .15):
                    I = -I
                Q, m = c.at(B + I * ((x + r.uniform(-.4, .4, len(B))) * CM)[:, None], c.thick)
                Q0, _ = c.at(B + I * (x + 1.5) * CM, c.thick)
                D = unit(Q - Q0) * .9 + m * (.55 + .25 * (k > 0)) + r.normal(0, .28, (len(B), 3))
                b = blades(Q - m * .1 * CM, D, m, long * (1 - .12 * k), .55, "cotton " + color, 2, .25, seed + k, .3, .25, .05)
                b.w = {j: v[b.roots] for j, v in o._from(c, Q).items()}
                q.append(b)
    if q:
        o.layer(join(q), label or c.label + "_fur", None, False, grow=False)


def chapan(o, mat="dyed #5a2a2c", hem="calf", trim_="dyed pat=horn,#3a1518,#c9a24a,flat size=.55", width=6.0, open_=3.0, sleeve=1.02, arm=(6, 6, 5), belt="navel", collar=3.5, fur_=None, ease=None, flare=9, label="chapan", vents=((90, "knee", 1.5), (-90, "knee", 1.5)), **kw):
    """steppe robe: long, wide, open in front or held by a belt, broad borders with ram's horn ornament (or fur_ = colour: fur edges)"""
    f = [(10.75, open_), ("chest", open_ * .9), ("navel", .25 if belt else open_ * 1.2), ("thigh", 2.5 if belt else open_ * 1.6), (Z(hem), 7 if belt else open_ * 2.2)]
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=4, waist=3.5, hip=4), straight=.9, flare=flare, sleeve=sleeve, arm=arm, neck=(7.2, 0), front=f, cinch=(belt,) if belt else (), vents=vents, **{**dict(h=.14, seams=("back", "sleeve"), full=(1.05, 1.08, 1.08)), **kw})
    if trim_:
        edging(o, c, trim_, width)
        for q in neckline(c):
            band(o, c, q, width * .7, trim_, 1.6 if collar else .2, .3, label=label + "_trim")
    if fur_:
        fur(o, c, ("front", "hem", "cuff"), fur_)
        o.collar(c, 4.5, fall=5.5, mat="wool " + fur_, thick=.9, open_=1.2)
    return c


def kamzol(o, mat="velvet #2a1f4a", hem="hip", trim_="gold", closed=True, buttons=6, button="silver", ease=None, label="waistcoat", neck=(6.8, 4), **kw):
    """sleeveless waistcoat of the steppe, close to the body"""
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=1.6, waist=1.2, hip=2), straight=.2, flare=4, sleeve=None, armhole=.5, neck=neck, front=[(10.9, .05 if closed else 3), (Z(hem), .05 if closed else 4)], **{**dict(seams=("back", "side")), **kw})
    if trim_:
        for e in ("front", "neck", "hem"):
            o.trim(c, e, stuff(trim_), 1.6, thick=.15)
    if buttons and closed:
        o.row(c, 0, 10.75 - neck[1] * CM - .1, Z(hem) + .35, buttons, button, .8)
    return c


def shirt(o, mat="asa #d9d0ba", hem="seat", sleeve=.97, arm=(5, 5, 4), collar=None, neck=(7, 0), closing=None, label="shirt", ease=None, **kw):
    """plain straight shirt of cotton or hemp under other clothes or alone. closing: None, "front" (loops), "side" (Chinese, over the right breast)"""
    if closing:
        return magua(o, mat, hem, sleeve, arm, collar, closing=closing, label=label, ease=ease or dict(chest=3.5, waist=3.5, hip=3.5), **{**dict(slits=((90, "hip", .8), (-90, "hip", .8))), **kw})
    c = gown(o, label, mat, hem=hem, ease=ease or dict(chest=3, waist=3, hip=3), straight=.8, sleeve=sleeve, arm=arm, neck=neck, **kw)
    if collar:
        o.collar(c, collar, mat=stuff(mat), lean=.08, thick=.3)
    return c


# ================================================================ whole men: DRESS[name] = (function, hat, shoes)
DRESS, JAPAN = {}, []


def costume(names, hat=None, shoes=None, jp=False):
    def put(fn):
        for n in names.split(","):
            DRESS[n.strip()] = (fn, hat, shoes)
            if jp:
                JAPAN.append(n.strip())
        return fn
    return put


def wear(o, name, hat=True, shoes=True, **colours):
    """dresses a whole man in one of DRESS and returns {piece: Cloth}. On a Soldier also the usual hat and shoes (hat=False, shoes=False: choose your own)"""
    if name not in DRESS:
        raise KeyError("no dress '%s'; there are: %s" % (name, ", ".join(DRESS)))
    fn, h, b = DRESS[name]
    g = fn(o, **colours) or {}
    if hasattr(o, "fights"):                                    # a Soldier
        if hat and h:
            o.hat(h[0], **h[1])
        if shoes and b:
            o.shoes(b[0], **b[1])
    return g


@costume("samurai", None, ("waraji", {}), True)
def d_samurai(o, robe="dyed #55606e", skirt="dyed pat=stripe,#4a4640:5,#5c564c:1", coat=None, crest="mitsudomoe", sash="kinu #2b2a30"):
    g = dict(robe=kosode(o, robe))
    obi(o, sash, knot=None)
    g["skirt"] = hakama(o, skirt)
    if coat:
        g["coat"] = haori(o, coat, crest=crest)
    return g


@costume("shinsengumi", ("hachigane", {}), ("waraji", dict(legs="kyahan")), True)
def d_shinsengumi(o, robe="asa #3f4754", skirt="dyed #6b665c", coat="asa #7fa8c0", teeth="asa #e6e2d6"):
    g = dict(robe=kosode(o, robe, sode=None, arm=(4, 4, 3)))
    obi(o, "kinu #2b2a30", knot=None)
    g["skirt"] = hakama(o, skirt, hem=1.0)
    g["coat"] = haori(o, coat, mountains_=teeth)
    return g


@costume("satsuma, shizoku", ("hachimaki", {}), ("waraji", dict(legs="kyahan")), True)
def d_satsuma(o, robe="dyed pat=kasuri,#2c3a55,#c8c4b4", skirt="dyed pat=stripe,#57534a:4,#6a655a:1", sash="kinu #c9c2ae", cord="cotton #e8e4d6"):
    g = dict(robe=kosode(o, robe, sode=None, arm=(5, 5, 6), sleeve=.80, layers=("cotton #e8e4d8",)))
    obi(o, sash, knot="bow")
    g["skirt"] = hakama(o, skirt, hem=1.7, width=(12, 7))
    if cord:
        tasuki(o, cord)
    return g


@costume("onmitsu, shinobi", ("zukin", {}), ("jikatabi", {}), True)
def d_onmitsu(o, robe="dyed #23262f", skirt="dyed #262932", sash="dyed #1b1c22"):
    g = dict(robe=kosode(o, robe, sode=None, arm=(3, 3, 2), sleeve=.92, hem=6.0, layers=("asa #3a3d44",)))
    g["skirt"] = kobakama(o, skirt, shin=True, ease=7)
    obi(o, sash, height=5.5, knot="kai")
    tekko(o, sash, ties="cotton #3a3c44")
    return g


@costume("ashigaru", ("jingasa", {}), ("waraji", dict(legs="kyahan")), True)
def d_ashigaru(o, robe="dyed pat=komon,#4a5a74,#c4c0b0", skirt="asa #6b6350", sash="asa #8a7c5c"):
    """under the armour of foot soldiers (okashi gusoku) and of riders"""
    g = dict(robe=kosode(o, robe, sode=None, arm=(3, 3, 1.5), sleeve=.95, hem=6.2))
    g["skirt"] = kobakama(o, skirt, ease=7)
    obi(o, sash, height=4.5, knot=None)
    tekko(o)
    return g


@costume("ikki, farmer", ("sugegasa", {}), ("waraji", {}), True)
def d_ikki(o, robe="dyed pat=boro,#2f3e57,#4a5a74", trousers="asa #4a5468", cape="straw #b39a5e", patches=4):
    g = dict(trousers=momohiki(o, trousers, length=.80))
    g["robe"] = kosode(o, robe, hem=5.6, sode=(7, 10), rag=.35, holes=2, layers=("asa #b8ad92",))
    if patches:
        mend(o, g["robe"], patches)
    obi(o, "asa #6d6350", height=5, knot="kai")
    if cape:
        g["cape"] = straw(o, "waist", cape, arm=.42)
    return g


@costume("wokou, sailor", ("hachimaki", {}), ("bare", dict(dirt=.3)), True)
def d_wokou(o, robe="dyed #7a4a3a", sash="asa #c8bfa4"):
    fundoshi(o)
    g = dict(robe=kosode(o, robe, hem=5.5, sode=None, sleeve=.62, arm=(5, 6, 6), v=17, layers=(), rag=.3))
    obi(o, sash, height=6, knot="kai")
    return g


@costume("denshutai", ("nirayama", {}), ("ankle boot", dict(legs="gaiters")), True)
def d_denshutai(o, coat="rasha #26304c", trousers="rasha #d9d5c6", facing_="rasha #b8322a"):
    g = dict(trousers=breeches(o, trousers), coat=tunic(o, coat, buttons=7, cuff=(facing_, 4), collar_mat=facing_))
    o.belt("navel", 4.5, "leather #1c1512")
    return g


@costume("boshin", ("shaguma_black", {}), ("waraji", dict(legs="kyahan")), True)
def d_boshin(o, coat="rasha #1f1f22", trousers="rasha #222226", sash="cotton #ded8c6", brocade="kinran #8c2a24"):
    g = dict(trousers=breeches(o, trousers, ease=6, crotch=3, tuck=.6), coat=tunic(o, coat, sleeve=.92, arm=(5, 5, 7), buttons=5, height=3.4))
    obi(o, sash, height=8, knot="kai")
    if brocade:
        kingire(o, g["coat"], 1, brocade)
    return g


@costume("meiji cavalry", ("meiji_cap", {}), ("riding boot", dict(spurs="steel")), True)
def d_meiji(o, coat="rasha #232c48", trousers="rasha #9c2a22", stripe="rasha #2f4a34", braid="silk #c9a24a", facing_="rasha #9c2a22"):
    g = dict(trousers=breeches(o, trousers, tuck=.55, stripe=stripe), coat=tunic(o, coat, frogs=dict(mat=braid), buttons=0, collar_mat=facing_, cuff=(facing_, 5)))
    return g


@costume("bokudan", ("bokuzukin", {}), ("jikatabi", {}), True)
def d_bokudan(o, robe="dyed pat=kasuri,#39415a,#b8b4a4", trousers="dyed pat=stripe,#3a3d48:4,#5a5c62:1", tag="山中"):
    g = dict(robe=kosode(o, robe, hem=6.2, sode=None, sleeve=.94, arm=(4, 4, 2), layers=("cotton #e8e4d8",)))
    g["trousers"] = monpe(o, trousers)
    himo(o, 8.05, 2.6, trousers, knot="bow")
    if tag:
        patch(o, g["robe"], 9.5, 9.45, 7, 7, badge(tag, "#e6e0ce", "#1a1816", "#e6e0ce", "", 8, "", False), stitch="#8a8474", label="tag")
    return g


@costume("tang bing", ("qing_winter", {}), ("chinese boot", {}))
def d_tangbing(o, robe="dyed #b98a80", jacket="dyed #26241f", trousers="dyed #7f98b8"):
    g = dict(trousers=kuzi(o, trousers, tuck=.55), robe=changpao(o, robe, hem="knee", belt="navel", hoof=trousers))
    o.belt("navel", 4, "leather #2a1a12")
    g["jacket"] = magua(o, jacket, hem="hip", sleeve=.55, border=[("dyed #8c4a44", 0, 1.5)])
    return g


@costume("green standard", ("qing_straw", {}), ("chinese boot", {}))
def d_green(o, robe="dyed #c09a90", coat="dyed #3a5f94", border="dyed #6a4424", line="dyed #c9a24a", sign="兵"):
    return dict(robe=changpao(o, robe, hem="calf"), coat=brave(o, coat, border, sign, lines=[(line, 5.2, 6.4)] if line else (), sleeve=.55, hem="thigh"))


@costume("xiang brave, brave", ("qing_wrap", {}), ("cloth shoe", dict(legs="leg wraps")))
def d_brave(o, trousers="dyed #2c3850", shirt_="asa #b7b09c", coat="dyed #2c4a72", border="dyed #9c2f26", sign="勇", small="湘軍"):
    return dict(trousers=kuzi(o, trousers, tuck=.6), shirt=shirt(o, shirt_, closing="side"), coat=brave(o, coat, border, sign, small))


@costume("tiger man", ("tiger_hood", {}), ("cloth shoe", {}))
def d_tiger(o, coat="dyed pat=tiger,#d09a34,#1c1512", tail_=True):
    g = dict(trousers=kuzi(o, coat), coat=magua(o, coat, hem="hip", sleeve=1.0, arm=(4, 4, 3)))
    o.belt("navel", 4, "cotton #1c1512")
    if tail_:
        tail(o, coat)
    return g


@costume("tuanlian", ("douli", {}), ("waraji", {}))
def d_tuanlian(o, trousers="dyed #39404c", shirt_="asa #b8ae94", vest="padded #3a3f4a gap=5", sash="cotton #6b2a22"):
    g = dict(trousers=kuzi(o, trousers, length=.72, tie=None), shirt=shirt(o, shirt_, closing="side"))
    if vest:
        g["vest"] = magua(o, vest, hem="hip", sleeve=None, armhole=1.5, knots=5)
    o.belt("navel", 5, stuff(sash))
    return g


@costume("banner robe", ("qing_winter", {}), ("chinese boot", {}))
def d_banner(o, robe="kinu #2b3f66", cuff="kinu #7f98b8", belt="silk #c9a24a"):
    """riding robe of the Eight Banners, also under the armour"""
    g = dict(robe=changpao(o, robe, hem="calf", hoof=cuff, belt="navel", slits=(0, 180, 90, -90), slit="seat"))
    o.belt("navel", 4, belt)
    return g


@costume("imperial guard, solon hunter", ("qing_winter", {}), ("chinese boot", {}))
def d_guard(o, robe="dyed #34302a", under_="kinu #7f98b8", skirt="deer #b8986a", belt="leather #3a2618"):
    """guards and hunters as painted in 1760: dark jacket, deer-skin war skirt in two halves. A hunter: robe="deer #a07a50" """
    g = dict(robe=changpao(o, robe, hem="knee", belt="navel"), skirt=zhanqun(o, skirt))
    o.belt("navel", 4.5, belt)
    return g


@costume("boxer", ("boxer", {}), ("cloth shoe", {}))
def d_boxer(o, trousers="dyed #2c3448", shirt_="asa #c8bfa6", red="cotton #a3201c", sign="神"):
    g = dict(trousers=kuzi(o, trousers, tie=red), shirt=shirt(o, shirt_, closing="side", hem="hip"))
    if sign:
        dudou(o, g["shirt"], char=sign)
    o.sash("navel", 11, red)
    o.hang(68, "navel", 38, 9, red)
    return g


@costume("big sword", ("field_cap", {}), ("cloth shoe", dict(legs="puttees")))
def d_bigsword(o, coat="dyed #6d7480", trousers=None, belt="leather #4a3020"):
    g = dict(trousers=breeches(o, trousers or coat, tuck=.6), coat=tunic(o, coat, collar="fall", pockets=("chest", "hip"), button="iron", arm=(3.5, 3.5, 3)))
    o.belt("navel", 4.5, belt)
    return g


@costume("eighth route", ("towel", {}), ("cloth shoe", dict(legs="leg wraps")))
def d_eighth(o, coat="padded #6a7280 gap=5", trousers="padded #6a7280 gap=5", belt="leather #4a3020"):
    g = dict(trousers=kuzi(o, trousers, tuck=.6), coat=padded(o, coat))
    o.belt("navel", 4.5, belt)
    return g
