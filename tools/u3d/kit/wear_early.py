"""Clothes of Europe and its colonies, about 1450-1715. See GUIDE_early.md.
o = Outfit(Body("average")); d = doublet(o, "#5a3a28", style="soldier"); breeches(o, "#6b5a44"); band(o, lace=4); bandolier(o); o.dress(f)
attire(o, "musketeer of the guard", main="#23407a") dresses a whole man. Every garment is one call and returns its Cloth, so that others can add trims.
Widths and lengths in cm, heights as names or units, angles in degrees (0 front, 90 left): as in garment.py. Colours: "#7a1f22" or a full material text.
wear = 0 new .. .3 in service .. .6 shabby .. 1 rags (from .7 on hems are torn and patches appear)."""
import math, os
import numpy as np
import bpy
from . import mat
from .core import *
from .skin import neighbours, spread, step
from .drape import Cloth, clip, FABRIC
from .garment import Z, lin, thicken, hull2, weld_at
from .mat import rgb, shade, toward
ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "art")
TAU, UP = 2 * np.pi, np.array([0, 0, 1.0])
LINEN = "linen #e6dfcc"


def RNG(seed=0):
    return np.random.default_rng(abs(int(seed)) * 2 + (seed < 0))


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def wob(x, seed=0, n=5, lo=.4, hi=2.6):
    """soft random waves of x, about -1..1"""
    r = RNG(seed)
    k, p, a = r.uniform(lo, hi, n), r.uniform(0, TAU, n), r.uniform(.5, 1, n)
    return sum(a[i] * np.sin(k[i] * np.asarray(x, float) + p[i]) for i in range(n)) / a.sum() * 1.4


def facing(g, D):
    """turns the faces so that they look along D (one direction, or one per point)"""
    return g if (g.normals() * D).sum() >= 0 else g.flip()


# ================================================================ drawn patterns (made once, kept in art/early_*.png)
def cells(w, h, px=36):
    return np.meshgrid((np.arange(int(w * px)) + .5) / px, (np.arange(int(h * px)) + .5) / px)


def curve(X, Y, P, w):
    """1 inside a line of half width w (number or one per point) along the points P"""
    P = np.asarray(P, float)
    w = np.broadcast_to(np.asarray(w, float), len(P))
    f = np.full(X.shape, 9.0)
    for (a, b), (c, d), u, v in zip(P[:-1], P[1:], w[:-1], w[1:]):
        t = np.clip(((X - a) * (c - a) + (Y - b) * (d - b)) / max((c - a) ** 2 + (d - b) ** 2, 1e-9), 0, 1)
        f = np.minimum(f, np.hypot(X - a - (c - a) * t, Y - b - (d - b) * t) - (u + (v - u) * t))
    return f


def leaf(X, Y, x, y, l, w, a):
    """a pointed leaf from (x, y) in direction a (degrees)"""
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    u, v = ((X - x) * c + (Y - y) * s) / l, (-(X - x) * s + (Y - y) * c)
    return np.where((u > 0) & (u < 1), np.abs(v) - w * np.sin(np.pi * np.clip(u, 0, 1) ** .8), np.hypot(np.minimum(u, 0) + np.maximum(u - 1, 0), v / l) * l)


def d_lace(w=6.0, h=7.0):
    """bobbin lace: a scallop with a palmette, clothwork joined by fine bars; the outer edge is below"""
    X, Y = cells(w, h)
    f, m = np.full(X.shape, 9.0), lambda *a: np.minimum.reduce(a)
    for o in (-w, 0, w):
        x = X - o - w / 2
        edge = 3.15 - 2.75 * np.clip(1 - (x / (w / 2)) ** 2, 0, 1) ** .5      # height of the scalloped rim
        rim = np.where(np.abs(x) <= w / 2, np.abs(Y - edge - .28) - .26, 9)
        f = m(f, rim, np.hypot(x, Y - 3.6) - .42)
        for i in range(7):
            a = -90 + (i - 3) * 27
            l = 2.6 - .16 * abs(i - 3)
            p = leaf(x, Y, .5 * np.cos(np.radians(a)), 3.6 + .5 * np.sin(np.radians(a)), l, .40, a)
            f = m(f, np.maximum(p, .055 - np.abs(p + .23)))
        for s in (1, -1):
            f = m(f, leaf(x, Y, s * .25, 4.2, 2.3, .36, 90 - s * 48), leaf(x, Y, s * .2, 4.3, 1.5, .28, 90 - s * 14), np.hypot(x - s * 2.9, Y - 4.0) - .34)
        for i in range(9):                                      # small loops outside the rim
            q = (i - 4) / 4.4 * w / 2
            f = m(f, np.abs(np.hypot(x - q, Y - (3.15 - 2.75 * max(1 - (q / (w / 2)) ** 2, 0) ** .5) + .12) - .13) - .05)
    inside = np.minimum(Y - (3.15 - 2.75 * np.clip(1 - ((X % w - w / 2) / (w / 2)) ** 2, 0, 1) ** .5), 5.9 - Y)
    net = np.minimum(np.abs((X * .5 + Y * .866) % .62 - .31), np.minimum(np.abs((X * .5 - Y * .866) % .62 - .31), 9)) - .04
    f = m(f, np.where(inside > 0, net, 9), np.where(Y > 6.0, np.maximum(np.abs(Y - 6.5) - .5, .1 - np.hypot(X % .5 - .25, Y - 6.35)), 9))
    return np.clip(.5 - f * 26, 0, 1), w / h


def d_damask(w=9.0, h=15.0):
    """pomegranates in pointed ovals, half drop repeat"""
    X, Y = cells(w, h, 24)
    f = np.full(X.shape, 9.0)
    for ox, oy in [(a * w + b * w / 2, c * h + b * h / 2) for a in (-1, 0, 1) for c in (-1, 0, 1) for b in (0, 1)]:
        x, y = X - ox, Y - oy
        a = np.abs(x)
        t = y / (h / 2)
        og = w / 4 * (1 + np.cos(np.pi * np.clip(t, -1, 1)))
        f = np.minimum(f, np.where(np.abs(t) < 1, np.abs(a - og) - .22 - .12 * np.sin(np.abs(t) * 24), 9))
        f = np.minimum(f, np.maximum(np.hypot(a / 1.0, (y + .3) / 1.35) - 1.05, .12 - np.abs((x + y) % .7 - .35)))
        for b, l, k in ((90, 2.6, .5), (62, 2.7, .5), (34, 2.5, .48), (4, 2.1, .42), (-30, 1.9, .4), (-62, 2.0, .4)):
            r = np.radians(b)
            p = leaf(a, y + .3, 1.15 * np.cos(r), 1.5 * np.sin(r), l, k, b)
            f = np.minimum(f, np.maximum(p, .05 - np.abs(p + .28)))
    return np.clip(.5 - f * 14, 0, 1), w / h


def d_scroll(w=9.0, h=5.0):
    """running vine with spirals, leaves and flowers between two borders"""
    X, Y = cells(w, h, 40)
    f = np.full(X.shape, 9.0)
    for o in (-w, 0, w):
        t = np.linspace(0, w, 40)
        f = np.minimum(f, curve(X, Y, np.stack([o + t, h / 2 + .95 * np.sin(t / w * TAU)], 1), .10))
        for k, s in ((.25, -1), (.75, 1)):
            u = np.linspace(0, 1, 34)
            cx, cy = o + w * k, h / 2 - s * .30
            r, a = 1.25 * (1 - .78 * u), np.pi / 2 * -s + s * u * 9.2
            f = np.minimum(f, curve(X, Y, np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1), .10 - .03 * u))
            f = np.minimum(f, np.hypot(X - cx, Y - cy) - .26)
            for b in range(6):
                f = np.minimum(f, leaf(X, Y, cx + .30 * np.cos(b * 1.047), cy + .30 * np.sin(b * 1.047), .42, .15, b * 60))
            for b, l in ((20, 1.0), (75, .9), (130, 1.0), (185, .8)):
                q = np.radians(b) * s
                f = np.minimum(f, leaf(X, Y, cx + 1.18 * np.cos(q), cy + 1.18 * np.sin(q), l, .22, np.degrees(q) + 30 * s))
    for y in (.32, h - .32):
        f = np.minimum(f, np.abs(Y - y) - .14)
    return np.clip(.5 - f * 22, 0, 1), w / h


DRAW = dict(lace=d_lace, damask=d_damask, scroll=d_scroll)


def drawing(name):
    """the picture of a pattern (grey, 0..1) and its width : height"""
    f = os.path.join(ART, "early_%s_v2.png" % name)
    a, ratio = None, dict(lace=6 / 7, damask=9 / 15, scroll=9 / 5)[name]
    if not os.path.exists(f):
        os.makedirs(ART, exist_ok=True)
        a, ratio = DRAW[name]()
        im = bpy.data.images.new("early", a.shape[1], a.shape[0], alpha=False)
        im.pixels.foreach_set(np.stack([a, a, a, a * 0 + 1], -1).astype(np.float32).ravel())
        im.filepath_raw, im.file_format = f, "PNG"
        im.save()
        bpy.data.images.remove(im)
    im = bpy.data.images.load(f, check_existing=True)
    im.colorspace_settings.name = "Non-Color"
    return im, ratio


def tex(n, name, vec):
    im, _ = drawing(name)
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension = im, "REPEAT"
    n.t.links.new(vec, t.inputs[0])
    return t.outputs[0]


# ================================================================ materials of this module, by description: "buff #c49a58", "lace", "galoon #caa24a metal=1"
OWN, FAB = {}, dict(buff="hide", pinked="silk", striped="wool", damask="brocade", arrows="wool", kersey="wool")


def m_buff(name, c="#c39a5c", wear=.35, dirt=.35, seed=0, rough=.86, crease=1.0, **kw):
    """oil-tanned buff leather: thick, napped, cloudy, dark where hands and straps rub, pale and open at cut edges"""
    n = mat.Net(name)
    c = rgb(c)
    big, mid = n.noise(.8, 5, .6, seed=seed), n.noise(3.4, 6, .68, dist=.5, seed=seed + 1)
    col = n.mix(n.ramp(big, .3, .7), shade(c, .74), shade(c, 1.16))
    col = n.mix(n.math("MULTIPLY", n.ramp(mid, .46, .72), .45), col, toward(shade(c, .62), rgb("#5a3517"), .3))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(1.3, 6, .75, dist=1.0, seed=seed + 7), .55, .75), .25 + dirt * .6), col, toward(shade(c, .42), rgb("#3a2a1c"), .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .04, .45), .3 + wear * .6), col, toward(shade(c, 1.45), (.72, .6, .42), .45))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .03, .5), .65), col, shade(c, .34))
    col = mat.grime(n, col, dirt, seed)
    folds = n.voronoi(2.6, vec=n.rest((1, 1, 1.7), seed), feature="DISTANCE_TO_EDGE")
    nm = n.bump(n.ramp(folds, 0, .16), .22 * crease, .035)
    nm = n.bump(mid, .35, .05, nm)
    nm = n.bump(n.noise(46, 4, .8, seed=seed), .4, .012, nm)
    return n.finish(col, n.math("ADD", rough - .08, n.math("MULTIPLY", n.math("SUBTRACT", 1, mid), .16)), 0, nm, Sheen_Weight=.22, Sheen_Roughness=.5, Sheen_Tint=toward(shade(c, 1.5), (.9, .85, .7), .3), Specular_IOR_Level=.28)


def m_lace(name, c="#ece6d8", metal=0.0, dirt=.1, **kw):
    """lace with real holes; uv: v 0 (outer edge) .. 1 over the band, u in band widths"""
    n = mat.Net(name)
    c = rgb(c)
    v = n.put("ShaderNodeMapping", None, Vector=n.uv(1.0), Scale=(1 / drawing("lace")[1], 1, 1))
    a = tex(n, "lace", v)
    col = n.mix(n.ramp(n.noise(2.2, 4), .3, .7), shade(c, .86), shade(c, 1.08))
    col = mat.grime(n, col, dirt)
    nm = n.bump(a, .5, .02)
    nm = n.bump(n.noise(70, 2, .6), .35, .01, nm)
    m = n.finish(col, .45 if metal else .85, metal * .9, nm, Alpha=n.ramp(a, .38, .62), Sheen_Weight=0 if metal else .2)
    return m


def m_two(name, c="#7a1f22", over="#caa24a", art="damask", size=9.0, band=0.0, metal=0.0, gloss=.35, wear=.3, dirt=.25, relief=.5, seed=0, **kw):
    """a drawn pattern woven or embroidered in a second colour. size: width of one repeat in cm on cloth; band=1: runs along a strap (uv: v 0..1 across, u in strap widths)"""
    n = mat.Net(name)
    c, d = rgb(c), rgb(over)
    r = drawing(art)[1]
    k = (1 / r, 1, 1) if band else (13.46 / size, 13.46 / size * r, 1)
    a = n.ramp(tex(n, art, n.put("ShaderNodeMapping", None, Vector=n.uv(1.0), Scale=k)), .3, .7)
    big = n.noise(1.2, 5, .6, seed=seed)
    wo = n.math("MULTIPLY", n.ramp(n.noise(5, 6, .75, seed=seed + 2), .5, .72), wear)
    base = n.mix(n.ramp(big, .3, .7), shade(c, .8), shade(c, 1.15))
    top = n.mix(n.ramp(n.noise(9, 4, .7, seed=seed + 1), .3, .7), shade(d, .7), shade(d, 1.2))
    f = n.math("MULTIPLY", a, n.math("SUBTRACT", 1, n.math("MULTIPLY", wo, .7)))
    col = n.mix(f, base, top)
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .04, .5), .5), col, shade(c, .4))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(a, relief, .025)
    nm = n.bump(n.wave(26, n.uv(1.0, .4), "X", .5), .16, .01, nm)
    return n.finish(col, n.mix(f, (.8,) * 3, (gloss,) * 3), n.math("MULTIPLY", f, metal), nm, Sheen_Weight=.25, Sheen_Tint=shade(c, 1.4))


def m_galoon(name, c="#c9a24a", metal=1.0, wear=.3, pitch=.055, dirt=.2, seed=0, **kw):
    """woven braid of gold, silver or wool: herringbone ribs"""
    n = mat.Net(name)
    c = rgb(c)
    u, v = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=n.uv(1.0)) for k in (0, 1))
    h = n.math("PINGPONG", n.math("ADD", n.math("MULTIPLY", v, 1 / pitch), n.math("PINGPONG", n.math("MULTIPLY", u, 1.3 / pitch), 1.0)), .5)
    h = n.ramp(h, .03, .4)
    big = n.noise(3, 5, .7, seed=seed)
    col = n.mix(h, shade(c, .38), n.mix(n.ramp(big, .3, .7), shade(c, .8), shade(c, 1.2)))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(4, 6, .7, seed=seed + 1), .5, .75), wear * .6), col, shade(c, .4))
    col = mat.grime(n, col, dirt, seed)
    return n.finish(col, .42 if metal else .85, metal * .85, n.bump(h, .7, .02), Specular_IOR_Level=.5 if metal else .25, Sheen_Weight=0 if metal else .3)


def m_striped(name, c="#c9a13a", over="#1b1a1c", width=3.0, share=.5, kind="wool", dirt=.25, wear=.3, seed=0, **kw):
    """stripes along the garment; width of a pair in cm, share of the second colour"""
    n = mat.Net(name)
    c, d = rgb(c), rgb(over)
    u = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(1.0))
    s = n.math("PINGPONG", n.math("MULTIPLY", u, 13.46 / width), .5)
    f = n.ramp(s, share / 2 - .015, share / 2 + .015, 1, 0, False)
    big = n.noise(.9, 4, .6, seed=seed)
    col = n.mix(f, n.mix(n.ramp(big, .3, .7), shade(c, .82), shade(c, 1.12)), n.mix(n.ramp(big, .3, .7), shade(d, .82), shade(d, 1.12)))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, shade(c, .3))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(n.noise(60, 3, .7, seed=seed), .3, .012)
    return n.finish(col, .55 if kind == "silk" else .92, 0, nm, Sheen_Weight=.3, Sheen_Tint=shade(c, 1.4), Specular_IOR_Level=.4 if kind == "silk" else .22)


def m_pinked(name, c="#4a2c2a", over="#c9a35a", size=1.6, length=.62, gloss=.5, dirt=.2, wear=.3, seed=0, **kw):
    """satin or fine leather with rows of tiny slanting cuts that show the lining; size: distance of the cuts in cm"""
    n = mat.Net(name)
    c, d = rgb(c), rgb(over)
    q = n.put("ShaderNodeMapping", None, Vector=n.uv(1.0), Scale=(13.46 / size,) * 3)
    x, y = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=q) for k in (0, 1))
    row = n.math("FLOOR", y)
    odd = n.math("MODULO", n.math("ABSOLUTE", row), 2.0)
    fx = n.math("SUBTRACT", n.math("FRACT", n.math("ADD", x, n.math("MULTIPLY", odd, .5))), .5)
    fy = n.math("SUBTRACT", n.math("FRACT", y), .5)
    sg = n.math("SUBTRACT", n.math("MULTIPLY", odd, 2), 1)
    a = n.math("ADD", n.math("MULTIPLY", fx, .77), n.math("MULTIPLY", n.math("MULTIPLY", fy, .64), sg))
    b = n.math("SUBTRACT", n.math("MULTIPLY", fy, .77), n.math("MULTIPLY", n.math("MULTIPLY", fx, .64), sg))
    e = n.math("SQRT", n.math("ADD", n.math("POWER", n.math("DIVIDE", a, .13), 2), n.math("POWER", n.math("DIVIDE", b, length / 2), 2)))
    f = n.ramp(e, .75, 1.0, 1, 0)
    lip = n.math("MULTIPLY", n.ramp(e, .9, 1.25, 0, 1), n.ramp(e, 1.25, 1.9, 1, 0))
    big = n.noise(.9, 4, .6, seed=seed)
    col = n.mix(n.ramp(big, .3, .7), shade(c, .8), shade(c, 1.18))
    col = n.mix(n.math("MULTIPLY", lip, .35), col, shade(c, 1.9))
    col = n.mix(f, col, shade(d, .8))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .05, .6), .5), col, shade(c, .4))
    col = mat.grime(n, col, dirt, seed)
    nm = n.bump(n.math("SUBTRACT", lip, f), .6, .03)
    nm = n.bump(n.noise(2.2, 5, .55, dist=.6, seed=seed + 5), .18, .1, nm)
    return n.finish(col, gloss, 0, nm, Sheen_Weight=.25, Sheen_Tint=shade(c, 1.5), Specular_IOR_Level=.45)


def m_arrows(name, c="#8c1d1f", a="#1f2f55", b="#d8b85a", d="#e6dcc0", e="#2f4a30", size=4.0, dirt=.2, **kw):
    """finger-woven sash (ceinture flechee): zigzag arrows in several colours; uv: v 0..1 across, u in sash widths"""
    n = mat.Net(name)
    u, v = (n.put("ShaderNodeSeparateXYZ", None, k, Vector=n.uv(1.0)) for k in (0, 1))
    z = n.math("PINGPONG", n.math("MULTIPLY", v, size), .5)
    s = n.math("FRACT", n.math("ADD", n.math("MULTIPLY", u, 2.4), n.math("MULTIPLY", z, 1.15)))
    col = rgb(c)
    for x0, x1, q in ((.0, .10, d), (.10, .26, a), (.26, .33, b), (.50, .57, b), (.57, .74, e), (.74, .80, d)):
        f = n.math("MULTIPLY", n.ramp(s, x0, x0 + .012, 0, 1, False), n.ramp(s, x1, x1 + .012, 1, 0, False))
        col = n.mix(f, col, rgb(q))
    mid = n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", v, .5)), .09, .10, 1, 0, False)
    col = n.mix(mid, col, rgb(c))
    w = n.wave(20, n.put("ShaderNodeCombineXYZ", None, X=n.math("ADD", u, n.math("MULTIPLY", z, .8)), Y=v), "X", .4)
    col = n.mix(n.math("MULTIPLY", w, .3), col, (.02, .015, .012))
    col = mat.grime(n, col, dirt)
    return n.finish(col, .95, 0, n.bump(w, .6, .02), Sheen_Weight=.3)


def m_kersey(name, c="#7a6a52", wear=.3, dirt=.3, seed=0, twill=1.0, fleck=.5, **kw):
    """coarse country cloth: twill lines, uneven dye, nubs and stray fibres"""
    n = mat.Net(name)
    c = rgb(c)
    big, mid = n.noise(.6, 5, .62, seed=seed), n.noise(5, 5, .7, seed=seed + 1)
    col = n.mix(n.ramp(big, .3, .7), shade(c, .76), shade(c, 1.18))
    col = n.mix(n.math("MULTIPLY", n.ramp(mid, .4, .75), .35), col, shade(c, .62))
    nub = n.ramp(n.noise(34, 3, .7, vec=n.rest((1, 1, .35), seed)), .62, .72)
    col = n.mix(n.math("MULTIPLY", nub, .35 * fleck), col, toward(shade(c, 2.0), (.7, .65, .55), .4))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .02, .45), .15 + wear * .6), col, toward(shade(c, 1.5), (.5, .45, .36), .35))
    col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .04, .55), .55), col, shade(c, .42))
    col = mat.grime(n, col, dirt, seed)
    tw = n.wave(15, n.uv(1.0, .8), "X", .8)
    nm = n.bump(tw, .22 * twill, .014)
    nm = n.bump(n.noise(48, 4, .8, seed=seed), .45, .014, nm)
    nm = n.bump(n.noise(2.0, 5, .55, dist=.6, seed=seed + 5), .28, .1, nm)
    return n.finish(col, .96, 0, nm, Sheen_Weight=.34, Sheen_Roughness=.45, Sheen_Tint=toward(shade(c, 1.5), (.8, .8, .75), .35), Specular_IOR_Level=.18)


def m_strand(name, c="#4a3424", rough=.6, **kw):
    """threads and hairs; the tint of the points varies them"""
    n = mat.Net(name)
    c = rgb(c)
    return n.finish(n.mix(n.noise(4, 3), shade(c, .72), shade(c, 1.25)), rough, 0, None, Specular_IOR_Level=.35, Sheen_Weight=.2, Sheen_Tint=shade(c, 1.6))


OWN.update(buff=m_buff, lace=m_lace, damask=m_two, embroidered=lambda nm, c="#6e1a1d", **k: m_two(nm, c, **{**dict(art="scroll", band=1, metal=.8, gloss=.4, relief=.9), **k}), galoon=m_galoon,
           striped=m_striped, pinked=m_pinked, arrows=m_arrows, kersey=m_kersey, strand=m_strand)


def stuff(m, wear=None, base="broadcloth"):
    """a material text that mat.py understands: '#7a1f22' becomes base cloth, kinds of OWN are registered, wear and dirt are added when they are not given"""
    if m in mat.DEFINED:
        return m
    m = base + " " + m if m[0] == "#" else m
    if wear is not None and m.split()[0] not in ("picture", "gold", "silver", "brass", "steel", "strand"):
        m += "" if "wear=" in m else " wear=%.2f" % (.08 + wear * .85)
        m += "" if "dirt=" in m else " dirt=%.2f" % (.04 + min(wear, 1) * .95)
    w = m.split()
    if w[0] in OWN and m not in mat.DEFINED:
        c, kw = [x for x in w[1:] if x[0] == "#"], {}
        for x in w[1:]:
            if "=" in x:
                k, v = x.split("=", 1)
                try:
                    v = float(v)
                except ValueError:
                    pass
                kw[k] = v
        mat.define(m, lambda nm: OWN[w[0]](nm, **({"c": c[0]} if c else {}), **kw))
    if w[0] in OWN:
        mat.make(m)                                             # at once: a stand-in made by Part.through() would keep the name
    return m


def fab(m, other="broadcloth"):
    """the cloth (weight, stiffness) a material text behaves like"""
    k = m.split()[0]
    return FAB.get(k, k if k in FABRIC else other)


def hexof(m, other="#8a7a62"):
    return next((x for x in m.split() if x[0] == "#"), other)


def tone(m, f):
    """the same cloth lighter (f > 1) or darker"""
    h = hexof(m)
    c = [min(255, int(int(h[i:i + 2], 16) * f)) for i in (1, 3, 5)] if len(h) == 7 else [128] * 3
    r = m.replace(h, "#%02x%02x%02x" % tuple(c)) if h in m else m
    return stuff(r) if r.split()[0] in OWN else r


# ================================================================ tools on the body and on garments
def limb_len(o, limb):
    a, b, c = o.arm_axis() if limb == "arm" else o.leg_axis()
    return np.linalg.norm(b - a) + np.linalg.norm(c - b)


def place(o, P, limb):
    """degrees round, length along from the top (units), radius, belongs to the part. limb: arm, leg or trunk"""
    if limb == "trunk":
        return o.angle(P), 10.9 - P[:, 2], np.full(len(P), 1.15), ~o.is_arm(P) & (P[:, 2] < 10.6)
    t, a, r = o.limb_place(P, limb)
    on = o.is_arm(P) if limb == "arm" else (P[:, 2] < 8.2) & ~o.is_arm(P)
    return a, t * limb_len(o, limb), np.clip(r, .15, 1.3), on


class Cut:
    """a pattern of cuts: called with places on the shell -> distance in units, < 0 inside; half = half width; run(P) = length along"""

    def __init__(self, fn, half, run):
        self.fn, self.half, self.run = fn, half, run

    def __call__(self, P):
        return self.fn(P)


def span(o, limb, t):
    """(from, to) along a part in units: shares of the limb, or heights for the trunk"""
    if limb == "trunk":
        return 10.9 - Z(t[0]), 10.9 - Z(t[1])
    L = limb_len(o, limb)
    return t[0] * L, t[1] * L


def panes(o, limb="arm", n=8, t=(.08, .46), gap=1.6, start=0.0, end=.45, only=None):
    """long openings between n strips (panes) round a sleeve, a leg or the trunk; gap = widest opening in cm; end: how blunt its ends are (0 rectangular); only = (from, to) degrees"""
    y0, y1 = span(o, limb, t)

    def fn(P):
        a, y, r, on = place(o, P, limb)
        d = np.abs((a - start + 180 / n) % (360 / n) - 180 / n) * np.pi / 180 * r
        s = np.clip((y - y0) / (y1 - y0), 0, 1)
        f = np.maximum(d - gap * CM / 2 * np.maximum(np.sin(np.pi * s), 1e-3) ** end, np.maximum(y0 - y, y - y1))
        if only:
            f = np.where((a - only[0]) % 360 <= (only[1] - only[0]) % 360, f, 1)
        return np.where(on, f, 1)
    return Cut(fn, gap * CM / 2, lambda P: place(o, P, limb)[1])


def cuts(o, limb="arm", n=6, rows=4, t=(.1, .45), length=5, width=1.2, slant=0.0, start=0.0, stagger=True, only=None):
    """rows of short cuts: n round the part, rows along it (t = shares of the limb or heights), slant in degrees (alternating with stagger='zigzag')"""
    y0, y1 = span(o, limb, t)
    ys = np.linspace(y0, y1, rows) if rows > 1 else [(y0 + y1) / 2]

    def fn(P):
        a, y, r, on = place(o, P, limb)
        f = np.ones(len(P)) * 9
        for j, yj in enumerate(ys):
            off = start + (180 / n if stagger and j % 2 else 0)
            x = ((a - off + 180 / n) % (360 / n) - 180 / n) * np.pi / 180 * r
            g = np.radians(-slant if stagger == "zigzag" and j % 2 else slant)
            u, v = x * np.cos(g) + (y - yj) * np.sin(g), -x * np.sin(g) + (y - yj) * np.cos(g)
            l = length * CM / 2
            f = np.minimum(f, np.maximum(np.abs(u) - width * CM / 2 * np.sqrt(np.clip(1 - (v / l) ** 2, 0, 1)), np.abs(v) - l))
        if only:
            f = np.where((a - only[0]) % 360 <= (only[1] - only[0]) % 360, f, 1)
        return np.where(on, f, 1)
    return Cut(fn, width * CM / 2, lambda P: place(o, P, limb)[1])


def both(*fns):
    """several patterns at once"""
    return Cut(lambda P: np.minimum.reduce([f(P) for f in fns]), max(f.half for f in fns), fns[0].run)


def slash(o, c, fn, under=LINEN, puff=1.2, lift=.18, seed=0, label=None, crease=.35, bind=None):
    """cuts a garment open (it must be made with wear=False) and lets the lining bulge out. fn: panes(), cuts(), both(); puff: cm it stands out; bind: material of a narrow edging"""
    q, N = c.part, c.part.normals()
    f = fn(q.at["base"])
    if not (f < 0).any():
        return c
    i = clip(q, f - .11)
    if fn.half < .075:                                          # small cuts need finer cloth
        i = i.subsurf(1, True)
    b = i.at["base"]
    e = fn(b)
    n = unit(i.normals())
    k = np.clip(-e / max(fn.half, .02), 0, 1)
    s = fn.run(b)
    x = b[:, 0] * 5 + b[:, 1] * 6
    wr = .55 * np.cos(k * 5.2 + 2.4 * wob(s * 2.5 + x, seed)) + .9 * wob(s * 8 + x, seed + 1) + .4 * wob(s * 17 - x * 2, seed + 2)
    h = np.where(e < 0, puff * np.sqrt(1 - (1 - k) ** 2) * (1 + crease * wr), -.12)
    i.v = i.v + n * (h * CM)[:, None]
    i.at["cav"] = np.clip(1 - k * 2.2, 0, 1) * .9 + np.clip(-wr, 0, 1) * .25
    out = clip(q, -f)
    g = np.clip(fn(out.at["base"]), 0, 1)
    out.v = out.v + unit(out.normals()) * (lift * CM * np.exp(-g / .07))[:, None]
    out.at["edge"] = np.exp(-g / .02) * .5
    under = stuff(under)
    i = o.weights(i.mat(under) if len(i.mats) == 1 else i.mat(under, np.ones(len(i.mi), bool)), at=b, smooth=5)
    c.part, c._t = out, None
    c.cuts = {**c.cuts, "slash": lambda P: -fn(P)}
    c._rims = None
    c.puffs = getattr(c, "puffs", []) + [(i, label or c.label + "_puffs", bind)]
    return c


def puff(o, c, limb="arm", rings=(.04, .30, .52), amp=3.0, pleats=20, depth=.6, full=.7, seed=0, sag=.25):
    """gathers a garment (made with wear=False) into puffs between the ties at the shares `rings`; amp: cm they stand out (one number or one per puff)"""
    p = c.part
    B = p.at["base"]
    a, y, r, on = place(o, B, limb)
    t = y / limb_len(o, limb) if limb != "trunk" else B[:, 2]
    ax = o.arm_axis() if limb == "arm" else o.leg_axis()
    Q = o.left(p.v)
    _, _, m, _ = o.along(Q, ax)
    e = unit(Q - m)
    e[:, 1] *= np.where(p.v[:, 1] < 0, -1, 1)
    amps = np.broadcast_to(np.asarray(amp, float), len(rings) - 1)
    ph = np.radians(a) * pleats + 1.2 * wob(np.radians(a) * 3 + np.where(B[:, 1] < 0, 2, 0), seed)
    for t0, t1, am in zip(rings[:-1], rings[1:], amps):
        x = np.clip((t - t0) / (t1 - t0), 0, 1)
        w = np.where(on & (t > t0) & (t < t1), 1.0, 0)
        up = np.sin(np.pi * x ** (1 - sag)) ** full
        near = np.exp(-(np.minimum(x, 1 - x) / .22) ** 2) * np.clip(np.minimum(x, 1 - x) / .05, 0, 1)
        d = am * up + depth * np.cos(ph) * (near + .35 * up) + .35 * am * .4 * wob(np.radians(a) * 4 + x * 5, seed + 3) * up
        p.v = p.v + e * (w * d * CM)[:, None]
    return c


def quilt(o, c, style="vertical", size=4.0, depth=.55, plump=.4, where=None, seed=0):
    """real padding on a garment made with wear=False: channels ("vertical", "rows") or "diamond" / "square"; size in cm"""
    p = c.part
    B, n = p.at["base"], unit(p.normals())
    s = size * CM
    w = np.ones(len(B))
    out = np.zeros(len(B))
    for limb in ("trunk", "arm"):
        a, y, r, on = place(o, B, limb)
        x = np.radians(a) * (1.2 if limb == "trunk" else .55)
        k = max(round(TAU * (1.2 if limb == "trunk" else .55) / s), 3) / (TAU * (1.2 if limb == "trunk" else .55))
        x, y = x * k, y / s
        z = lambda v: np.abs(np.sin(np.pi * v)) ** plump
        h = dict(vertical=lambda: z(x), rows=lambda: z(y), diamond=lambda: z(x + y * .8) * z(x - y * .8), square=lambda: z(x) * z(y))[style]()
        out = np.where(on if limb == "arm" else ~o.is_arm(B), h, out)
    if where is not None:
        w = w * where(B)
    p.v = p.v + n * ((out - .35) * depth * CM * w)[:, None]
    p.at["cav"] = np.maximum(p.at.get("cav", 0), (1 - np.clip(out / .45, 0, 1)) * .5 * w)
    return c


def done(o, c, cover=True, trunk_only=False, lining=None, back=22, trim=None):
    """puts on a garment made with wear=False, with its puffs. lining: material of the inner side, seen at open fronts and turned hems"""
    pf = getattr(c, "puffs", [])
    o.wear(c, cover=cover and not pf, trunk_only=trunk_only)
    if lining and not pf:
        line(o, c, lining, back)
    if pf:
        o.layers[-1]["part"] = thicken(c.part, c.thick, 1)
    for i, l, bind in pf:
        o.layer(i, l, None, False, grow=False)
        if bind:
            o.trim(c, "slash", stuff(bind), .55, inset=0)
    return c


def line(o, c, mt, back=22):
    """gives the garment c an inner side of another material"""
    m = stuff(mt)
    t = thicken(c.part, c.thick, back)
    k, n = len(c.part.fs) - 1, len(t.fs) - 1
    f = np.zeros(n, bool)
    N = c.part.normals()
    cen = t.centers()
    rim = c.part.keep(np.ones(k, bool))
    f[k:] = True                                                # inner faces come after the outer ones, then the rims (outer material)
    near = o_inner(c.part, back)
    f[k + near:] = False
    t = t.mat(m, f)
    for l in o.layers[::-1]:
        if l["cloth"] is c:
            l["part"] = t
            break
    return c


def o_inner(p, back):
    """number of inner faces thicken() makes"""
    from .drape import rims
    rs = rims(p)
    if not rs:
        return 0
    if not back:
        return len(p.fs) - 1
    near = np.zeros(len(p.v))
    near[np.concatenate(rs)] = 1
    near = spread(neighbours(p), near, back) > 1e-5
    return int(np.minimum.reduceat(near[p.lv], p.fs[:-1]).sum())


def seam_at(o, c, a, side=1):
    """places on the shell round the shoulder seam (a = degrees: 0 on top, 90 front, -90 back, 180 armpit)"""
    a = np.radians(np.asarray(a, float))
    z = 9.95
    m = np.array([.10, (1.12 + (z - 9.70) * .291 / .957), z])
    e1, e2 = np.array([1.0, 0, 0]), np.array([0, .291, .957])
    D = np.cos(a)[:, None] * e2 + np.sin(a)[:, None] * e1
    t = c._tree()[0]
    out = []
    for d in D:
        h = t.ray_cast(m * (1, side, 1) + d * (1, side, 1) * 1.6, -d * (1, side, 1), 1.6)
        out.append(h[0] if h[0] is not None else t.find_nearest(m * (1, side, 1) + d * (1, side, 1) * .5)[0])
    return np.array(out, float)


def tie(o, c, limb="arm", t=.5, width=1.6, mt=None, thick=.3, lift=.05, label=None, side=(1, -1)):
    """a ribbon or band round the sleeves or legs of the garment c (quick: it knows the cloth below)"""
    m = stuff(mt) if mt else c.part.mats[0]
    a = np.linspace(-180, 180, 40, endpoint=False)
    for s in side:
        B = o.on_arm(c, np.full(40, t), a, s) if limb == "arm" else leg_at(o, c, np.full(40, t), a, s)
        P, N = c.at(B, c.thick)
        for _ in range(4):
            P = P * .4 + (np.roll(P, 1, 0) + np.roll(P, -1, 0)) * .3
        g = o.weights(strip(P, N, width, m, thick, lift, uv="real", closed=True), smooth=2)
        o.layer(g, label or c.label + "_ties", None, False, grow=False)
    return c


def seams(o, c, what=("arm", "back", "side"), width=.34, mt=None, low="hem", stitch=None):
    """raised seams: shoulder, middle of the back, sides, sleeve (outer back). stitch: thread material for visible stitches"""
    m = mt or tone(c.part.mats[0], .78)
    B = c.part.at["base"]
    zl = max(B[~o.is_arm(B), 2].min() + .02, Z(low) if low != "hem" else 0)
    L = []
    for w in what:
        if w == "arm":
            L += [seam_at(o, c, np.linspace(-118, 118, 24), s) for s in (1, -1)]
        elif w in ("back", "side", "curved"):
            z = np.linspace(zl, 10.55 if w == "back" else 8.9, 30)
            if w == "back":
                L.append(o.front(c, z * 0, z, True))
            elif w == "curved":                                 # the two curved seams of a tailored back
                for s in (1, -1):
                    z = np.linspace(8.0, 9.75, 20)
                    L.append(o.front(c, s * (.42 + .62 * ((z - 8.0) / 1.75) ** 2.2), z, True))
            else:
                for s in (1, -1):
                    P = np.stack([np.interp(z, o.zz, (o.g[:, 0] + o.g[:, 1]) / 2) - .12, z * 0 + s * 3.0, z], 1)
                    t = c._tree()[0]
                    H = [t.ray_cast(p, (0, -s, 0), 3) for p in P]
                    P = np.array([h[0] for h in H if h[0] is not None and abs(h[0][1]) > .7 and not o.b.arm(np.array([h[0]]))[0] > .5], float).reshape(-1, 3)
                    if len(P) > 5:
                        L.append(P)
        elif w == "sleeve":
            L += [o.on_arm(c, np.linspace(.12, .9, 30), 150, s) for s in (1, -1)]
    for b in L:
        o.lace(c, b, m, width, .07, .0, label=c.label + "_seams")
        if stitch:
            stitches(o, c, b, stitch)


def stitches(o, c, B, mt="strand #d8cba8", gap=.95, length=.55, r=.07, side=0.0, label=None):
    """a row of stitches along places B on the shell; side: cm beside the line"""
    B = path(B, max(4, int(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() / (gap * CM))))
    P, N = c.at(B, c.thick + .03 * CM)
    T = unit(np.gradient(P, axis=0))
    P = P + np.cross(N, T) * side * CM
    q = [tube(np.array([p - t * l, p + n * r * 1.6 * CM, p + t * l]), [r * .5 * CM, r * CM, r * .5 * CM], 4, stuff(mt), caps=False) for p, t, n, l in zip(P, T, N, np.full(len(P), length * CM / 2))]
    g = o.weights(join(q), smooth=0)
    o.layer(g, label or c.label + "_stitches", None, False, grow=False)
    return g


def march(sh, P, T, st, m, lift=.3, fall=.4, soft=.3, closed=False):
    """lets cloth run down over the outside sh from the points P (n, 3) in directions T: m steps of length st (units; number or one per point) -> (m + 1, n, 3)"""
    P, T, g = np.array(P, float), unit(T), lift * CM
    st = np.broadcast_to(np.asarray(st, float), len(P))[:, None]
    rows = [P]
    for _ in range(m):
        Q = P + T * st
        d = sh.near(Q)[2]
        Q = sh.out(Q - UP * np.minimum(np.clip(d - g, 0, None)[:, None], st * fall), g)
        S = (np.roll(Q, 1, 0) + np.roll(Q, -1, 0)) / 2
        if not closed:
            S[0], S[-1] = Q[0], Q[-1]
        Q = Q + (S - Q) * soft
        Q = sh.out(P + unit(Q - P) * st, g)
        T = unit(unit(Q - P) - UP * fall * .5)
        rows.append(Q)
        P = Q
    return np.array(rows)


def strip(P, N, width, mt, t=.12, lift=.05, uv="band", closed=False, taper=None, off=0.0, waves=0.0, crown=0.0):
    """a flat band along points P with normals N (no search for the surface below). uv 'band': v 0..1 across, u in band widths; off: cm beside the line"""
    P, N = np.asarray(P, float), unit(N)
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0))
    S = np.cross(N, T)
    w = width * CM * (np.ones(len(P)) if taper is None else np.interp(np.linspace(0, 1, len(P)), *zip(*taper)))
    x = np.array([-.5, -.5, -.25, 0, .25, .5, .5])
    h = np.array([0, 1, 1 + crown, 1 + crown * 1.3, 1 + crown, 1, 0]) * t * CM + lift * CM
    V = P[:, None] + S[:, None] * (x[None] * w[:, None] + off * CM)[..., None] + N[:, None] * h[None, :, None]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([P, P[:1]]) if closed else P, axis=0), axis=1))])[:len(P) + (1 if closed else 0)]
    if closed:
        s = s / s[-1] * max(round(s[-1] / (width * CM)), 1) * width * CM
    k = 1 / (width * CM) if uv == "band" else 1
    U = np.stack(np.meshgrid(x + .5 if uv == "band" else x * width * CM, s * k), -1)[..., ::-1]
    g = grid(V, mat=mt, uv=U, wrap_rows=closed)
    return facing(g, np.repeat(N, 7, 0) * np.tile([0, .5, 1, 1, 1, .5, 0], len(P))[:, None])


def tabs(o, z="waist", n=8, length=11, mt="broadcloth #5a3a28", lining=None, shape="square", spread_=1.12, flare=2.2, gap=1.0, over=.8, thick=None, label="tabs", front=0.0, trim=None, tw=1.0, buttons=None, dip=0.0, start=None, up=.05):
    """the skirts of a doublet or jerkin: n laps round the waist. length: cm, a number or (front, back); shape: square, round, point; gap: cm left free between them at the hem (negative: they overlap);
    front: cm left open in front; dip: cm the waist line drops to a point in front; trim: material along the edges"""
    m, li = stuff(mt), stuff(lining or mt)
    trim, tw = trim or tone(m, .72), tw if trim else .45
    z0 = Z(z)
    out, bt, edge = [], [], []
    t = FABRIC[fab(m)][4] if thick is None else thick
    for k in range(n):
        w = 360 / n
        mid = (k + .5) * w if start is None else start + k * w
        a0 = (mid + 180) % 360 - 180
        L = length if np.isscalar(length) else length[0] + (length[1] - length[0]) * abs(a0) / 180
        rows, cols = max(7, int(L / 1.4)), 11
        s, u = np.linspace(0, 1, rows), np.linspace(-1, 1, cols)
        cut = dict(square=.06 * np.abs(u) ** 8, round=.42 * np.abs(u) ** 3, point=.45 * np.abs(u), scallop=.25 * u * u)[shape]
        hw = w / 2 * (1 + (spread_ - 1) * s) - gap / 2 / 1.25 / CM * CM * 57.3 * CM * s * .5
        A = mid + u[None] * hw[:, None]
        if front:
            f = front * CM / 1.1 * 57.3 / 2
            q = (A + 180) % 360 - 180
            A = np.where(np.abs(q) < f, np.where(a0 > 0, f, -f), A)
        drop = np.clip(1 - np.abs((A + 180) % 360 - 180) / 60, 0, 1) * dip * CM
        H = z0 + up - drop - s[:, None] * (1 - cut[None]) * L * CM
        P, _ = o.spot(A, H)
        c = np.array([.33, 0])
        D = P[..., :2] - c
        R = np.linalg.norm(D, axis=2)
        r = np.maximum(R, R.max(1, keepdims=True) - .16)
        for i in range(1, rows):
            r[i] = np.maximum(r[i], r[i - 1] - .012)
        r[1:-1] = r[1:-1] * .5 + (r[:-2] + r[2:]) * .25
        r = r + (.12 + flare * s[:, None] ** 1.2 + over * (u[None] * .5 + .5) * (.3 + .7 * s[:, None])) * CM
        d = np.radians(A)
        x = np.stack([np.cos(d), np.sin(d)], -1)
        d0 = unit(D)
        x = np.where(np.abs(r)[..., None] > 0, d0, x)
        V = np.concatenate([c + x * r[..., None], H[..., None]], 2)
        g = facing(grid(V, mat=m), np.concatenate([d0, d0[..., :1] * 0], 2).reshape(-1, 3))
        g = o.weights(g, smooth=6)
        th = thicken(g, t * CM, 0)
        f = np.zeros(len(th.fs) - 1, bool)
        f[len(g.fs) - 1:2 * (len(g.fs) - 1)] = True
        out.append(th.mat(li, f) if li != m else th)
        N = g.normals().reshape(rows, cols, 3)
        if trim:
            E = np.concatenate([V[1:, 0], V[-1, 1:-1], V[1:, -1][::-1]])
            M = np.concatenate([N[1:, 0], N[-1, 1:-1], N[1:, -1][::-1]])
            C = V.mean((0, 1))
            Q = E + (C - E) * np.minimum(tw * .75 * CM / np.maximum(np.linalg.norm(C - E, axis=1, keepdims=True), 1e-6), .4)
            edge.append(strip(Q, M, tw, stuff(trim), .08, t + .02))
        if buttons:
            for b in (-.55, .55):
                j = int((b + 1) / 2 * (cols - 1))
                bt.append((V[1, j] + N[1, j] * t * CM, N[1, j]))
    q = join(out)
    o.layer(q, label, None, False, grow=q)
    if edge:
        o.layer(o.weights(join(edge), smooth=2), label + "_trim", None, False, grow=False)
    if bt:
        knobs(o, bt, buttons)
    return q


def knobs(o, at, mt="brass", r=.6, label="buttons"):
    """small buttons at [(point, normal), ...]"""
    q = lathe([(r * .85, 0), (r, .12 * r), (r * .96, .4 * r), (r * .6, .72 * r), (0, .82 * r)], 10, stuff(mt)).scale(CM)
    out = []
    for p, n in at:
        f = frame(n)
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), p
        out.append(q.xf(m))
    g = o.weights(join(out), smooth=0)
    o.layer(g, label, None, False, grow=False)
    return g


def wings(o, c, width=3.4, mt=None, style="plain", trim=None, span_=118, droop=.35, thick=None, n=9):
    """shoulder wings over the sleeve heads. style: plain, tabs (cut into n pieces), roll (stuffed), laced"""
    m = stuff(mt or c.part.mats[0])
    t = c.thick if thick is None else thick * CM
    for s in (1, -1):
        a = np.linspace(-span_, span_, 46)
        P, N = c.at(seam_at(o, c, a, s), c.thick)
        for _ in range(4):
            P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
        D = unit(unit(N) * .62 + np.array([0, .86 * s, -.30]))
        w = width * CM * np.clip(np.cos(np.radians(a / span_ * 90)), 0, 1) ** .45
        if style == "tabs":
            k = (a + span_) / (2 * span_) * n
            w = w * np.where(np.abs(k - np.round(k)) < .10, .35, 1.0)
        x = np.linspace(0, 1, 6)
        V = np.stack([P + N * .02 + D * (w * q)[:, None] - UP * (droop * w * q * q)[:, None] - D * .03 for q in x])
        g = facing(grid(V, mat=m), np.tile(N, (6, 1)))
        if style == "roll":
            b = np.linspace(0, TAU, 12, endpoint=False)
            S = unit(np.cross(D, np.gradient(P, axis=0)))
            r = w * .42
            V = (P + N * .03 + D * r[:, None])[:, None] + D[:, None] * (np.cos(b)[None] * r[:, None])[..., None] + S[:, None] * (np.sin(b)[None] * r[:, None] * .8)[..., None]
            g = grid(V, wrap=True, mat=m)
            g = facing(g, g.v - np.repeat(P + N * .03 + D * r[:, None], 12, 0))
        g = o.weights(g, at=np.tile(P, (6, 1)) if style != "roll" else np.repeat(P, 12, 0), smooth=2)
        o.layer(g if style == "roll" else thicken(g, t, 0), c.label + "_wings", None, False, grow=g)
        if trim:
            E = V[-1] - D * .035 if style != "roll" else P + N * .05 + D * (w * .84)[:, None]
            o.layer(o.weights(strip(E, facing_n(D, N), .8, stuff(trim), .1, .35), smooth=1), c.label + "_trim", None, False, grow=False)
    return c


def facing_n(D, N):
    return unit(N - D * (N * D).sum(1, keepdims=True))


# ================================================================ linen and lace
def neck_weights(o, g, lo=11.0, hi=11.55, most=.7, smooth=3):
    """clothes below, the neck above"""
    g = o.weights(g, smooth=smooth)
    x = step(g.v[:, 2], lo, hi) * most
    g.w = {b: q * (1 - x) for b, q in g.w.items()}
    g.w["Neck"] = g.w.get("Neck", 0) + x
    return g


def split(V, k, linen, lace, t=.09, uvw=None):
    """a sheet V (rows, columns, 3): rows up to k in linen (with thickness), the rest in lace"""
    out = V.reshape(-1, 3) * 0
    a = grid(V[:k + 1], mat=linen)
    parts = [a]
    if lace and k + 1 < len(V):
        W = V[k:]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(W[-1], axis=0), axis=1))])
        d = np.linalg.norm(W[-1] - W[0], axis=1).mean()
        U = np.stack(np.meshgrid(s / d, np.linspace(1, 0, len(W))), -1)
        parts.append(grid(W, mat=lace, uv=U))
    return parts


def band(o, drop=(11, 11, 10), lace=0.0, mt=LINEN, lacemat="lace", gap=9, point=0.0, r=.62, z=11.34, rise=.12, ripple=.10, strings=True, wear=.15, label="collar", lift=.25, tassels=None, seed=0):
    """falling band: the linen collar turned down over the shoulders. drop = cm at the front, over the shoulder, at the back; lace = width of a lace edge in cm; gap = degrees free under the chin;
    point = extra cm at the front corners; r = radius (units) of the fold, .56 without a standing collar below; strings: ties with small tassels. A wide capelet: drop=(16, 20, 18)"""
    m, lm = stuff(mt, wear), stuff(lacemat)
    n = 84
    d = np.linspace(gap, 360 - gap, n)
    a = np.radians(d)
    fr = np.minimum(d, 360 - d)
    L = np.interp(fr, [0, 90, 180], drop) + point * np.clip(1 - (fr - gap) / 34, 0, 1) ** 1.3
    dr = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    zt = z + rise * (1 - np.cos(a)) / 2 * 1.6 - .05 * np.clip(1 - fr / 40, 0, 1)
    c = np.array([.19, 0, 0]) + np.stack([(zt - 11) * .25, 0 * a, 0 * a], 1)
    ring_ = lambda q, h: c + dr * np.asarray(q)[..., None] + UP * (zt + h)[:, None]
    top = [ring_(r - .055 + 0 * a, -.30 + 0 * a), ring_(r - .045 + 0 * a, -.12 + 0 * a), ring_(r - .03 + 0 * a, -.02 + 0 * a), ring_(r + 0 * a, .015 + 0 * a), ring_(r + .035 + 0 * a, -.02 + 0 * a)]
    k, e = 10, (5 if lace else 0)
    P0 = ring_(r + .055 + 0 * a, -.08 + 0 * a)
    T = dr * .5 - UP
    M = march(o.env, P0, T, L * CM / k, k, lift, .55, .25)
    if lace:
        M = np.concatenate([M, march(o.env, M[-1], M[-1] - M[-2], lace * CM / e, e, lift, .4, .2)[1:]])
    V = np.concatenate([np.array(top), M])
    q = len(V)
    s = np.clip(np.linspace(-.6, 1, q), 0, 1)[:, None]
    n_ = grid(V).normals().reshape(q, n, 3)
    n_ = n_ if (n_[-2] * (dr + UP * .4)).sum() > 0 else -n_
    V = V + n_ * (ripple * CM * s * (1 + wob(a * 5, seed + 2, lo=1, hi=3.2)[None] + .5 * np.sin(a * 23 + seed)[None] * s))[..., None]
    k = q - e - 1
    out = []
    for g, th in zip(split(V, k, m, lm if lace else None), (.10, 0)):
        g = facing(g, np.array([0, 0, 1.0]) + (g.v - [.2, 0, 10.9]) * (1, 1, 0))
        g = neck_weights(o, g)
        out.append(thicken(g, th * CM, 0) if th else g)
    if not lace:
        E = np.concatenate([V[len(top):, 0], V[-1, 1:-1], V[len(top):, -1][::-1]])
        M = np.concatenate([n_[len(top):, 0], n_[-1, 1:-1], n_[len(top):, -1][::-1]])
        out.append(neck_weights(o, strip(E + unit(V[len(top) + 3].mean(0) - E) * .05, M, .35, m, .05, .10)))
    g = join(out)
    o.layer(g, label, None, False, grow=g)
    if strings:
        ties(o, [(.98, .05, 11.1)], tassels or m, 9, label)
    return g


def ties(o, at, mt=LINEN, length=9, label="strings", r=.11, tassel=1.6, n=2, spread_=.35, seed=0):
    """thin strings with little tassels hanging in pairs from places near the body"""
    m, q = stuff(mt), []
    for j, p in enumerate(at):
        c, N, d = (x[0] for x in o.env.near([p]))
        c = c + N * .25 * CM
        for i in range(n):
            u = (i / max(n - 1, 1) - .5) * 2 * spread_ if n > 1 else 0
            l = length * CM * (1 - .12 * i)
            R = march(o.env, [c + (0, u * .1, 0), c + (0, u * .1 + .02, 0)], [(0.0, u, -1)] * 2, l / 9, 9, .25, .3, 0)[:, 0]
            q.append(tube(R, r * CM, 5, m))
            e = R[-1]
            q.append(ball(r * 2.4 * CM, m, 8).move(*e))
            q.append(o.fringe([e + (0, -.03, 0), e + (0, 0, 0), e + (0, .03, 0)], tassel, m, step_=.12, r=.06, seed=seed + i))
        q.append(ball(r * 3 * CM, m, 8, (.8, 1.3, 1)).move(*(c + N * .1 * CM)))
    g = o.weights(join(q), smooth=0)
    o.layer(g, label, None, False, grow=False)
    return g


def ruff(o, width=7.0, height=4.2, pleats=34, mt="linen #efeadd", lace=0.0, tilt=7, r=.56, z=11.24, layers=1, open_=0, wear=.1, label="ruff", seed=0, limp=.0):
    """starched ruff of figure-eight pleats: width = cm it stands out, height = of the pleats; open_ = degrees free in front; layers 1-3; limp 0..1 = tired, uneven pleats; lace: cm of lace at the rim.
    Small soldier's ruff: width=4, height=3, pleats=26. Spanish court ruff: width=11, height=5.5, pleats=44"""
    m = stuff(mt, wear)
    n = pleats * 14
    out = []
    a = np.linspace(0, TAU, n, endpoint=False) if not open_ else np.radians(np.linspace(open_, 360 - open_, n))
    for j in range(layers):
        k = pleats * a + j * 1.7 + limp * .8 * wob(a * 6, seed)
        w = width * (1 - .10 * j) * (1 + limp * .12 * wob(a * 9, seed + 1))
        s = np.linspace(0, 1, 7)[:, None]
        h = height * CM * (.42 + .58 * s ** .7) * (1 + limp * .2 * wob(a * 11, seed + 2))
        aa = a + .92 * np.sin(2 * k) * s ** .8 / pleats
        R = r + w * CM * (s - .035 * (1 - np.cos(2 * k)) * s)
        zz = h / 2 * np.sin(k) + j * height * .55 * CM - .25 * limp * CM * s * (1 + np.sin(a * 7))
        out.append(np.stack([R * np.cos(aa), R * np.sin(aa), zz], 2))
    V = np.concatenate(out)
    t = np.radians(tilt)
    X = V[..., 0].copy()
    V[..., 0], V[..., 2] = X * np.cos(t) + V[..., 2] * np.sin(t), -X * np.sin(t) + V[..., 2] * np.cos(t)
    V = V + np.array([.20, 0, z])
    low = np.stack([V[6][..., 0], V[6][..., 1], np.repeat(z - (V[6][:, 0] - .2) * np.sin(t), 1)], 1)[::max(1, n // 48)]     # never cuts the shoulders: the rim is bent up
    d = [o.env.tree.ray_cast((q[0], q[1], q[2] + .6), (0, 0, -1), 3)[0] for q in low]
    need = [p[2] + .3 * CM + height * CM / 2 - q[2] + np.interp(np.hypot(*(q[:2] - [.2, 0])), [0, 1], [0, 0]) for p, q in zip(d, low) if p is not None and p[2] < 11.2]
    need = float(np.clip(np.percentile(need, 90), 0, .3)) if need else 0
    V[..., 2] += need * (np.tile(np.linspace(0, 1, 7), layers)[:, None] ** 1.3 * .8 + .2)
    parts = []
    for j in range(layers):
        g = grid(V[j * 7:j * 7 + 7], wrap=not open_, mat=m)
        g.w = dict(Neck=np.full(len(g.v), .55), Ribcage=np.full(len(g.v), .45))
        parts.append(thicken(facing(g, UP), .07 * CM, 0))
        if lace:
            q = V[j * 7 + 6]
            D = unit((q - [.2, 0, z]) * (1, 1, 0))
            W = np.array([q + D * lace * CM * x for x in np.linspace(0, 1, 3)])
            u = np.linspace(0, round(TAU * (r + width * CM) * 2.2 / (lace * CM)), n + (1 if not open_ else 0))
            g = grid(W, wrap=not open_, mat=stuff("lace"), uv=np.stack(np.meshgrid(u, [1, .5, 0]), -1))
            g.w = dict(Neck=np.full(len(g.v), .55), Ribcage=np.full(len(g.v), .45))
            parts.append(g)
    b = np.linspace(0, TAU, 40, endpoint=False)                 # neckband inside
    g = grid(np.array([np.stack([.20 + (r + .01) * np.cos(b), (r + .01) * np.sin(b), z + q - .06 * np.cos(b)], 1) for q in (-.16, .14)]), wrap=True, mat=m)
    g.w = dict(Neck=np.full(len(g.v), .55), Ribcage=np.full(len(g.v), .45))
    parts.append(thicken(facing(g, (g.v - [.2, 0, z]) * (1, 1, 0)), .1 * CM, 0))
    g = join(parts)
    o.layer(g, label, None, False, grow=False)
    return g


def cravat(o, style="soldier", mt="linen #e8e2d2", length=None, width=None, lace=None, z=(10.98, 11.60), wear=.2, seed=0, label="cravat"):
    """neckcloths of 1660-1715: soldier (plain, two short ends), lace (wide lace ends), steinkirk (twisted, end stuck into the coat), stock (no ends), kerchief (knotted, country people)"""
    S = dict(soldier=(20, 6.5, 0, 4, .55), lace=(17, 9, 7, 5, .6), steinkirk=(26, 4, 5, 4, .6), stock=(0, 0, 0, 3, .4), kerchief=(12, 7, 0, 3, .9))[style]
    L, W, lc = length or S[0], width or S[1], S[2] if lace is None else lace
    m = stuff(mt, wear)
    o.neckcloth(z, m, folds=S[3], depth=S[4], label=label, seed=seed)
    if not L:
        return
    P0 = np.array([1.05, 0, z[0] + .16])
    c, N, _ = (q[0] for q in o.env.near([P0]))
    out = []
    n = 25
    u = np.linspace(-.5, .5, n)
    for i, (sd, l) in enumerate(((.55, L), (-.45, L * .9))[:1 if style == "steinkirk" else 2]):
        st = np.stack([c[0] + .30 + 0 * u, c[1] + (u * W * .34 + sd * .8) * CM, c[2] + .02 + 0 * u], 1)
        T = np.stack([.25 + 0 * u, u * .55 + sd * .22, -1 + 0 * u], 1)
        k = max(6, int(l / 1.5))
        M = march(o.env, st, T, l * CM / k, k, .45 + .35 * i, .35, .12)
        if lc:
            M = np.concatenate([M, march(o.env, M[-1], M[-1] - M[-2], lc * CM / 4, 4, .45 + .35 * i, .3, .1)[1:]])
        q = grid(M).normals().reshape(M.shape)
        q = q if q[..., 0].sum() > 0 else -q
        s = np.linspace(0, 1, len(M))[:, None]
        f = np.sin(u[None] * TAU * 2.6 + .7 * wob(s * 4, seed + i) + i * 1.1)
        if style == "steinkirk":
            f = np.sin(u[None] * TAU * 2 + s * 14)
        M = M + q * ((.55 - .25 * s) * (1 + f) * CM * .8)[..., None]
        for g, th in zip(split(M, len(M) - 1 - (4 if lc else 0), m, stuff("lace") if lc else None), (.09, 0)):
            g = neck_weights(o, facing(g, (1.0, 0, .2)), 11.0, 11.5, .5)
            out.append(thicken(g, th * CM, 0) if th else g)
    g = join(out)
    o.layer(g, label, None, False, grow=g)
    kn = ball(1.0, m, 16, (.75, 1.35, 1.0))                     # knot
    a = np.arctan2(kn.v[:, 1], kn.v[:, 2])
    kn.v = kn.v * (1 + .09 * np.cos(a * 5 + kn.v[:, 0] * 2))[:, None]
    kn = kn.scale(1.75 * CM).move(*(c + np.array([.09, 0, .03])))
    o.layer(neck_weights(o, kn, 10.6, 11.2, .5, 0), label, None, False, grow=False)
    return g


def wrist(o, side, t, ang, r, base=None):
    """rings round the forearm: shares t (n), angles (m), distance r (n or n, m; cm) from the bare arm -> points, directions"""
    if getattr(o, "bare", None) is None:
        v = o.b.part.v
        o.bare = o._radius(v[o.b.arm(v) > .9], o.arm_axis())
    A, B, C = o.arm_axis()
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    t = np.asarray(t, float)
    s = t * (l1 + l2)
    d = np.where((s < l1)[:, None], (B - A) / l1, (C - B) / l2)
    k = np.where((s < l1)[:, None], A + (B - A) / l1 * s[:, None], B + (C - B) / l2 * (s - l1)[:, None])
    w = unit(np.cross(d, (1.0, 0, 0)))
    w = w * np.where(w[:, 1:2] < 0, -1, 1)
    f = np.cross(w, d)
    f = f * np.where(f[:, :1] < 0, -1, 1)
    a = np.radians(ang)
    e = f[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]
    R = np.interp(np.minimum(t, 1.0), *o.bare)[:, None] + np.broadcast_to(np.asarray(r, float).reshape(len(t) if np.size(r) > 1 else 1, -1), (len(t), len(a))) * CM
    return (k[:, None] + e * R[..., None]) * (1, side, 1), e * (1, side, 1)


def linen_cuffs(o, c=None, style="turned", height=7.0, lace=0.0, mt=LINEN, out=1.0, end=.985, wear=.15, label="cuffs", seed=0):
    """linen at the wrists: turned (plain cuff turned back over the sleeve), lace (the same with a lace edge), ruff (small figure-eight ruff), ruffle (gathered frill over the hand), puff (full shirt sleeve that comes out of a wide coat cuff, with a frill)"""
    m, L = stuff(mt, wear), limb_len(o, "arm")
    parts = []
    lace = lace or (4.0 if style == "lace" else 0.0)
    for s in (1, -1):
        n = 64
        a = np.linspace(-180, 180, n, endpoint=False)
        if style in ("turned", "lace"):
            h = height
            k, e = 6, 4 if lace else 0
            x = np.concatenate([[-.02, 0], np.linspace(.12, 1, k), 1 + np.linspace(0, 1, e + 1)[1:] * lace / h])
            t = end - np.clip(x, -.02, 9) * h * CM / L
            base = None
            if c is not None:                                   # lies on the sleeve
                B = o.on_arm(c, np.minimum(t, end - .01)[:, None] * 1.0, a[None], s)
                P, _ = c.at(B.reshape(-1, 3), c.thick)
                P = P.reshape(len(t), n, 3)
                _, D = wrist(o, s, t, a, 0)
                ax = (P - D * 0).mean(1, keepdims=True)
                base = np.linalg.norm(P - ax, axis=2)
                base = np.maximum(base, base.mean(1, keepdims=True) * .98)
            r = (.15 + out * np.clip(x, 0, 2) ** 1.2 * .8)[:, None] + .10 * np.sin(np.radians(a) * 9 + s)[None] * np.clip(x, 0, 1)[:, None]
            if base is not None:
                V = ax + D * (base + r * CM)[..., None]
                V[0] = V[1] - D[1] * .22 * CM * 2.2
            else:
                V, D = wrist(o, s, t, a, r + .4)
            q = len(V) - 1 - e
            g = grid(V[:q + 1], wrap=True, mat=m)
            parts.append((thicken(facing(g, D[:q + 1].reshape(-1, 3)), .09 * CM, 0), V[:q + 1]))
            if e:
                u = np.linspace(0, max(round(TAU * .5 / (lace * CM)), 3), n + 1)
                g = grid(V[q:], wrap=True, mat=stuff("lace"), uv=np.stack(np.meshgrid(u, np.linspace(1, 0, e + 1)), -1))
                parts.append((facing(g, D[q:].reshape(-1, 3)), V[q:]))
        elif style == "ruff":
            p = 15
            n = p * 12
            a = np.linspace(0, 360, n, endpoint=False)
            x = np.linspace(0, 1, 5)
            k = np.radians(a) * p
            h = height * .30
            V = np.zeros((5, n, 3))
            for i, q in enumerate(x):
                tt = end + .012 + h * CM / L * np.sin(k) * (.4 + .6 * q)
                aa = a + np.degrees(.9 * np.sin(2 * k) * q / p)
                A, D = wrist(o, s, np.array([end + .012]), aa, .9 + q * height * .42)
                V[i] = A[0] + (tt - end - .012)[:, None] * L * unit(np.array(o.arm_axis()[2]) - o.arm_axis()[1]) * (1, s, 1)
            g = grid(V, wrap=True, mat=m)
            parts.append((thicken(facing(g, unit(np.array(o.arm_axis()[2]) - o.arm_axis()[1]) * (1, s, 1)), .06 * CM, 0), V))
        else:
            puffed = style == "puff"
            t = np.concatenate([np.linspace(.80, end - .012, 9), [end, end + .012]]) if puffed else np.array([end - .02, end, end + .012])
            fr = np.linspace(0, 1, 6)[1:]
            pl = np.cos(np.radians(a) * 15 + 1.5 * wob(np.radians(a) * 3, seed + s))
            x = np.clip((t - .80) / (end - .012 - .80), 0, 1)
            r = (.5 + 2.4 * np.sin(np.pi * np.clip(x, .25, 1)) ** .7 * (1 if puffed else 0))[:, None] + .32 * pl[None] * (np.sin(np.pi * np.clip(x, .3, 1)) + .25)[:, None] * (1 if puffed else .3)
            r[-2:] = .45
            V1, D1 = wrist(o, s, t, a, r)
            V2, D2 = wrist(o, s, end + .012 + fr * height * .75 * CM / L, a, .5 + (fr * height * .32)[:, None] + (.75 * fr ** .7)[:, None] * np.cos(np.radians(a) * 13 + 1.2 * wob(np.radians(a) * 4, seed + 7))[None])
            V, D = np.concatenate([V1, V2]), np.concatenate([D1, D2])
            g = grid(V, wrap=True, mat=m)
            parts.append((thicken(facing(g, D.reshape(-1, 3)), .07 * CM, 0), V))
    g = join([o.weights(p, smooth=2) for p, _ in parts])
    o.layer(g, label, None, False, grow=False)
    return g


# ================================================================ fastenings, trims, ornaments
def fasten(o, c, z0="neck", z1="waist", n=14, mt="brass", r=.62, y=.9, holes=None, hl=2.4, kind="dome", back=False, down=.12):
    """a row of buttons beside the front edge (y cm to the wearer's right) and stitched buttonholes on the other side (holes = material, None = none)"""
    a, b = Z(z0) - down, Z(z1) + .04
    z = np.linspace(a, b, n)
    o.buttons(c, o.front(c, z * 0 - y * CM, z, back), stuff(mt), r, kind=kind)
    if holes:
        for h in z:
            o.lace(c, o.front(c, np.linspace(.35, .35 + hl, 6) * CM, h + 0 * np.arange(6), back), stuff(holes), .45, .10, .02, label=c.label + "_holes")
            if hl > 3:
                o.lace(c, o.front(c, -np.linspace(1.6, .35 + hl, 6) * CM, h + 0 * np.arange(6), back), stuff(holes), .45, .10, .02, label=c.label + "_holes")
    return c


def loops(o, c, z0, z1, n=9, width=(9, 7), mt="galoon #c9a24a", w=1.4, button="brass", r=.8, tassel=None, ends="point", mid=True, back=False, gap=.4):
    """bars of braid across the breast (petlitsy, Brandenburgs): width = half width in cm at top and bottom; ends: point, square, tassel; tassel: material"""
    m = stuff(mt)
    for t in np.linspace(0, 1, n):
        h, l = Z(z0) + (Z(z1) - Z(z0)) * t, width[0] + (width[1] - width[0]) * t
        for s in (1, -1):
            y = np.linspace(gap, l, 9)
            B = o.front(c, s * y * CM, h + 0 * y, back)
            P, N = c.at(path(B, 16), c.thick)
            tp = [(0, 1), (.86, 1), (1, .05)] if ends == "point" else None
            g = o.weights(strip(P, N, w, m, .14, .05, uv="real", taper=tp), smooth=2)
            o.layer(g, c.label + "_loops", None, False, grow=False)
            if tassel:
                p, q = P[-1] + N[-1] * .02, stuff(tassel)
                g = join([ball(.42 * CM, q, 8).move(*p), o.fringe([p - (0, .035, 0), p, p + (0, .035, 0)], 3.2, q, step_=.16, r=.07)])
                o.layer(o.weights(g, smooth=0), c.label + "_loops", None, False, grow=False)
            if button and not mid:
                o.buttons(c, B[-2:-1], stuff(button), r, lift=.15)
        if button and mid:
            o.buttons(c, o.front(c, [-.9 * CM], [h], back), stuff(button), r, lift=.18)
    return c


def guards(o, c, edge="hem", mt="velvet #17161a", width=1.6, n=2, gap=1.0, inset=.5, side=None):
    """parallel bands of trimming along an edge (velvet guards, livery lace)"""
    for i in range(n):
        o.trim(c, edge, stuff(mt), width, side, inset + i * (width + gap))
    return c


def edging(o, c, edge, width=4.0, mt="lace", side=None, lift=.15, inset=-.1, wave=.25, seed=0, label=None):
    """lace or fringe that stands out beyond an edge of the garment c (hem, front, cuff, neck ...)"""
    for P, N, closed in c.edges(edge, side, n=.09):
        for _ in range(4):
            P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
        T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0))
        D = -unit(np.cross(N, T))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        f = np.sin(s * 13.46 / width * 5 + 1.4 * wob(s * 3, seed))
        x = np.linspace(0, 1, 5)
        V = np.array([P + D * (inset + width * q) * CM + N * ((lift + .1 + wave * q * (1 + f)) * CM + c.thick)[:, None] - UP * .1 * width * CM * q * q for q in x])
        if closed:
            V, s = np.concatenate([V, V[:, :1]], 1), np.append(s, s[-1] + .09)
        g = facing(grid(V, mat=stuff(mt), uv=np.stack(np.meshgrid(s / (width * CM), 1 - x), -1)), np.tile(np.concatenate([N, N[:1]]) if closed else N, (5, 1)))
        o.layer(o.weights(g, smooth=3), label or c.label + "_edging", None, False, grow=False)
    return c


def bow(size=5.0, mt="silk #8a1c1c", loops_=2, tails=6.0, w=1.6, seed=0, metal=None):
    """a bow of ribbon (cm; back on x = 0, looking to +X): for garters, shoulders, sleeves, breeches"""
    m, q, rng = stuff(mt), [], RNG(seed)
    for i in range(loops_):
        for s in (1, -1):
            a = np.linspace(0, 1, 15)
            t = np.radians(s * (14 + 38 * i) * rng.uniform(.8, 1.2))
            l = size * .5 * rng.uniform(.88, 1.08)
            y, x = l * np.sin(np.pi * a) ** .8 * 1.0, .35 + 1.15 * np.sin(TAU * a) * .55 + .9 * np.sin(np.pi * a) + i * .25
            P = np.stack([x, s * y * np.cos(t), y * np.abs(s) * np.sin(t) * s], 1)
            S = np.array([.12, -np.sin(t) * s, np.cos(t)])
            ww = w * (.35 + .65 * np.sin(np.pi * a) ** .5)
            q.append(thicken(grid(np.stack([P - S * ww[:, None] / 2, P + S * ww[:, None] / 2], 1), mat=m), .07, 0))
    for s in (1, -1)[:2 if tails else 0]:
        a = np.linspace(0, 1, 9)
        l = tails * rng.uniform(.85, 1.1)
        P = np.stack([.35 + .25 * np.sin(a * 7 + s), s * (.3 + a * l * .22), -a * l], 1)
        q.append(thicken(grid(np.stack([P - [0, w * .42, 0], P + [0, w * .42, 0]], 1), mat=m), .07, 0))
        if metal:
            q.append(cyl(.18, 1.6, 8, metal).move(*(P[-1] - [0, 0, 1.2])))
    q.append(ball(.62, m, 10, (.9, 1.0, 1.15)).move(.6, 0, 0))
    return join(q)


def rosette(size=3.4, mt="silk #8a1c1c", n=14, layers=2, button=None):
    """a ribbon rosette (cm; back on x = 0)"""
    q, m = [], stuff(mt)
    for k in range(layers):
        b, R = np.linspace(0, TAU, n * 8 + 1), size / 2 * (1 - .32 * k)
        r = np.linspace(.12, 1, 5)[:, None]
        V = np.stack([.25 + .35 * k + r * (.35 + .28 * np.sin(b * n + k)), r * R * np.cos(b + .05 * np.sin(b * n * 2)), r * R * np.sin(b)], 2)
        q.append(thicken(facing(grid(V, mat=m), (1, 0, 0)), .06, 0))
    q.append(ball(size * .12, stuff(button or mt), 10).move(.75 + .3 * layers, 0, 0))
    return join(q)


def garters(o, t=.53, mt="silk #8a1c1c", width=2.2, style="tied", size=6.0, side=62, wear=.2, label="garters"):
    """garters below the knee: plain (band only), tied (bow at the outer side), rosette, buckle"""
    for s, b in ((1, "LLeg"), (-1, "RLeg")):
        p, P, N = o.band(b, t, width, stuff(mt, wear), thick=.16, lift=.1, label=label)
        a = np.degrees(np.arctan2(s * (P[:, 1] - P[:, 1].mean()), P[:, 0] - P[:, 0].mean()))
        i = np.abs(a - side).argmin()
        q = dict(tied=lambda: bow(size, stuff(mt, wear), 2, size * 1.1, width * .7, 3 + s), rosette=lambda: rosette(size * .8, stuff(mt, wear)), buckle=lambda: box(.25, width * 1.1, width * 1.3, "brass", .06).cut(box(1, width * .6, width * .75)).move(.2, 0, 0)).get(style)
        if q:
            o.put(q().scale(CM), at=P[i], upright=.9, label=label)


def points(o, z="waist", at=(-150, -110, -70, -35, 35, 70, 110, 150), mt="silk #2a2a32", length=7.0, tips="brass", bows=True, seed=0, label="points"):
    """ribbon points with metal tips that tie hose to doublet, or for show round the waist"""
    m, q = stuff(mt), []
    for i, a in enumerate(at):
        P, N = o.spot(a, Z(z))
        N = unit(N * (1, 1, .2))
        S = unit(np.cross(UP, N))
        for s in (1, -1):
            u = np.linspace(0, 1, 9)
            l = length * CM * RNG(seed + i * 2 + s).uniform(.8, 1.1)
            R = P + N * (.35 * CM + .05 * np.sin(u * 5)[:, None]) + S * (s * (.02 + .07 * u)[:, None]) - UP * (u * l)[:, None]
            R = o.core.out(R, .3)
            q.append(tube(R, .17 * CM, 5, m))
            e = unit(R[-1] - R[-2])
            q.append(tube([R[-1] - e * .02, R[-1] + e * 1.7 * CM], [.20 * CM, .07 * CM], 7, stuff(tips)))
            if bows:
                b = np.linspace(0, np.pi, 9)
                q.append(tube(P + N * .5 * CM + S * (s * np.sin(b) * 1.7 * CM)[:, None] + UP * ((np.sin(2 * b) * .7 + .1) * CM)[:, None], .16 * CM, 5, m))
        q.append(ball(.38 * CM, m, 8).move(*(P + N * .5 * CM)))
    g = o.weights(join(q), smooth=0)
    o.layer(g, label, None, False, grow=False)
    return g


# ---- crosses and badges as cloth sewn on
def sd_box(y, z, a, b, w, h):
    return np.maximum(np.abs(y - a) - w, np.abs(z - b) - h)


def sign(kind, y, z):
    """distance to a figure about 2 high (cross, crosslet, saltire, fleury, burgundy, christ, malta, george, fleur, lozenge, disc, heart, shield); y to the left, z up"""
    m = lambda *a: np.minimum.reduce(a)
    if kind in ("saltire", "burgundy"):
        u, v = (y + z) * .7071, (z - y) * .7071
        f = m(sd_box(u, v, 0, 0, 1.25, .13), sd_box(u, v, 0, 0, .13, 1.25))
        if kind == "burgundy":                                  # ragged staves
            for p, q in ((u, v), (v, u)):
                for i, x in enumerate((-1.0, -.62, -.28, .28, .62, 1.0)):
                    s = 1 if i % 2 else -1
                    f = m(f, sd_box(p, q, x, s * .24, .075, .16))
        return f
    A = [(y, z), (z, y), (y, -z), (z, -y)]
    if kind in ("cross", "george"):
        w = .2 if kind == "cross" else .16
        return m(sd_box(y, z, 0, 0, w, 1), sd_box(y, z, 0, 0, 1 if kind == "cross" else .78, w))
    if kind == "christ":
        f = m(sd_box(y, z, 0, 0, .13, .9), sd_box(y, z, 0, 0, .9, .13))
        for a, b in A:
            f = m(f, np.maximum(np.abs(a) - .13 - .33 * np.clip((b - .62) / .38, 0, 1), np.abs(b - .81) - .19))
        return f
    if kind == "malta":
        f = 9 + 0 * y
        for a, b in A:
            f = m(f, np.maximum(np.maximum(np.abs(a) - .06 - .42 * np.clip(b, 0, 1), -b), b - 1 + .28 * np.clip(1 - np.abs(a) / .4, 0, 1)))
        return f
    if kind == "fleury":                                        # the cross of the King's musketeers
        f = m(sd_box(y, z, 0, 0, .085, .72), sd_box(y, z, 0, 0, .72, .085))
        for a, b in A:
            c = np.abs(a)
            tip = np.maximum(c - .115 * np.sqrt(np.clip(1 - ((b - .80) / .22) ** 2, 0, 1)), np.abs(b - .80) - .22)
            curl = np.where(b > .60, np.abs(np.hypot(c - .175, b - .70) - .105) - .042, np.maximum(np.abs(np.hypot(c - .175, b - .70) - .105) - .042, .60 - b))
            curl = np.where((c < .175) & (b > .72), 9, curl)
            f = m(f, tip, curl, sd_box(c, b, 0, .585, .17, .035))
        return m(f, np.hypot(y, z) - .19)
    if kind == "flames":                                        # rays between the arms of that cross
        r, a = np.hypot(y, z), np.arctan2(z, y)
        k = np.abs((a - np.pi / 4 + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        return np.minimum(np.maximum(k * r - .075 * np.clip(1 - r / .62, 0, 1) - .012, r - .60), np.maximum(np.abs(k - .30) * r - .05 * np.clip(1 - r / .46, 0, 1) - .008, r - .44))
    if kind == "fleur":
        c = np.abs(y)
        return m(np.maximum(c - .26 * np.sqrt(np.clip(1 - ((z - .35) / .62) ** 2, 0, 1)), np.abs(z - .35) - .62), np.abs(np.hypot(c - .42, z - .30) - .27) - .11 + np.where(z < .1, (.1 - z) * .8, 0), sd_box(c, z, 0, -.16, .42, .07), np.maximum(c - .30 * np.clip((-.18 - z) / .6, 0, 1) - .05, np.abs(z + .52) - .38))
    if kind == "lozenge":
        return np.abs(y) * 1.25 + np.abs(z) - 1
    if kind == "heart":
        c = np.abs(y)
        return m(np.hypot(c - .42, z - .38) - .48, np.maximum((c * .72 + -(z + .85) * .62) * 1.0, z - .38))
    if kind == "shield":
        return np.maximum(np.abs(y) - .78 * np.sqrt(np.clip(1 - np.clip((-z - .0) / 1.0, 0, 1) ** 2, 0, 1)), np.abs(z) - 1)
    return np.hypot(y, z) - 1


def emblem(o, c, kind="cross", y=0, z=9.2, size=24, mt="silk #e8e4d8", back=False, edge=None, ew=.9, lift=.12, thick=.22, aspect=1.0, label="emblem"):
    """a figure cut from cloth and sewn on the front or back (see sign() for kinds); size = height in cm; edge: a second cloth that shows round it, ew cm wide"""
    h = size * CM / 2
    n = int(np.clip(size * 2.6, 24, 96))
    u = np.linspace(-1.35, 1.35, n)
    Y, X = u * h * aspect, u * h
    S, T = np.meshgrid(u, u)
    B = o.front(c, y * CM + S * h * aspect * (-1 if back else 1), Z(z) + T * h, back)
    P, N = c.at(B.reshape(-1, 3), c.thick + lift * CM)
    f = sign(kind, S, T).ravel()
    k = 1 / (size / 2)
    for g_, m, l in (((f - ew * k, edge, 0),) if edge else ()) + ((f, mt, .10 if edge else 0),):
        g = grid((P + N * l * CM).reshape(n, n, 3), mat=stuff(m))
        g = facing(g, N)
        g.at["f"] = g_
        g.w = o._from(c, P)
        g = clip(g, g.at["f"])
        g.at.pop("f")
        if len(g.v) > 3:
            o.layer(thicken(g, thick * CM, 0), label, None, False, grow=False)
    return c


# ================================================================ straps and sashes
def upright(o, part, p, n, lean=True, length=0.0, lift=.2, label="gear", weigh=True):
    """hangs a rigid thing from the point p (normal n) straight down over the clothes. The part: origin where it hangs, back on x = 0, looking +X, length = cm it reaches down"""
    x = unit(np.array(n) * (1, 1, 0) + 1e-6)
    q = np.array(p, float)
    down = -UP
    if lean and length:
        l = length * CM
        t = o.core.tree
        far = 0
        for s in (.35, .7, 1.0):
            h = t.ray_cast(q - UP * l * s + x * 2, -x, 2.6)
            if h[0] is not None:
                far = max(far, ((np.array(h[0]) - q) @ x) / s)
        e = unit(-UP * l + x * np.clip(far, -.25 * l, 1.2 * l))
        down = e
    y = unit(np.cross(-down, x))
    m = np.eye(4)
    xx = np.cross(y, -down)
    m[:3, :3], m[:3, 3] = np.stack([xx, y, -down], 1), q + xx * lift * CM
    g = part.scale(CM).xf(m)
    return o.weights(g, at=q[None] + RNG(1).normal(0, .10, (10, 3)), rigid=True) if weigh else g


def hoop(P, a0, a1):
    """the points of a closed strap between two shares of its length (from the shoulder forwards)"""
    n = len(P)
    return np.arange(int(a0 * n), int(a1 * n)) % n


def buckle(w=4.5, mt="brass", h=None):
    """square buckle with a tongue (cm, back on x = 0, strap along Z)"""
    h = h or w * .95
    q = box(.30, w + 1.1, h, mt, .08).cut(box(2, w * .92, h * .60)).move(.22, 0, 0)
    return q + tube([(.3, 0, h * .36), (.45, 0, 0), (.38, 0, -h * .40)], .13, 6, mt)


def baldric(o, side=1, width=9.0, mt="leather #5a3a22", pattern=None, border=None, fringe=0.0, low=-84, z=6.9, lining=None, wear=.3, hanger=True, label="baldric", thick=.32, bw=1.1, metal="brass", bk=True, over=.95):
    """broad sword belt over one shoulder (side 1 = left shoulder, sword at the right; use side=-1 for a sword at the left hip). pattern: 'embroidered #6e1a1d over=#caa24a' covers it; border: braid along both edges; fringe: cm of fringe"""
    m = stuff(mt, wear)
    p, P, N = o.sling(side, -low if side < 0 else low, z, width, m, over=over, thick=thick, label=label)
    if pattern:
        g = strip(P, N, width * .92, stuff(pattern, wear), .05, .03, closed=True)
        o.layer(o.weights(g, smooth=2), label, None, False, grow=False)
    if border:
        for s in (1, -1):
            g = strip(P, N, bw, stuff(border, wear), .13, .04, uv="real", closed=True, off=s * (width / 2 - bw * .45))
            o.layer(o.weights(g, smooth=2), label, None, False, grow=False)
    S = unit(np.cross(N, unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))))
    if fringe:
        for s in (1, -1):
            E = P + S * s * width / 2 * CM
            E = np.concatenate([E, E[:1]])
            g = o.fringe(E, fringe, stuff(border or "strand #c9a24a"), step_=.5, r=.10)
            v = o.env.out(g.v, .25)
            g.v = v
            o.layer(o.weights(g, smooth=0), label, None, False, grow=False)
    front = [i for i in range(len(P)) if N[i][0] > .55]
    if bk and front:
        i = min(front, key=lambda i: abs(P[i][2] - 9.3))
        T = unit(P[(i + 1) % len(P)] - P[i - 1])
        q = buckle(width * .8, stuff(metal), width * .62).scale(CM)
        R = np.eye(4)
        z_ = T if T[2] > 0 else -T
        R[:3, :3], R[:3, 3] = np.stack([N[i], unit(np.cross(z_, N[i])), z_], 1), P[i] + N[i] * .03
        o.layer(o.weights(q.xf(R), at=P[[i]] + RNG(0).normal(0, .05, (6, 3)), rigid=True), label, None, False, grow=False)
    if hanger:                                                  # frog for the scabbard at the lowest point
        i = P[:, 2].argmin()
        o.layer(upright(o, frog(m, stuff(metal), width), P[i] + N[i] * .02, N[i], lift=.3), label, None, False, grow=False)
    return p, P, N


def frog(mt="leather #4a2f1c", metal="brass", w=8.0):
    """the leather pocket in which scabbard and bayonet hang (cm)"""
    w = min(w, 8.0)
    g = plate([(-w * .5, 1.5), (w * .5, 1.5), (w * .42, -7), (w * .2, -10.5), (-w * .2, -10.5), (-w * .42, -7)], .45, mt, bevel=.12, plane="yz").move(.35, 0, 0)
    q = [g]
    for z in (-2.2, -7.4):
        a = np.linspace(-np.pi / 2, np.pi / 2, 9)
        P = np.stack([.5 + 2.3 * np.cos(a), w * .34 * np.sin(a), z + 0 * a], 1)
        q.append(sweep(P, [(-.12, -1.0), (.12, -1.0), (.12, 1.0), (-.12, 1.0)], mt, up=(0, 0, 1)))
    q += [rivets([(.62, s * w * .36, z) for s in (1, -1) for z in (.4, -4.8)], .32, metal, normals=[(1, 0, 0)] * 4)]
    return join(q)


def bottle(mt="wood #5a3a22", cap=None, h=9.0, r=1.5, cord="strand #b8a884", s=5.5):
    """one wooden powder bottle of a bandolier with its two strings (cm; hangs from the origin)"""
    b = lathe([(0, 0), (r * .8, 0), (r, .25), (r, h * .12), (r * .93, h * .16), (r * .96, h * .60), (r * .93, h * .70), (r, h * .72), (r, h * .76), (r * .80, h * .80), (r * .82, h * .90)], 14, mt)
    c = lathe([(r * .82, 0), (r * 1.08, .05), (r * 1.10, h * .20), (r * .95, h * .25), (r * .3, h * .275), (0, h * .28)], 14, cap or mt).move(0, 0, h * .74)
    q = [b, c]
    for k in (1, -1):
        q += [box(.55, .5, 1.1, mt, .12).move(0, k * (r + .15), h * .80), tube([(0, k * (r + .2), h * .72), (.05, k * (r + .35), h * .9), (0, k * (r * .95), h + s * .5), (-r * .6, k * .55, h + s)], .11, 5, stuff(cord))]
    return join(q).move(r + .15, 0, -h - s + .4)


def pouch(w=10, h=10, mt="leather #5a3c22", kind="bag", d=3.0, metal="brass"):
    """bullet bag (kind bag: drawstring; round: flap and button; box: cartridge box) in cm, hangs from the origin"""
    m = stuff(mt)
    if kind == "bag":
        n, a = 26, np.linspace(0, TAU, 26, endpoint=False)
        V = []
        for z, k in ((0, .52), (-.6, .60), (-1.2, .46), (-1.9, .50), (-3.2, .78), (-5.4, .98), (-7.4, 1.0), (-9.0, .84), (-9.8, .5), (-10, .05)):
            f = 1 + .10 * np.cos(a * 9 + z) * np.clip(1.2 + z / 5, 0, 1)
            V.append(np.stack([d * .5 + d * .55 * k * np.cos(a) * f, w / 2 * k * np.sin(a) * f, z * h / 10 + 0 * a], 1))
        g = grid(np.array(V), wrap=True, mat=m)
        g = facing(g, g.v - g.v.mean(0))
        return g + tube(np.stack([d * .5 + d * .31 * np.cos(a), w * .26 * np.sin(a), 0 * a - 1.25], 1), .16, 6, stuff("strand #c8b48c"), closed=True) + tube([(d * .8, .6, -1.3), (d * .95, 1.0, -3), (d * 1.05, .9, -4.6)], .13, 5, stuff("strand #c8b48c"))
    b = box(d, w, h, m, .5).move(d / 2, 0, -h / 2)
    n = 13
    u, s = np.linspace(-1, 1, 15), np.linspace(0, 1, n)
    drop = h * (.62 if kind == "round" else .8)
    e = np.sqrt(np.clip(1 - np.abs(u) ** (2.2 if kind == "round" else 6), 0, 1)) * .9 + .1
    R = np.stack([np.clip(s * 4, 0, 1) * d + .25, 0 * s, np.where(s < .25, .15, -(s - .25) / .75)], 1)
    V = np.stack([np.repeat(R[:, :1], 15, 1) + .12, np.repeat(u[None] * w * .53, n, 0), np.where(R[:, 2:] > 0, .18, R[:, 2:] * drop * e[None])], 2)
    g = thicken(facing(grid(V, mat=m), (1, 0, .4)), .22, 0)
    return join([b, g, knobpart(metal, .7).move(d + .45, 0, -drop * .82)])


def knobpart(mt="brass", r=.7):
    return lathe([(r, 0), (r, .2 * r), (r * .8, .55 * r), (0, .75 * r)], 12, stuff(mt)).rot("y", 90)


def flask(kind="horn", mt=None, metal="brass", l=17.0):
    """powder flasks (cm, hang from the origin): horn (cow horn), flat (flattened horn or wood with metal mounts), priming (small)"""
    if kind == "horn":
        t = np.linspace(0, 1, 20)
        P = np.stack([2.4 + 0 * t, l * .52 * np.sin(t * 2.0 - 1.0), -4 - l * .33 * np.cos(t * 2.0 - 1.0) + l * .16], 1)
        r = np.interp(t, [0, .08, .5, 1], [2.6, 2.7, 1.9, .75])
        q = [tube(P, r, 16, mt or "horn #6b5236"), tube([P[0] - (0, .1, 0), P[0] - unit(P[1] - P[0]) * .6], [2.62, 2.2], 16, "wood #5a3a22")]
        e = unit(P[-1] - P[-2])
        q += [tube([P[-1], P[-1] + e * 1.4, P[-1] + e * 1.7, P[-1] + e * 3.2], [.9, .85, .45, .35], 10, metal)]
        q += [tube([P[1] + (0, 0, 2.2), (.8, P[1][1] * .5, .4), (.3, 0, .6)], .16, 5, stuff("strand #8a6a44")), tube([P[-3], (.8, P[-3][1] * .5, .2), (.3, 0, .6)], .16, 5, stuff("strand #8a6a44"))]
        return join(q)
    k = .55 if kind == "priming" else 1.0
    prof = [(-7.2, 1.0), (-5.0, 5.0), (0, 4.3), (4.2, 2.6), (6.2, 1.5)]
    z = np.linspace(-7.2, 6.2, 16)
    w = np.interp(z, *zip(*prof))
    a = np.linspace(0, TAU, 24, endpoint=False)
    V = np.stack([1.9 + 1.7 * np.cos(a)[None] * np.clip(w / 4.5, .3, 1)[:, None], w[:, None] * np.sin(a)[None], np.repeat(z[:, None], 24, 1)], 2)
    g = grid(V, wrap=True, mat=mt or "leather #2a1c14 wear=.5", caps=True)
    g = facing(g, g.v - g.v.mean(0))
    q = [g, cyl(1.5, 1.6, 16, metal).move(1.9, 0, 6.6), cyl(.55, 3.6, 10, metal).move(1.9, 0, 8.6), box(.3, 3.4, .5, metal, .08).move(3.0, .9, 7.6)]
    for s in (1, -1):
        q.append(tube([(1.9, s * w[8], z[8]), (1.0, s * 3.4, 7), (.4, s * .6, 13)], .16, 5, stuff("strand #6a2a22")))
    return join(q).move(0, 0, -13).scale(k)


def bandolier(o, side=1, n=12, mt="leather #6b4a2c", bottles="wood #4a3222", cap=None, width=4.6, z=7.1, low=-86, bag=True, prime=True, cord="strand #b8a884", wear=.35, drop=5.0, label="bandolier", over=.92, metal="brass", bagmat=None):
    """the musketeer's collar of charges ("twelve apostles"): a strap from one shoulder to the other hip with n hanging powder bottles, bullet bag and priming flask"""
    m = stuff(mt, wear)
    p, P, N = o.sling(side, low if side > 0 else -low, z, width, m, over=over, label=label)
    bt, k = bottle(stuff(bottles), cap and stuff(cap), cord=cord, s=drop), len(P)
    ok = [i for i in range(k) if abs(N[i][2]) < .6 and P[i][2] < 10.25]
    fr = [i for i in ok if N[i][0] > 0]
    ba = [i for i in ok if N[i][0] <= 0]
    s = P[:, 2]
    out = []
    for g, c in ((fr, round(n * .58)), (ba, n - round(n * .58))):
        g = sorted(g, key=lambda i: -s[i])
        for x in np.linspace(.04, .90, c) * (len(g) - 1):
            i = g[int(round(x))]
            out.append(upright(o, bt, P[i] + N[i] * .01 - UP * width * .2 * CM, N[i], True, 9.0 + drop, .1))
    o.layer(join(out), label, None, False, grow=False)
    i = P[:, 2].argmin()
    if bag:
        o.layer(upright(o, pouch(9.5, 10, bagmat or mt), P[i] + N[i] * .02, N[i], True, 11, .2), label, None, False, grow=False)
    if prime:
        j = (i + 5) % k if N[(i + 5) % k][0] > N[(i - 5) % k][0] else (i - 5) % k
        o.layer(upright(o, flask("priming", metal=stuff(metal)), P[j] + N[j] * .02, N[j], True, 11, .3), label, None, False, grow=False)
    f = [i for i in fr if abs(P[i][2] - 9.75) < .3]
    if f:
        i = f[len(f) // 2]
        T = unit(P[(i + 1) % k] - P[i - 1])
        T = T if T[2] > 0 else -T
        R = np.eye(4)
        R[:3, :3], R[:3, 3] = np.stack([N[i], unit(np.cross(T, N[i])), T], 1), P[i] + N[i] * .02
        o.layer(o.weights(buckle(width, stuff(metal)).scale(CM).xf(R), at=P[[i]] + RNG(0).normal(0, .05, (6, 3)), rigid=True), label, None, False, grow=False)
    return p, P, N


def shoulder_sash(o, side=1, mt="silk #c9c2b0", width=17.0, folds=6, depth=.9, low=-78, z=7.35, knot=True, tails=26, fringe=5.0, fringe_mat=None, seed=0, wear=.2, label="sash", narrow=.45, over=.80):
    """scarf of an officer or party colour from one shoulder (1 = left) to the other hip, in soft folds, knotted there"""
    m = stuff(mt, wear, "silk")
    low = low if side > 0 else -low
    _, P, N = o.sling(side, low, z, 3.0, m, over=over, lift=.3, wear=False, label=label)
    P = P - N * .3 * CM
    k = len(P)
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    S = np.cross(N, T)
    i0 = int(P[:, 2].argmin())
    d = np.abs((np.arange(k) - i0 + k // 2) % k - k // 2) / (k / 2)          # 0 at the knot .. 1 on the shoulder
    w = width * (narrow + (1 - narrow) * np.sin(np.pi / 2 * np.clip(d * 2.2, 0, 1))) * np.where(d > .8, 1 - .28 * (d - .8) / .2, 1)
    u = np.linspace(-.5, .5, folds * 7 + 1)
    s = np.arange(k) / k * TAU
    q = RNG(seed)
    e = np.sort(np.concatenate([[-.02, 1.02], np.linspace(0, 1, folds + 1)[1:-1] + q.uniform(-.3, .3, folds - 1) / folds]))
    v = u[None] + .5 + .07 * (np.sin(s * 2 + seed) + np.sin(s * 3 + 1))[:, None] + .03 * np.sin(s[:, None] * 5 + u[None] * 7)
    i = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
    x = np.clip((v - e[i]) / (e[i + 1] - e[i]), 0, 1)
    f = q.uniform(.5, 1, len(e))[i] * np.sin(np.pi * x ** .72) ** .75 * np.clip((.5 - np.abs(u)) * folds * 1.6, 0, 1)[None] ** .6
    V = P[:, None] + S[:, None] * (u[None] * w[:, None] * CM)[..., None]
    sh = V.shape
    V = o.core.out(V.reshape(-1, 3), .15).reshape(sh)
    for _ in range(3):
        V = V * .5 + (np.roll(V, 1, 0) + np.roll(V, -1, 0)) * .25
        V = o.core.out(V.reshape(-1, 3), .15).reshape(sh)
    V = V + N[:, None] * ((.1 + depth * (.2 + .8 * f)) * CM)[..., None]
    g = facing(grid(V, mat=m, wrap_rows=True), np.repeat(N, len(u), 0))
    g = o.weights(g, smooth=4)
    o.layer(g, label, None, False, grow=g)
    if knot:
        p = P[i0] + N[i0] * .10
        a = np.degrees(np.arctan2(p[1], p[0] - .3))
        o.knot(a, p[2], width * .42, m, label=label, seed=seed)
        for j, l in enumerate((tails, tails * .85)):
            o.hang(a + (6 if j else -7), p[2] - .05, l, width * .42, m, folds=3, fringe=fringe, fringe_mat=stuff(fringe_mat or mt, None, "silk"), sway=(-2, 2)[j], seed=seed + j, label=label, lift=.35 + .4 * j)
    return g


def waist_sash(o, mt="silk #8a1c1c", z="waist", height=11, side=72, tails=(34, 28), fringe=5.0, fringe_mat=None, tilt=1.0, folds=7, seed=0, wear=.2, label="sash", width=None, depth=.8, knot=6, **kw):
    """sash wound round the waist, knotted at `side` degrees with hanging ends"""
    m = stuff(mt, wear, "silk")
    fm = stuff(fringe_mat, None, "silk") if fringe_mat else m
    g = o.sash(z, height, m, folds, depth, tilt, seed=seed, label=label, **kw)
    if knot:
        o.knot(side, z, knot, m, label=label, seed=seed)
        for j, l in enumerate(tails):
            o.hang(side + (5 if j else -5), Z(z) - .08, l, width or height * .62, m, folds=3, fringe=fringe, fringe_mat=fm, sway=(-2.5, 2.0)[j % 2], seed=seed + j, label=label, lift=.35 + .35 * j)
    return g


def woven_sash(o, colors=None, z="waist", width=11, side=70, tails=(46, 40), fringe=16, wear=.3, label="sash", turns=2):
    """finger-woven arrow sash of the voyageurs, wound tight, with long twisted fringes. colors: text such as '#8c1d1f a=#1f2f55 b=#d8b85a d=#e6dcc0 e=#2f4a30'"""
    m = stuff("arrows " + (colors or "#8c1d1f"), wear)
    for i in range(turns):
        a = np.linspace(-180, 180, 72, endpoint=False)
        h = Z(z) + (.10 - .20 * i + .05 * np.sin(np.radians(a) * 1 + i * 2)) * (1 if turns > 1 else 0)
        P = o.spot(a, h)[0]
        P[:, :2] = hull2(P[:, :2])
        _, Q, N = o.lay(P, width * (.92 if i else 1), m, thick=.25, closed=True, label=label, wear=False)
        g = o.weights(strip(Q - N * .25 * CM, N, width * (.86 if i else 1), m, .28, .02, closed=True), smooth=3)
        o.layer(g, label, None, False, grow=g)
    o.knot(side, z, 6.5, m, label=label)
    for j, l in enumerate(tails):
        a = np.radians(side + (7 if j else -6))
        p, n = o.spot(side + (7 if j else -6), Z(z) - .12)
        k = 14
        x = unit(np.array([-np.sin(a), np.cos(a), 0]))
        w = width * .62
        S = np.array([p + x * (u * w * CM * .8) for u in np.linspace(-.5, .5, 5)])
        M = march(o.core, S + unit(n) * .06, np.tile(-UP, (5, 1)) + x * (.06 if j else -.08), l * CM / k, k, .5 + .5 * j, .25, .3)
        C, D = M.mean(1), unit(np.cross(np.gradient(M.mean(1), axis=0), x))
        D = D if (D @ unit(n * (1, 1, 0))).sum() > 0 else -D
        g = strip(C, D, w, m, .25, 0, waves=0)
        E = np.array([C[-1] + x * u * w * CM for u in np.linspace(-.5, .5, 5)])
        q = rng_fringe(o, E, fringe, ["strand #8c1d1f", "strand #1f2f55", "strand #d8b85a", "strand #e6dcc0", "strand #2f4a30"], j)
        o.layer(o.weights(g + q, smooth=3), label, None, False, grow=False)


def rng_fringe(o, E, length, mats, seed=0, n=13, r=.20):
    """twisted strings of several colours"""
    rng, q = RNG(seed), []
    for i, p in enumerate(path(E, n)):
        l = length * CM * rng.uniform(.85, 1.08)
        d = rng.normal(0, .05, 3) * (1, 1, 0)
        u = np.linspace(0, 1, 7)[:, None]
        q.append(tube(p + d * np.sin(u * 5) - UP * u * l, np.linspace(r, r * .7, 7) * CM, 5, stuff(mats[i % len(mats)])))
        q.append(ball(r * 1.6 * CM, stuff(mats[i % len(mats)]), 6).move(*(p - UP * l * .8 + d * np.sin(4))))
    return join(q)


def rope_belt(o, z="waist", r=.75, mt="rope #a08a60", turns=2, side=18, ends=(30, 24), label="belt", knots=True):
    """a rope tied round the waist"""
    for i in range(turns):
        a = np.linspace(-180, 180, 64, endpoint=False)
        P = o.spot(a, Z(z) + (i - (turns - 1) / 2) * 2.1 * r * CM + .03 * np.sin(np.radians(a) * 2 + i))[0]
        P[:, :2] = hull2(P[:, :2])
        o.cord(P, r, stuff(mt), closed=True, label=label)
    p, n = o.spot(side, Z(z))
    k = join([tube(np.stack([.5 * np.cos(b) * .5 + .7, 1.25 * np.cos(b + q) , 1.05 * np.sin(b) + (q - .8) * .3], 1) * r * 1.35, r * .95, 8, stuff(mt), closed=True) for b in [np.linspace(0, TAU, 18, endpoint=False)] for q in (0, .8, 1.6)])
    o.put(k.scale(CM), side, z, label=label)
    for j, l in enumerate(ends):
        s = side + (7 if j else -6)
        p, n = o.spot(s, Z(z) - .05)
        M = march(o.core, [p + n * .05] * 2 + np.array([[0, 0, 0], [0, .01, 0]]), [(0, .06 * (1 if j else -1), -1)] * 2, l * CM / 14, 14, .8, .3, 0)[:, 0]
        o.cord(M, r * .95, stuff(mt), label=label, tight=2)
        if knots:
            e = M[-1]
            g = join([ball(r * 1.7 * CM, stuff(mt), 9, (1, 1, .85)).move(*e), o.fringe([e - (0, .03, .02), e - (0, 0, .02), e + (0, .03, -.02)], 4, stuff("strand " + hexof(mt, "#a08a60")), step_=.14, r=.07)])
            o.layer(o.weights(g, smooth=0), label, None, False, grow=False)


# ================================================================ age and poverty
def torn(o, z, deep=5.0, seed=0, n=9):
    """hem that is frayed and torn: pass it as cuts=dict(hem=torn(o, 'thigh'))"""
    zh, rng = Z(z), RNG(seed)
    A, D, W = rng.uniform(-180, 180, n), rng.uniform(.25, 1, n) * deep * CM, rng.uniform(3, 9, n)

    def fn(P):
        a = o.angle(P)
        h = .5 * CM * (1 + wob(np.radians(a) * 6, seed, lo=1, hi=5)) + .35 * CM * np.sin(np.radians(a) * 47 + 2 * wob(np.radians(a) * 9, seed + 1))
        for x, d, w in zip(A, D, W):
            h = np.maximum(h, d * np.clip(1 - np.abs((a - x + 180) % 360 - 180) / w, 0, 1) ** .8)
        return np.where(o.is_arm(P), -1, zh + h - P[:, 2])
    return fn


def patches(o, c, n=4, mats=("kersey #6b5a48", "kersey #4a4a50", "linen #a89a78"), size=(6, 10), seed=0, where=None, thread="strand #cfc4a4"):
    """sewn-on patches with coarse stitches at likely places (elbows, shoulder, skirts); where = [(y cm, z, back), ...]"""
    rng = RNG(seed)
    B = c.part.at["base"]
    lo = B[~o.is_arm(B), 2].min() + .5
    spots = where or [(rng.uniform(4, 12) * rng.choice([1, -1]), rng.uniform(lo, 9.9), rng.random() < .45) for _ in range(n)]
    for i, (y, z, back) in enumerate(spots):
        w, h = rng.uniform(*size), rng.uniform(*size)
        sk = rng.uniform(-1.2, 1.2, 4)
        t = np.linspace(-.5, .5, max(6, int(h / .9)))
        u = np.linspace(-.5, .5, max(6, int(w / .9)))
        U, T = np.meshgrid(u, t)
        Y = (y + U * (w + sk[0] * T)) * CM
        H = Z(z) + (T * (h + sk[1] * U) + sk[2] * U) * CM
        G = o.front(c, Y, H, back)
        o.panel(c, G, stuff(mats[i % len(mats)], .5), lift=.04, thick=.18)
        E = np.concatenate([G[0], G[1:, -1], G[-1][::-1][1:], G[:-1, 0][::-1]])
        stitches(o, c, E, thread, 1.3, .8, .08, side=0, label=c.label + "_stitches")
    return c


def fur_edge(o, c, edge, width=4.0, color="#3a2a1e", length=2.6, n=2600, side=None, seed=0, tip=None, P=None, N=None, closed=False):
    """fur along an edge of a garment (or along own points P with normals N): a soft roll with strands"""
    runs = [(P, N, closed)] if P is not None else c.edges(edge, side, n=.1)
    base = "wool %s" % color
    for P, N, cl in runs:
        for _ in range(4):
            P[1:-1] = P[1:-1] * .5 + (P[:-2] + P[2:]) * .25
        T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if cl else np.gradient(P, axis=0))
        S = unit(np.cross(N, T))
        a = np.linspace(-.9, np.pi + .9, 9)
        w = width * CM / 2
        C = P + S * w * .55
        th = c.thick if c is not None else .02
        V = C[:, None] + S[:, None] * (np.cos(a) * w)[None, :, None] + N[:, None] * ((np.sin(a) * .8 * w) + th)[None, :, None]
        g = grid(V, mat=stuff(base, .3), wrap_rows=cl)
        D = (S[:, None] * np.cos(a)[None, :, None] + N[:, None] * np.sin(a)[None, :, None])
        g = o.weights(facing(g, D.reshape(-1, 3)), smooth=2)
        o.layer(g, (c.label if c is not None else "coat") + "_fur", None, False, grow=False)
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        o.layer(hairs(g, int(n * L / 6), length, color, tip, seed, flow=-UP * .5), (c.label if c is not None else "coat") + "_fur", None, False, grow=False)
    return c


def hairs(g, n, length=2.5, color="#3a2a1e", tip=None, seed=0, flow=(0, 0, -.5), width=.30, stand=.75, mt=None):
    """n flat strands growing out of the part g (it has weights)"""
    rng = RNG(seed)
    t, own = g.tris()
    A, B, C = (g.v[g.lv[t[:, i]]] for i in range(3))
    ar = np.linalg.norm(np.cross(B - A, C - A), axis=1)
    i = rng.choice(len(t), n, p=ar / ar.sum())
    u, v = rng.random(n), rng.random(n)
    f = u + v > 1
    u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v)
    N = unit(np.cross(B - A, C - A))[i]
    P = A[i] + (B - A)[i] * u[:, None] + (C - A)[i] * v[:, None]
    V = g.lv[t[i, 0]]
    d = unit(N * stand + np.asarray(flow, float) + rng.normal(0, .28, (n, 3)))
    l = length * CM * rng.uniform(.6, 1.15, n)[:, None]
    s = unit(np.cross(d, N + rng.normal(0, .3, (n, 3)))) * width * CM / 2
    Q1 = P + d * l * .55
    Q2 = P + unit(d + np.asarray(flow, float) * .55) * l
    pts = np.stack([P - s, P + s, Q1 - s * .8, Q1 + s * .8, Q2], 1).reshape(-1, 3)
    k = np.arange(n)[:, None] * 5
    lv = np.concatenate([(k + [0, 1, 3, 2]), (k + [2, 3, 4])], 1)
    q = Part(pts, lv=lv.ravel(), fs=np.concatenate([[0], np.cumsum(np.tile([4, 3], n))]), mat=stuff(mt or "strand " + color))
    q.w = {b: np.repeat(x[V], 5) for b, x in g.w.items()}
    sh = rng.uniform(-.35, .25, n)
    tint = np.repeat(sh[:, None], 5, 1)
    tint[:, 4] += .25 if tip is None else 0
    tint[:, :2] -= .3
    q.at["tint"] = np.repeat(tint.reshape(-1, 1), 3, 1)
    return q


# ================================================================ garments: common parts
def on_arm_area(o):
    """area function: the sleeves"""
    def fn(P):
        a = o.b.arm(P)
        return np.where(P[:, 2] > 8.6, np.where(a > .05, -o.armside(P), 1.0), np.where(a > .5, -1.0, 1.0))
    return fn


def half(side=1):
    """area function: the left (1) or right (-1) half, for clothes of two colours (mi-parti)"""
    return lambda P: -P[:, 1] * side


def ring_at(o, c, a, z):
    """places on the shell of c at angles a (degrees) and heights z round the trunk"""
    a, z = np.broadcast_arrays(np.radians(np.asarray(a, float)), np.asarray(z, float))
    t = c._tree()[0]
    xf, xb, _ = o.girth(z.ravel())
    out = []
    for q, h, m in zip(a.ravel(), z.ravel(), (xf + xb) / 2):
        d = np.array([np.cos(q), np.sin(q), 0])
        r = t.ray_cast(np.array([m, 0, h]), d, 3)
        out.append(r[0] if r[0] is not None else t.find_nearest(np.array([m, 0, h]) + d * 1.2)[0])
    return np.array(out, float).reshape(a.shape + (3,))


def bulge(o, c, amp=2.2, z0=9.8, z1=8.45, z2=7.95, width=70):
    """peascod belly of the 1570s-90s: the padded front hangs over the waist (garment made with wear=False)"""
    B = c.part.at["base"]
    z = B[:, 2]
    f = np.where(z > z1, step(z, z0, z1), np.clip((z - z2) / (z1 - z2), 0, 1) ** .5)
    a = np.clip(1 - (np.abs(o.angle(B)) / width) ** 2, 0, 1)
    c.part.v = c.part.v + np.array([1.0, 0, -.25]) * (f * a * amp * CM * ~o.is_arm(B))[:, None]
    return c


def pleats(o, c, at=(104, -104), spread_=30, n=4, depth=1.3, top=7.85):
    """bunches of deep pleats in the skirts at the side seams (garment made with wear=False)"""
    p = c.part
    B, N = p.at["base"], unit(p.normals() * (1, 1, .2))
    a, z = o.angle(B), B[:, 2]
    d = np.zeros(len(B))
    for x in at:
        q = (a - x + 180) % 360 - 180
        e = np.clip(1 - np.abs(q) / spread_, 0, 1)
        d += (np.cos(q / spread_ * np.pi * n) * .5 + .1) * np.clip(e * 2.2, 0, 1)
    p.v = p.v + N * (d * depth * CM * np.clip((top - z) / 1.2, 0, 1) * ~o.is_arm(B))[:, None]
    return c


def placket(o, c, z0="neck", z1="waist", y0=-1.2, y1=1.5, mt=None, down=.12):
    """the lap of a buttoned front"""
    a, b = Z(z1) + .02, Z(z0) - down + .06
    o.flat(c, y0, y1, a, b, stuff(mt) if mt else c.part.mats[0], lift=0, thick=.20)
    return c


def closed(*z):
    return [(h, .05) for h in z]


def finish(o, c, pre=None, lining=None, cover=True, back=22):
    if pre:
        pre(o, c)
    return done(o, c, cover, lining=lining, back=back)


def tailor(o, label, mt, wear=.3, areas=(), tear=None, seed=0, hem="hip", cuts=None, fabric=None, **kw):
    """o.top() that knows this module's materials, does not put the garment on yet (use finish), and tears the hem of worn clothes"""
    m = stuff(mt, wear)
    cuts = dict(cuts or {})
    tear = max(0, wear - .62) * 22 if tear is None else tear
    if tear and "hem" not in cuts:
        cuts["hem"] = torn(o, hem, tear, seed)
    kw.setdefault("thick", None)
    return o.top(label, m, fabric=fabric or fab(m), hem=hem, areas=[(f, stuff(x, wear)) for f, x in areas], cuts=cuts, wear=False, **kw)


# ================================================================ body garments
def shirt(o, mt=LINEN, hem="seat", neck="band", open_=9, wide=1.0, sleeve=.985, wear=.3, label="shirt", cuffs=True, rolled=False, seed=0, pre=None, **kw):
    """linen shirt, cut full. neck: band (narrow standing collar), fall (turned-down collar), low (wide and gathered, about 1500), open; open_: depth of the slit in cm; rolled: sleeves rolled up above the elbow; wide 1 = 3-4 cm looser than the body"""
    s = .44 if rolled else sleeve
    c = tailor(o, label, mt, wear, seed=seed, hem=hem, **{**dict(ease=dict(chest=3 * wide, waist=3.2 * wide, hip=3.2 * wide), neck=(11.5, 0) if neck == "low" else (7.8, 0 if neck == "band" and not open_ else 3), arm=(4 * wide, 4.4 * wide, 1.4 if not rolled else 3),
               full=(1.14, 1.24, 1.14), front=[("neck", .35), (10.75 - open_ * CM - .25, .05)] if open_ else None, sleeve=s), **kw})
    finish(o, c, pre)
    m = c.part.mats[0]
    if neck in ("band", "fall"):
        o.collar(c, 3.0 if neck == "band" else 3.4, 0 if neck == "band" else 6.5, m, thick=.14, point=2.5)
    elif neck == "low":
        o.trim(c, "neck", m, 1.4, inset=0)
    if rolled:
        o.cuffs(c, 6, m, out=.7, flare=.4, thick=.5)
    elif cuffs:
        o.cuffs(c, 4.0, m, out=.12, flare=.06, thick=.14)
    return c


DOUBLET = dict(
    soldier=dict(z=8.02, ease=(1.6, 1.2), arm=(3.0, 2.6, 1.0), collar=5, wings=3.0, wing="plain", tabs=dict(n=8, length=(10, 12), shape="square"), n=15, r=.60),
    spanish=dict(z=7.95, ease=(1.5, 1.0), arm=(2.6, 2.0, .7), collar=6.5, wings=3.0, wing="tabs", tabs=dict(n=12, length=5.0, shape="square", flare=1.2), n=22, r=.48, peascod=2.4, dip=2.6),
    tudor=dict(z=7.95, ease=(1.7, 1.2), arm=(3.4, 2.6, .9), collar=4, wings=0, wing="roll", tabs=dict(n=4, length=9, shape="square", gap=1), n=12, r=.55),
    cavalier=dict(z=8.12, ease=(1.6, 1.4), arm=(4.2, 3.2, 1.0), collar=5.5, wings=2.6, wing="plain", tabs=dict(n=6, length=(18, 16), shape="round", gap=3), n=16, r=.55, slashes="cavalier", dip=2.0),
    short=dict(z=8.35, ease=(2.2, 2.6), arm=(3.4, 4.0, 3.6), collar=0, wings=0, tabs=None, n=9, r=.5, sleeve=.60, neck=(8, 0), open_=True),
    landsknecht=dict(z=8.05, ease=(2.0, 1.4), arm=(3.4, 2.6, .8), collar=0, wings=0, tabs=None, n=0, neck=(11.5, 5), slashes="landsknecht", puffs=((.03, .27, .50), (3.2, 2.5)), full=(1.05, 1.10, 1.0)),
    reiter=dict(z=8.0, ease=(1.7, 1.2), arm=(4.0, 3.0, 1.0), collar=6, wings=0, tabs=dict(n=10, length=4, shape="round"), n=18, r=.5, slashes="reiter", puffs=((.03, .22, .42), (2.8, 2.0))),
    peasant=dict(z=6.75, ease=(2.6, 3.0), arm=(3.4, 3.2, 2.2), collar=3, wings=0, tabs=None, n=8, r=.6, flare=5, pins=("neck", "cuff"), straight=.5))


def slashing(o, name, n=1.0):
    """named patterns of cuts for doublets, jerkins and hose; also a pattern of your own from panes(), cuts(), both()"""
    if isinstance(name, Cut):
        return name
    if isinstance(name, (list, tuple)):
        return both(*[slashing(o, x) for x in name])
    P = dict(sleeves=lambda: cuts(o, "arm", 7, 6, (.12, .88), 6.0, 1.3), panes=lambda: panes(o, "arm", 8, (.06, .50), 1.7),
             chest=lambda: cuts(o, "trunk", 16, 3, (10.05, 8.6), 6.0, 1.2, stagger=False, only=(-62, 62)), body=lambda: cuts(o, "trunk", 18, 4, (10.0, 8.45), 5.0, 1.2),
             cavalier=lambda: both(panes(o, "arm", 7, (.05, .47), 1.9), panes(o, "trunk", 11, (10.25, 8.9), 1.3, only=(-60, 60)), panes(o, "trunk", 11, (10.25, 9.0), 1.2, only=(125, 235))),
             landsknecht=lambda: both(panes(o, "arm", 9, (.055, .255), 2.8, end=.4), panes(o, "arm", 9, (.285, .485), 2.6, 20, end=.4), cuts(o, "arm", 5, 4, (.58, .90), 5.5, 1.5, 25, stagger="zigzag"),
                                      cuts(o, "trunk", 14, 3, (9.75, 8.45), 7.5, 1.7, 32, stagger="zigzag")),
             reiter=lambda: both(panes(o, "arm", 10, (.05, .21), 2.0), panes(o, "arm", 10, (.24, .41), 1.8, 18), cuts(o, "trunk", 20, 5, (10.0, 8.35), 3.6, .9, stagger=True)),
             mary_rose=lambda: cuts(o, "trunk", 26, 6, (9.95, 8.3), 3.4, .75), long=lambda: panes(o, "trunk", 14, (10.0, 8.3), 1.4),
             thigh=lambda: cuts(o, "leg", 8, 4, (.10, .42), 6.0, 1.7, 0), knee=lambda: panes(o, "leg", 9, (.36, .55), 2.4))
    if name not in P:
        raise ValueError("slashes '%s'; known: %s" % (name, " ".join(P)))
    return P[name]()


def doublet(o, mt="#5a3a28", style="soldier", sleeves=None, under=LINEN, trim=None, trims=("front",), buttons="brass wear=.4", holes=None, slashes=None, puffs=None, lining=None, wear=.3, label="doublet", seed=0, other=None, puff_h=1.3, pre=None,
            guard=None, seamwork=True, tabmat=None, **kw):
    """doublet 1500-1670. style: soldier (1620-45), spanish (1570-1600, peascod), tudor (1540), cavalier (1635, satin with panes and deep skirts), short (1660), landsknecht (1515-30), reiter (1550-70), peasant (plain jacket).
    sleeves: other cloth for the sleeves; under: linen or silk seen in the cuts; slashes: name or pattern, see slashing(), False = none; trim: braid down the front (and trims = other edges); holes: material of long buttonholes;
    other: colour of the left half (mi-parti); any value of DOUBLET can be given (collar, wings, tabs=dict(...) or None, n buttons, peascod ...), the rest goes to o.top()"""
    S = {**DOUBLET[style], **kw}
    g = lambda k, d=None: S.pop(k, d)
    z, e, collar, wg, wing, tb, n, r, pc, dip, sl, pf, op = g("z"), g("ease"), g("collar", 0), g("wings", 0), g("wing", "plain"), g("tabs"), g("n", 0), g("r", .6), g("peascod", 0), g("dip", 0), g("slashes"), g("puffs"), g("open_")
    sl, pf = sl if slashes is None else slashes, pf if puffs is None else puffs
    ar = ([(on_arm_area(o), sleeves)] if sleeves else []) + ([(half(1), other)] if other else [])
    cu = {}
    if dip:
        cu["hem"] = lambda P: np.where(o.is_arm(P), -1, z - dip * CM * np.clip(1 - np.abs(o.angle(P)) / 60, 0, 1) - P[:, 2])
    c = tailor(o, label, mt, wear, ar, 0 if tb else None, seed, z - (dip * CM if dip else 0), cu, **{**dict(ease=dict(chest=e[0], waist=e[1], hip=e[1] + .6) if isinstance(e, tuple) else e, straight=0, full=(1.04, 1.13, 1.02), slack=(1.0, 1.06), sleeve=.97,
               front=closed("neck", z - .5) if n else ([("neck", 1.6), (z - .5, 5)] if op else None), pins=("neck", "cuff", "hem"), neck=(8, 0)), **S})
    if pc:
        bulge(o, c, pc)
    if pf:
        puff(o, c, "arm", pf[0], pf[1], seed=seed)
    if sl:
        slash(o, c, slashing(o, sl), under, puff_h, seed=seed)
    finish(o, c, pre, lining)
    m = c.part.mats[0]
    if style == "landsknecht" or (not collar and not op):
        o.trim(c, "neck", stuff(guard or mt, wear), 1.8, inset=0)
    if pf:                                                      # the ties between the puffs
        for t in pf[0][1:]:
            tie(o, c, "arm", t, 1.5, guard and stuff(guard, wear))
    if seamwork and not pf:
        seams(o, c, ("arm", "curved") if style != "peasant" else ("arm", "side"), .4)
    if collar:
        o.collar(c, collar, mat=stuff(sleeves if sleeves and style == "tudor" else mt, wear), lean=.05)
    if n:
        placket(o, c, "neck", z)
        if trim and "front" in trims:
            for s in (1, -1):
                o.trim(c, "front", stuff(trim, wear), 1.1, s, 1.7)
        fasten(o, c, "neck", z, n, buttons, r, 0, holes)
    if trim:
        for t in trims:
            if t != "front":
                o.trim(c, t, stuff(trim, wear), 1.1)
    if wg:
        wings(o, c, wg, stuff(mt, wear), wing, trim=trim if trim and "wings" in trims else None)
    if tb:
        tabs(o, z, mt=stuff(tabmat or mt, wear), lining=lining, trim=trim if trim and "tabs" in trims else None, dip=dip, label=label + "_tabs", **tb)
        P = ring_at(o, c, np.linspace(-180, 180, 61), z + .05 - np.clip(1 - np.abs(np.linspace(-180, 180, 61)) / 60, 0, 1) * dip * CM)
        o.lace(c, P, m, .7, .18, .02, label=label + "_seams")
    return c


def jerkin(o, mt="buff #8a6238", style="plain", hem=6.72, sleeves=None, under=LINEN, collar=4, wing=3.0, close="buttons", n=11, metal="brass", slashes=None, trim=None, wear=.4, label="jerkin", seed=0, thong="leather #2c1d12", vents=(90, -90, 180), pre=None, ease=None, **kw):
    """sleeveless leather (or cloth) jerkin with short skirts, worn over a doublet or shirt. style: plain, slashed (pinked in rows, Mary Rose), long (long cuts), studded (rows of rivets), quilted.
    close: buttons, laced, open, hooks"""
    f = [("neck", .05), (hem, .05)] if close not in ("open", "laced") else [("neck", 1.0), ("waist", 1.0), (hem, 2.2)] if close == "laced" else [("neck", 3), ("waist", 3.5), (hem, 6)]
    c = tailor(o, label, mt, wear, (), None, seed, hem, **{**dict(ease=ease or dict(chest=1.3, waist=1.1, hip=2.2), flare=5, straight=.05, sleeve=None, armhole=2.0, front=f, vents=[(a, 7.7, 1.0) for a in vents], full=(1.02, 1.05, 1.06), slack=(1, 1), neck=(8.4, 0), pins=("neck", "armhole")), **kw})
    if style == "quilted":
        quilt(o, c, "vertical", 3.4, .6)
    if slashes or style in ("slashed", "long"):
        slash(o, c, slashing(o, slashes or ("mary_rose" if style == "slashed" else "long")), under, .35, seed=seed)
    finish(o, c, pre)
    m = c.part.mats[0]
    seams(o, c, ("curved",), .4)
    for e in ("hem", "armhole", "front", "neck") if not trim else ():
        o.trim(c, e, tone(m, .8), .55, inset=.35, thick=.07)
    if trim:
        for e in ("hem", "armhole", "front"):
            o.trim(c, e, stuff(trim, wear), 1.1, inset=.2)
    if style == "studded":
        zz = np.arange(hem + .25, 10.1, .36)
        A, H = np.meshgrid(np.arange(-172, 180, 14.4), zz)
        A = A + np.where(np.arange(len(zz)) % 2, 7.2, 0)[:, None]
        P = ring_at(o, c, A, H).reshape(-1, 3)
        P = P[~o.is_arm(P) & (o.armside(P) < -.12)]
        o.buttons(c, P, stuff(metal), .55, .02, label=label + "_studs")
    if collar:
        o.collar(c, collar, mat=m, lean=.04)
    if wing:
        wings(o, c, wing, m, "plain" if style != "slashed" else "tabs")
    if close == "buttons":
        placket(o, c, "neck", "waist")
        fasten(o, c, "neck", 7.9, n, metal, .62, 0)
    elif close == "hooks":
        fasten(o, c, "neck", 7.9, n, metal, .4, .9, kind="flat")
    elif close == "laced":
        laced(o, c, "neck", 7.8, n, thong)
    return c


def laced(o, c, z0="neck", z1="waist", n=9, mt="leather #2c1d12", y=1.7, r=.20, cross=True, ends=9, metal=None, back=False, label=None):
    """crossed thong or cord through eyelets along an open front"""
    z = np.linspace(Z(z0) - .2, Z(z1) + .1, n)
    E = {s: c.at(o.front(c, z * 0 + s * y * CM, z, back), c.thick + .05 * CM) for s in (1, -1)}
    q = []
    k = stuff(mt)
    for s in (1, -1):
        P, N = E[s]
        q += [lathe([(.42, 0), (.40, .16), (.24, .18), (.20, .02)], 10, stuff(metal or mt)).scale(CM).xf(turned(N[i], P[i])) for i in range(n)]
        for i in range(n - 1):
            A, B = P[i], E[-s][0][i + 1 if cross else i]
            M = (A + B) / 2 + (N[i] + E[-s][1][i]) / 2 * (.45 if s > 0 else .2) * CM
            q.append(tube(path([A + N[i] * .1 * CM, M, B + N[i] * .1 * CM], 7), r * CM, 5, k))
    for s in (1, -1):
        P, N = E[s]
        R = march(o.core, [P[-1] + N[-1] * .02] * 2 + np.array([[0, 0, 0], [0, .01, 0]]), [(0, -s * .25, -1)] * 2, ends * CM / 8, 8, .4, .3, 0)[:, 0]
        q.append(tube(R, r * CM, 5, k))
    o.layer(o.weights(join(q), smooth=0), label or c.label + "_lacing", None, False, grow=False)
    return c


def turned(n, p):
    """places a thing modelled along +Z with its foot at the origin on the point p, looking along n"""
    f = frame(n)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = np.stack([f[:, 1], f[:, 2], f[:, 0]], 1), p
    return m


def buff_coat(o, mt="buff #c39a5c", sleeves="buff", hem=5.45, close="laced", collar=4.5, lace=None, bars=0, buttons="brass", n=12, cuff=None, wear=.4, label="buffcoat", seed=0, trim=None, thong="leather #3a2716", flare=15, thick=.50, pre=None, points_=False, **kw):
    """buff coat of 1620-80: thick oil-tanned hide with wide overlapping skirts. sleeves: "buff" (two layers: thick to the elbow, thin below), "short" (to the elbow), None, or a cloth (sleeves of another material);
    close: laced, hooks (hidden), buttons, silver (rows of braid with clasps); lace: gold or silver braid on the edges; bars: number of braid rings on each sleeve"""
    m = stuff(mt, wear)
    ar = []
    sl = dict(buff=.955, short=.50).get(sleeves, .97 if sleeves else None)
    if sleeves == "buff":
        ar = [(o.below("arm", .47), tone(mt, 1.07))]
    elif sleeves and sleeves != "short":
        ar = [(on_arm_area(o), sleeves)]
    c = tailor(o, label, mt, wear, ar, None, seed, hem, fabric="hide", **{**dict(ease=dict(chest=2.4, waist=1.8, hip=3.2), flare=flare, straight=.12, sleeve=sl, arm=(3.0, 3.4, 1.8 if sl != .50 else 4.0), neck=(8.2, 0), front=[("neck", .25), ("waist", .25), ("hip", .6), (hem, 2.6)],
               vents=[(180, 7.5, 1.6)], full=(1.02, 1.07, 1.10), slack=(1.0, 1.04), thick=thick, armhole=1.5), **kw})
    finish(o, c, pre, tone(mt, .86), back=30)
    seams(o, c, ("arm", "curved", "sleeve") if sl and sl > .6 else ("arm", "curved") if sl else ("curved",), .5, stitch="strand #d9c69a")
    for e in ("hem", "front", "vent0") + (("armhole",) if not sl else ()):
        o.trim(c, e, tone(m, .82), .5, inset=.5, thick=.06)
    if collar:
        o.collar(c, collar, mat=m, lean=.03, thick=.42)
    if lace:
        for e in ("front", "hem"):
            o.trim(c, e, stuff(lace, wear), 1.5, inset=.4)
        if sl:
            o.trim(c, "cuff", stuff(lace, wear), 1.5, inset=.4)
    if bars and sl:
        for s in (1, -1):
            for t in np.linspace(.17, sl - .08, bars):
                B = o.on_arm(c, np.full(41, t), np.linspace(-180, 180, 41), s)
                o.lace(c, B, stuff(lace or "galoon #c9a24a", wear), 1.4, .13, .03, label=label + "_bars")
    if close == "laced":
        laced(o, c, "neck", 7.85, n, thong, y=1.6)
    elif close == "buttons":
        fasten(o, c, "neck", 7.9, n, buttons, .65, 1.2)
    elif close == "hooks":
        for z in np.linspace(10.55, 7.95, n):
            P, N = c.at(o.front(c, [0], [z]), c.thick)
            o.layer(o.weights(tube([P[0] + (0, -.09, 0), P[0] + N[0] * .02, P[0] + (0, .09, 0)], .11 * CM, 5, stuff(buttons)), smooth=0), label + "_hooks", None, False, grow=False)
    elif close == "silver":
        loops(o, c, 10.45, 7.95, n, (5.5, 4.5), lace or "galoon #c9c6ba", 1.3, buttons, .55, gap=.2)
    if cuff:
        o.cuffs(c, 7, stuff(cuff, wear), out=.5, flare=.5)
    return c


COATS = dict(
    parliament=dict(hem=5.75, ease=(3.4, 3.8, 4.2), straight=.75, flare=8, arm=(4.2, 4.0, 3.0), collar=(3.5, 0), n=11, cuff=(8, .4, .5), sleeve=.95, buttons="tin", r=.65),
    trayned=dict(hem=6.1, ease=(3.0, 3.0, 3.6), straight=.6, flare=7, arm=(4.0, 3.6, 2.4), collar=(3.5, 0), n=12, cuff=(6, .3, .4), sleeve=.96, buttons="tin", r=.6),
    imperial=dict(hem=5.35, ease=(3.2, 3.2, 4.2), straight=.6, flare=12, arm=(4.4, 4.2, 3.4), collar=(3, 6), n=14, cuff=(11, .9, .9), sleeve=.94, buttons="tin", r=.7),
    swedish=dict(hem=5.9, ease=(2.8, 2.6, 3.8), straight=.4, flare=11, arm=(4.0, 3.6, 2.4), collar=(4, 0), n=12, cuff=(7, .4, .5), sleeve=.96, buttons="tin", r=.65),
    persian=dict(hem=4.75, ease=(2.6, 2.6, 4.0), straight=.35, flare=11, arm=(3.6, 4.0, 4.2), collar=None, n=20, cuff=(13, 1.2, 1.3), sleeve=.80, buttons="tin", r=.7, pocket=(5.75, 13, 5, 0), full_front=True),
    justaucorps=dict(hem=4.25, ease=(2.0, 1.8, 3.6), straight=.1, flare=17, arm=(3.0, 3.4, 4.2), collar=None, n=20, cuff=(16, 1.5, 2.0), sleeve=.82, buttons="brass", r=.85, pocket=(5.95, 16, 7, 3), pleats=1.3),
    karoliner=dict(hem=4.35, ease=(1.7, 1.3, 3.0), straight=0, flare=14, arm=(2.6, 2.4, 1.8), collar=(3, 6), n=12, cuff=(8, .5, .5), sleeve=.94, buttons="brass", r=.85, pocket=(6.2, 15, 6, 2.5), pleats=1.2, turnback=True),
    provincial=dict(hem=4.45, ease=(1.6, 1.3, 2.8), straight=0, flare=12, arm=(2.6, 2.6, 2.8), collar=(3, 5), n=10, cuff=(12, .9, .9), sleeve=.93, buttons="tin", r=.8, pocket=(6.3, 15, 6, 2.5), pleats=1.1, lapels=True, turnback=True))


def coat(o, mt="#9b2a22", style="parliament", facing_=None, lining=None, open_=None, buttons=None, holes=None, lace=None, laced_edges=("front", "cuff", "pocket"), wear=.3, label="coat", seed=0, pre=None, lapels=None, sleeves=None, waistcoat=None, collar=None, cuff=None, **kw):
    """soldiers' and townsmen's coats 1640-1715. style: parliament (loose red coat of the New Model Army), trayned (short), imperial (Austrian pearl-grey, falling collar), swedish, persian (first long coat of the 1660s-70s), justaucorps (1680-1715, big cuffs, wide skirts),
    karoliner (Swedish 1700, turned-back skirts), provincial (1755, lapels). facing_: cuffs, collar, lapels and lining; open_: None = buttoned to the waist, 'chest', 'all' = worn open; lace: braid along laced_edges; holes: material of long buttonhole braid"""
    S = {**COATS[style], **kw}
    g = lambda k, d=None: S.pop(k, d)
    hem, e, co, n, cf, bt, r, pk, pl, tbk, lp, ff = g("hem"), g("ease"), g("collar"), g("n"), g("cuff"), buttons or g("buttons"), g("r"), g("pocket"), g("pleats", 0), g("turnback"), g("lapels"), g("full_front")
    S.pop("buttons", None)
    co, cf, lp = co if collar is None else collar, cf if cuff is None else cuff, lp if lapels is None else lapels
    fm = stuff(facing_ or mt, wear)
    zh = Z(hem)
    w = S.get("flare", 8) * .32
    front = dict(chest=[("neck", 2.2), ("chest", 2.6), ("waist", .3), ("hip", 2.0), (hem, w + 3)], all=[("neck", 2.6), ("chest", 5.0), ("waist", 6.0), ("hip", 7), (hem, w + 7)]).get(open_, [("neck", .05), ("waist", .05), ("hip", .05 if ff else .8), (hem, .1 if ff else w)])
    c = tailor(o, label, mt, wear, [(on_arm_area(o), sleeves)] if sleeves else (), None, seed, hem, **{**dict(ease=dict(chest=e[0], waist=e[1], hip=e[2]), front=front, vents=[(180, 7.2, 1.4)], full=(1.06, 1.15, 1.22), slack=(1.0, 1.06), neck=(8, 0)), **S})
    if pl:
        pleats(o, c, depth=pl)
    finish(o, c, pre, lining or facing_, back=30)
    m = c.part.mats[0]
    seams(o, c, ("arm", "back") if style in ("parliament", "trayned", "imperial", "swedish") else ("arm", "back", "curved"), .42)
    if co:
        o.collar(c, co[0], co[1], fm, point=1.5 if co[1] else 0, lean=.06)
    if cf:
        o.cuffs(c, cf[0], fm, out=cf[1], flare=cf[2], buttons=4 if cf[0] > 10 else 0, button=stuff(bt), slit=None)
        if lace and "cuff" in laced_edges:
            t = S.get("sleeve", .95)
            for s in (1, -1):
                B = o.on_arm(c, np.full(41, t - (cf[0] - 1.2) / limb_len(o, "arm") * CM), np.linspace(-180, 180, 41), s)
                P, N = c.at(B, c.thick + (cf[1] + cf[2] + .45) * CM)
                o.layer(o.weights(strip(P, N, 1.6, stuff(lace), .12, 0, uv="real"), smooth=2), label + "_lace", None, False, grow=False)
    zb = 7.95 if not ff and not open_ else zh + .35 if ff else 7.95
    if not open_ and not lp:
        placket(o, c, "neck", zb)
        fasten(o, c, "neck", zb, n, bt, r, 0, holes, hl=5.5 if holes and holes.split()[0] in ("galoon", "wool") else 2.6)
    elif open_ and not lp:
        for s in (1, -1):
            E = c.edges("front", s, base=True)
            if E:
                P = E[0][0]
                P = P[P[:, 2].argsort()]
                zz = np.linspace(max(zb, P[:, 2].min()), P[:, 2].max() - .15, n)
                y = np.interp(zz, P[:, 2], P[:, 1])
                B = o.front(c, y + s * 1.7 * CM, zz)
                if s < 0:
                    o.buttons(c, B, stuff(bt), r)
                else:
                    for q in B:
                        o.lace(c, o.front(c, np.linspace(q[1] - .4 * CM, q[1] + 2.4 * CM, 5), np.full(5, q[2])), stuff(holes or tone(mt, .55)), .4, .1, .02, label=label + "_holes")
    if lp:
        for s in (1, -1):
            o.flat(c, s * .9, (s * 4.6, s * 8.6), 8.0, 10.55, fm, thick=.3)
            o.row(c, (s * 7.4, s * 3.9), 10.4, 8.15, 8, stuff(bt), r)
            if lace:
                y = np.linspace(0, 1, 14)
                o.lace(c, o.front(c, s * (8.2 - 4.0 * y) * CM, 10.5 - 2.45 * y), stuff(lace), 1.2, .12, .32, label=label + "_lace")
    if pk:
        for s in (1, -1):
            low_pocket(o, c, s * 13.5, pk[0], pk[1], pk[2], pk[3], None, bt, 3 if pk[3] else 4, lace if lace and "pocket" in laced_edges else None, r=r * .9)
    if tbk:
        turnbacks(o, c, fm, hem, bt)
    if lace:
        for e_ in ("front", "hem", "neck"):
            if e_ in laced_edges:
                o.trim(c, e_, stuff(lace), 1.5, inset=.35)
    return c


def low_pocket(o, c, y, z, w=15, h=6, point=2.5, mt=None, button="brass", n=3, lace=None, r=.75, back=False):
    """the scalloped pocket flap low on the skirts, with buttons below it"""
    m = mt or c.part.mats[0]
    k, u = max(5, int(h / 1.1)), np.linspace(-1, 1, 17)
    Y = np.repeat(((y + u * w * .5) * CM)[None], k, 0)
    lo = h + point * (np.abs(np.cos(u * np.pi * 1.0)) ** .8 * (np.abs(u) < .5) + .55 * (np.abs(u) >= .5) * np.abs(np.sin(u * np.pi)) * 0)
    d = np.linspace(-.3, 1, k)[:, None] * lo[None]
    G = o.front(c, Y, Z(z) - d * CM, back)
    o.panel(c, G, m, lift=.35, thick=.28)
    if lace:
        E = np.concatenate([G[1:, 0], G[-1, 1:-1], G[1:, -1][::-1]])
        E = E + (G.mean((0, 1)) - E) * .10
        o.lace(c, E, stuff(lace), 1.1, .12, .75, label=c.label + "_lace")
    if n:
        q = np.linspace(-.8, .8, n) if n > 1 else [0]
        o.buttons(c, o.front(c, (y + np.array(q) * w * .5) * CM, Z(z) - (h + (point if n == 3 else 0) * (np.abs(np.array(q)) < .4) + 1.5) * CM, back), stuff(button), r)
    return c


def turnbacks(o, c, mt, hem, button="brass", top=6.7, w=(9, 0)):
    """skirts hooked back at the corners: the lining shows as triangles in front and at the back"""
    zh = Z(hem) + .03
    for back, y0 in ((False, 1.2), (True, .9)):
        for s in (1, -1):
            E = c.edges("vent0" if back else "front", s if not back else None, base=True)
            zz = np.linspace(zh, top, 16)
            if not back and E:
                P = E[0][0][E[0][0][:, 2].argsort()]
                e = np.abs(np.interp(zz, P[:, 2], P[:, 1]))
            else:
                e = np.full(16, y0 * CM) + .06 * np.clip((top - zz) / 2, 0, 1)
            u = np.linspace(0, 1, 7)
            W = (w[0] + (w[1] - w[0]) * (zz - zh) / (top - zh)) * CM
            Y = s * (e[:, None] + .02 + W[:, None] * u[None] + .001)
            o.panel(c, o.front(c, Y, np.repeat(zz[:, None], 7, 1), back), stuff(mt), lift=.06, thick=.22)
            o.buttons(c, o.front(c, [s * (e[0] + W[0] - .06)], [zh + .10], back), stuff(button), .7, lift=.3)
    return c


def cassock(o, mt="#24427c", kind="guard", lining="#8c1d1f", lace="galoon #cfccc0", cross="fleury", cross_mat="galoon #d8d5c8 pitch=.03", flames="silk #b8322a", edge="galoon #c9a24a", size=25, hem=5.55, wear=.2, label="cassock", seed=0, sleeve=.50, worn="closed", bands=2, pre=None, **kw):
    """loose coat of four panels, open at the sides. kind: guard (tabard of the King's musketeers 1622-60: blue with a silver cross and lace), cardinal (red with a white cross), plain (soldier's cassock, mandilion).
    cross: see sign(), None = none; flames: the rays in its angles; lace: braid along all edges, bands = rows of it; sleeve: how far the side panels cover the arms"""
    if kind == "cardinal":
        mt, cross = ("#a5231f" if mt == "#24427c" else mt), ("cross" if cross == "fleury" else cross)
    if kind == "plain":
        cross, lace, bands = (None if cross == "fleury" else cross), (None if lace == "galoon #cfccc0" else lace), 1
    A = o.arm_axis()

    def under(P):                                               # the sleeve panels hang open below the arm and at the sides
        t, a, r = o.limb_place(P, "arm")
        d = np.abs((a + 90 + 180) % 360 - 180) * np.pi / 180 * r
        return np.where(o.b.arm(P) > .30, .30 - d, -1)
    c = tailor(o, label, mt, wear, (), None, seed, hem, dict(under=under), **{**dict(ease=dict(chest=3.6, waist=4.5, hip=5.0), flare=15, straight=1.0, sleeve=sleeve, arm=(5.5, 7.5, 9.5), neck=(8.4, 0), front=closed("neck", hem) if worn == "closed" else [("neck", .3), ("waist", 3), (hem, 9)],
               vents=[(90, 8.9, 5), (-90, 8.9, 5)], full=(1.06, 1.15, 1.22), slack=(1.0, 1.02), pins=("neck",)), **kw})
    finish(o, c, pre, lining, back=30)
    if lace:
        for e in ("front", "hem", "cuff", "vent0", "vent1", "under"):
            guards(o, c, e, lace, 1.5, bands if e != "front" else 1, .7, .4)
    if cross:
        for b, z in ((False, 8.75), (True, 8.85)):
            if flames and cross == "fleury":
                emblem(o, c, "flames", 0, z, size * 1.05, flames, b, lift=.05)
            emblem(o, c, cross, 0, z, size, cross_mat, b, edge=edge, ew=.45, lift=.12)
        for s in (1, -1) if sleeve and cross else ():
            on_sleeve(o, c, cross, s, .30, size * .52, cross_mat, edge)
    o.collar(c, 3.2, 0, stuff(mt, wear), lean=.05)
    if worn == "closed":
        fasten(o, c, "neck", 7.6, 9, "silver", .6, 0)
    return c


def on_sleeve(o, c, kind, side, t, size, mt, edge=None, at=90, lift=.12, ew=.45):
    """a figure (see sign) sewn on the outside of a sleeve at share t of the arm"""
    n, L = 34, limb_len(o, "arm")
    u = np.linspace(-1.3, 1.3, n)
    S, T = np.meshgrid(u, u)
    h = size * CM / 2
    B = o.on_arm(c, t - T * h / L, at + S * h / .95 * 57.3 * side * (1 if at > 0 else -1) * .8, side)
    P, N = c.at(B.reshape(-1, 3), c.thick + lift * CM)
    f, k = sign(kind, S, T).ravel(), 2 / size
    for q, m in (((f - ew * k, edge),) if edge else ()) + ((f, mt),):
        g = facing(grid((P + N * (.08 * CM if m is mt else 0)).reshape(n, n, 3), mat=stuff(m)), N)
        g.at["f"], g.w = q, o._from(c, P)
        g = clip(g, g.at["f"])
        g.at.pop("f")
        o.layer(thicken(g, .2 * CM, 0), "emblem", None, False, grow=False)


# ================================================================ the East: kaftans, dolmans, peasant coats
def off_centre(y0=2.2, y1=9.0, z0=10.7, z1=8.0, gap=1.3):
    """a front that closes at the side: cut line from y0 cm (at height z0) to y1 cm (at z1 and below); pass it as cuts=dict(lap=...)"""
    def fn(P):
        y = np.interp(P[:, 2], [z1, z0], [y1, y0]) * CM
        return np.where((P[:, 0] > .2) & (P[:, 2] < z0 + .6), gap * CM / 2 - np.abs(P[:, 1] - y), -1)
    return fn


def lapline(o, c, y0=2.2, y1=9.0, z0=10.7, z1=8.0, low=5, mt=None, width=2.6, thick=.3):
    """the free edge of a coat that closes at the side: a band that covers the cut line"""
    z = np.linspace(Z(low) + .02, z0 - .1, 44)
    y = np.interp(z, [z1, z0], [y1, y0])
    u = np.linspace(-.5, .5, 5)
    G = o.front(c, (y[:, None] + u[None] * width) * CM, np.repeat(z[:, None], 5, 1))
    o.panel(c, G, stuff(mt) if mt else c.part.mats[0], lift=.05, thick=thick)
    return c


def kaftan(o, mt="#8c1f22", facing_=None, style="strelets", hem=2.0, bars=9, bar="galoon #c9a24a", bar_w=(8, 7), ends="point", tassel=None, collar=5, trim=None, fur=None, lining="#c9a24a", buttons="brass", to="waist", wear=.25, label="kaftan", seed=0, cuff=None, pre=None, open_low=True, **kw):
    """long coat of the Russian strelets 1550-1700 (hem 2 = shin, 'calf', 'knee'): high collar, bars of braid across the breast (bars = number, bar = material, tassel = material of small tassels), sleeves long and pushed up in folds.
    style: strelets, boyar (wide, fur-trimmed), polish (zupan: narrow, many buttons, below the knee). facing_: collar and cuffs; fur: colour of a fur edging; to: how far down it is closed"""
    zh = Z(hem)
    T = dict(strelets=dict(ease=dict(chest=2.8, waist=2.8, hip=4.0), flare=15, arm=(4.0, 3.8, 1.7)), boyar=dict(ease=dict(chest=3.6, waist=4.2, hip=5.2), flare=18, arm=(5, 4.6, 2.2)), polish=dict(ease=dict(chest=1.6, waist=1.2, hip=2.8), flare=13, arm=(2.6, 2.2, .8)))[style]
    c = tailor(o, label, mt, wear, (), None, seed, hem, **{**dict(T, straight=.35 if style != "polish" else .05, front=[("neck", .05), ("waist", .05), ("hip", .5 if open_low else .05), (zh, 4 if open_low else .05)], vents=[(104, 6.3, 2.0), (-104, 6.3, 2.0)] if style != "polish" else [(180, 7, 1)],
               full=(1.06, 1.20, 1.28), slack=(1.0, 1.15 if style != "polish" else 1.06), sleeve=.975, neck=(8, 0)), **kw})
    finish(o, c, pre, lining, back=26)
    seams(o, c, ("arm", "back"), .42)
    fm = stuff(facing_ or mt, wear)
    if collar:
        o.collar(c, collar, mat=fm, lean=.02, thick=.45)
        if trim:
            pass
    if trim:
        for e in ("front", "hem", "cuff", "vent0", "vent1"):
            o.trim(c, e, stuff(trim, wear), 1.4, inset=.3)
    if style == "polish":
        placket(o, c, "neck", "waist")
        fasten(o, c, "neck", 7.95, bars * 2, buttons, .5, 0, kind="knot")
    elif bars:
        placket(o, c, "neck", to)
        loops(o, c, 10.45, Z(to) + .18, bars, bar_w, stuff(bar, wear), 1.5, buttons, .72, tassel, ends)
    if cuff or facing_:
        o.cuffs(c, 7, fm, out=.25, flare=.3, dip=4)
    if fur:
        for e in ("hem", "front", "cuff"):
            fur_edge(o, c, e, 3.6, fur, 1.8, 2200)
    return c


def dolman(o, mt="#2f4a7a", style="hajduk", braid="silk #d8b24a", rows=11, hem=6.7, facing_=None, buttons="brass", collar=5, width=(9.5, 6), cord=.30, cuff=True, lining="#b3282a", wear=.25, label="dolman", seed=0, skirt=True, pre=None, **kw):
    """close Hungarian coat with cord braiding. style: hajduk (footman of 1600-1720, skirts to mid-thigh), dolman (short). facing_: collar and pointed cuffs"""
    c = tailor(o, label, mt, wear, (), None, seed, hem, **{**dict(ease=dict(chest=1.7, waist=1.0, hip=2.4), flare=8, straight=0, front=[("neck", .05), ("waist", .05), ("hip", .5), (hem, 2.6)], vents=[(100, 7.3, 1.6), (-100, 7.3, 1.6)] if skirt else (), full=(1.03, 1.10, 1.12), slack=(1.0, 1.07),
               arm=(2.2, 2.0, .7), sleeve=.975, neck=(8, 0)), **kw})
    finish(o, c, pre, lining)
    seams(o, c, ("curved",), .4)
    fm = stuff(facing_ or mt, wear)
    b = stuff(braid, wear, "silk")
    o.collar(c, collar, mat=fm, lean=.04)
    for e in ("front", "hem", "cuff") + (("vent0", "vent1") if skirt else ()):
        o.trim(c, e, b, .75, inset=.25)
    for i, t in enumerate(np.linspace(0, 1, rows)):             # doubled cords with loops at the ends
        h, w = 10.42 + (8.02 - 10.42) * t, width[0] + (width[1] - width[0]) * t
        for s in (1, -1):
            a = np.linspace(0, 1, 10)
            up = np.stack([s * (w * a + .3), h + .55 * CM + 0 * a], 1)
            k = np.linspace(np.pi / 2, -np.pi / 2, 8)
            end = np.stack([s * (w + .4 + 1.5 * np.cos(k)), h + 1.15 * np.sin(k) * CM], 1)
            Y = np.concatenate([up, end, up[::-1] - [0, 1.1 * CM]])
            o.lace(c, o.front(c, Y[:, 0] * CM, Y[:, 1]), b, cord * 2, cord * 1.2, .03, label=label + "_braid")
    zz = np.linspace(10.42, 8.02, rows)
    for y, r in ((0, .72), (1, .6), (-1, .6)):
        o.buttons(c, o.front(c, y * (width[0] + (width[1] - width[0]) * np.linspace(0, 1, rows)) * .93 * CM, zz), stuff(buttons), r, lift=.3)
    if cuff:
        o.cuffs(c, 6, fm, out=.15, flare=.12, dip=6)
        braid_knots(o, c, b)
    return c


def braid_knots(o, c, mt="silk #d8b24a", t=(.80, .62), w=.6):
    """Hungarian knots above pointed cuffs"""
    for s in (1, -1):
        for d in (1, -1):
            a = np.linspace(0, 1, 26)
            x, y = np.sin(np.pi * a * 1.0) * (1 - a) * 46 * d + 10 * d * np.sin(TAU * a), t[0] - .035 + (t[1] - t[0] + .02) * a - .02 * np.sin(TAU * a)
            o.lace(c, o.on_arm(c, y, 90 + x, s), mt, w, .16, .04, label=c.label + "_braid")


def peasant_coat(o, mt="kersey #8a7a60", style="armyak", hem=3.1, belt="rope", lap=(1.5, 8.5), collar=None, trim=None, wear=.45, label="coat", seed=0, pre=None, **kw):
    """coats of country people, wrapped left over right. style: armyak (wide, shawl collar, to the calf), zipun (collarless, knee), smock (closed blouse), svita (with pleats at the back). belt: rope, a sash material or None"""
    T = dict(armyak=dict(e=(3.8, 4.2, 5), flare=13, arm=(4.6, 4.6, 3.4), straight=.7), zipun=dict(e=(2.8, 2.8, 4), flare=11, arm=(3.8, 3.6, 2.4), straight=.5), svita=dict(e=(2.6, 2.0, 4), flare=17, arm=(3.6, 3.4, 2.2), straight=.2), smock=dict(e=(4, 4.4, 5), flare=8, arm=(4.6, 4.4, 2), straight=.8))[style]
    kw = {**dict(ease=dict(chest=T["e"][0], waist=T["e"][1], hip=T["e"][2]), flare=T["flare"], arm=T["arm"], straight=T["straight"], full=(1.08, 1.18, 1.22), slack=(1.0, 1.07), sleeve=.965, neck=(8.4, 5 if style == "armyak" else 0)), **kw}
    cu = {} if style == "smock" else dict(lap=off_centre(lap[0], lap[1], 10.5, 8.0))
    if belt:
        kw.setdefault("cinch", ("waist",))
    c = tailor(o, label, mt, wear, (), None, seed, hem, cu, **kw)
    if style == "svita":
        pleats(o, c, (150, -150), 34, 4, 1.4)
    finish(o, c, pre)
    m = c.part.mats[0]
    seams(o, c, ("arm",) if style == "smock" else ("arm", "back"), .5)
    if style != "smock":
        lapline(o, c, lap[0], lap[1], 10.5, 8.0, hem, trim)
    if style == "armyak":
        shawl(o, c, collar or tone(m, .82))
    elif style == "smock":
        o.collar(c, 3, 6, m, point=1, thick=.2)
    else:
        o.trim(c, "neck", stuff(collar or tone(m, .8)), 1.6, inset=0)
    if style != "smock":
        o.trim(c, "cuff", stuff(trim or tone(m, .85)), 2.0, inset=.2)
    if belt == "rope":
        rope_belt(o)
    elif belt:
        waist_sash(o, belt, height=8, tails=(26, 22), fringe=4, knot=5)
    return c


def shawl(o, c, mt, width=8.0, low=8.05, y=5.5, back=5.0):
    """a turned-down shawl collar that runs round the neck and down the crossed front"""
    m = stuff(mt)
    P, N, cl = c.edge("neck", n=60)
    k = P[:, 0].argmax()
    P = np.roll(P, -k, 0)
    d = np.linspace(0, 1, 60)
    T = unit((P - [.15, 0, 0]) * (1, 1, 0)) - UP * .4
    L = (back + (width - back) * np.abs(2 * d - 1) ** 1.5) * CM
    M = march(o.env, P + UP * .10 + unit(P - [.15, 0, 11]) * .02, T, L / 6, 6, .4, .5, .3)
    M = np.concatenate([M[:1] - UP * .16 - T * .02, M])
    g = facing(grid(M, mat=m), np.tile(unit(T + UP * 1.2), (len(M), 1)))
    o.layer(thicken(neck_weights(o, g, 11.0, 11.5, .3), .3 * CM, 0), c.label + "_collar", None, False, grow=g)


def capote(o, mt="kersey #d5cdb8", stripe="#2b4a7a", hem=5.2, hood="down", lining=None, open_=None, sash=None, wear=.35, label="capote", seed=0, bars=(3.5, 6.5), fringe=False, buttons="horn", n=5, pre=None, cuffs=True, **kw):
    """blanket coat of the coureurs des bois and voyageurs: hood, stripe round hem and sleeves. hood: down, None; open_: None closed, 'chest', 'all'; sash: colours for woven_sash() or True; bars = stripe from .. to cm above the hem"""
    L = limb_len(o, "arm")
    st = (lambda P: np.where(o.is_arm(P), np.abs(.955 - (bars[0] * .6 + bars[1] * .4) * CM / L - o.limb_place(P, "arm")[0]) * L - (bars[1] - bars[0]) / 2 * CM * .9, np.maximum(Z(hem) + bars[0] * CM - P[:, 2], P[:, 2] - Z(hem) - bars[1] * CM)))
    fr = {None: [("neck", .05), ("waist", .05), ("hip", .8), (hem, 3.5)], "chest": [("neck", 2.5), ("chest", 2.5), ("waist", .3), ("hip", 1), (hem, 4)], "all": [("neck", 3), ("chest", 5), ("waist", 6), (hem, 10)]}[open_]
    kw = {**dict(ease=dict(chest=3.4, waist=3.2, hip=4.4), flare=10, straight=.6, arm=(4.4, 4.0, 2.8), full=(1.06, 1.14, 1.16), slack=(1, 1.05), sleeve=.955, front=fr, vents=[(180, 6.6, 1.2)], neck=(8.6, 0), thick=.5), **kw}
    if sash:
        kw.setdefault("cinch", ("waist",))
    c = tailor(o, label, mt, wear, [(st, "kersey " + stripe if stripe[0] == "#" else stripe)] if stripe else (), None, seed, hem, **kw)
    finish(o, c, pre, lining or mt, back=28)
    m = c.part.mats[0]
    seams(o, c, ("arm", "back"), .5, tone(m, .92), stitch="strand #4a3a2a")
    for e in ("front", "hem", "cuff"):
        o.trim(c, e, stuff(stripe if stripe else tone(m, .8), wear, "kersey"), .9, inset=0)
    if n and not open_:
        for z in np.linspace(10.3, 8.4, n):                     # thong ties or horn toggles
            o.buttons(c, o.front(c, [-1.2 * CM], [z]), stuff(buttons), .9, kind="toggle", lift=.2)
            o.lace(c, o.front(c, np.linspace(-1.2, 4.5, 6) * CM, np.full(6, z)), stuff("leather #4a3020"), .5, .25, .03, label=label + "_loops")
    if hood:
        hood_down(o, m, lining or tone(m, .8), stripe and stuff(stripe, wear, "kersey"))
    if sash:
        woven_sash(o, None if sash is True else sash, wear=wear)
    return c


def hood_down(o, mt="kersey #d5cdb8", lining=None, trim=None, size=1.0, label="hood", r=.60, z=11.12, front=26, seed=0, point=1.0):
    """a hood lying on the shoulders and back, pushed off the head"""
    m, li = stuff(mt), stuff(lining or mt)
    n, k = 74, 9
    d = np.linspace(front, 360 - front, n)
    a, b = np.radians(d), np.clip((np.minimum(d, 360 - d) - front) / (180 - front), 0, 1)      # 0 at the front ends .. 1 behind
    dr = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    zt = z + .22 * b - .12 * (1 - b) ** 2
    P0 = np.array([.17, 0, 0]) + dr * r + UP * zt[:, None]
    L = (5.0 + 5 * step(b, .1, .6) + 15 * point * np.clip((b - .62) / .38, 0, 1) ** 1.6) * size * CM
    M = march(o.env, P0, dr * 1.0 - UP * .55, L / k, k, .5, .45, .35)
    N = grid(M).normals().reshape(M.shape)
    N = N if (N * (dr + UP)).sum() > 0 else -N
    s = np.linspace(0, 1, k + 1)[:, None]
    T = (2.0 + 3.6 * step(b, .1, .8)) * size * CM
    w = 1 + .16 * wob(a * 7 + s * 3, seed, lo=.8, hi=3) + .10 * np.sin(a * 17 + 4 * s + wob(a * 5, seed + 2))
    up = M + N * (T * np.sqrt(np.clip(1 - s ** 2.6, 0, 1)) * w)[..., None] + .02 * N
    lip = [up[0] - dr * .05 * x - UP * (.02 + .10 * x * x)[..., None] if np.ndim(x) else up[0] - dr * (.10 * x) - UP * (.30 * x * x) + UP * .03 * np.sin(np.pi * min(x, 1)) for x in (.5, 1.0, 1.7)]
    V = np.concatenate([M[:-1], M[-1:] + N[-1:] * .03, up[::-1][1:], np.array(lip)])
    g = grid(V, mat=m)
    ref = np.concatenate([-N[:-1], N[-1:] * 0, N[::-1][1:], np.repeat(-dr[None], 3, 0)]).reshape(-1, 3)
    g = facing(g, ref)
    f = np.zeros(len(g.fs) - 1, bool)
    f[-3 * (n - 1):] = True
    g = neck_weights(o, g.mat(li, f), 11.1, 11.6, .4, 4)
    o.layer(g, label, None, False, grow=g)
    if trim:
        o.layer(neck_weights(o, strip(up[0], unit(N[0] + UP * .4), 1.2, trim, .12, .03, uv="real"), 11.1, 11.6, .4), label, None, False, grow=False)
    return g


# ================================================================ quilted and layered coats of the colonies
def quilted_coat(o, mt="canvas #cbb893", style="escaupil", pattern="vertical", size=4.2, depth=.75, hem=5.6, sleeve=None, bind="leather #5a3a22", close="ties", ties_="strand #6a4a2c", wear=.45, label="quilted", seed=0, pre=None, n=6, collar=3, **kw):
    """padded cotton or leather armour. style: escaupil (cotton armour of the conquistadors), gibao (bandeirante's gibao de armas: quilted deerskin, short sleeves), jack (sleeveless, to the hip). pattern: vertical, diamond, square, rows"""
    T = dict(escaupil=dict(hem=hem, sleeve=sleeve, armhole=2.5), gibao=dict(hem=hem, sleeve=.40 if sleeve is None else sleeve), jack=dict(hem=6.7 if hem == 5.6 else hem, sleeve=sleeve, armhole=2))[style]
    h = T.pop("hem")
    c = tailor(o, label, mt, wear, (), None, seed, h, fabric="quilt", **{**dict(T, ease=dict(chest=2.0, waist=1.9, hip=2.8), flare=8, straight=.3, arm=(3.0, 3.6, 4.0), front=[("neck", .5), ("waist", .5), ("hip", .8), (h, 2.5)], vents=[(95, 6.7, 2.0), (-95, 6.7, 2.0)], full=(1.0, 1.02, 1.05), slack=(1, 1), neck=(8.6, 0), thick=1.0), **kw})
    quilt(o, c, pattern, size, depth, seed=seed)
    finish(o, c, pre)
    for e in ("hem", "front", "neck", "vent0", "vent1", "armhole" if T["sleeve"] is None else "cuff"):
        o.trim(c, e, stuff(bind, wear), 1.3, inset=0)
    if collar:
        o.collar(c, collar, mat=stuff(bind, wear), lean=.04, thick=.5)
    if close == "ties":
        knots(o, c, 10.4, 8.1, n, ties_)
    elif close == "buckles":
        straps(o, c, 10.2, 8.1, n, bind)
    elif close == "laced":
        laced(o, c, "neck", 7.9, 10, bind)
    return c


def knots(o, c, z0, z1, n=6, mt="strand #6a4a2c", y=1.6, r=.17, l=4.5, seed=0):
    """pairs of thongs tied in small bows down an open front"""
    q, m = [], stuff(mt)
    for i, z in enumerate(np.linspace(Z(z0), Z(z1), n)):
        P, N = c.at(o.front(c, [-y * CM, 0, y * CM], [z] * 3), c.thick + .1 * CM)
        N = unit(N[1])
        C = P.mean(0) + N * .35 * CM
        q.append(tube(path([P[0], C, P[2]], 9), r * CM, 5, m))
        for s in (1, -1):
            a = np.linspace(0, np.pi, 9)
            S = np.array([0, s, 0])
            q.append(tube(C + S * (np.sin(a) * 1.6 * CM)[:, None] + UP * (np.sin(2 * a) * .7 * CM - np.sin(a) * .5 * CM)[:, None] + N * .2 * CM, r * CM, 5, m))
            e = l * CM * RNG(seed + i * 2 + s).uniform(.8, 1.15)
            t = np.linspace(0, 1, 6)[:, None]
            R = o.env.out(C + S * t * .35 * e - UP * t * e + N * .05 * np.sin(t * 3) * CM, .35)
            q.append(tube(R, r * CM, 5, m))
        q.append(ball(r * 2.3 * CM, m, 8).move(*C))
    o.layer(o.weights(join(q), smooth=0), c.label + "_ties", None, False, grow=False)
    return c


def straps(o, c, z0, z1, n=5, mt="leather #4a2f1c", w=2.2, l=(6, 7), metal="brass"):
    """short straps with buckles across a front"""
    for z in np.linspace(Z(z0), Z(z1), n):
        y = np.linspace(-l[0], l[1], 14) * CM
        P, N = c.at(o.front(c, y, 0 * y + z), c.thick)
        o.layer(o.weights(strip(P, N, w, stuff(mt), .22, .1, uv="real"), smooth=1), c.label + "_straps", None, False, grow=False)
        i = 5
        T = unit(P[i + 1] - P[i - 1])
        R = np.eye(4)
        R[:3, :3], R[:3, 3] = np.stack([N[i], unit(np.cross(T, N[i])), T], 1), P[i] + N[i] * .02
        o.layer(o.weights(buckle(w, stuff(metal), w * 1.0).scale(CM).xf(R), at=P[[i]] + RNG(0).normal(0, .05, (6, 3)), rigid=True), c.label + "_straps", None, False, grow=False)
    return c


def cuera(o, mt="buff #cbb48a", hem=4.35, edge="#9b2a22", pockets=True, arms_=True, close="straps", collar=4, wear=.4, label="cuera", seed=0, pre=None, layers=3, **kw):
    """the leather coat of the presidio soldiers: sleeveless, several layers of buckskin quilted together, bound with red, the arms of Spain on the pockets"""
    c = tailor(o, label, mt, wear, (), None, seed, hem, fabric="hide", **{**dict(ease=dict(chest=2.6, waist=2.6, hip=3.6), flare=12, straight=.5, sleeve=None, armhole=3.0, front=[("neck", .3), ("waist", .3), ("hip", .8), (hem, 3.0)], vents=[(92, 6.9, 2.4), (-92, 6.9, 2.4), (180, 6.4, 1.6)], full=(1.0, 1.03, 1.08), slack=(1, 1),
               neck=(8.6, 0), thick=1.1), **kw})
    finish(o, c, pre, tone(mt, .8), back=30)
    m, e_ = c.part.mats[0], stuff(edge, wear, "wool")
    for e in ("hem", "front", "neck", "armhole", "vent0", "vent1", "vent2"):
        o.trim(c, e, e_, 1.5, inset=0)
        for i in range(layers):                                 # rows of quilting beside the edges
            try:
                for B, N, cl in c.edges(e, n=.12, base=True):
                    I = unit(np.cross(o._shell_normals(c, B), np.gradient(B, axis=0)))
                    stitches(o, c, B + I * (2.6 + i * 1.3) * CM, "strand #8a7048", 1.0, .65, .07, label=label + "_stitches")
            except Exception:
                pass
    if collar:
        o.collar(c, collar, mat=e_, lean=.04, thick=.6)
    if pockets:
        for s in (1, -1):
            o.flat(c, s * 14 - 7.5, s * 14 + 7.5, 5.35, 6.45, m, thick=.35, lift=.05)
            o.flat(c, s * 14 - 8, s * 14 + 8, 6.35, 6.75, e_, thick=.35, lift=.4)
            if arms_:
                emblem(o, c, "shield", s * 14, 5.88, 10.5, "galoon #c9a24a", edge=edge, ew=.5, lift=.4)
                emblem(o, c, "cross", s * 14, 5.92, 6.4, stuff(edge, wear, "wool"), lift=.62)
    if close == "straps":
        straps(o, c, 10.25, 8.0, 5, "leather #5a3a22")
    elif close == "ties":
        knots(o, c, 10.4, 8.1, 6)
    return c


# ================================================================ cloaks
def cloak(o, mt="#2a2420", style="spanish", hem=None, lining=None, collar=None, guard=None, guard_w=1.6, rows=2, wear=.25, label="cloak", seed=0, side=None, cords=True, shoulder=None, pre=None, **kw):
    """style: spanish (short cape to the hip, 1550-1620), long (riding cloak, to the calf), town (to the knee), monk (wide, rough), captain (one shoulder: shoulder=1 left).
    lining shows at the front edges; guard: velvet or braid bands along the edges; collar: None = usual one, 0 none, 'fall' turned down, 'cape' (shoulder cape, as the yellow halberdiers)"""
    D = dict(spanish=(6.4, 15, "stand", 104), long=(2.6, 20, "fall", 108), town=(4.1, 16, "fall", 106), monk=(2.2, 16, "fall", 96), captain=(5.6, 16, "stand", 104))[style]
    m = stuff(mt, wear)
    zh = Z(hem) if hem is not None else D[0]
    sh = shoulder if shoulder is not None else (1 if style == "captain" else 0)
    cu = {}
    if sh:
        cu["free"] = lambda P: np.where(P[:, 2] > 5, -P[:, 1] * sh - .55 + .10 * (P[:, 2] - 8), -P[:, 1] * sh - .85)
    c = o.cape(label, m, zh, side or D[3], ease=3.0, flare=D[1], cuts=cu, wear=False, **{**dict(full=(1.05, 1.32)), **kw})
    if pre:
        pre(o, c)
    o.wear(c, cover=False, trunk_only=True)
    li = stuff(lining or tone(m, .8), wear)
    line(o, c, li, 40)
    if guard:
        for e in ("hem", "front"):
            guards(o, c, e, stuff(guard, wear), guard_w, rows, guard_w * .8, .5)
    k = D[2] if collar is None else collar
    if k == "stand":
        o.collar(c, 4.5, 0, li if lining else m, lean=-.10, open_=1)
    elif k == "fall":
        o.collar(c, 3.5, 7.5, m, lean=-.02, open_=1, point=1)
    elif k == "cape":
        shoulder_cape(o, m, guard=guard, lining=lining, guard_w=guard_w, rows=rows)
    if cords:
        P = [np.array([.80, s * .52, 10.62]) for s in (1, -1)]
        Q = o.env.near(P)[0]
        o.cord([Q[0], (Q[0] + Q[1]) / 2 + (.12, 0, -.14), Q[1]], .28, stuff(guard or "silk #3a3028"), label=label + "_cords")
        for q in Q:
            o.put(knobpart("brass", 1.2).scale(CM), at=q, label=label + "_cords", lift=.3)
    return c


def shoulder_cape(o, mt, length=20, guard=None, lining=None, guard_w=1.6, rows=2, r=.62, z=11.1, front=14, pleat=30, wear=.25, label="cape", seed=0):
    """short pleated cape round the shoulders (lansquenet halberdiers, mandilions, cloaks with a second layer)"""
    m = stuff(mt, wear)
    n, k = 180, 14
    d = np.linspace(front, 360 - front, n)
    a = np.radians(d)
    dr = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    P0 = np.array([.17, 0, z]) + dr * r + UP * (.12 * (1 - np.cos(a)) / 2)[:, None]
    M = march(o.env, P0, dr - UP * .4, length * CM / k, k, .5, .45, .25)
    N = grid(M).normals().reshape(M.shape)
    N = N if (N * (dr + UP)).sum() > 0 else -N
    s = np.linspace(0, 1, k + 1)[:, None]
    f = np.cos(a * pleat + .6 * wob(a * 5, seed))[None] * (.25 + .75 * s ** .6)
    V = M + N * ((.35 + .7 * (f + 1) * (.35 + .65 * s)) * CM)[..., None]
    g = facing(grid(V, mat=m), (N + UP * .2).reshape(-1, 3))
    g = neck_weights(o, g, 11.0, 11.5, .2, 4)
    t = thicken(g, .28 * CM, 0)
    if lining:
        q = np.zeros(len(t.fs) - 1, bool)
        q[len(g.fs) - 1:2 * (len(g.fs) - 1)] = True
        t = t.mat(stuff(lining, wear), q)
    o.layer(t, label, None, False, grow=g)
    if guard:
        G = g.normals().reshape(M.shape)
        for i in range(rows):
            j = k - .7 - i * guard_w * 1.7 / (length / k)
            j0, x = int(j), j - int(j)
            P, Q = V[j0] * (1 - x) + V[j0 + 1] * x, G[j0] * (1 - x) + G[j0 + 1] * x
            o.layer(neck_weights(o, strip(P, Q, guard_w, stuff(guard, wear), .12, .33, uv="real"), 11, 11.5, .2, 2), label, None, False, grow=False)
    return g


# ================================================================ legs
LEGS = dict(
    trunk=dict(length=.30, ease={0: 6, .08: 9.5, .16: 11, .22: 9.5, .27: 5, .30: 1.0}, seat=5.5, crotch=1, gravity=.25, full=(1.12, 1.25), slack=1.05),
    pumpkin=dict(length=.22, ease={0: 7, .07: 11, .13: 12, .18: 9, .22: 1.0}, seat=6.5, crotch=1, gravity=.2, full=(1.12, 1.25), slack=1.05),
    pluder=dict(length=.50, ease={0: 5, .1: 8, .25: 9, .36: 8.5, .45: 6, .50: 1.0}, seat=5, crotch=2, full=(1.12, 1.32), slack=1.18),
    venetian=dict(length=.565, ease={0: 5, .12: 6.5, .25: 5.8, .38: 3.4, .50: 1.6, .565: .6}, seat=4.5, full=(1.10, 1.16), slack=1.06),
    slops=dict(length=.53, ease={0: 5, .15: 7, .3: 8, .42: 7.4, .49: 5, .53: 1.0}, seat=4.5, crotch=2, full=(1.10, 1.24), slack=1.10),
    loose=dict(length=.54, ease={0: 4, .2: 5.2, .4: 5.2, .54: 4.6}, seat=3.6, full=(1.09, 1.14), slack=1.02, pins=("waist",)),
    gathered=dict(length=.56, ease={0: 4, .2: 5.0, .38: 5.0, .50: 3.4, .56: .8}, seat=3.6, full=(1.09, 1.16), slack=1.08),
    petticoat=dict(length=.50, ease={0: 5, .2: 8, .5: 11}, seat=5, full=(1.10, 1.30), slack=1.0, pins=("waist",)),
    fitted=dict(length=.56, ease={0: 2.6, .25: 2.6, .45: 2.0, .56: .7}, seat=2.4, full=(1.07, 1.10), slack=1.05),
    hungarian=dict(length=.985, ease={0: 1.3, .3: 1.1, .5: .9, .75: .7, .985: .5}, seat=1.4, full=(1.02, 1.03), slack=1.04),
    porty=dict(length=.95, ease={0: 4.5, .25: 5, .5: 5}, seat=4, full=(1.10, 1.18), slack=1.12, tuck=.53),
    trousers=dict(length=.95, ease={0: 3, .25: 3.4, .5: 3.4, .75: 3.6, .95: 4}, seat=2.8, full=(1.07, 1.10), slack=1.04),
    hose=dict(length=1.0, ease={0: .9, .3: .7, .5: .5, .75: .4, 1: .3}, seat=1.0, full=(1.01, 1.02), slack=1.02))


def breeches(o, mt="#6b5a44", style="gathered", other=None, under=LINEN, slashes=None, stripe=None, stripe_w=2.5, buttons=None, ribbons=None, band_=None, wear=.3, label="breeches", seed=0, canions=None, pre=None, puff_h=1.4, piece=False, **kw):
    """everything for the hips and thighs. style: trunk (round trunk hose), pumpkin (short and very round), pluder (full, hangs over the knee, 1550-80), venetian (pear-shaped), slops (wide, gathered at the knee, Spain and the navy), loose (open at the knee, 1640s),
    gathered (into a band below the knee), petticoat (rhinegraves, 1660s), fitted (1690-1715), hungarian (tight to the ankle), porty (wide, tucked into boots), trousers, hose (skin-tight with feet).
    slashes: 'panes' or a pattern (see slashing()); under: lining seen in them; other: colour of the left leg; stripe: braid down the sides; buttons: at the knee; ribbons: bunches of ribbon at the knee; canions: tight thigh covers below trunk hose; piece: the padded flap of 1500-60"""
    S = {**LEGS[style], **kw}
    m = stuff(mt, wear)
    ar = ([(half(1), stuff(other, wear))] if other else []) + ([(o.stripe(stripe_w), stuff(stripe, wear))] if stripe else [])
    if canions:
        o.tight(label + "_canions", stuff(canions, wear), t=(S["length"] - .08, .56), thick=.25, lift=.35, sag=.10)
    thick = S.pop("thick", None)
    c = o.legs(label, m, fabric=S.pop("fabric", fab(m)), areas=ar, wear=False, thick=thick, **S)
    if slashes is None and style in ("trunk", "pumpkin", "pluder"):
        slashes = "panes"
    if slashes:
        a, L = S["length"], limb_len(o, "leg")
        fn = panes(o, "leg", dict(trunk=13, pumpkin=14, pluder=11).get(style, 10), (-.17, a - .012), dict(trunk=2.0, pumpkin=2.2, pluder=3.4).get(style, 2.0), end=.30) if slashes == "panes" else slashing(o, slashes)
        slash(o, c, fn, under, puff_h if style != "pluder" else puff_h * 1.7, seed=seed)
    if pre:
        pre(o, c)
    done(o, c)
    if style not in ("loose", "petticoat", "trousers", "porty", "hose", "hungarian"):
        tie(o, c, "leg", S["length"] - .012, 2.2, stuff(band_ or tone(m, .85), wear), .25)
    if style == "loose":
        o.trim(c, "ends", stuff(band_ or tone(m, .85), wear), 1.6, inset=0)
    if buttons:
        for s in (1, -1):
            P = leg_at(o, c, np.linspace(.47, S["length"] - .02, 4), 84, s)
            o.buttons(c, P, stuff(buttons), .5)
    if ribbons:
        ribbon_edge(o, c, "ends", ribbons)
    if piece:
        codpiece(o, m, under)
    return c


def leg_at(o, c, t, a, side=1):
    """places on the shell of legwear: shares t of the leg, degrees a round it (90 = outer side)"""
    A, B, C = o.leg_axis()
    l1, l2 = np.linalg.norm(B - A), np.linalg.norm(C - B)
    out, tr = [], c._tree()[0]
    for x, q in zip(*np.broadcast_arrays(np.atleast_1d(np.asarray(t, float)), np.radians(np.asarray(a, float)))):
        s = x * (l1 + l2)
        d, k = ((B - A) / l1, A + (B - A) / l1 * s) if s < l1 else ((C - B) / l2, B + (C - B) / l2 * (s - l1))
        w = unit(np.cross(d, (1.0, 0, 0)))
        w = w if w[1] > 0 else -w
        f = np.cross(w, d)
        f = f if f[0] > 0 else -f
        e = (f * np.cos(q) + w * np.sin(q)) * (1, side, 1)
        h = tr.ray_cast(k * (1, side, 1) + e * 1.6, -e, 1.6)
        out.append(h[0] if h[0] is not None else tr.find_nearest(k * (1, side, 1) + e * .5)[0])
    return np.array(out, float)


def ribbon_edge(o, c, edge, mt, length=5.0, w=1.3, gap=1.5, seed=0):
    """loops of ribbon hanging from an edge (knees of the breeches, waist, shoulder)"""
    mats = [stuff(x) for x in ([mt] if isinstance(mt, str) else mt)]
    rng, q = RNG(seed), []
    for P, N, cl in c.edges(edge, None, n=gap * CM):
        T = unit(np.gradient(P, axis=0))
        for i in range(len(P)):
            l, b = length * CM * rng.uniform(.8, 1.1), np.linspace(0, 1, 11)
            a = rng.uniform(-.3, .3)
            R = P[i] + N[i] * ((.3 + 1.0 * np.sin(np.pi * b)) * CM)[:, None] - UP * (np.sin(np.pi * b) ** .8 * l)[:, None] + T[i] * ((b - .5) * w * .6 * CM + a * np.sin(np.pi * b) * l * .4)[:, None]
            q.append(grid(np.stack([R - T[i] * w / 2 * CM, R + T[i] * w / 2 * CM], 1), mat=mats[i % len(mats)]))
    g = o.weights(thicken(join(q), .06 * CM, 0), smooth=2)
    o.layer(g, c.label + "_ribbons", None, False, grow=False)
    return g


def codpiece(o, mt, under=LINEN):
    """the small laced flap at the front of hose about 1500-60"""
    P, N = o.spot(0, 6.55)
    g = ball(1.0, mt, 20, (.62, .60, 1.0))
    b = g.v.copy()
    g.v = g.v * (1 + .05 * np.sin(b[:, 1:2] * 14)) * 5.0 * CM
    g = g.move(*(P + N * .3 * CM))
    o.layer(o.weights(g, smooth=6), "codpiece", None, False, grow=False)


def stockings(o, mt="knit #cfc7b2", t=(.48, 1.6), sag=.14, wear=.3, other=None, stripe=None, garter=None, style="tied", label="stockings", **kw):
    """knitted or cloth hose for the lower legs (put them on first). other: colour of the left leg; stripe: 'striped #c9a13a over=#1b1a1c' as material works too; garter: ribbon colour, tied below the knee"""
    m = stuff(mt, wear)
    c = o.tight(label, m, t=t, sag=sag, areas=[(half(1), stuff(other, wear))] if other else (), **kw)
    if garter:
        garters(o, .53, garter, style=style, wear=wear)
    return c


def boot_hose(o, mt=LINEN, lace=5.0, t=.50, drop=6.0, wear=.2, flare=3.2, label="boothose", seed=0):
    """linen boot hose whose tops fall over the boots below the knee"""
    A, L = o.leg_axis(), limb_len(o, "leg")
    n = 72
    a = np.linspace(-180, 180, n, endpoint=False)
    for s in (1, -1):
        x = np.concatenate([[-.05, 0], np.linspace(.15, 1, 6), 1 + np.linspace(0, 1, 5)[1:] * (lace / drop if lace else 0)][:3 if lace else 2] if True else 0)
        t_ = t - .03 + np.clip(x, -.05, 9) * drop * CM / L
        P, D = o.ring_out(A, t_, a, s)
        R = P + D * ((.3 + flare * np.clip(x, 0, 2)[:, None] ** .8 * (1 + .10 * wob(np.radians(a) * 4, seed + s)[None]) + .3 * np.sin(np.radians(a) * 16)[None] * np.clip(x, 0, 1)[:, None]) * CM)[..., None]
        k = 7
        g = facing(grid(R[:k + 1], wrap=True, mat=stuff(mt, wear)), D[:k + 1].reshape(-1, 3))
        o.layer(thicken(o.weights(g, smooth=3), .09 * CM, 0), label, None, False, grow=False)
        if lace:
            u = np.linspace(0, round(TAU * .75 / (lace * CM)), n + 1)
            g = grid(R[k:], wrap=True, mat=stuff("lace"), uv=np.stack(np.meshgrid(u, np.linspace(1, 0, len(R) - k)), -1))
            o.layer(o.weights(facing(g, D[k:].reshape(-1, 3)), smooth=3), label, None, False, grow=False)


def vest(o, mt="#8c2a22", hem=5.2, n=16, buttons="tin", lace=None, wear=.3, label="vest", seed=0, open_=False, pockets=True, collar=0, pre=None, **kw):
    """long sleeveless waistcoat of 1670-1760, worn under an open coat. open_: unbuttoned from the chest up"""
    zh = Z(hem)
    f = [("neck", 2.4), ("chest", 1.6), (9.0, .05), ("waist", .05), ("navel", .3), (zh, 5)] if open_ else [("neck", .05), ("waist", .05), ("navel", .3), (zh, 5)]
    c = tailor(o, label, mt, wear, (), None, seed, hem, **{**dict(ease=dict(chest=.9, waist=.9, hip=1.8), flare=5, straight=.05, sleeve=None, armhole=1.0, front=f, vents=[(95, 6.9, 1.0), (-95, 6.9, 1.0)], full=(1.03, 1.05, 1.10), slack=(1, 1), neck=(8.2, 1)), **kw})
    finish(o, c, pre)
    m = c.part.mats[0]
    placket(o, c, 9.4 if open_ else "neck", 7.8)
    fasten(o, c, 9.3 if open_ else "neck", 7.55, n if not open_ else int(n * .7), buttons, .6, 0)
    if collar:
        o.collar(c, collar, mat=m, lean=.03)
    if pockets:
        for s in (1, -1):
            low_pocket(o, c, s * 9.5, 6.75, 12, 4.5, 2, None, buttons, 3, lace, r=.55)
    if lace:
        for e in ("front", "hem"):
            o.trim(c, e, stuff(lace), 1.3, inset=.3)
    return c


def leggings(o, mt="kersey #33466a", t=(.20, .985), garter="wool #8c2a22", flap=4.5, edge=None, wear=.35, label="leggings", seed=0, **kw):
    """cloth leggings (mitasses) of the woods: a tube to the thigh with a free flap along the outer seam, garters below the knee"""
    m = stuff(mt, wear, "kersey")
    c = o.legs(label, m, fabric="wool", waist=6.35, length=t[1], **{**dict(ease={0: 2.2, .2: 1.7, .45: 1.2, .7: 1.3, 1: 1.6}, seat=1.2, full=(1.04, 1.08), slack=1.06, wear=False), **kw})
    cut = c.part.v[c.part.fs[:-1]] if False else None
    o.wear(c, cover=False)
    if flap:
        tt = np.linspace(t[0] + .02, t[1] - .02, 40)
        for s in (1, -1):
            P, N = c.at(leg_at(o, c, tt, 96, s), .05 * CM)
            u = np.linspace(0, 1, 5)
            D = unit(N + np.array([-.55, 0, -.15]))
            w = flap * CM * (.75 + .25 * np.sin(tt * 40 + seed)[:, None] * .5 + .25 * tt[:, None])
            V = P[:, None] + D[:, None] * (u[None] * w)[..., None] + N[:, None] * (.25 * CM * np.sin(np.pi * u))[None, :, None]
            g = facing(grid(V, mat=m), np.repeat(np.array([[.6, s, 0]]), V.shape[0] * 5, 0))
            o.layer(thicken(o.weights(g, smooth=3), .22 * CM, 0), label, None, False, grow=False)
            if edge:
                E = V[:, -1]
                o.layer(o.weights(strip(E, np.repeat([[.7, s * .7, 0.0]], len(E), 0), 1.0, stuff(edge, wear), .1, .1, uv="real"), smooth=2), label, None, False, grow=False)
    if garter:
        garters(o, .53, garter, wear=wear, size=4.5)
    return c


def clout_(o, mt="kersey #8c2a22", wear=.35, length=30, width=24, label="clout"):
    """breechclout: a flap in front and behind over a thin belt"""
    o.belt("hip", 2.0, "leather #5a3a22")
    for a in (0, 180):
        o.hang(a, "hip", length, width, stuff(mt, wear, "kersey"), folds=2)


# ================================================================ whole men by name
SETS = {}


def attired(name, about, **d):
    def reg(fn):
        SETS[name] = (fn, about, d)
        return fn
    return reg


def attire(o, name, wear=.35, hat=True, shoes=True, over=None, **kw):
    """dresses a whole man by name and returns his garments in a dict (label: Cloth). Colours and other options of the set: attires(True). over = dict of options for the main garment.
    A Soldier also gets hat and shoes: hat = True (that of the set), False, a name or (name, dict of options); shoes the same"""
    k = name if name in SETS else next((k for k in SETS if all(w in k for w in name.lower().split())), None)
    if k is None:
        raise KeyError("no attire '%s'; known: %s" % (name, ", ".join(SETS)))
    fn, about, d = SETS[k]
    d = dict(d)
    H, S = d.pop("hat", None), d.pop("shoes", None)
    bad = set(kw) - set(d)
    if bad:
        raise KeyError("attire '%s' has no option %s; it has: %s" % (k, ", ".join(bad), ", ".join(d)))
    r = fn(o, wear, over or {}, **{**d, **kw})
    for what, std, val in (("hat", H, hat), ("shoes", S, shoes)):
        val = std if val is True else val
        if val and hasattr(type(o), what):
            val = (val, {}) if isinstance(val, str) else val
            getattr(o, what)(val[0], **{**({} if val[0] in ("bare", None) else {"wear": max(.15, wear)}), **val[1]})
    return r


def attires(about=False):
    """names of all sets; attires(True) also prints what they are and their options"""
    for k, (fn, a, d) in SETS.items() if about else ():
        print("%s: %s\n    %s" % (k, a, "  ".join("%s=%r" % x for x in d.items())))
    return list(SETS)


def armour_on(o, style, **kw):
    if style:
        from . import armour
        armour.cuirass(o, style, **kw)


@attired("new model army", "English musketeer 1645: loose red coat, grey breeches, linen band, bandolier", main="#8e2620", facing="#c2a878", legs="kersey #857d6c", hose="knit #a89f8a", apostles=True, hat=("montero cap", {}), shoes=("latchet shoe", {}))
def _nma(o, w, over, main, facing, legs, hose, apostles):
    stockings(o, hose, garter="wool #5a4a34", wear=w)
    b = breeches(o, legs, "gathered", wear=w)
    c = coat(o, main, facing_=facing, wear=w, **{**dict(style="parliament"), **over})
    n = band(o, (8, 8, 8), wear=w)
    if apostles:
        bandolier(o, wear=w)
    return dict(breeches=b, coat=c, band=n)


@attired("pikeman", "pikeman 1620-60: doublet, breeches, band, cuirass (armour= pikeman, brandenburg, jamestown, peascod, almain or None), sash", main="#7a4a2c", legs="#6a4028", hose="knit #a8a08e", sash=None, armour="pikeman", lace=0, hat=("morion pikeman", {}), shoes=("latchet shoe", {}))
def _pike(o, w, over, main, legs, hose, sash, armour, lace):
    stockings(o, hose, garter="silk #5a3a2a", wear=w)
    b = breeches(o, legs, "gathered", wear=w, buttons="brass")
    c = doublet(o, main, wear=w, **{**dict(style="soldier", tabs=None if armour else dict(n=8, length=(10, 12), shape="square")), **over})
    armour_on(o, armour)
    n = band(o, (10, 10, 9), lace=lace, wear=w, r=.66)
    linen_cuffs(o, c, "turned" if not lace else "lace", wear=w, lace=lace)
    if sash:
        shoulder_sash(o, 1, sash, wear=w)
    return dict(breeches=b, doublet=c, band=n)


@attired("trained band", "townsman in a buff coat 1600-60: hide coat over cloth sleeves, breeches, band, sash or baldric", main="buff #bd9558", sleeves="#6b3f2a", legs="#4d3a30", hose="knit #8f8a80", sash=None, sword=True, lace=4, hat=("capotain", {}), shoes=("latchet shoe", {}))
def _trained(o, w, over, main, sleeves, legs, hose, sash, sword, lace):
    stockings(o, hose, garter="silk #2c2a30", wear=w)
    b = breeches(o, legs, "gathered", wear=w)
    c = buff_coat(o, main, wear=w, **{**dict(sleeves=sleeves, close="laced"), **over})
    n = band(o, lace=lace, wear=w)
    linen_cuffs(o, c, "turned", wear=w)
    if sash:
        waist_sash(o, sash, wear=w)
    if sword:
        baldric(o, -1, 6.5, wear=w)
    return dict(breeches=b, coat=c, band=n)


@attired("musketeer of the guard", "King's musketeer 1622-60: blue tabard with silver cross, doublet, loose breeches, lace, boots", main="#23407a", under="#5a2420", legs="#4a2320", cross="fleury", lace=5, hat=("musketeer hat", {}), shoes=("cavalier boot", {}))
def _guard(o, w, over, main, under, legs, cross, lace):
    stockings(o, "knit #ded6c2", wear=w)
    b = breeches(o, legs, "loose", wear=w, ribbons="silk #c9a24a")
    boot_hose(o, lace=lace, wear=w)
    d = doublet(o, under, "soldier", wear=w, tabs=None, slashes="panes", wings=0, collar=4)
    c = cassock(o, main, wear=w, **{**dict(cross=cross), **over})
    n = band(o, (12, 13, 10), lace=lace, wear=w, r=.66)
    linen_cuffs(o, d, "lace", lace=lace, wear=w)
    baldric(o, -1, 8.5, pattern="embroidered #5a2a1e over=#c9a24a", border="galoon #c9a24a", wear=w)
    return dict(breeches=b, doublet=d, cassock=c, band=n)


@attired("civic guard", "town militia 1620-60 (Night Watch): dark doublet with panes, sash, lace band, loose breeches", main="#26242a", legs="#2a272c", hose="knit #6a6460", sash="silk #a8341e", lace=6, under=LINEN, hat=("cavalier hat", {}), shoes=("latchet shoe", {}))
def _civic(o, w, over, main, legs, hose, sash, lace, under):
    stockings(o, hose, garter="silk #1f1d22", wear=w, style="rosette")
    b = breeches(o, legs, "gathered", wear=w, stripe="galoon #1a181c metal=0")
    c = doublet(o, main, wear=w, **{**dict(style="cavalier", under=under), **over})
    n = band(o, lace=lace, wear=w) if lace is not False else None
    linen_cuffs(o, c, "lace", lace=lace, wear=w)
    if sash:
        shoulder_sash(o, 1, sash, wear=w)
    return dict(breeches=b, doublet=c, band=n)


@attired("coureur des bois", "fur trader 1660-1760: blanket coat with hood, woven sash, breechclout and leggings", main="kersey #d2c9b2", stripe="#2b4a7a", legs="kersey #33466a", clout="kersey #8c2a22", sash="#8c1d1f a=#1f2f55 b=#d8b85a d=#e6dcc0 e=#2f4a30", hat=("voyageur cap", {}), shoes=("woodland moccasin", {}))
def _coureur(o, w, over, main, stripe, legs, clout, sash):
    breeches(o, "linen #b8ab8e", "fitted", wear=w, length=.40, ease={0: 2.4, .2: 2.8, .40: 2.6})
    leggings(o, legs, wear=w)
    clout_(o, clout, wear=w)
    c = capote(o, main, stripe, wear=w, sash=sash, **over)
    return dict(coat=c)


@attired("adalid", "Spanish border scout 1500-1600: leather jerkin with cuts over a doublet, trunk hose, boots", main="buff #8a6238", sleeves="#6b2a22", legs="#5a3a2a", hose="knit #a8895c", ruff=3.5, hat=("spanish toque", {}), shoes=("soft boot", {}))
def _adalid(o, w, over, main, sleeves, legs, hose, ruff):
    stockings(o, hose, wear=w)
    b = breeches(o, legs, "trunk", wear=w, under="linen #c9a25a", canions=hose)
    d = doublet(o, sleeves, "spanish", wear=w, tabs=None, peascod=0, wings=0)
    c = jerkin(o, main, wear=w, **{**dict(style="slashed"), **over})
    if ruff:
        ruff_(o, ruff)
    return dict(breeches=b, doublet=d, jerkin=c)


@attired("tercio", "Spanish foot 1570-1640: pinked doublet, full breeches, small ruff, cuirass (armour=) or bandolier", main="pinked #4a2c22 over=#b8893f", legs="#5a2a24", hose="knit #b8a57c", armour=None, apostles=True, ruff=4, sash="silk #a8241e", hat=("morion", {}), shoes=("latchet shoe", {}))
def _tercio(o, w, over, main, legs, hose, armour, apostles, ruff, sash):
    stockings(o, hose, garter="silk #8a2a1e", wear=w)
    b = breeches(o, legs, "slops", wear=w, stripe="galoon #b8893f metal=0")
    d = doublet(o, main, wear=w, **{**dict(style="spanish", tabs=None if armour else DOUBLET["spanish"]["tabs"]), **over})
    armour_on(o, armour)
    ruff_(o, ruff) if ruff else band(o, (8, 8, 8), wear=w)
    linen_cuffs(o, d, "ruff", wear=w)
    if apostles and not armour:
        bandolier(o, wear=w)
    if sash:
        shoulder_sash(o, -1, sash, width=13, wear=w)
    return dict(breeches=b, doublet=d)


@attired("hermandad", "country police of Castile: green sleeves, leather jerkin, breeches", main="buff #7d5a38", sleeves="#2f5a34", legs="#4a4034", hose="knit #a89d86", hat=("flat bonnet", {}), shoes=("latchet shoe", {}))
def _hermandad(o, w, over, main, sleeves, legs, hose):
    stockings(o, hose, garter="wool #2f5a34", wear=w)
    b = breeches(o, legs, "venetian", wear=w)
    d = doublet(o, sleeves, "soldier", wear=w, tabs=None, wings=0, collar=4)
    c = jerkin(o, main, wear=w, **{**dict(close="laced", trim="wool #2f5a34"), **over})
    band(o, (7, 6, 6), wear=w)
    waist_sash(o, "wool #2f5a34", height=7, tails=(24, 20), wear=w)
    return dict(breeches=b, doublet=d, jerkin=c)


@attired("landsknecht", "German mercenary 1515-40: slashed doublet, pluder hose in two colours", main="#b8862e", other="#8c1d1f", under=LINEN, legs="pluder", hat=("landsknecht bonnet", {}), shoes=("cow mouth shoe", {}))
def _landsknecht(o, w, over, main, other, under, legs):
    stockings(o, "knit " + main if main[0] == "#" else main, other="knit " + other if other and other[0] == "#" else other, wear=w)
    b = breeches(o, main, legs, other=other, under=under, wear=w, piece=True)
    shirt(o, wear=w, neck="low", sleeve=None, hem="hip")
    d = doublet(o, main, wear=w, **{**dict(style="landsknecht", other=other, under=under), **over})
    points(o)
    garters(o, .5, "silk " + (other or main) if (other or main)[0] == "#" else other or main, wear=w)
    return dict(breeches=b, doublet=d)


@attired("landwehr", "farmer militia about 1700 (Mark Brandenburg): grey-brown coat, neckcloth, fitted breeches", main="kersey #6e6250", facing="kersey #5a5a5e", legs="canvas #8a7a5c", hose="knit #9a9286", hat=("felt hat", {}), shoes=("latchet shoe", {}))
def _landwehr(o, w, over, main, facing, legs, hose):
    stockings(o, hose, garter="leather #4a3422", style="buckle", wear=w)
    b = breeches(o, legs, "fitted", wear=w, buttons="horn")
    c = coat(o, main, facing_=facing, wear=w, **{**dict(style="justaucorps", cuff=(9, .8, .8), pleats=.8, hem=4.7, buttons="horn"), **over})
    cravat(o, "kerchief", "cotton #8a3a2c", wear=w)
    o.belt("waist", 4, "leather #4a3422")
    return dict(breeches=b, coat=c)


@attired("imperial musketeer", "Austrian foot 1650-1700: pearl-grey coat with coloured cuffs, cravat, bandolier", main="#a9a69c", facing="#2f4f8a", legs="#a09c90", hose="knit #2f4f8a", apostles=True, hat=("felt hat", {}), shoes=("latchet shoe", {}))
def _imperial(o, w, over, main, facing, legs, hose, apostles):
    stockings(o, hose, garter="leather #3a2a1c", style="buckle", wear=w)
    b = breeches(o, legs, "fitted", wear=w)
    c = coat(o, main, facing_=facing, wear=w, **{**dict(style="imperial"), **over})
    cravat(o, "soldier", wear=w)
    if apostles:
        bandolier(o, wear=w, bottles="wood #3a2c20")
    o.belt("waist", 5, "leather #8a6a42")
    return dict(breeches=b, coat=c)


@attired("hajduk", "Hungarian footman 1600-1720: braided coat, tight breeches, wound sash, cloak on one shoulder", main="#2f4a7a", facing="#a3282a", braid="silk #d8b24a", legs="#a3282a", sash="silk #c9a24a", cloak=None, hat=("hajduk cap", {}), shoes=("hussar boot", {}))
def _hajduk(o, w, over, main, facing, braid, legs, sash, cloak):
    b = breeches(o, legs, "hungarian", wear=w, stripe=braid, stripe_w=1.2)
    c = dolman(o, main, wear=w, **{**dict(facing_=facing, braid=braid), **over})
    if sash:
        waist_sash(o, sash, height=10, wear=w, tails=(24, 20))
    if cloak:
        cloak_(o, cloak, "captain", wear=w)
    return dict(breeches=b, coat=c)


@attired("strelets", "Russian strelets 1630-1700: long kaftan with braid bars, high collar, sash, bandolier (berendeika)", main="#8c1f22", facing="#c9a24a", bar="galoon #c9a24a", sash="silk #3a5a3a", lining="#c9a24a", apostles=True, hat=("strelets hat", {}), shoes=("russian boot", {}))
def _strelets(o, w, over, main, facing, bar, sash, lining, apostles):
    breeches(o, "#4a4438", "porty", wear=w)
    c = kaftan(o, main, wear=w, **{**dict(facing_=facing, bar=bar, lining=lining), **over})
    if sash:
        waist_sash(o, sash, height=8, wear=w, tails=(30, 24))
    if apostles:
        bandolier(o, wear=w, side=1)
    return dict(coat=c)


@attired("opolchenie", "Russian townsmen and peasants 1612: wrapped coat, rope belt, shirt, bast shoes or boots", main="kersey #7d6b50", trim=None, belt="rope", style="armyak", legs="striped #7a7a80 over=#4a5a7a width=1.2 kind=linen", hat=("fur trimmed cap", {}), shoes=("russian boot", {}))
def _opolchenie(o, w, over, main, trim, belt, style, legs):
    breeches(o, legs, "porty", wear=w)
    shirt(o, "linen #cdbf9e", wear=w, hem="hip", sleeve=None)
    c = peasant_coat(o, main, style, trim=trim, belt=belt, wear=w, **over)
    return dict(coat=c)


@attired("provincial", "colonial officer or soldier 1740-63 (Virginia): blue coat turned up red, red waistcoat, silver lace", main="#1f2f55", facing="#9b2a22", vest="#9b2a22", legs="#9b2a22", hose="linen #b9b0a0", lace="galoon #c9ccd0", sash=None, hat=("tricorne", {}), shoes=("buckle shoe", {}))
def _provincial(o, w, over, main, facing, vest, legs, hose, lace, sash):
    stockings(o, hose, garter="leather #2a2018", style="buckle", wear=w)
    b = breeches(o, legs, "fitted", wear=w, buttons="tin")
    v = vest_(o, vest, lace=lace, wear=w)
    cravat(o, "stock", wear=w)
    c = coat(o, main, facing_=facing, wear=w, **{**dict(style="provincial", open_="all", lace=lace), **over})
    linen_cuffs(o, c, "ruffle", wear=w)
    if sash:
        shoulder_sash(o, -1, sash, wear=w)
    return dict(breeches=b, vest=v, coat=c)


@attired("jamestown", "English soldier in Virginia 1607: canvas or fustian doublet, full breeches, plain band", main="canvas #a8946a", legs="#7a5a3c", hose="knit #6d7a6a", armour="jamestown", sash=None, hat=("morion", {}), shoes=("latchet shoe", {}))
def _jamestown(o, w, over, main, legs, hose, armour, sash):
    stockings(o, hose, garter="wool #7a2a22", wear=w)
    b = breeches(o, legs, "venetian", wear=w)
    c = doublet(o, main, wear=w, **{**dict(style="soldier", n=18, r=.5, buttons="tin", tabs=None if armour else dict(n=8, length=6, shape="square")), **over})
    armour_on(o, armour)
    band(o, (8, 8, 7), wear=w, r=.66)
    if sash:
        waist_sash(o, sash, wear=w)
    return dict(breeches=b, doublet=c)


@attired("conquistador", "Spaniard in the Indies 1500-50: quilted cotton armour or jerkin over a doublet, short trunk hose", main="canvas #cbb893", sleeves="#7a2a22", legs="#7a2a22", under="linen #d8c28a", hose="knit #b09a6a", hat=("conquistador bonnet", {}), shoes=("cow mouth shoe", {}))
def _conq(o, w, over, main, sleeves, legs, under, hose):
    stockings(o, hose, t=(.10, 1.6), wear=w)
    b = breeches(o, legs, "pumpkin", under=under, wear=w)
    d = doublet(o, sleeves, "tudor", wear=w, tabs=None, under=under, slashes="sleeves")
    c = quilted_coat(o, main, wear=w, **over)
    return dict(breeches=b, doublet=d, coat=c)


@attired("bandeirante", "backwoodsman of Sao Paulo 1600-1720: quilted hide coat, shirt, breeches, high boots", main="buff #9a7446", legs="#5a4632", shirt="linen #cfc4a6", pattern="diamond", cloak=None, hat=("felt hat", dict(color="#4a3626")), shoes=("cavalier boot", {}))
def _bandeirante(o, w, over, main, legs, shirt, pattern, cloak):
    b = breeches(o, legs, "gathered", wear=w)
    s = shirt_(o, shirt, neck="fall", wear=w)
    c = quilted_coat(o, main, wear=w, **{**dict(style="gibao", pattern=pattern, close="buckles"), **over})
    waist_sash(o, "wool #7a2a22", height=8, tails=(26, 20), wear=w)
    o.belt("waist", 4.5, "leather #4a2f1c")
    if cloak:
        cloak_(o, cloak, "captain", hem=3.2, lining="#8c1d1f", wear=w)
    return dict(breeches=b, shirt=s, coat=c)


@attired("guararapes", "soldier of the war in Pernambuco 1645-54: light doublet or jerkin, linen drawers, bare or stockinged legs", main="#7a6a4a", legs="canvas #b8a880", hose=None, sash="silk #a8241e", apostles=True, facing=None, hat=("felt hat", {}), shoes=("bare", {}))
def _guararapes(o, w, over, main, legs, hose, sash, apostles, facing):
    if hose:
        stockings(o, hose, wear=w)
    b = breeches(o, legs, "loose", wear=w)
    c = doublet(o, main, wear=w, sleeves=facing, **{**dict(style="soldier", n=12), **over})
    band(o, (8, 8, 8), wear=w)
    if apostles:
        bandolier(o, wear=w)
    if sash:
        waist_sash(o, sash, height=8, tails=(26, 22), wear=w)
    return dict(breeches=b, doublet=c)


@attired("henrique dias", "Free Black companies of Pernambuco (portrait of Henrique Dias): white coat with red collar and cuffs, blue sash, red vest", main="linen #d6cdb8", facing="#a3282a", vest="#a3282a", legs="linen #c9bfa6", sash="silk #2f4f9a", hat=("felt hat", {}), shoes=("bare", {}))
def _dias(o, w, over, main, facing, vest, legs, sash):
    b = breeches(o, legs, "loose", wear=w)
    v = vest_(o, vest, wear=w, pockets=False, buttons="brass", hem=6.0)
    c = coat(o, main, facing_=facing, wear=w, **{**dict(style="swedish", open_="all", buttons="brass", collar=(5, 0)), **over})
    cravat(o, "stock", wear=w)
    if sash:
        shoulder_sash(o, -1, sash, wear=w)
    return dict(breeches=b, vest=v, coat=c)


@attired("soldado de cuera", "presidio soldier of New Spain 1700-1800: long sleeveless coat of quilted hide, blue jacket, breeches", main="buff #cbb48a", jacket="#22355c", facing="#a3282a", legs="#22355c", hat=("felt hat", dict(color="black")), shoes=("riding boot", {}))
def _cuera(o, w, over, main, jacket, facing, legs):
    b = breeches(o, legs, "fitted", wear=w, buttons="brass")
    j = coat(o, jacket, "trayned", facing_=facing, wear=w, hem=6.6, buttons="brass", cuff=(7, .3, .3), collar=(4, 0))
    c = cuera(o, main, wear=w, **over)
    cravat(o, "kerchief", "cotton #2a2a30", wear=w)
    return dict(breeches=b, jacket=j, coat=c)


@attired("karoliner", "Swedish or north German foot 1700-20: blue coat with turned-back yellow skirts", main="#2a4470", facing="#cda43a", legs="#cda43a", hose="knit #cda43a", hat=("karpus", {}), shoes=("latchet shoe", {}))
def _karoliner(o, w, over, main, facing, legs, hose):
    stockings(o, hose, garter="leather #3a2a1c", style="buckle", wear=w)
    b = breeches(o, legs, "fitted", wear=w, buttons="brass")
    c = coat(o, main, facing_=facing, wear=w, **{**dict(style="karoliner"), **over})
    cravat(o, "soldier", "linen #1f1d1e", wear=w)
    o.belt("waist", 5, "buff #c39a5c")
    return dict(breeches=b, coat=c)


vest_, cloak_, shirt_, ruff_, = vest, cloak, shirt, ruff
