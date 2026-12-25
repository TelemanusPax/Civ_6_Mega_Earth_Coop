"""Weapons by name: make("talwar"), make("pike", L=480), make("dhal"). See GUIDE_blade.md; names() lists them all.
Measures in this file are CENTIMETRES; make() returns finished parts in units (units(p) does it for parts you build yourself).
Space: middle of the fist at the origin, blade or pole along +X, edge down (-Z), flat sides left and right (+-Y).
Shields: hand at the origin, face towards +Y, up +Z. Bows: shooting towards +X, limbs along Z, string on the -X side."""
import math, os
import numpy as np
import bpy
from . import mat
from .core import CM, Part, ball, box, braid, frame, grid, join, lathe, path, plate, ring, rivets, rope, rot, sweep, tube
from .sdf import Sculpt
ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "art")


# ---------------------------------------------------------------- small helpers
def units(p):
    """a part made in centimetres -> game units"""
    p = p.copy()
    p.v, p.uv = p.v * CM, p.uv * CM
    return p


def picture_uv(p):
    """call it on parts with a 0..1 uv (pictures, feathers) so that units() leaves the uv alone"""
    p.uv = p.uv / CM
    return p


def smooth(u, V, x, loose=False):
    """values at x on a smooth curve through the rows V at u; loose: rounder, for lines (may overshoot a little)"""
    u, V, x = np.asarray(u, float), np.asarray(V, float), np.asarray(x, float)
    flat = V.ndim == 1
    V = V[:, None] if flat else V
    n = len(u)
    if n == 1:
        r = np.repeat(V, x.size, 0).reshape(x.shape + V.shape[1:])
        return r[..., 0] if flat else r
    h = np.diff(u)[:, None]
    d = np.diff(V, axis=0) / h
    m = np.zeros_like(V)
    m[0], m[-1] = d[0], d[-1]
    if n > 2:
        a, b, p, q = d[:-1], d[1:], h[:-1], h[1:]
        if loose:
            m[1:-1] = (a * q + b * p) / (p + q)
            m[0], m[-1] = 1.5 * d[0] - .5 * m[1], 1.5 * d[-1] - .5 * m[-2]
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                m[1:-1] = np.where(a * b > 0, 3 * (p + q) / ((2 * q + p) / a + (q + 2 * p) / b), 0)
    k = np.clip(np.searchsorted(u, x, side="right") - 1, 0, n - 2)
    t = ((x - u[k]) / h[k, 0])[..., None]
    r = (1 + 2 * t) * (1 - t) ** 2 * V[k] + t * (1 - t) ** 2 * h[k] * m[k] + t * t * (3 - 2 * t) * V[k + 1] + t * t * (t - 1) * h[k] * m[k + 1]
    return r[..., 0] if flat else r


def table(v, x):
    """a number, or a table [(place 0..1, value), ...] read at x"""
    x = np.asarray(x, float)
    if np.isscalar(v):
        return np.full(x.shape, float(v))
    v = np.asarray(v, float)
    return smooth(v[:, 0], v[:, 1], np.clip(x, v[0, 0], v[-1, 0]))


def curve(pts, n):
    """n points on a smooth line; a point given twice makes a corner"""
    p = [tuple(map(float, q)) for q in pts]
    seg = [[p[0]]]
    for a, b in zip(p[:-1], p[1:]):
        if a == b:
            seg.append([b])
        else:
            seg[-1].append(b)
    seg = [np.array(s) for s in seg if len(s) > 1]
    ln = np.array([np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in seg])
    c = np.round(np.cumsum(ln) / ln.sum() * (n - 1)).astype(int)
    for i in range(len(c)):
        c[i] = max(c[i], (c[i - 1] if i else 0) + 1)
    c[-1] = n - 1
    out, k = [seg[0][:1]], 0
    for s, e in zip(seg, c):
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        x = np.linspace(0, u[-1], 400)
        q = smooth(u, s, x, True)
        w = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        at = np.linspace(0, w[-1], e - k + 1)[1:]
        out.append(np.stack([np.interp(at, w, q[:, j]) for j in range(q.shape[1])], 1))
        k = e
    return np.concatenate(out)


def crisp(P, e=.04):
    """rounds the corners of a profile a little (two points instead of one)"""
    P = np.asarray(P, float)
    out = [P[0]]
    for a, b, c in zip(P[:-2], P[1:-1], P[2:]):
        u, v = b - a, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if lu < 1e-9 or lv < 1e-9 or np.dot(u, v) / (lu * lv) > .97:
            out.append(b)
        else:
            out += [b - u / lu * min(e, lu * .4), b + v / lv * min(e, lv * .4)]
    return np.array(out + [P[-1]])


# ---------------------------------------------------------------- materials
def own(name, fn):
    """mat.define, but safe after bevel() and cut(), which leave an empty material with the same name behind"""
    def go(nm):
        old = bpy.data.materials.get(nm)
        if old:
            old.name = "old"
        return fn(nm)
    return mat.define(name, go)


def image(n, file, vec, box=False, colour=False):
    t = n.t.nodes.new("ShaderNodeTexImage")
    t.image, t.extension = bpy.data.images.load(os.path.join(ART, file + ".png"), check_existing=True), "REPEAT"
    if not colour:
        t.image.colorspace_settings.name = "Non-Color"
    if box:
        t.projection, t.projection_blend = "BOX", .25
    n.t.links.new(vec, t.inputs[0])
    return t.outputs[0]


TONE = dict(brass="#d3ab5b", gold="#e6b552", silver="#dcd9d1", copper="#c17850", steel="#b3b1ac")


def metal_of(name):
    c, o = mat.M[name]
    return mat.rgb(TONE.get(name, c)), {**dict(rough=.32, tarnish=.3, dark=None), **o}


STEEL = dict(
    old=dict(c="#b4b2ad", rough=.36, patina=.35, bevel=.35, bright=.5, spots=.25),
    bright=dict(c="#c6c5c1", rough=.27, patina=.10, bevel=.30, bright=.35, spots=.05),
    satin=dict(c="#b9b8b4", rough=.42, patina=.15, bevel=.30, bright=.3, spots=.05),
    wootz=dict(c="#9c9a95", rough=.33, patina=.25, bevel=.3, bright=.3, wootz=.75, spots=.1),
    pamor=dict(c="#8d8a83", rough=.45, patina=.2, bevel=.0, bright=.0, pamor=.9, black=.55, spots=.0),
    hamon=dict(c="#aeb2b6", rough=.17, patina=.03, bevel=.0, bright=.0, hamon=.85, spots=.0),
    forged=dict(c="#a5a29c", rough=.46, patina=.45, bevel=.55, bright=.7, black=.8, hammer=.5, spots=.4),
    dark=dict(c="#87837c", rough=.5, patina=.6, bevel=.35, bright=.8, black=.35, spots=.5),
    blued=dict(c="#3a3e46", rough=.34, patina=.1, bevel=.25, bright=.9, spots=.0),
    park=dict(c="#3b3c3a", rough=.58, patina=.1, bevel=.22, bright=1.2, spots=.0))


def steel(look="old", **kw):
    """blade steel (see STEEL). bevel: width of the bright ground edge, patina, spots, black: forge scale away from the edge,
    wootz: watered steel, hamon: height of the temper line, gold / blue: part of the length covered with gold scrolls / blued"""
    o = {**dict(wootz=0, pamor=0, hamon=0, black=0, hammer=0, gold=0, blue=0, seed=0, metal=.74), **STEEL[look], **kw}
    name = "blade " + " ".join("%s=%s" % i for i in sorted(o.items()))

    def fn(nm):
        n = mat.Net(nm)
        S = n.t.nodes.new("ShaderNodeSeparateXYZ")
        n.t.links.new(n.attr("bl"), S.inputs[0])
        s, c, d = S.outputs[0], S.outputs[1], S.outputs[2]
        base, seed = mat.rgb(o["c"]), o["seed"]
        blot = n.noise(2.2, 7, .7, dist=.5, seed=seed)
        lines = n.noise(1, 3, .65, vec=n.uv((2.0, 210)))        # polishing lines along the blade
        cross = n.noise(1, 2, .5, vec=n.uv((230, 6)))           # grinding lines across the edge
        col = n.mix(n.ramp(lines, .3, .7), mat.shade(base, .84), mat.shade(base, 1.10))
        ro = n.math("ADD", o["rough"] - .05, n.math("MULTIPLY", lines, .10))
        bmp = n.bump(lines, .05, .004)
        if o["wootz"]:
            w = n.noise(7, 5, .62, vec=n.rest((1, 1, 1), seed + 3), dist=3.0)
            w = n.math("MULTIPLY", n.ramp(n.math("PINGPONG", n.math("MULTIPLY", w, 9), .5), .12, .4), o["wootz"])
            col = n.mix(w, col, mat.shade(base, .33))
            ro = n.math("ADD", ro, n.math("MULTIPLY", w, .10))
        if o["black"]:
            k = n.math("MULTIPLY", n.ramp(d, .35, 1.1, .15, 1), n.ramp(blot, .25, .6, .55, 1))
            k = n.math("MULTIPLY", k, o["black"])
            col = n.mix(k, col, mat.rgb("#1b1a19"))
            ro = n.math("ADD", ro, n.math("MULTIPLY", k, .16))
        if o["pamor"]:
            w = n.noise(1, 3, .5, vec=n.uv((3.4, 13)), dist=2.4, seed=seed)
            w = n.ramp(n.math("PINGPONG", n.math("MULTIPLY", w, 8), .5), .30, .42)
            col = n.mix(n.math("MULTIPLY", w, o["pamor"]), col, mat.rgb("#d6d3ca"))
        if o["hamon"]:
            h = n.math("ADD", n.math("MULTIPLY", n.noise(1, 3, .55, vec=n.uv((9, 0)), seed=seed), 1.5), o["hamon"] - .75)
            f = n.ramp(n.math("SUBTRACT", d, h), -.05, .10, 1, 0)
            grain = n.noise(1, 5, .7, vec=n.uv((6, 40)), dist=1.5)
            col = n.mix(n.math("MULTIPLY", n.ramp(grain, .35, .7), .35), mat.shade(base, .62), mat.shade(base, .82))
            col = n.mix(f, col, mat.shade(base, 1.35))
            ro = n.math("ADD", o["rough"], n.math("MULTIPLY", f, .27))
        if o["patina"]:
            p = n.math("MULTIPLY", n.ramp(blot, .40, .74), o["patina"])
            col = n.mix(p, col, mat.rgb("#453d35"))
            ro = n.math("ADD", ro, n.math("MULTIPLY", p, .22))
        if o["bevel"]:
            b = n.ramp(d, o["bevel"] * .93, o["bevel"] * 1.03, 1, 0)
            col = n.mix(n.math("MULTIPLY", b, min(1, .55 + .3 * o["bright"])), col, n.mix(n.ramp(cross, .3, .7), mat.shade(mat.rgb("#c9c8c5"), .85), mat.rgb("#e2e1de")))
            ro = n.math("ADD", n.math("MULTIPLY", ro, n.math("SUBTRACT", 1, n.math("MULTIPLY", b, .25))), 0)
        if o["blue"]:
            col = n.mix(n.ramp(s, o["blue"], o["blue"] + .012, 1, 0), col, mat.rgb("#1d2b5c"))
        met = o["metal"]                                        # a little diffuse light keeps flat sides from going black
        if o["spots"]:
            r = n.math("MULTIPLY", n.ramp(n.noise(9, 6, .8, seed=seed + 5), .60, .72), n.math("MULTIPLY", n.ramp(blot, .4, .65), o["spots"] * 1.6), clamp=True)
            col = n.mix(r, col, mat.rgb("#4a2a18"))
            ro = n.math("ADD", ro, n.math("MULTIPLY", r, .35))
            met = n.math("SUBTRACT", met, n.math("MULTIPLY", r, .7))
        if o["hammer"]:
            bmp = n.bump(n.voronoi(5.5, feature="SMOOTH_F1", vec=n.rest((1, 1, 1), seed)), .35 * o["hammer"], .05, bmp)
        e = n.attr("edge", "Fac")
        col = n.mix(n.math("MULTIPLY", n.ramp(e, .08, .5), .7), col, (.8, .8, .79))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .35), .55), col, mat.rgb("#2a2622"))
        if o["gold"]:
            g = n.math("MULTIPLY", n.ramp(image(n, "bl_scroll", n.uv(13.46 / 3.4)), .4, .6), n.ramp(s, o["gold"], o["gold"] + .004, 1, 0))
            g = n.math("MULTIPLY", g, n.math("MULTIPLY", n.ramp(c, .10, .12), n.ramp(c, .90, .88)))
            col = n.mix(g, col, mat.rgb("#d9a441"))
            bmp = n.bump(g, .3, .01, bmp)
        t = n.put("ShaderNodeTangent", {"direction_type": "UV_MAP", "uv_map": "UVMap"})
        return n.finish(col, n.math("MULTIPLY", ro, 1, clamp=True), met, bmp, Anisotropic=.45, Tangent=t, Specular_IOR_Level=.5)
    return own(name, fn)


def ornate(metal="gold", ground=None, art="bl_scroll", size=3.0, depth=.5, wear=.3, rough=None, uv=False):
    """decorated metal. ground None: embossed or engraved in the metal itself; ground "#1c1d21": the pattern lies as metal in a dark ground
    (gold on blued steel, silver on black). size: width of the pattern in cm; uv: laid along the part instead of along the axes"""
    name = "ornate %s %s %s size=%s depth=%s wear=%s rough=%s uv=%s" % (metal, ground, art, size, depth, wear, rough, uv)

    def fn(nm):
        n = mat.Net(nm)
        c, o = metal_of(metal)
        r0 = o["rough"] if rough is None else rough
        a = n.noise(3.0, 6, .7, dist=.4)
        k = n.ramp(image(n, art, n.uv(13.46 / size)) if uv else image(n, art, n.rest(13.46 / size), box=True), .25, .65)
        col = n.mix(n.math("MULTIPLY", n.ramp(a, .38, .72), .35), c, mat.shade(c, .5))
        dark = mat.rgb(ground) if ground else mat.toward(mat.shade(c, .22), (.02, .015, .01), .3)
        w = n.math("MULTIPLY", n.ramp(n.noise(6, 5, .7, seed=3), .5, .75), wear)
        if ground:
            m = n.math("MULTIPLY", k, n.math("SUBTRACT", 1, w), clamp=True)
            g = n.mix(n.math("MULTIPLY", n.ramp(a, .35, .7), .4), dark, mat.shade(dark, 2.2))
            col, ro = n.mix(m, g, col), n.math("ADD", n.math("MULTIPLY", m, -.08), r0 + .10)
        else:
            col = n.mix(n.math("MULTIPLY", n.math("SUBTRACT", 1, k), .55), col, dark)
            ro = n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", 1, k), .15), r0)
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .6), col, mat.shade(dark, .5))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .06, .5), .5), col, mat.shade(c, 1.45))
        nm2 = n.bump(k, depth if not ground else depth * .4, .03, n.bump(n.noise(24, 4, .7), .05, .01))
        return n.finish(col, ro, .85, nm2)
    return own(name, fn)


def carved(base="#4a2c1a", art="bl_chip", size=6.0, depth=.8, rough=.45, fill=None, gloss=.1):
    """wood, horn, ivory or leather with a carved or tooled pattern; fill: colour rubbed into the hollows"""
    name = "carved %s %s size=%s depth=%s rough=%s fill=%s gloss=%s" % (base, art, size, depth, rough, fill, gloss)

    def fn(nm):
        n = mat.Net(nm)
        c = mat.rgb(base)
        a, f = n.noise(1.4, 6, .65), n.noise(1, 4, .6, vec=n.uv((3, 40)))
        k = n.ramp(image(n, art, n.rest(13.46 / size), box=True), .3, .7)
        col = n.mix(n.ramp(a, .3, .7), mat.shade(c, .7), mat.shade(c, 1.25))
        col = n.mix(n.math("MULTIPLY", n.ramp(f, .5, .75), .35), col, mat.shade(c, .45))
        lo = mat.rgb(fill) if fill else mat.shade(c, .3)
        col = n.mix(n.math("MULTIPLY", k, .75), col, lo)
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .6), col, mat.shade(c, .2))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .05, .5), .45), col, mat.toward(mat.shade(c, 2.0), (.5, .38, .25), .3))
        return n.finish(col, n.math("ADD", rough - .08, n.math("MULTIPLY", a, .16)), 0, n.bump(k, -depth, .03, n.bump(f, .1, .01)), Coat_Weight=gloss, Coat_Roughness=.2)
    return own(name, fn)


def rayskin(c="#d9d2bd"):
    """white nodules of ray skin under a Japanese grip"""
    def fn(nm):
        n = mat.Net(nm)
        k = mat.rgb(c)
        v = n.ramp(n.voronoi(48), .0, .55, 1, 0)
        big = n.ramp(n.voronoi(13), .0, .35, 1, 0)
        h = n.math("MAXIMUM", v, n.math("MULTIPLY", big, 1.3))
        return n.finish(n.mix(n.ramp(h, .1, .7), mat.shade(k, .45), k), .42, 0, n.bump(h, .9, .02), Coat_Weight=.25)
    return own("rayskin " + c, fn)


def cowhide(c="#e6dfd0", spots="#1d1815", amount=.5, size=1.0, speck=0.0, seed=0, down=(0, 0, 1)):
    """short-haired cattle hide with patches; amount 0..1 of the second colour, speck: flecks of it in the white"""
    name = "cowhide %s %s amount=%s size=%s speck=%s seed=%s" % (c, spots, amount, size, speck, seed)

    def fn(nm):
        n = mat.Net(nm)
        a, b = mat.rgb(c), mat.rgb(spots)
        f = n.noise(.55 / size, 4, .45, dist=.7, seed=seed + 2)
        edge = n.math("MULTIPLY", n.math("SUBTRACT", n.noise(1, 3, .7, vec=n.rest((26, 26, 5))), .5), .10)
        m = n.ramp(n.math("ADD", f, edge), .62 - .30 * amount, .635 - .30 * amount)
        if speck:
            m = n.math("MAXIMUM", m, n.math("MULTIPLY", n.ramp(n.noise(7, 3, .6, seed=seed), .63, .66), speck))
        hair = n.noise(1, 4, .7, vec=n.rest((46, 46, 4)), dist=.4)
        col = n.mix(m, n.mix(n.ramp(hair, .3, .7), mat.shade(a, .72), a), n.mix(n.ramp(hair, .3, .7), mat.shade(b, .5), mat.shade(b, 1.7)))
        col = mat.grime(n, col, .35)
        return n.finish(col, .72, 0, n.bump(hair, .55, .02), Sheen_Weight=.25, Sheen_Roughness=.4)
    return own(name, fn)


def painted(file, rough=.6, coat=0.0, bumpy=.3, metal=0, grain=30):
    """one of the pictures art/<file>.png on a 0..1 uv, over leather, hide, wood or (metal=1: the light parts are gold) steel"""
    name = "painted %s rough=%s coat=%s bumpy=%s metal=%s" % (file, rough, coat, bumpy, metal)

    def fn(nm):
        n = mat.Net(nm)
        t = image(n, file, n.uv(1.0), colour=True)
        a = n.noise(grain, 5, .7)
        col = n.mix(n.math("MULTIPLY", n.ramp(n.noise(1.6, 6, .65), .35, .72), .35), t, (.03, .024, .018))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .5), col, (.02, .016, .012))
        met = 0.0
        if metal:
            met = n.ramp(n.put("ShaderNodeRGBToBW", None, 0, Color=t), .06, .16)
            col = n.mix(met, col, n.mix(1, col, (1.6, 1.5, 1.35), "MULTIPLY"))
        return n.finish(col, n.math("ADD", rough - .06, n.math("MULTIPLY", a, .12)), met, n.bump(a, bumpy, .02), Coat_Weight=coat, Coat_Roughness=.12)
    return own(name, fn)


def cane(c="#b98f52", dark=.45, lap=.62, coat=.15):
    """split cane wound round coils or plaited; uv: along the winding, across it"""
    name = "cane %s dark=%s lap=%s coat=%s" % (c, dark, lap, coat)

    def fn(nm):
        n = mat.Net(nm)
        k = mat.rgb(c)
        S = n.put("ShaderNodeSeparateXYZ", None, 0, Vector=n.uv(13.46))
        x, y = S, S.node.outputs[1]
        w = n.math("ADD", n.math("DIVIDE", x, lap), n.math("MULTIPLY", y, .55))
        f = n.math("PINGPONG", w, .5)                           # 0 at the joints of the strips, .5 in the middle
        cell = n.put("ShaderNodeTexWhiteNoise", {"noise_dimensions": "2D"}, 0, Vector=n.put("ShaderNodeCombineXYZ", None, 0, X=n.math("ROUND", w), Y=n.math("ROUND", n.math("MULTIPLY", y, .9))))
        fib = n.noise(1, 3, .6, vec=n.uv((30, 240)))
        col = n.mix(cell, mat.shade(k, .72), mat.shade(k, 1.18))
        col = n.mix(n.math("MULTIPLY", n.ramp(fib, .4, .75), .35), col, mat.shade(k, .5))
        col = n.mix(n.math("MULTIPLY", n.ramp(f, .14, .02, 0, 1), dark), col, mat.shade(k, .16))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .01, .25), .6), col, mat.shade(k, .14))
        return n.finish(mat.grime(n, col, .35), .5, 0, n.bump(n.ramp(f, 0, .25), .6, .03, n.bump(fib, .15, .01)), Coat_Weight=coat, Coat_Roughness=.3)
    return own(name, fn)


def fine(metal="steel", rough=None, patina=.3, engrave=0., metallic=.82):
    """plain metal of hilts and fittings, a little less mirror-like than the kit's own metals; engrave: fine scrollwork cut into it"""
    name = "fine %s rough=%s patina=%s engrave=%s metallic=%s" % (metal, rough, patina, engrave, metallic)

    def fn(nm):
        n = mat.Net(nm)
        c, o = metal_of(metal)
        r0 = max(.24, o["rough"]) if rough is None else rough
        a, b = n.noise(2.6, 7, .7, dist=.5), n.noise(26, 4, .7)
        col = n.mix(n.math("MULTIPLY", n.ramp(a, .40, .74), patina), n.mix(n.ramp(b, .3, .7), mat.shade(c, .9), mat.shade(c, 1.08)), mat.toward(mat.shade(c, .3), (.05, .035, .02), .4))
        bmp = n.bump(b, .06, .01)
        if engrave:
            k = n.ramp(image(n, "bl_scroll", n.rest(13.46 / 2.4), box=True), .3, .6)
            col = n.mix(n.math("MULTIPLY", k, engrave * .7), col, mat.shade(c, .18))
            bmp = n.bump(k, -.5 * engrave, .02, bmp)
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .7), col, mat.toward(mat.shade(c, .12), (.02, .015, .01), .4))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("edge", "Fac"), .06, .5), .55), col, mat.toward(mat.shade(c, 1.35), (.9, .9, .9), .15))
        return n.finish(col, n.math("ADD", r0, n.math("MULTIPLY", n.ramp(a, .4, .74), patina * .35)), metallic, bmp)
    return own(name, fn)


# ---------------------------------------------------------------- the bar: grips, handles, shafts, clubs, sheaths
class Stem:
    """A bar of changing cross-section along a line in the XZ plane. rows: (x, z, half width across y, half height in the plane, boxiness);
    the last two may be left out (= round). Boxiness 1 lozenge, 2 round, 4 nearly square.
    t runs 0..1 along it; angles in degrees round it: 0 = left (+Y), 90 = towards 'up' (the back, when it runs along +X), -90 = edge side."""

    def __init__(self, rows, dense=260):
        R = np.array([(r[0], r[1], r[2], r[3] if len(r) > 3 and r[3] is not None else r[2], r[4] if len(r) > 4 else 2.) for r in rows], float)
        u = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1), 1e-6))]
        x = np.unique(np.r_[np.linspace(0, u[-1], dense), u])
        self.P, self.W = smooth(u, R[:, :2], x, True), smooth(u, R[:, 2:], x)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))]
        self.L = self.s[-1]

    def x(self, x):
        """t of the first place where the line passes x"""
        d = self.P[:, 0] - x
        i = np.nonzero(d[:-1] * d[1:] <= 0)[0]
        if not len(i):
            return 0. if abs(d[0]) < abs(d[-1]) else 1.
        i = i[0]
        f = d[i] / (d[i] - d[i + 1]) if d[i] != d[i + 1] else 0
        return float((self.s[i] + f * (self.s[i + 1] - self.s[i])) / self.L)

    def cm(self, c):
        """t at c centimetres from the start (negative: from the end)"""
        return float(c / self.L if c >= 0 else 1 + c / self.L)

    def at(self, t):
        s = np.asarray(t, float) * self.L
        f = lambda A: np.stack([np.interp(s, self.s, A[:, j]) for j in range(A.shape[1])], -1)
        e = max(self.L * .004, 1e-3)
        a, b = np.clip(s - e, 0, self.L), np.clip(s + e, 0, self.L)
        g = lambda q: np.stack([np.interp(q, self.s, self.P[:, j]) for j in range(2)], -1)
        T = g(b) - g(a)
        T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-9)
        over = np.where(s < 0, s, np.where(s > self.L, s - self.L, 0))
        return f(self.P) + T * over[..., None], T, f(self.W)

    def surf(self, t, a, out=0.):
        """points and normals on the surface at t, angle a (they are broadcast), out = distance over it"""
        t, a, out = np.broadcast_arrays(np.asarray(t, float), np.asarray(a, float), np.asarray(out, float))
        P, T, W = self.at(t)
        A, B, q = np.maximum(W[..., 0] + out, .004), np.maximum(W[..., 1] + out, .004), 2 / W[..., 2]
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        c, s = np.where(np.abs(c) < 1e-9, 0, c), np.where(np.abs(s) < 1e-9, 0, s)
        y, h = np.sign(c) * np.abs(c) ** q * A, np.sign(s) * np.abs(s) ** q * B
        pt = np.stack([P[..., 0] - T[..., 1] * h, y, P[..., 1] + T[..., 0] * h], -1)
        e = np.maximum(2 - q, .02)
        ny, nh = np.sign(c) * np.abs(c) ** e / A, np.sign(s) * np.abs(s) ** e / B
        l = np.maximum(np.hypot(ny, nh), 1e-9)
        ny, nh = ny / l, nh / l
        return pt, np.stack([-T[..., 1] * nh, ny, T[..., 0] * nh], -1)

    def skin(self, mat, t0=0., t1=1., n=16, seg=20, out=0., ends=(.15, .15), relief=None):
        """the bar itself from t0 to t1. ends: rounding radius at both ends (large = dome). relief(t, angle) -> height added"""
        T, I = [], []
        L = self.L
        for r, side in ((ends[0], 0), (ends[1], 1)):
            k = 1 if r <= 0 else 3 if r < .3 else 6
            q = np.linspace(0, np.pi / 2, k + 1)[:-1] if r > 0 else np.zeros(0)
            a, i = r * (1 - np.cos(q)) / L, r * (1 - np.sin(q))
            T.append(t0 + a if side == 0 else (t1 - a)[::-1])
            I.append(-i if side == 0 else -i[::-1])
        a, b = t0 + ends[0] / L, t1 - ends[1] / L
        m = np.linspace(a, b, max(2, n)) if np.isscalar(n) else np.unique(np.clip(n, a, b))
        t = np.r_[T[0], m, T[1]]
        o = out + np.r_[I[0], np.zeros(len(m)), I[1]]
        ph = np.arange(seg) * 360. / seg
        o = o[:, None] + (relief(t[:, None], ph[None]) if relief else 0)
        P, _ = self.surf(t[:, None], ph[None], o)
        per = np.pi * (self.at(.5 * (t0 + t1))[2][:2].sum())
        uv = np.stack(np.broadcast_arrays((t * L)[:, None], np.arange(seg + 1)[None] / seg * per), -1)
        return grid(P, wrap=True, caps=True, mat=mat, uv=uv)

    def collar(self, mat, t0, t1, prof=((0, .12), (1, .12)), seg=28, n=1, sink=.3, e=.04):
        """ring or mount round it. prof: (place 0..1 from t0 to t1, height over the surface)"""
        w = (t1 - t0) * self.L
        p = [(0, -sink)] + [(q[0] * w, q[1]) for q in prof] + [(w, -sink)]
        p = crisp(p, e)
        if n > 1:
            r = []
            for a, b in zip(p[:-1], p[1:]):
                k = max(1, int(round(n * abs(b[0] - a[0]) / w)))
                r += [a + (b - a) * j / k for j in range(k)]
            p = np.array(r + [p[-1]])
        ph = np.arange(seg) * 360. / seg
        P, _ = self.surf((t0 + p[:, 0] / self.L)[:, None], ph[None], p[:, 1][:, None])
        return grid(P, wrap=True, mat=mat)

    def wrap(self, mat, t0, t1, turns=None, pitch=.3, h=.1, shape="cord", seg=20, n=6, lean=1, out=0., wire=None):
        """cord, wire or a leather strip wound round it: one skin with a helical relief. shape: cord, strip (overlapping), flat (narrow gaps);
        wire = (material, radius) laid into the grooves"""
        w = (t1 - t0) * self.L
        turns = max(1, int(round(turns or w / pitch)))
        f, r = {"cord": (np.linspace(0, 1, n + 1)[:-1], None), "strip": (np.array([0, .05, .14, .5, .93]), np.array([0, .9, 1, .75, .35])),
                "flat": (np.array([0, .06, .14, .5, .86, .94]), np.array([0, .8, 1, 1.08, 1, .8]))}[shape]
        r = np.sqrt(np.clip(1 - (2 * f - 1) ** 2, 0, 1)) if r is None else r
        k = len(f)
        m = turns * k + 1
        i = np.arange(m)
        s = i // k + f[i % k]                                   # turns done at every row
        ph = np.arange(seg) / seg
        t = t0 + (s[:, None] + ph[None] - ph[None].max() * (s[:, None] / turns)) * (t1 - t0) / turns
        P, N = self.surf(t, lean * ph[None] * 360, out + r[i % k][:, None] * h)
        if wire:
            g = np.arange(turns) * k
            wire = tube((P[g] + N[g] * wire[1] * .55).reshape(-1, 3), wire[1], 6, wire[0])
        a, j = np.meshgrid(np.arange(m - 1), np.arange(seg), indexing="ij")
        a, j = a.ravel(), j.ravel()
        last = j == seg - 1
        ok = ~last | (a + 1 + k < m)
        a, j, last = a[ok], j[ok], last[ok]
        a1, a2, j1 = np.where(last, a + k, a), np.where(last, a + 1 + k, a + 1), np.where(last, 0, j + 1)
        F = np.stack([a * seg + j, a1 * seg + j1, a2 * seg + j1, (a + 1) * seg + j], 1)
        F = F if lean > 0 else F[:, ::-1]
        per = np.pi * self.at(.5 * (t0 + t1))[2][:2].sum()
        U = np.stack([(s[a] + j / seg) * per, f[a % k] * w / turns], 1)                      # u along the cord
        V = np.stack([(s[a] + (j + 1) / seg) * per, f[a % k] * w / turns], 1)
        W = np.stack([(s[a] + (j + 1) / seg) * per, (f[a % k] + 1. / k) * w / turns], 1)
        X = np.stack([(s[a] + j / seg) * per, (f[a % k] + 1. / k) * w / turns], 1)
        uv = np.stack([U, V, W, X], 1)
        p = Part(P.reshape(-1, 3), F, uv=(uv if lean > 0 else uv[:, ::-1]).reshape(-1, 2), mat=mat)
        return p + wire if wire else p

    def coil(self, mat, t0, t1, pitch=1., r=.06, lean=1, start=0., seg=5, step=18, out=None, flat=None):
        """wire laid round it with gaps; flat = (half width, half thickness) gives a ribbon"""
        w = (t1 - t0) * self.L
        m = max(8, int(w / pitch * step))
        q = np.linspace(0, 1, m)
        P, N = self.surf(t0 + q * (t1 - t0), lean * (q * w / pitch * 360 + start), (r * .6 if out is None else out))
        o = ring(seg, r) if flat is None else ring(8, flat[0], ry=flat[1], k=3)
        return sweep(P, o if lean > 0 else o, mat, up=N, caps=True)

    def strap(self, mat, t0, t1, a=90., width=.8, h=.08, n=16, sink=.15):
        """strip lying along it at angle a: back straps, splints, tang edges"""
        t = np.linspace(t0, t1, n)
        _, _, W = self.at(t)
        half = np.degrees(width / 2 / np.maximum(np.where(abs(math.sin(math.radians(a))) > .7, W[:, 0], W[:, 1]), .1))
        half = np.minimum(half, 80)
        rows = [(-1, -sink), (-1, h * .7), (-.86, h), (0, h * 1.05), (.86, h), (1, h * .7), (1, -sink)]
        P = np.stack([self.surf(t, a + q * half, o)[0] for q, o in rows], 1)
        return grid(P, mat=mat, wrap=True, caps=True)

    def studs(self, mat, t, a, r=.2, h=.5, out=0.):
        """domed nails at places t, angles a (broadcast)"""
        t, a = np.broadcast_arrays(np.atleast_1d(np.asarray(t, float)), np.asarray(a, float))
        P, N = self.surf(t.ravel(), a.ravel(), out)
        return rivets(P, r, mat, N, h)


def lengthwise(p):
    """lets the grain of the material run along a swept or turned part"""
    p.uv = p.uv[:, ::-1].copy()
    return p


def turned(mat, prof, seg=28, e=.04, flat=(1, 1)):
    """turned round the X axis: prof = [(x, radius), ...] with x rising; flat squashes it in y and z"""
    p = crisp(prof, e)
    return lengthwise(lathe(np.maximum(p[:, ::-1], (0, -1e9)), seg, mat, "x").scale((1, flat[0], flat[1])))


def point(p, at, to):
    """turns a part made along +X so that it starts at 'at' and runs towards 'to' (a direction)"""
    a = np.asarray(at, float)
    d = np.asarray(to, float)
    return p.aim(a, a + d, (0, 0, 1) if abs(d[2]) < .9 * np.linalg.norm(d) else (1, 0, 0))


def torus(c, R, r, mat, n=(0, 1, 0), seg=24, side=8):
    """ring round the direction n"""
    f = frame(n, (0, 0, 1) if abs(np.asarray(n, float)[2]) < .9 else (1, 0, 0))
    t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    P = np.asarray(c, float) + (np.cos(t)[:, None] * f[:, 1] + np.sin(t)[:, None] * f[:, 2]) * R
    return tube(P, r, side, mat, closed=True, caps=False)


def bar(P, w, h, mat, up=None, k=2.4, seg=10, n=None, taper=None):
    """bent flat or round bar through points in space: w across, h thick (half sizes)"""
    P = curve(P, n or max(12, len(P) * 5))
    s = np.ones(len(P)) if taper is None else table(taper, np.linspace(0, 1, len(P)))
    return lengthwise(sweep(P, ring(seg, w, ry=h, k=k), mat, up=up, scale=np.repeat(s[:, None], 2, 1)))


def beads(P, r, mat, n=None, closed=True):
    """row of small beads along points"""
    P = path(P, n, closed) if n else np.asarray(P, float)
    b = ball(r, mat, 8)
    return join([b.move(p) for p in P])


# ---------------------------------------------------------------- blades
class Blade:
    """A blade with a true cross-section. Shoulder at x = 0, along +X, edge down.
    L length, w width and t thickness at the back or middle (numbers or tables along the length),
    bend: turn of the line in degrees over the length, + = tip up (sabre), or a table [(place, degrees)]; wave = (number, height),
    tip = (length, place of the point across the width 0 edge .5 middle 1 back, roundness 1 straight .. 2 round),
    sec: flat, wedge, lens, diamond, hollow, ridge; edges 1 or 2; bevel: width ground to the edge;
    fuller = [(place across, width, depth 0..1, from, to)]; spine = (height, thickness) of a T back; ricasso: blunt length;
    or give the outline: edge = [(x, z), ...], back = [(x, z), ...] from shoulder to tip (a point given twice = corner); waist: hollows both sides (axes)."""

    def __init__(self, L=80., w=3.2, t=.55, bend=0., wave=None, tip=(7, 1., 2.), sec="wedge", edges=1, bevel=.35, fuller=(), spine=None, ricasso=0., rows=44, edge=None, back=None,
                 ridge=.62, false_edge=0., waist=0.):
        self.waist = waist
        self.sec, self.edges, self.bevel, self.fuller, self.spine, self.ricasso, self.ridge, self.false_edge = sec, edges, bevel, fuller, spine, ricasso, ridge, false_edge
        if edge is not None:
            self.E, self.B = curve(edge, rows), curve(back, rows)
            m = (self.E + self.B) / 2
            self.sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))]
            self.L = self.sl[-1]
            s = self.sl / self.L
            C = m
        else:
            tl, at, rd = tip
            nt = 12
            k = np.sin(np.linspace(0, np.pi / 2, nt + 1)) if rd > 1.05 else np.linspace(0, 1, nt + 1)
            s = np.r_[np.linspace(0, 1 - tl / L, rows - nt), (1 - tl / L) + k[1:] * tl / L]
            d = np.linspace(0, 1, 500)
            a = np.radians(table(bend if not np.isscalar(bend) else [(0, 0), (1, bend)], d))
            x = np.r_[0, np.cumsum((np.cos(a[1:]) + np.cos(a[:-1])) / 2)] * L / 499
            z = np.r_[0, np.cumsum((np.sin(a[1:]) + np.sin(a[:-1])) / 2)] * L / 499
            C = np.stack([np.interp(s, d, x), np.interp(s, d, z)], 1)
            aa = np.interp(s, d, a)
            N = np.stack([-np.sin(aa), np.cos(aa)], 1)
            if wave:
                env = np.clip(s * 6, 0, 1) * np.clip((1 - s) * 2.2, 0, 1) ** .6
                C = C + N * (np.sin(s * wave[0] * np.pi) * wave[1] * env)[:, None]
                g = np.gradient(C, axis=0)
                g /= np.linalg.norm(g, axis=1, keepdims=True)
                N = .5 * N + .5 * np.stack([-g[:, 1], g[:, 0]], 1)
                N /= np.linalg.norm(N, axis=1, keepdims=True)
            W = table(w, s)
            u = np.clip((s - (1 - tl / L)) / (tl / L), 0, 1)
            g = 1 - np.maximum(1 - u ** rd, 0) ** (1 / rd)
            ce, cb = at * g, 1 - (1 - at) * g
            self.E, self.B = C + N * ((ce - .5) * W)[:, None], C + N * ((cb - .5) * W)[:, None]
            self.L, self.sl = L, s * L
        self.s = s
        self.n = len(s)
        self.w = np.maximum(np.linalg.norm(self.B - self.E, axis=1), .02)
        self.w0 = self.w.max()
        self.T = table(t, s) * np.clip(self.w / (.38 * np.interp(np.clip(s, 0, .8), s, self.w)), .12, 1) ** .7
        self.C = (self.E + self.B) / 2
        r = (self.B - self.E) / self.w[:, None]

        def slope(Q):                                           # how squarely the rows meet a border
            g = np.gradient(Q, axis=0)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            return np.clip(np.abs(g[:, 0] * r[:, 1] - g[:, 1] * r[:, 0]), .22, 1)
        self.ce, self.cb = slope(self.E), slope(self.B)

    def _half(self, c, creases=False):
        """half thickness at c (rows, columns) across the width"""
        w, T = self.w[:, None], self.T[:, None]
        k = np.clip(self.w[:, None] / self.w0, 0, 1)
        d, db = c * w * self.ce[:, None], (1 - c) * w * self.cb[:, None]
        S = self.sec
        m = np.abs(2 * c - 1)
        H = {"flat": lambda: T / 2 * np.ones_like(c), "wedge": lambda: T / 2 * (.62 + .38 * np.clip(c / .85, 0, 1)), "lens": lambda: T / 2 * (1 - .72 * m ** 2),
             "diamond": lambda: T / 2 * (1 - .75 * m), "hollow": lambda: T / 2 * (.30 + .70 * (1 - m) ** 1.9),
             "ridge": lambda: T / 2 * np.where(c < self.ridge, .10 + .90 * c / self.ridge, 1 - .22 * (c - self.ridge) / (1 - self.ridge))}[S]()
        for cen, fw, dep, s0, s1 in self.fuller:
            f = np.clip((self.s[:, None] - s0) / .02, 0, 1) * np.clip((s1 - self.s[:, None]) / .06, 0, 1)
            hw = fw / 2 / w * np.maximum(np.sqrt(f), .3)
            q = np.clip(1 - ((c - cen) / hw) ** 2, 0, None)
            H = H - T / 2 * dep * np.sqrt(q) * f
        if self.spine:
            q = np.clip(db / self.spine[0], 0, 1)
            H = np.maximum(H, self.spine[1] / 2 * np.clip(1.3 - q ** 3, 0, 1) * np.clip(k * 2, 0, 1) * (q < 1))
        b = max(self.bevel, .05)
        e = np.clip(d / b, 0, 1)
        if self.edges == 2:
            e = np.minimum(e, np.clip(db / b, 0, 1))
        elif self.false_edge:
            e = np.minimum(e, np.maximum(np.clip(db / b, 0, 1), np.clip((self.false_edge - self.s[:, None]) / .02, 0, 1)))
        if self.ricasso:
            e = np.maximum(e, np.clip((self.ricasso - self.sl[:, None]) / .8, 0, 1))
        return np.maximum(H * e, .012)

    def columns(self):
        w = self.w[:, None]
        one = np.ones((self.n, 1))
        g = np.minimum(.045 / w, .04)
        L = [0 * one, g]

        def crease(c):
            L.extend([c - g, c, c + g])
        b = max(self.bevel, .05)
        lim = .46 if self.edges == 2 else .8
        crease(np.minimum(b / (w * self.ce[:, None]), lim))
        two = self.edges == 2 or self.false_edge
        if two:
            crease(1 - np.minimum(b / (w * self.cb[:, None]), .46 if self.edges == 2 else .3))
        if self.spine:
            crease(np.maximum(1 - self.spine[0] / (w * self.cb[:, None]), .5))
        for cen, fw, dep, s0, s1 in self.fuller:
            f = np.clip((self.s[:, None] - s0) / .02, 0, 1) * np.clip((s1 - self.s[:, None]) / .06, 0, 1)
            hw = fw / 2 / w * np.maximum(np.sqrt(f), .3)
            crease(np.clip(cen - hw, .08, .92))
            crease(np.clip(cen + hw, .08, .92))
            L.extend([np.clip(cen + hw * q, .08, .92) * one for q in (-.72, -.3, .3, .72)])
        if self.sec == "ridge":
            crease(self.ridge * one)
        if self.sec == "diamond":
            crease(.5 * one)
        if self.sec in ("lens", "hollow"):
            L.extend([q * one for q in (.14, .26, .38, .5, .62, .74, .86)])
        elif not self.fuller:
            L.extend([q * one for q in (.4, .7)])
        L.extend([1 - g, one])
        c = np.sort(np.clip(np.concatenate([q * one for q in L], 1), 0, 1), 1)
        return c

    def part(self, mat=None):
        c = self.columns()
        h = self._half(c)
        E, B = self.E[:, None], self.B[:, None]
        Q = E + (B - E) * c[..., None]
        if self.waist:
            d = self.E[-1] - self.E[0]
            Q = Q - (d / np.linalg.norm(d)) * (np.linspace(-1, 1, self.n)[:, None] * np.sin(np.pi * c ** .75) * self.waist)[..., None]
        one = lambda y: np.stack([Q[..., 0], y, Q[..., 1]], -1)
        P = np.concatenate([one(h), one(-h)[:, ::-1]], 1)
        d = c * self.w[:, None] * self.ce[:, None]
        if self.edges == 2:
            d = np.minimum(d, (1 - c) * self.w[:, None] * self.cb[:, None])
        elif self.false_edge:
            d = np.where(self.s[:, None] > self.false_edge, np.minimum(d, (1 - c) * self.w[:, None] * self.cb[:, None]), d)
        if self.ricasso:
            d = np.where(self.sl[:, None] < self.ricasso, 9, d)
        dd, cc = np.concatenate([d, d[:, ::-1]], 1), np.concatenate([c, c[:, ::-1]], 1)
        v = np.concatenate([c, -c[:, ::-1], c[:, :1]], 1) * self.w[:, None]
        uv = np.stack([np.repeat(self.sl[:, None], v.shape[1], 1), v], -1)
        p = grid(P, wrap=True, caps=True, uv=uv, mat=mat or steel())
        bl = np.stack([np.repeat(self.s[:, None], P.shape[1], 1), cc, dd], -1).reshape(-1, 3)
        k = P.shape[1]
        p.at["bl"] = np.concatenate([bl, bl[:k], bl[-k:]])
        return p

    def rows(self, gap=.35, thick=.35, t0=0., t1=1., over=.8, k=2.3, n=14):
        """rows for a Stem that fits round the blade: sheaths and mounts"""
        s = np.linspace(t0, t1, n)
        f = lambda A: np.stack([np.interp(s, self.s, A[:, j]) for j in range(2)], 1)
        E, B = f(self.E), f(self.B)
        g = np.gradient(f(self.C), axis=0)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        N = np.stack([-g[:, 1], g[:, 0]], 1)
        e, b = ((E - f(self.C)) * N).sum(1), ((B - f(self.C)) * N).sum(1)
        C = f(self.C) + N * ((e + b) / 2)[:, None]
        T, h = np.interp(s, self.s, self.T), (b - e) / 2
        if t1 >= 1:                                             # a sheath keeps its width at the point instead of following the tip
            wide = np.maximum.accumulate(h[::-1])[::-1]
            slim = np.nonzero(h < .74 * np.interp(np.maximum(s - .16, 0), s, wide))[0]
            slim = slim[slim > n // 2]
            if len(slim):
                i = slim[0] - 1
                u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[i:], axis=0), axis=1))]
                d = g[i] / np.linalg.norm(g[i])
                turn = (g[i] - g[max(i - 2, 0)]) / max(np.linalg.norm(C[i] - C[max(i - 2, 0)]), 1e-6) * .6
                C[i:] = C[i] + d * u[:, None] + turn * (u[:, None] ** 2) / 2
                h[i:] = np.maximum(h[i:], h[i] * (1 - .42 * (u / u[-1]) ** 1.6))
                g[i:] = d + turn * u[:, None]
                g /= np.linalg.norm(g, axis=1, keepdims=True)
        R = [(C[i, 0], C[i, 1], T[i] / 2 + thick, max(h[i] + gap, .1), k) for i in range(n)]
        if over and t1 >= 1:
            R.append((C[-1, 0] + g[-1, 0] * over, C[-1, 1] + g[-1, 1] * over, R[-1][2] * .85, R[-1][3] * .82, k))
        return R


# ---------------------------------------------------------------- small metalwork
FIN = dict(ball=[(-.1, .42), (.12, .42)] + [(1.05 - math.cos(q), math.sin(q)) for q in np.linspace(.45, math.pi, 10)],
           bud=[(0, .5), (.12, .62), (.28, .5), (.5, .85), (.9, 1.), (1.4, .82), (1.9, .42), (2.25, .2), (2.4, 0)],
           acorn=[(0, .45), (.2, .45), (.3, 1), (.75, 1.05), (.85, .85), (1.3, .8), (1.7, .5), (1.95, .15), (2., 0)],
           spike=[(0, 1), (.3, 1), (.5, .7), (1, .8), (3, .4), (5, 0)], disc=[(0, .4), (.1, .4), (.2, 1), (.5, 1), (.62, .5), (.7, 0)],
           dome=[(0, 1), (.3, .95), (.6, .75), (.85, .4), (.95, 0)], button=[(0, .6), (.1, 1), (.3, 1), (.5, .7), (.6, 0)],
           urn=[(0, .5), (.2, .7), (.35, .5), (.6, .95), (1.2, 1.05), (1.9, .85), (2.3, .45), (2.5, .5), (2.7, .3), (2.8, 0)],
           onion=[(0, .45), (.15, .75), (.3, .75), (.42, .45), (.7, .95), (1.1, 1.05), (1.6, .8), (2., .35), (2.5, .14), (2.9, 0)])
MOUNT = dict(plain=[(0, .10), (1, .10)], lip=[(0, .24), (.10, .24), (.13, .12), (.87, .12), (.90, .22), (1, .22)], round=[(0, .02), (.2, .16), (.5, .22), (.8, .16), (1, .02)],
             beads=[(0, .05), (.06, .22), (.14, .05), (.2, .1), (.32, .26), (.44, .1), (.5, .1), (.56, .1), (.68, .26), (.8, .1), (.86, .05), (.94, .22), (1, .05)],
             taper=[(0, .30), (.06, .30), (.09, .14), (.93, .09), (.95, .17), (1, .17)], ribs=[q for k in range(6) for q in ((k / 6, .04), (k / 6 + .04, .16), (k / 6 + .12, .16))] + [(1, .04)])


def pierce(p, tool, mat=None):
    """cuts openings; their walls get vertices of their own (cut() alone leaves dark smears round them)"""
    q = p.cut(tool.mat("iron rough=.52"))
    wall = np.isin(q.mi, [i for i, m in enumerate(q.mats) if m == "iron rough=.52"])
    l = np.repeat(wall, np.diff(q.fs))
    u, inv = np.unique(q.lv[l], return_inverse=True)
    q.lv = q.lv.copy()
    q.lv[l] = len(q.v) + inv.ravel()
    q.v = np.concatenate([q.v, q.v[u]])
    q.at = {k: np.concatenate([a, a[u]]) for k, a in q.at.items()}
    q.sm = np.where(wall, False, q.sm)
    return q


def finial(kind, r, mat, at=(0, 0, 0), to=(1, 0, 0), seg=16):
    """small turned end: ball bud acorn spike disc dome button urn onion"""
    return point(turned(mat, [(x * r, q * r) for x, q in FIN[kind]], seg), at, to)


def flat_bar(P, w, t, mat, n=None, taper=None, k=2.6, up=(0, 1, 0), seg=12):
    """strip bent in the XZ plane: w half width across y, t half thickness (knuckle bows)"""
    P = [(p[0], 0, p[1]) if len(p) == 2 else p for p in P]
    return bar(P, t, w, mat, up=up, k=k, n=n or 6 * len(P), taper=taper, seg=seg)


def tongue(a, b, h, th, mat, blunt=False):
    """pointed plate along x from -a to b, h half height, th thick (langets: one plate through the blade shows on both sides)"""
    up = curve([(-a, 0), (-a * .62, h * .42), (-a * .2, h), (b * .25, h), (b * .7, h * (.8 if blunt else .5)), (b, h * (.45 if blunt else 0))], 21)
    lo = up[::-1] * (1, -1)
    o = np.concatenate([up, lo[0 if blunt else 1:-1]])
    return plate(o, th, mat, bevel=min(.09, th * .2))


def cross(x, lo, hi, mat, w=.5, t=.42, ends="ball", r=.7, lang=None, th=1., bow=0., s=0., mid=1.25, tip=.72, k=2.6, blunt=False):
    """guard bar at x from z = -lo to +hi; w half width across y, t half thickness along x; ends: a finial or None; bow: ends bent to the blade;
    lang = (length over the grip, over the blade, half height) of the tongues, th their thickness"""
    z = np.linspace(-lo, hi, 21)
    u = np.where(z < 0, z / max(lo, .01), z / max(hi, .01))
    P = np.stack([x + bow * u * u, s * u, z], 1)
    c = lo / (lo + hi)
    out = [bar(P, w, t, mat, (1, 0, 0), k, 12, 25, [(0, tip), (c * .7, .9 * .5 + tip * .5), (c, mid), (c + (1 - c) * .3, .9 * .5 + tip * .5), (1, tip)])]
    if ends:
        out += [finial(ends, r, mat, P[0], P[0] - P[1]), finial(ends, r, mat, P[-1], P[-1] - P[-2])]
    if lang:
        out.append(tongue(lang[0], lang[1], lang[2], th, mat, blunt).move(x))
    return join(out)


class Cage:
    """Egg-shaped surface round the hand for basket hilts, shells and swept bars: place 0 at the guard (x0) .. 1 at the pommel (x1);
    angle 0 = over the fingers, 90 = left, 180 = back of the hand, -90 = right. prof: size along it, z: height of its middle (number or table)"""

    def __init__(self, x0, x1, ry=5., rz=6., prof=((0, .72), (.3, 1), (.7, .86), (1, .2)), z=0.):
        self.a = (x0, x1, ry, rz, prof, z)

    def p(self, u, a, out=0.):
        x0, x1, ry, rz, prof, z = self.a
        u, a = np.broadcast_arrays(np.asarray(u, float), np.radians(np.asarray(a, float)))
        r, z = table(list(prof), u), table(z if np.isscalar(z) else list(z), u)
        return np.stack([x0 + (x1 - x0) * u, (ry * r + out) * np.sin(a), z - (rz * r + out) * np.cos(a)], -1)

    def bars(self, lines, w=.42, t=.17, mat="brass", taper=None, k=2.6, n=26, seg=10):
        """each line: [(place, angle), ...]"""
        out = []
        for l in lines:
            q = curve(np.asarray(l, float) * (1, 1 / 60), n) * (1, 60)
            P = self.p(q[:, 0], q[:, 1])
            c = np.radians(q[:, 1])
            N = np.stack([0 * c, np.sin(c), -np.cos(c)], 1)
            s = np.ones(n) if taper is None else table(taper, np.linspace(0, 1, n))
            out.append(sweep(P, ring(seg, w, ry=t, k=k), mat, up=N, scale=np.repeat(s[:, None], 2, 1)))
        return join(out)

    def sheet(self, u0, u1, lo, hi, mat, t=.14, n=14, m=16, rim=0.):
        """a piece of plate: from place u0 to u1, between the angles lo and hi (numbers or tables over the piece)"""
        s = np.linspace(0, 1, n)
        a0, a1 = table(lo, s), table(hi, s)
        q = np.linspace(0, 1, m)
        P = self.p((u0 + (u1 - u0) * s)[:, None], a0[:, None] + (a1 - a0)[:, None] * q[None])
        p = grid(P, mat=mat, flip=True).solid(t, 0)
        if rim:
            e = np.concatenate([P[0], P[1:, -1], P[-1, ::-1][1:], P[1:-1, 0][::-1]])
            p = p + tube(e, rim, 6, mat, closed=True, caps=False)
        return p


def scales(rows, mat="horn #1d1a18", tang="steel", strip=.42, pins=(.25, .5, .75), pin=("brass", .22), bolster=None, cap=None, ends=(.5, .1), seg=24, n=26, proud=.03):
    """grip of two slabs riveted on a flat tang. rows as for Stem, from the pommel (-X) to the blade; strip: width of the tang seen at back and belly;
    bolster = (length, height, material) at the blade, cap = the same at the end. Gives (parts, stem)"""
    g = Stem(rows)
    out = [g.skin(mat, 0, 1, n, seg, 0, ends)]
    if strip:
        out += [g.strap(tang, 0.004, .996, a, strip, proud, 20) for a in (90, -90)]
    if pins:
        a = np.array([0, 180.])
        t = np.asarray(pins, float)
        out.append(g.studs(pin[0], np.repeat(t, 2), np.tile(a, len(t)), pin[1], .28, -.01))
    if bolster:
        l, h, m = bolster[:3]
        out.append(g.collar(m, g.cm(-l), 1, [(a, b * h / .12) for a, b in MOUNT[bolster[3] if len(bolster) > 3 else "plain"]]))
    if cap:
        l, h, m = cap[:3]
        out.append(g.skin(m, -h / g.L, g.cm(l), 8, seg, h, (min(.6, ends[0]), .05)))
    return out, g


def ringlet(at, mat, r=.9, t=.14, n=(0, 1, 0), stud=.28):
    """hanging ring on a small eye at a point"""
    a = np.asarray(at, float)
    return join([torus(a + (0, 0, stud * .6), stud, t * .8, mat, (1, 0, 0), 12, 6), torus(a + (0, 0, stud * .9 + r * .92), r, t, mat, n, 22, 7)])


def stitch(P, N, mat="linen #b9a888", pitch=.45, r=.05):
    """row of stitches along points on a surface with normals N"""
    P, N = np.asarray(P, float), np.asarray(N, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    m = max(2, int(s[-1] / pitch))
    f = lambda A, q: np.stack([np.interp(q, s, A[:, j]) for j in range(3)], -1)
    c = (np.arange(m) + .5) * s[-1] / m
    out = []
    for a, b, o in zip(f(P, c - pitch * .33), f(P, c + pitch * .33), f(N, c)):
        out.append(tube([a - o * r * .4, (a + b) / 2 + o * r * .7, b - o * r * .4], [r * .6, r, r * .6], 5, mat))
    return join(out)


def chain(P, r=.35, wire=.09, mat="iron", kind="round"):
    """links along points; r inner size of a link"""
    P = np.asarray(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    lk = r * (2.4 if kind == "round" else 3.2)
    m = max(1, int(round(s[-1] / lk)))
    c = (np.arange(m) + .5) * s[-1] / m
    f = lambda q: np.stack([np.interp(np.clip(q, 0, s[-1]), s, P[:, j]) for j in range(3)], -1)
    h = lk / 2 + wire * .6
    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    o = np.stack([np.clip(np.cos(a) * h * 1.25, -h, h), np.sin(a) * r * .8, 0 * a], 1)
    link = tube(o, wire, 6, mat, closed=True, caps=False)
    out = []
    for i, (p, q, e) in enumerate(zip(f(c), f(c - lk / 2), f(c + lk / 2))):
        d = (e - q) / max(np.linalg.norm(e - q), 1e-9)
        out.append(link.rot("x", 45 + 90 * (i % 2)).aim(p, p + d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)))
    return join(out)


def strands(roots, dirs, length, r=.05, droop=.6, mat="hair #1c1815", n=6, spread=.18, wave=.15, seed=0, down=(0, 0, -1), clump=0.):
    """hair or threads: from each root in a direction, falling towards 'down'. length number or (lo, hi)"""
    g = np.random.default_rng(seed)
    R, D = np.asarray(roots, float), np.asarray(dirs, float)
    m, t = len(R), np.linspace(0, 1, n)
    l = g.uniform(*length, m) if np.ndim(length) else np.full(m, float(length)) * g.uniform(.85, 1.05, m)
    rnd = lambda sd, *n: np.clip(g.normal(0, sd, n), -1.8 * sd, 1.8 * sd)
    D = D / np.linalg.norm(D, axis=1, keepdims=True) + rnd(spread, m, 3)
    dn = np.asarray(down, float)
    w = droop * t ** .8
    T = D[:, None] * (1 - w)[None, :, None] + dn * w[None, :, None] + np.cumsum(rnd(wave, m, n, 3), 1) * .4
    T /= np.linalg.norm(T, axis=2, keepdims=True)
    P = np.concatenate([np.zeros((m, 1, 3)), np.cumsum((T[:, 1:] + T[:, :-1]) / 2, 1)], 1) * (l[:, None, None] / (n - 1)) + R[:, None]
    if clump:
        c = P.mean(0)[None]
        P = P + (c - P) * (clump * t ** 1.5)[None, :, None]
    S = np.cross(T, g.normal(size=(m, 1, 3)))
    S /= np.maximum(np.linalg.norm(S, axis=2, keepdims=True), 1e-9)
    N = np.cross(T, S)
    k = r * (1 - .75 * t ** 2)[None, :, None]
    a = np.array([0, 2.094, 4.189])
    V = P[:, :, None] + (S[:, :, None] * np.cos(a)[:, None] + N[:, :, None] * np.sin(a)[:, None]) * k[..., None]     # m, n, 3, 3
    i, j, q = np.meshgrid(np.arange(m), np.arange(n - 1), np.arange(3), indexing="ij")
    b = (i * n + j) * 3
    F = np.stack([b + q, b + (q + 1) % 3, b + 3 + (q + 1) % 3, b + 3 + q], -1).reshape(-1, 4)
    u = np.stack([np.stack([l[i] * (j + dj) / (n - 1), (i * 3 + q + dq) * .05], -1) for dj, dq in ((0, 0), (0, 1), (1, 1), (1, 0))], -2).reshape(-1, 2)
    return Part(V.reshape(-1, 3), F, uv=u, mat=mat)


def tassel(at=(0, 0, 0), l=9., r=.9, mat="silk #8f1d1d", knot=None, cord=0., n=70, down=(0, 0, -1), head="ball", seed=1):
    """knot with hanging threads; cord: length of the cord above it"""
    a, d = np.asarray(at, float), np.asarray(down, float)
    d = d / np.linalg.norm(d)
    out, k = [], knot or mat
    if cord:
        out.append(rope([a, a + d * cord], .16, 3, mat=k))
        a = a + d * cord
    h = turned(k, [(0, .25 * r), (.1 * r, .55 * r), (.5 * r, .85 * r), (1. * r, .7 * r), (1.15 * r, .5 * r), (1.3 * r, .62 * r), (1.5 * r, .62 * r), (1.6 * r, .5 * r)], 14)
    out.append(point(h, a, d))
    q = np.random.default_rng(seed)
    f = frame(d, (1, 0, 0) if abs(d[0]) < .9 else (0, 1, 0))
    w, rr = q.uniform(0, 2 * np.pi, n), np.sqrt(q.uniform(0, 1, n)) * r * .5
    o = np.outer(np.cos(w) * rr, f[:, 1]) + np.outer(np.sin(w) * rr, f[:, 2])
    out.append(strands(a + d * r * 1.45 + o, d + o / r * .55, (l * .85, l), .055, .5, mat, 6, .05, .05, seed, d))
    return join(out)


def beast(kind="lion", size=4., mat="brass", h=None):
    """head of an animal for pommels and staffs, looking to +X, top +Z, neck at the origin. size = length in cm. lion horse eagle ram dragon tiger parrot"""
    S = Sculpt(sym=True)
    if kind in ("lion", "tiger", "dragon"):
        S.ell((.42, 0, .05), (.30, .27, .30), .1).cap((.5, 0, 0), (.86, 0, -.04), .17, .13, .08).cap((.5, 0, -.13), (.80, 0, -.19), .11, .09, .03)
        S.cap((0, 0, -.05), (.35, 0, 0), .32, .30, .1).cap((.62, 0, .10), (.90, 0, .08), .07, .08, .05)                      # neck, nose
        S.ball((.55, .14, .15), .07, .03).cap((.45, .12, .26), (.68, .13, .20), .045, .035, .03).cap((.28, .20, .26), (.20, .27, .40), .08, .05, .04)
        S.cut("ball", (.60, .15, .145), .035, k=.02).cut("cap", (.60, .0, -.10), (.98, .10, -.12), .025, k=.02).ball((.90, .05, .06), .035, .02)
        for a in np.linspace(-60, 200, 9) if kind == "lion" else ():
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            S.cap((.30, abs(c) * .24, s * .24), (.10, abs(c) * .42, s * .42 - .05), .09, .05, .05)
        if kind == "dragon":
            S.cap((.25, .12, .30), (-.25, .22, .58), .05, .02, .03).cap((.90, .06, .05), (1.05, .20, .22), .03, .012, .02).cap((.55, .1, -.25), (.35, .15, -.45), .05, .01, .04)
    elif kind == "horse":
        S.cap((0, 0, -.15), (.30, 0, .16), .26, .20, .12).cap((.30, 0, .18), (.86, 0, -.22), .19, .12, .1).ball((.88, 0, -.24), .125, .06).cap((.35, 0, .02), (.62, 0, -.14), .16, .1, .08)
        S.cap((.27, .08, .33), (.24, .12, .52), .05, .025, .03).ball((.45, .135, .17), .045, .03).cut("ball", (.95, .07, -.22), .03, k=.02).cut("cap", (.80, 0, -.33), (1.02, .09, -.30), .02, k=.02)
        S.cap((.28, 0, .40), (-.12, 0, .18), .08, .10, .05).cap((.36, 0, .36), (.50, 0, .22), .05, .03, .04)
    elif kind in ("eagle", "parrot"):
        S.cap((0, 0, -.05), (.32, 0, .05), .27, .26, .1).ell((.44, 0, .08), (.30, .23, .25), .08)
        S.line([(.60, 0, .10), (.86, 0, .10), (1.0, 0, -.04), (.98, 0, -.20)], [.15, .12, .08, .025], .05).cap((.60, 0, -.04), (.82, 0, -.09), .09, .05, .04)
        S.cap((.48, .16, .22), (.72, .12, .17), .05, .03, .03).ball((.56, .185, .12), .05, .02).cut("cap", (.70, 0, -.02), (.95, .10, -.03), .012, k=.015)
    elif kind == "ram":
        S.cap((0, 0, -.05), (.30, 0, .10), .26, .24, .1).cap((.32, 0, .10), (.85, 0, -.14), .20, .13, .1).ball((.48, .16, .12), .05, .02)
        t = np.linspace(0, 1, 20)
        S.line(np.stack([.25 - .26 * np.sin(t * 5.6) * (1 - .35 * t), .20 + .16 * t, .10 + .30 * np.cos(t * 5.6) * (1 - .35 * t)], 1), .115 * (1 - .75 * t) + .01, .03)
    p = S.mesh(h or .035, mat=mat)
    return p.scale(size)


def carrier(at, mat, r=.9, side=(0, 0, 1)):
    return ringlet((0, 0, 0), mat, r).xf(frame(side, (1, 0, 0))[:, [1, 2, 0]]).move(*at)


# ---------------------------------------------------------------- hilts. Each gives (parts, x of the blade's shoulder); metal and grip are materials
STEEL_M, BRASS, SILVER, GOLD, IRON = fine("steel", .36), fine("brass", .30), fine("silver", .30), fine("gold", .26, .2), fine("iron", .5, .5)
OBSIDIAN = "plain #0b0d10 rough=.13 coat=.6"
KOFT, KOFT_S, EMBOSS = ornate("gold", "#1b1c20", size=2.6), ornate("silver", "#191a1c", size=2.4), ornate("silver", size=2.6)
HORN, BONE, IVORY = "horn #1e1a17", "bone #cdbb93", "ivory #e2d6ba"


def tulwar(metal=KOFT_S, knuckle=True, disc=3.1, spike=0.):
    """Indian all-metal hilt: swelling grip, dished disc, langets, S-shaped knuckle guard"""
    m, d = metal, disc
    g = Stem([(-4.6, 0, .80, 1.0), (-3.4, 0, .62, .84), (-1.9, 0, .80, 1.12, 1.8), (0, 0, 1.02, 1.42, 1.7), (1.9, 0, .80, 1.12, 1.8), (3.3, 0, .66, .95), (4.7, 0, .80, 1.25)])
    out = [g.skin(m, 0, 1, 40, 24)] + [g.collar(m, t, t + .05, MOUNT["round"]) for t in (.135, .80)]
    out.append(cross(4.7, 4.2, 4.2, m, .52, .46, "bud", .72, (2.7, 3.7, .85), 1.5, mid=1.5))
    out.append(turned(m, [(0, .85), (.10, 1.5), (.34, d * .62), (.62, d - .12), (.70, d), (.92, d), (.98, d - .2), (.80, d * .62), (.66, 1.45), (1.02, 1.32), (1.45, .85), (1.62, .42)], 36).rot("z", 180).move(-4.5))
    out.append(finial("spike" if spike else "onion", spike / 5 if spike else .5, m, (-5.9, 0, 0), (-1, 0, -.12 if spike else 0)))
    a = np.linspace(0, 2 * np.pi, 31)[:-1]
    out.append(beads(np.stack([0 * a - 5.42, np.cos(a) * (d - .22), np.sin(a) * (d - .22)], 1), .15, m))
    if knuckle:
        P = [(4.5, -1.9), (3.5, -3.7), (1.6, -4.9), (-.9, -5.0), (-3.0, -4.4), (-4.2, -4.2), (-5.1, -4.7), (-5.1, -5.5), (-4.5, -5.7)]
        out += [flat_bar(P, .42, .17, m, 50, [(0, 1.3), (.2, .85), (.5, 1.05), (.9, .75), (1, .6)]), finial("ball", .3, m, (-4.55, 0, -5.7), (1, 0, -.1))]
    return out, 4.9


HAFT = dict(                                                     # lines of slab grips, from the pommel to the blade
    shamshir=[(-6.7, -3.9, .92, 1.12), (-6.55, -2.6, .90, 1.2), (-5.6, -.9, .87, 1.25), (-3.4, -.05, .85, 1.22), (0, .1, .9, 1.22), (3.0, 0, .86, 1.15), (4.6, 0, .84, 1.2)],
    pala=[(-6.1, -3.5, 1.15, 1.3), (-6.1, -2.1, 1.28, 1.7), (-5.0, -.4, 1.1, 1.5), (-3, .1, .92, 1.2), (0, .1, .95, 1.2), (3, 0, .9, 1.15), (4.6, 0, .86, 1.2)],
    khyber=[(-6.5, -2.1, .70, .62), (-6.35, -1.0, .95, 1.2), (-5.2, -.1, .98, 1.45), (-3, .35, .88, 1.15), (0, .25, .92, 1.15), (3, .35, .9, 1.35), (4.8, .4, .8, 1.6)],
    nimcha=[(-5.2, -2.7, .60, .50), (-6.1, -2.0, .85, .95), (-6.0, -.8, 1.0, 1.35), (-4.4, .1, .95, 1.35), (-1.5, .1, .92, 1.15), (2, 0, .92, 1.15), (4.6, 0, .95, 1.3)],
    yatagan=[(-5.4, .1, .82, 1.1), (-3, .1, .80, 1.15), (0, 0, .85, 1.22), (3.2, 0, .85, 1.3), (4.7, 0, .72, 1.45)],
    shashka=[(-7.3, -2.2, .85, 1.0), (-6.7, -1.2, 1.05, 1.75), (-4.8, 0, .95, 1.35), (-1, .25, .95, 1.2), (2.5, 0, .95, 1.2), (5, 0, .92, 1.5)],
    knife=[(-5.2, -.35, .9, 1.35), (-4.2, -.15, .95, 1.4), (-1.5, .1, .95, 1.25), (1.8, 0, .9, 1.2), (4.2, 0, .85, 1.45)],
    straight=[(-5.4, 0, .85, 1.35), (-4.4, 0, .85, 1.3), (0, 0, .92, 1.25), (4.4, 0, .85, 1.35)],
    machete=[(-6.3, -1.5, .95, 1.35), (-5.4, -.5, 1.05, 1.75), (-3.2, .1, 1.0, 1.35), (0, .2, 1.05, 1.45), (3, 0, 1.0, 1.35), (5.0, 0, .85, 1.7)],
    kukri=[(-5.8, -.3, 1.35, 1.75), (-5.0, -.2, 1.3, 1.65), (-2.6, .1, 1.0, 1.25), (0, .1, 1.15, 1.45), (2.6, 0, .95, 1.2), (4.6, 0, 1.0, 1.4)],
    pesh=[(-5.6, .2, .95, 1.55), (-4.4, .15, .85, 1.35), (0, .05, .85, 1.25), (4.4, 0, .85, 1.4)])


def slab(line="knife", grip=HORN, metal=SILVER, tang=STEEL_M, pins=(.3, .55, .8), pin=None, guard=None, bolster=None, cap=None, ends=(.55, .1), strip=.42, bow=None, x=4.6, **kw):
    """two slabs on a flat tang (sabres of the East, knives, machetes): line = name in HAFT or rows; guard = arguments of cross() without x and material,
    bolster and cap = (length, height[, kind of MOUNT]), bow = points of a knuckle bow"""
    m = metal
    out, g = scales(HAFT[line] if isinstance(line, str) else line, grip, tang, strip, pins, pin or (m, .2), bolster and (bolster[0], bolster[1], m, *bolster[2:]), cap and (cap[0], cap[1], m), ends, **kw)
    if guard:
        out.append(cross(x, mat=m, **guard))
    if bow:
        out.append(flat_bar(bow, .38, .15, m, 40, [(0, 1.1), (.3, .9), (.8, .9), (1, .7)]))
    return out, x


def shamshir(grip=HORN, metal=STEEL_M, tang=STEEL_M):
    """Persian: slim grip turned down at the end, metal cap, long straight cross"""
    return slab("shamshir", grip, metal, tang, (.45, .68, .86), None, dict(lo=6.3, hi=6.3, w=.40, t=.36, ends="acorn", r=.55, lang=(3.3, 4.6, .72), th=1.95, mid=1.6), cap=(1.7, .09))


def pala(grip=HORN, metal=SILVER, tang=SILVER, lo=5.8, hi=5.8):
    """Ottoman: round pistol grip, cross with acorn ends, lanyard hole"""
    p, x = slab("pala", grip, metal, tang, (.5, .84), None, dict(lo=lo, hi=hi, w=.45, t=.42, ends="acorn", r=.62, lang=(3.0, 4.0, .85), th=2.1, mid=1.5), ends=(1.05, .1))
    for y in (-1, 1):
        p += [torus((-5.75, y * 1.22, -2.0), .42, .13, metal, (0, 1, 0), 18, 8), ball(.38, "plain #0a0908", 12, (1, .25, 1)).move(-5.75, y * 1.17, -2.0)]
    return p, x


def yatagan(grip=IVORY, metal=EMBOSS, ear=1.):
    """no guard, big splayed ears, embossed bolster with tongues on the blade"""
    p, x = slab("yatagan", grip, metal, metal, (.22, .45, .68), None, None, (2.6, .10, "lip"), ends=(.2, .1), strip=.7, x=4.6)
    S = Sculpt(sym=True)
    S.cap((-4.4, 0, .1), (-5.5, .35, .1), .82, .8, .3, flat=((0, 0, 1), 1.35)).ell((-7.1, 1.30 * ear, -.1), (2.1 * ear, .52, 2.5 * ear), .5, rot("z", 26))
    S.cut("ell", (-8.0, 0, 0), (2.0, .55, 3.2), k=.3)
    p.append(S.mesh(.14, mat=grip))
    for y in (-1, 1):
        p += rivets([(-6.6, y * 1.55, 0)], .45, metal, [(-.35, y, 0)], .5),
    return p + [tongue(.6, 3.2, 1.0, 1.0, metal).move(4.5), tongue(.4, 2.2, .6, 1.02, metal).move(4.5, 0, 1.0), tongue(.4, 2.2, .6, 1.02, metal).move(4.5, 0, -1.0)], x


def khyber(grip=HORN, metal=ornate("brass", size=2.0)):
    """long knife of the Khyber: beaked pommel, engraved bolster, brass tang bands"""
    p, x = slab("khyber", grip, metal, BRASS, (.30, .52, .74), (BRASS, .2), None, (1.9, .13, "beads"), ends=(.45, .1), strip=.55, x=4.6)
    return p, x


def nimcha(grip="horn #2a211a", metal=BRASS, cap=EMBOSS):
    """Arab sabre hilt: hooked pommel, brass knuckle bow, quillons bent to the blade"""
    p, x = slab("nimcha", grip, metal, "bone #b7a37c", (.55, .78), (SILVER, .2), dict(lo=3.6, hi=4.6, w=.42, t=.36, ends="ball", r=.55, bow=1.7, lang=(1.8, 3.2, .8), th=2.1, mid=1.5), ends=(.4, .1), strip=.5,
                bow=[(4.5, -1.2), (4.1, -3.4), (2.5, -4.6), (-.5, -4.8), (-3.4, -4.3), (-5.0, -3.3), (-5.35, -2.4)])
    g = Stem(HAFT["nimcha"])
    return p + [g.skin(cap, -.012, .40, 14, 24, .07, (.4, .05)), g.collar(cap, .39, .43, MOUNT["round"])], x


def shashka(grip=HORN, metal=ornate("silver", "#141414", size=2.0)):
    """Caucasian and Cossack: no guard, cleft pommel"""
    p, x = slab("shashka", grip, metal, metal, (.42, .72), None, None, (1.3, .10, "lip"), ends=(.5, .1), strip=.5, x=4.9)
    notch = plate([(-10, -2.6), (-10, .8), (-6.4, -.9)], .55, grip, bevel=.1).rot("x", 90, (0, 0, -.9)).move(0, 0, -.2)
    p[0] = p[0].cut(notch)
    return p, x


def kattara(grip="leather #171310", metal=EMBOSS, wire=SILVER, tail=True):
    """Omani: long round grip without a real guard, block pommel with a thong"""
    g = Stem([(-9.6, 0, 1.15, 1.55, 3.2), (-8.4, 0, 1.02, 1.3, 2.8), (-6, 0, .95, 1.12), (0, 0, 1.0, 1.22), (2.8, 0, 1.05, 1.3), (4.0, 0, 1.08, 1.75), (4.9, 0, 1.0, 2.35, 2.4)])
    out = [g.skin(grip, 0, 1, 30, 22, 0, (.3, .1)), g.wrap(wire, .22, .80, pitch=.34, h=.09, seg=18, n=4), g.skin(metal, -.004, .13, 8, 24, .08, (.35, .06)), g.collar(metal, .175, .225, MOUNT["beads"]), g.collar(metal, .795, .845, MOUNT["beads"]),
           g.collar(metal, .90, 1.0, MOUNT["lip"]), cross(4.9, 2.6, 2.6, metal, .75, .3, None, bow=.9, lang=(.2, 2.6, .8), th=1.3, mid=1.1)]
    if tail:
        out.append(tassel((-9.2, 0, -1.5), 5, .55, "leather #5a2415", cord=2.5, n=24))
    return out, 4.9


def takouba(grip="leather #5b1f16", metal=BRASS, cover="leather #2a1712"):
    """Tuareg and Hausa: box-shaped guard, short grip, stepped brass pommel"""
    g = Stem([(-4.4, 0, .85, 1.1), (-1, 0, .95, 1.25), (3.8, 0, 1.0, 1.4)])
    out = [g.skin(grip, 0, 1, 16, 20), g.wrap(metal, .30, .44, pitch=.3, h=.1, seg=18, n=4), g.wrap(metal, .60, .74, pitch=.3, h=.1, seg=18, n=4), g.collar(metal, .0, .10, MOUNT["round"]), g.collar(metal, .9, 1, MOUNT["round"])]
    o = curve([(3.7, -4.3), (3.7, -4.3), (3.4, 0), (3.7, 4.3), (3.7, 4.3), (6.3, 4.7), (6.3, 4.7), (6.5, 1.8), (6.5, 1.8), (6.5, -1.8), (6.5, -1.8), (6.3, -4.7), (6.3, -4.7), (3.7, -4.3)], 60)[:-1]
    out.append(plate(o, 1.9, cover, bevel=.18))
    for z in (-3.9, 3.9, -1.75, 1.75):
        out.append(plate([(3.52, z - .28), (6.6, z - .28), (6.6, z + .28), (3.52, z + .28)], 2.06, metal, bevel=.08))
    out.append(rivets([(5, y * 1.0, z) for y in (-1, 1) for z in (-2.8, 0, 2.8)], .30, metal, [(0, y, 0) for y in (-1, 1) for _ in range(3)], .5))
    c = [(0, .9), (.2, 1.5), (.5, 2.2), (1.1, 2.35), (1.3, 2.1), (1.45, 2.1), (1.9, 1.75), (2.0, 1.45), (2.15, 1.45), (2.6, 1.1), (2.75, .6), (3.0, .55), (3.15, 0)]
    return out + [turned(metal, c, 28, flat=(.62, 1)).rot("z", 180).move(-4.2)], 5.6


def kaskara(grip="leather #3b2015", metal=IRON, tuft="leather #6b2216"):
    """Sudanese: iron cross with flared arms, leather grip, disc pommel, tassel"""
    g = Stem([(-5.0, 0, .85, 1.1), (-3.6, 0, .8, .98), (0, 0, .92, 1.15), (4.2, 0, .95, 1.3)])
    out = [g.skin(grip, 0, 1, 12, 20), g.wrap(grip, .10, .93, pitch=1.0, h=.12, shape="strip"), cross(4.6, 7.6, 7.6, metal, .55, .55, None, lang=(2.3, 4.6, .95), th=1.7, mid=1.35, tip=1.35),
           turned(grip, [(0, .9), (.25, 1.9), (.6, 2.35), (1.1, 2.35), (1.5, 1.7), (1.65, .8), (1.75, 0)], 26, flat=(.7, 1)).rot("z", 180).move(-4.8), finial("button", .5, metal, (-6.4, 0, 0), (-1, 0, 0))]
    return out + ([tassel((-4.2, .5, -1.2), 9, .6, tuft, cord=4, n=34)] if tuft else []), 4.8


def spool(grip="horn #3a2a1c", metal=BRASS, r=2.15, L=10., flat=.86):
    """waisted grip between two discs (shotel, East African and Congolese swords)"""
    h = L / 2
    p = [(-h, r * .96), (-h + .12, r), (-h + .55, r * .98), (-h + 1.0, r * .72), (-h + 2.0, r * .52), (0, r * .50), (h - 2.0, r * .54), (h - 1.0, r * .76), (h - .5, r), (h - .1, r), (h, r * .9)]
    out = [turned(grip, p, 28, .08, (flat, 1)), turned(metal, [(-h - .16, 0), (-h - .16, r * .62), (-h - .05, r * .68), (-h + .05, r * .66)], 26, .03, (flat, 1)), finial("button", .38, metal, (-h - .1, 0, 0), (-1, 0, 0)),
           turned(metal, [(h - .06, r * .8), (h + .02, r * .84), (h + .16, r * .8), (h + .22, r * .4), (h + .22, 0)], 26, .03, (flat, 1))]
    return out, h


def akrafena(metal=GOLD, end="ball", cord="wool #2c1712"):
    """Akan state sword: gold leaf over carved wood, two big fluted knobs"""
    def knob(x, r, n=8, l=1.):
        c = Stem([(x - r * l * 1.02, 0, .55), (x - r * l * .72, 0, r * .74), (x, 0, r), (x + r * l * .72, 0, r * .74), (x + r * l * 1.02, 0, .55)])
        return c.skin(metal, 0, 1, 26, 48, 0, (.1, .1), lambda t, a: -.17 * r * np.abs(np.sin(np.radians(a * n / 2))) ** .45 * np.sin(np.pi * np.clip(t, 0, 1)) ** .5 * -1 - .17 * r)
    g = Stem([(-4.2, 0, 1.15), (-3.4, 0, .95), (0, 0, 1.15), (3.4, 0, .95), (4.2, 0, 1.15)])
    out = [g.skin(metal, 0, 1, 46, 30, 0, (.1, .1), lambda t, a: .13 * np.sin(np.radians(a * 5) + t * 14)), g.collar(metal, .02, .1, MOUNT["beads"]), g.collar(metal, .90, .98, MOUNT["beads"]), knob(6.3, 2.35), knob(-6.3, 2.35)]
    out.append(turned(metal, [(8.2, 1.0), (8.5, 1.45), (8.9, 1.45), (9.1, 1.1), (9.1, 0)], 24, flat=(.8, 1)))
    if end == "ball":
        out += [turned(metal, [(0, .8), (.3, 1.2), (.6, 1.2), (.8, .7), (1.2, .7), (1.5, 1.35), (2.2, 1.5), (2.9, 1.0), (3.2, .4), (3.25, 0)], 24).rot("z", 180).move(-8.3)]
    elif end:
        out += [turned(metal, [(0, .8), (.3, 1.3), (.7, 1.3), (.9, .9), (.9, 0)], 24).rot("z", 180).move(-8.3), beast(end, 4.2, metal).rot("y", 0).rot("z", 180).move(-8.9)]
    return out, 9.0


def congo(grip="wood #2e1b12", metal=fine("copper", .3), wire=True, r=2.3):
    """Congolese: carved wooden spool wound with wire, tacked flat pommel"""
    g = Stem([(-6.0, 0, r * .62, r), (-5.2, 0, r * .62, r), (-4.2, 0, .95, 1.15), (0, 0, 1.0, 1.15), (3.2, 0, .95, 1.1), (4.6, 0, 1.25, 1.75), (5.4, 0, 1.2, 1.7)])
    out = [g.skin(grip, 0, 1, 40, 26, 0, (.5, .25))]
    if wire:
        out += [g.wrap(metal, .20, .42, pitch=.26, h=.09, seg=18, n=4), g.wrap(metal, .56, .78, pitch=.26, h=.09, seg=18, n=4)]
    a = np.linspace(0, 360, 13)[:-1]
    P = np.stack([0 * a - 6.0, np.cos(np.radians(a)) * r * .36, np.sin(np.radians(a)) * r * .62], 1)
    return out + [rivets(P, .2, metal, np.tile([-1., 0, 0], (12, 1)), .7)], 5.2


def firangi(metal=KOFT, spike=7., pad="velvet #7a1a1c"):
    """Hindu basket hilt: broad knuckle strip, dished plates, disc pommel with a spike (khanda, firangi)"""
    p, x = tulwar(metal, False, 3.0, spike)
    m = metal
    o = curve([(-5.2, 0), (-4.4, 1.9), (-2.2, 2.5), (0, 1.7), (2.2, 2.5), (4.0, 1.7), (4.6, 0)], 41)
    o = np.concatenate([o, o[::-1][1:-1] * (1, -1)])
    guard = plate(o, .22, m, bevel=.06, plane="xy").bend(lambda v: np.stack([v[:, 0], v[:, 1], v[:, 2] - .10 * v[:, 1] ** 2], 1))
    p.append(guard.rot("y", 90).move(5.2))
    P = [(4.9, -3.6), (4.2, -5.6), (2.0, -6.5), (-1.5, -6.4), (-4.0, -5.4), (-5.2, -3.0)]
    p.append(flat_bar(P, 1.35, .13, m, 40, [(0, .9), (.3, 1.15), (.7, 1.05), (1, .55)], k=5))
    p.append(turned(pad, [(0, .5), (.1, 2.4), (.35, 2.7), (.6, 2.4), (.7, .5)], 30, flat=(.8, 1.25)).move(4.1))
    return p, x


def pata(metal=KOFT, straps="leather #4a1f16", L=27.):
    """gauntlet sword of the Marathas: the hand grips a cross bar inside a steel cuff"""
    m = metal
    x = np.array([-L, -L + 1.2, -L * .7, -L * .4, -8., -3., 1., 4.2, 5.8, 6.4])
    ry = np.array([5.6, 5.0, 4.6, 4.5, 4.7, 5.2, 5.3, 4.5, 2.8, 1.2])
    rz = np.array([5.4, 4.8, 4.4, 4.4, 4.7, 5.2, 5.3, 4.5, 2.8, 1.3])
    half = np.array([92, 92, 92, 95, 105, 142, 160, 176, 179.9, 179.9])
    q = np.linspace(-L, 6.4, 44)
    f = lambda v: smooth(x, v, q)
    a = np.linspace(-1, 1, 41)
    A = np.radians(f(half)[:, None] * a)
    P = np.stack(np.broadcast_arrays(q[:, None], f(ry)[:, None] * np.sin(A), f(rz)[:, None] * np.cos(A) + .4), -1)
    out = [grid(P, mat=m, flip=True).solid(.2, 0)]
    e = np.concatenate([P[:-5, 0], P[:-5, -1][::-1]])
    out += [tube(np.concatenate([P[0, 1:-1], P[:-6, -1], ]), .22, 7, m), tube(P[:-6, 0], .22, 7, m), tube([(1.0, -4.6, 0), (0, 0, 0), (1.0, 4.6, 0)], .9, 14, "leather #2a1812")]
    for k in (8, 15):
        r = P[k, 4:-4:4]
        out.append(rivets(r, .28, m, (r - (q[k], 0, .4)) / 4.5, .6))
    for u in (-L * .82, -L * .5):
        t = np.linspace(math.radians(88), math.radians(272), 24)
        w = np.interp(u, x, ry) + .1
        out.append(sweep(np.stack([0 * t + u, w * np.sin(t), w * np.cos(t) + .4], 1), ring(10, 1.1, ry=.14, k=4), straps, up=np.stack([0 * t, np.sin(t), np.cos(t)], 1)))
    out += [turned(m, [(5.4, 2.6), (6.0, 2.3), (6.6, 1.5), (7.2, 1.3), (7.8, .9), (8, 0)], 24, flat=(.75, 1)), tongue(1, 7, 1.2, 1.3, m).move(7), tongue(1, 4.5, .55, 1.35, m).move(7, 0, 1.25), tongue(1, 4.5, .55, 1.35, m).move(7, 0, -1.25)]
    return out, 7.


def tsuba(shape="round", r=3.8, t=.45, mat=ornate("gold", "#2a2724", size=5, wear=.7), holes="wheel"):
    """Japanese guard plate, standing across x"""
    a = np.linspace(0, 2 * np.pi, 73)[:-1]
    R = r * dict(round=1 + 0 * a, mokko=.93 + .09 * np.abs(np.cos(2 * a)) ** .6, square=1 / np.maximum(np.abs(np.cos(a)) ** 5 + np.abs(np.sin(a)) ** 5, 1e-6) ** .2 * .92)[shape]
    o = np.stack([R * np.cos(a), R * np.sin(a) * 1.04], 1)
    H = []
    if holes == "wheel":
        for k in range(8):
            c = k * np.pi / 4 + np.pi / 8
            i = np.linspace(-.26, .26, 7)
            H.append(np.concatenate([np.stack([np.cos(c + i), np.sin(c + i)], 1) * r * .80, np.stack([np.cos(c - i * .8), np.sin(c - i * .8)], 1) * r * .57]))
    elif holes == "sukashi":
        H = [np.stack([.62 * r * np.sin(q) + .16 * r * np.cos(a[::4]) * 1.1, .62 * r * np.cos(q) + .16 * r * np.sin(a[::4])], 1) for q in (.9, 2.3, 3.9, 5.3)]
    elif holes == "bar":                                        # army sword 1934: solid with chrysanthemum rim
        pass
    p = plate(o, t, mat, H, .06, "yz")
    rim = sweep(np.stack([0 * a, o[:, 0] * .985, o[:, 1] * .985], 1), ring(8, t * .68, ry=.2, k=3), mat, up=np.stack([0 * a, np.cos(a), np.sin(a)], 1), closed=True)
    return p + rim


def katana_hilt(L=25., ito="silk #1b1c22", metal=ornate("gold", "#1c1a18", size=1.6, wear=.2), guard=None, same=None, n=None, r=(1.12, 1.62), start=4.9):
    """wrapped grip: ray skin, crossing flat braid, ornaments under it, collar and cap, guard, washers"""
    a, b = r
    g = Stem([(start - L, -.25, a * .98, b * .98, 2.2), (start - L * .72, .0, a * .93, b * .93, 2.2), (start - L * .4, .05, a * .92, b * .92, 2.2), (start - .6, 0, a, b, 2.2), (start, 0, a * 1.02, b * 1.02, 2.2)])
    out = [g.skin(same or rayskin(), 0, 1, 20, 28, -.02)]
    t0, t1 = g.cm(1.0), g.cm(-1.1)
    w = (t1 - t0) * g.L
    n = n or int(round(w / 1.85))
    p = w / n
    q = np.linspace(0, n, n * 28 + 1)
    for sg in (1, -1):
        ph = q * 360
        k = np.round(q * 2)
        near = np.exp(-((q * 2 - k) / .17) ** 2)                # at the crossings: one lies over the other, folded narrow
        over = np.where((k % 2 == 0) == (sg > 0), 1, 0)
        t = t0 + (q if sg > 0 else q) / n * (t1 - t0)
        P, N = g.surf(t, sg * ph, .07 + near * over * .17)
        wide = p / 4 * (.50 + .47 * np.abs(np.sin(np.radians(ph))) ** .8)
        out.append(sweep(P, ring(12, 1., ry=1., k=2.7), ito, up=N, scale=np.stack([wide, .085 + .06 * near], 1)))
    out += [g.collar(metal, g.cm(-1.2), 1, MOUNT["lip"]), g.skin(metal, -.003, g.cm(1.2), 8, 26, .10, (.45, .06))]
    for sd, u in ((0, .44), (180, .68)):                       # menuki
        P, N = g.surf(np.linspace(u - .055, u + .055, 9), sd + 4 * np.sin(np.linspace(0, 6, 9)), .05)
        out.append(tube(P, .40 * np.sin(np.linspace(.25, 2.9, 9)) + .05, 8, GOLD))
    x = start + .22
    out.append((tsuba() if guard is None else guard).move(x + .30))
    for d in (.0, .60):
        out.append(turned(GOLD, [(-.08, 0), (-.08, 1.95), (.08, 1.95), (.08, 0)], 32, .02, (.70, 1)).move(x + d))
    return out, x + .7


def dao_hilt(L=16., cord="cotton #20304f", metal=IRON, guard="dish", pommel="cap", cant=1.5, sash=None, wrap="cross"):
    """Chinese sabre: corded grip bent down at the end, dished or S-shaped guard, cap or ring pommel, sash = material of a cloth tail"""
    x1 = 4.4
    x0 = x1 - L
    g = Stem([(x0, -cant, .92, 1.4), (x0 + L * .22, -cant * .42, .88, 1.25), (x0 + L * .5, .05, .95, 1.3), (x1 - 2, .05, 1.0, 1.35), (x1, 0, 1.0, 1.45)])
    out = [g.skin("wood #2b1a12", 0, 1, 20, 22), g.wrap(cord, g.cm(1.4), g.cm(-1.1), pitch=.42, h=.10, seg=20, n=5)]
    if wrap == "cross":
        n = max(3, int(L / 2.6))
        q = np.linspace(0, n, n * 26)
        for sg in (1, -1):
            P, N = g.surf(g.cm(1.6) + q / n * (g.cm(-1.4) - g.cm(1.6)), sg * q * 360 + 90, .15 + .05 * (sg > 0))
            out.append(sweep(P, ring(8, .24, ry=.09, k=2.6), cord, up=N))
    out.append(g.collar(metal, g.cm(-1.3), 1, MOUNT["lip"]))
    if pommel == "ring":
        d = np.array([math.cos(math.radians(200)), math.sin(math.radians(200))]) * 2.0
        out += [torus((x0 + d[0], 0, -cant + d[1]), 2.0, .42, metal, (0, 1, 0), 30, 10), g.collar(metal, 0, g.cm(1.6), MOUNT["lip"])]
        tail = np.array([x0 + d[0] * 1.9, 0, -cant + d[1] * 1.7])
    else:
        out += [g.skin(metal, -.01, g.cm(1.6), 8, 24, .14, (.7, .08)), torus((x0 + .6, 0, -cant - 1.6), .45, .1, metal, (0, 1, 0), 14, 6)]
        tail = np.array([x0 + .4, 0, -cant - 1.9])
    if guard == "dish":
        out.append(turned(metal, [(-.95, 3.55), (-.75, 3.72), (-.2, 3.62), (.12, 3.2), (.22, 1.6), (.3, 1.5), (.3, 0), (0, 0), (0, 1.5), (-.12, 3.1), (-.5, 3.4), (-.95, 3.55)], 40, .04, (.84, 1.12)).move(x1 + .5))
    elif guard == "s":
        out += [flat_bar([(x1 + 2.2, 5.0), (x1 + 1.6, 5.7), (x1 + .7, 5.2), (x1 + .3, 3.4), (x1 + .3, 0), (x1 + .3, 0), (x1 + .2, -3.4), (x1 - .4, -5.2), (x1 - 1.4, -5.6), (x1 - 2.0, -4.8)], .8, .22, metal, 60, [(0, .5), (.2, .9), (.5, 1.25), (.8, .9), (1, .5)])]
    if sash:
        out.append(drape_tail(tail, sash))
    return out, x1 + .5


def drape_tail(at, cloth, l=34., w=5., n=2, seed=0):
    """strips of cloth or ribbon knotted at a point and hanging down"""
    a, out = np.asarray(at, float), [ball(.95, cloth, 16, (1, .9, .8)).move(*at)]
    for k in range(n):
        t = np.linspace(0, 1, 26)
        s = -1 if k % 2 else 1
        P = a + np.stack([-(1.5 + 1.6 * k) * np.sin(t * 2.2) - .8 * np.sin(t * 7 + k), s * (.8 * t + .5 * np.sin(t * 6 + 2 * k)), -l * (1 - .22 * k) * t], 1)
        y = np.linspace(-1, 1, 11)
        ww = w / 2 * (.18 + .82 * np.clip(t * 3.2, 0, 1) ** .7)
        f = .30 * np.sin(y * 7 + k)[None] * (1.1 - .5 * t)[:, None]
        G = P[:, None] + np.stack([(y[None] * ww[:, None]) * (.85), f + .25 * np.sin(y * 3 + t[:, None] * 6), .25 * np.abs(y[None]) * t[:, None]], -1)
        out.append(grid(G, mat=cloth).solid(.09, 0))
    return join(out)


def jian_hilt(grip="wood #4a2a18", metal=ornate("brass", size=2.0), L=11.5, tail="silk #9c1f1c"):
    """straight Chinese sword: ribbed grip, cloud guard and pommel, tassel"""
    x1 = 4.4
    x0 = x1 - L
    g = Stem([(x0, 0, .85, 1.1, 2.6), (x0 + 1.5, 0, .85, 1.12, 2.6), (x0 + L * .5, 0, 1.1, 1.5, 2.4), (x1 - 1.5, 0, .88, 1.18, 2.6), (x1, 0, .9, 1.25, 2.6)])
    out = [g.skin(grip, 0, 1, 60, 24, 0, (.1, .1), lambda t, a: -.10 * np.exp(-((t * 9) % 1 - .5) ** 2 / .006) * ((t > .06) & (t < .94))), g.collar(metal, 0, .09, MOUNT["lip"]), g.collar(metal, .91, 1, MOUNT["lip"])]
    up = curve([(x1 - .2, 0), (x1 - .2, 1.6), (x1 - .2, 1.6), (x1 + .2, 3.0), (x1 + 1.5, 4.2), (x1 + 2.9, 4.3), (x1 + 3.1, 3.3), (x1 + 2.4, 2.9), (x1 + 2.3, 2.9), (x1 + 2.6, 1.5), (x1 + 2.6, 1.5), (x1 + 3.4, 0)], 40)
    out.append(plate(np.concatenate([up, up[::-1][1:-1] * (1, -1)]), 1.7, metal, bevel=.28))
    up = curve([(.3, 0), (.3, 1.3), (.3, 1.3), (-.5, 1.6), (-1.1, 2.5), (-2.3, 2.6), (-2.7, 1.7), (-2.6, 1.3), (-2.6, 1.3), (-3.6, 1.1), (-3.9, 0)], 36)
    out.append(plate(np.concatenate([up, up[::-1][1:-1] * (1, -1)]), 1.6, metal, bevel=.28).move(x0))
    for q, zz in ((x1 + 1.3, 0), (x0 - 1.6, 0)):
        out.append(rivets([(q, y * .84, zz) for y in (-1, 1)], .55, metal, [(0, y, 0) for y in (-1, 1)], .5))
    if tail:
        out.append(tassel((x0 - 3.8, 0, 0), 22, 1.0, tail, cord=9, n=110))
    return out, x1 + 2.4


def kris_hilt(grip="wood #3b1d10", metal=ornate("gold", size=1.4), figure=None):
    """Javanese: bent wooden hilt with carved lobes, jewelled cup"""
    g = Stem([(-7.6, -3.7, 1.0, .85), (-7.2, -3.2, 1.45, 1.35), (-6.0, -2.0, 1.45, 1.55), (-4.0, -.85, 1.12, 1.2), (-1.4, -.1, 1.02, 1.12), (.8, 0, .92, 1.05), (2.2, 0, .62, .68)])
    out = [g.skin(grip, 0, 1, 40, 26, 0, (.6, .15), lambda t, a: .10 * np.exp(-((t - .56) / .012) ** 2) + .09 * np.exp(-((t - .61) / .012) ** 2) - .10 * np.exp(-((t - .30) / .03) ** 2) * (np.cos(np.radians(a - 90)) > .3))]
    for t in (.34, .86):                                       # small carved masks at the bend and the foot
        P, N = g.surf(np.array([t - .03, t, t + .03, t]), np.array([90, 74, 90, 106]), .02)
        out.append(rivets(P, .28, grip, N, .8))
    out.append(turned(metal, [(1.9, .6), (2.0, .95), (2.3, 1.15), (2.6, 1.15), (2.9, .85), (3.0, .5), (3.0, 0)], 22))
    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    out.append(rivets(np.stack([0 * a + 2.45, 1.1 * np.cos(a), 1.1 * np.sin(a)], 1), .2, "glass #a01c28", np.stack([0 * a, np.cos(a), np.sin(a)], 1), .9))
    return out, 3.0


def sabre(metal=BRASS, grip="leather #15110e", wire=None, guard="bars", branches=2, lang=None, head=None, back=1.0, L=11.2, quill="ball", pitch=.78, width=.78, bowl=(-62, 70)):
    """European hilt with a bound leather grip and a back strap. guard: "stirrup" (flat P-shaped bar), "bars" (knuckle bow and branches),
    "bowl" (sheet steel, bowl = angles it covers), "cross" (None = none); head: lion or eagle pommel; lang = (length over the blade, half height)"""
    m, wire, k = metal, wire or metal, L / 11.2
    g = Stem([(-6.2 * k, -1.5, .92, 1.05), (-5.6 * k, -.7, 1.0, 1.4), (-3.6 * k, .15, .95, 1.27), (-.5, .35, 1.02, 1.32), (2.6, .15, 1.0, 1.25), (5.0, 0, 1.0, 1.32)])
    out = [g.wrap(grip, .10, .985, pitch=pitch, h=.13, seg=22, n=6, wire=(wire, .07)), g.skin(grip, .05, 1, 14, 22)]
    if back:
        out += [g.strap(m, .02, .985, 90, back, .14, 24, .1), g.skin(m, -.02, .15, 10, 24, .16, (.75, .1))]
    out.append(g.collar(m, .90, 1., MOUNT["lip"]))
    if head:
        out.append(beast(head, 4.4, m).rot("y", 58).move(-5.6 * k, 0, -1.3))
    x, e = 5.4, (-5.9 * k, -2.6)
    if guard == "stirrup":
        P = [(x + .9, 5.2), (x + .1, 4.7), (x, 3.6), (x, 1.2), (x, -1.2), (x, -4.0), (x - .7, -5.3), (x - 2.0, -5.7), (-1.5, -5.4), (-4.2 * k, -4.4), e, (-6.1 * k, -1.2)]
        out.append(flat_bar(P, width, .2, m, 80, [(0, .62), (.08, .8), (.2, 1.5), (.3, 1.6), (.4, 1.15), (.6, .85), (.92, .62), (1, .5)], k=5))
    elif guard in ("bars", "bowl"):
        c = Cage(x, e[0] + .1, 5.6, 5.9, [(0, .60), (.10, .83), (.3, .98), (.62, .92), (.85, .62), (1, .06)], [(0, 0), (.6, -.25), (1, -1.0)])
        o = np.stack([np.cos(np.linspace(0, 2 * np.pi, 49)[:-1]), np.sin(np.linspace(0, 2 * np.pi, 49)[:-1])], 1)
        if guard == "bars":
            out.append(plate(np.stack([o[:, 0] * (3.5 + .25 * o[:, 0]) + .35, o[:, 1] * 2.5 + .25], 1), .34, m, bevel=.1, plane="xy").rot("y", 90).move(x))
            lines = [[(.0, 0), (.3, 0), (.7, 0), (1, 0)]] + [[(.0, 38 + 22 * i), (.18, 40 + 21 * i), (.45, 32 + 15 * i), (.72, 13 + 4 * i), (.90, 2)] for i in range(1, branches)] + ([[(.0, 42), (.18, 40), (.42, 27), (.62, 6)]] if branches else [])
            out.append(c.bars(lines[:1], .48, .24, m, [(0, 1.1), (.5, .9), (1, .8)]))
            if len(lines) > 1:
                out.append(c.bars(lines[1:], .36, .21, m))
        else:
            out.append(c.sheet(0, .80, [(0, bowl[0]), (.35, bowl[0] * .95), (.75, bowl[0] * .42), (1, -7)], [(0, bowl[1]), (.35, bowl[1] * .95), (.75, bowl[1] * .42), (1, 7)], m, .16, 20, 26, .16))
            out += [c.bars([[(.78, 0), (.9, 0), (1, 0)]], .55, .2, m), plate(np.stack([o[:, 0] * 3.6, o[:, 1] * 3.3], 1), .22, m, bevel=.06, plane="xy").rot("y", 90).move(x)]
        if quill:
            out += [bar([(x, 0, 2.5), (x, 0, 4.0), (x + .4, 0, 5.2), (x + 1.4, 0, 6.0)], .42, .3, m, (1, 0, 0), taper=[(0, 1.3), (.6, .8), (1, .7)]), finial(quill, .62, m, (x + 1.3, 0, 5.9), (.75, 0, .5))]
    elif guard:
        out.append(cross(x, 4.8, 4.8, m, .5, .42, "ball", .65, mid=1.4))
    if lang:
        out.append(tongue(.5, lang[0], lang[1], 1.5, m, True).move(x))
    return out, x


def rapier(metal=STEEL_M, kind="cup", grip=None, R=6.2):
    """cup hilt with pierced bowl, or swept rings; long quillons, thin bow, wire grip"""
    m = metal
    g = Stem([(-7.6, 0, .78, .9), (-4.5, 0, .95, 1.15), (-1.0, 0, .98, 1.2), (1.2, 0, .85, 1.0)])
    out = [g.wrap(grip or fine("iron", .35), 0, 1, pitch=.30, h=.10, seg=18, n=4), g.collar(m, 0, .05, MOUNT["round"]), g.collar(m, .95, 1, MOUNT["round"])]
    out.append(turned(m, [(0, .6), (.3, .9), (.5, .75), (1.2, 1.7), (2.2, 2.1), (3.2, 1.75), (3.8, .9), (4.0, .5), (4.3, .55), (4.6, 0)], 26).rot("z", 180).move(-7.4))
    out.append(cross(1.7, 11., 11., m, .34, .34, "ball", .62, mid=1.6, tip=.8, k=2))
    out.append(flat_bar([(1.6, -1.0), (1.3, -4.6), (-.6, -6.3), (-4.0, -5.6), (-7.6, -3.4), (-9.0, -2.0)], .34, .28, m, 44, k=2))
    for s in (-1, 1):                                            # finger rings
        out.append(tube(curve([(1.7, 0, s * 1.0), (3.6, 0, s * 2.4), (5.6, 0, s * 2.3), (6.8, 0, s * .8)], 20), .3, 8, m))
    out.append(turned(m, [(1.2, .95), (4.5, .95), (7.5, .9)], 14, flat=(.45, 1.2)))
    if kind == "cup":
        q = np.radians(np.linspace(0, 84, 15))
        e = ornate("steel", size=3.2, depth=.9)
        cup = [(7.6 - (1 - math.cos(a)) * R * .92, math.sin(a) * R) for a in q]
        out += [turned(e, cup[::-1] + [(7.42 - (1 - math.cos(a)) * R * .92, math.sin(a) * (R - .16)) for a in q], 44, .02), torus((cup[-1][0], 0, 0), R, .22, m, (1, 0, 0), 48, 8)]
    else:
        c = Cage(6.6, -7.6, 5.4, 6.0, [(0, .35), (.25, .8), (.55, 1), (1, .35)])
        out.append(c.bars([[(.0, 90), (.2, 60), (.45, 30), (.62, 8)], [(.02, 60), (.12, 30), (.3, 8), (.45, 0)], [(.36, 180), (.18, 140), (.06, 100), (.1, 60), (.3, 30)], [(.36, 180), (.18, 220), (.05, 262), (.12, 300), (.34, 340), (.5, 356)]], .27, .27, m, k=2))
    return out, 7.


def smallsword(metal=ornate("silver", size=2.2), grip=None):
    """light town and officer's sword: double shell, thin bow, urn pommel, wire grip"""
    m = metal
    g = Stem([(-4.6, .1, .65, .8), (-2.0, .15, .88, 1.1, 2.4), (.6, .1, .88, 1.1, 2.4), (3.6, 0, .68, .85)])
    out = [g.wrap(grip or SILVER, .02, .98, pitch=.24, h=.08, seg=18, n=4), g.collar(m, 0, .06, MOUNT["round"]), g.collar(m, .94, 1, MOUNT["round"]), finial("urn", 1.25, m, (-4.5, 0, .1), (-1, 0, 0), 22)]
    a = np.linspace(0, 2 * np.pi, 61)[:-1]
    r = 2.9 * (.80 + .28 * np.abs(np.sin(a)) ** 1.6) * (1 + .03 * np.cos(14 * a))
    sh = plate(np.stack([r * np.cos(a) * .95, r * np.sin(a) * 1.25], 1), .2, m, bevel=.05, plane="xy").bend(lambda v: np.stack([v[:, 0], v[:, 1], v[:, 2] + .05 * v[:, 1] ** 2], 1))
    out.append(sh.rot("y", 90).move(5.2))
    for s in (-1, 1):
        out.append(tube(curve([(3.8, 0, s * .6), (4.3, 0, s * 1.6), (5.1, 0, s * 1.5)], 14), .17, 7, m))
    out += [bar([(3.9, 0, 0), (3.9, 0, 2.0), (4.2, 0, 3.0), (4.6, 0, 3.4)], .3, .22, m, (1, 0, 0)), finial("bud", .4, m, (4.5, 0, 3.3), (.6, 0, .6)),
            flat_bar([(3.9, 0), (3.8, -2.0), (2.6, -3.7), (-.6, -4.2), (-3.8, -3.2), (-6.2, -1.3)], .28, .16, m, 44, [(0, 1.2), (.5, 1.1), (1, .7)]), turned(m, [(3.5, .85), (4.4, .8), (5.4, .9)], 16, flat=(.6, 1.1))]
    return out, 5.3


def basket(metal=STEEL_M, grip="leather #2a201a", lining="wool #7e1c1e", kind="scottish"):
    """closed basket: Scottish broadsword (pierced plates, S bars) or English mortuary hilt"""
    m = metal
    g = Stem([(-5.2, 0, .75, .95), (-2.5, 0, .98, 1.3), (1.0, 0, .98, 1.3), (4.6, 0, .8, 1.0)])
    out = [g.wrap(grip, .02, .98, pitch=.7, h=.12, seg=20, n=6, wire=(BRASS, .06)), finial("urn", 1.0, m, (-7.0, 0, 0), (-1, 0, 0)), turned(m, [(0, .8), (.3, 1.6), (1.0, 2.15), (1.7, 1.9), (2.2, 1.0), (2.3, 0)], 28).rot("z", 180).move(-5.0)]
    c = Cage(5.4, -6.0, 6.1, 6.6, [(0, .70), (.08, .86), (.35, 1), (.7, .84), (1, .30)])
    a = np.linspace(0, 2 * np.pi, 49)[:-1]
    out.append(plate(np.stack([np.cos(a) * 4.5, np.sin(a) * 4.1], 1), .26, m, bevel=.07, plane="xy").rot("y", 90).move(5.4))
    if kind == "scottish":
        lines = [[(0, s * q), (.3, s * q), (.7, s * q), (1, s * q)] for q in (0, 42, 84, 124) for s in ((1, -1) if q else (1,))]
        out.append(c.bars(lines, .34, .17, m))
        out.append(c.bars([[(.86, s * 124), (.88, s * 60), (.86, 0)] for s in (1, -1)] + [[(.12, s * 124), (.10, s * 60), (.12, 0)] for s in (1, -1)], .30, .15, m))
        for q in (0, 63, -63, 104, -104):
            out.append(c.sheet(.36, .64, [(0, q - 9), (.5, q - 15), (1, q - 9)], [(0, q + 9), (.5, q + 15), (1, q + 9)], m, .15, 9, 9, .12))
        L = Cage(5.1, -5.0, 5.7, 6.2, [(0, .72), (.1, .88), (.35, 1), (.62, .9)])
        out.append(L.sheet(0, .55, [(0, -128), (1, -118)], [(0, 128), (1, 118)], lining, .16, 14, 40))
    else:
        out.append(c.sheet(0, .42, [(0, -120), (.6, -96), (1, -58)], [(0, 120), (.6, 96), (1, 58)], ornate("steel", size=4, depth=.9), .16, 14, 40, .15))
        out.append(c.bars([[(.3, q), (.6, q * .8), (.85, q * .5), (.98, q * .4)] for q in (0, 62, -62)] + [[(.6, 50), (.66, 24), (.6, 0)], [(.6, -50), (.66, -24), (.6, 0)]], .32, .18, m))
    return out, 5.6


def briquet(metal=BRASS, ribs=16):
    """short infantry sabre and foot artillery sword: hilt cast in one piece, ribbed grip, single bow"""
    g = Stem([(-5.4, -1.5, 1.0, 1.0), (-5.0, -.7, 1.1, 1.45), (-3.2, .15, 1.0, 1.25), (0, .3, 1.08, 1.35), (3, .1, 1.0, 1.25), (4.6, 0, 1.0, 1.4)])
    out = [g.skin(metal, 0, 1, ribs * 8, 24, 0, (.8, .1), lambda t, a: -.10 * np.exp(-(((t - .2) * ribs / .7) % 1 - .5) ** 2 / .012) * ((t > .2) & (t < .9)) * (np.abs(a % 360 - 90) > 35))]
    out.append(flat_bar([(5.8, 5.4), (5.2, 4.9), (4.9, 3.6), (4.9, 0), (4.9, -3.2), (4.0, -4.8), (2.0, -5.3), (-2.5, -4.9), (-4.9, -3.2), (-5.2, -1.3)], .62, .26, metal, 70, [(0, .7), (.15, .8), (.3, 1.6), (.45, 1.), (.8, .8), (1, .6)], k=3.4))
    return out + [ball(.62, metal, 14).move(5.85, 0, 5.5)], 5.0


def shell_hilt(metal=IRON, grip="wood #2a1d14", R=5.2):
    """naval cutlass: iron grip, two discs in one piece of plate"""
    m = metal
    g = Stem([(-5.0, 0, 1.05, 1.15), (0, 0, 1.12, 1.25), (4.6, 0, 1.05, 1.15)])
    out = [g.skin(grip, 0, 1, 60, 22, 0, (.2, .1), lambda t, a: -.08 * np.exp(-((t * 12) % 1 - .5) ** 2 / .02))]
    c = Cage(5.0, -5.6, R, R + .6, [(0, .9), (.2, 1), (.7, .95), (1, .62)])
    d = plate(np.stack([np.cos(np.linspace(0, 6.2832, 49)[:-1]) * R, np.sin(np.linspace(0, 6.2832, 49)[:-1]) * R], 1), .2, m, bevel=.05, plane="xy").bend(lambda v: np.stack([v[:, 0], v[:, 1], v[:, 2] - .022 * (v[:, 0] ** 2 + v[:, 1] ** 2)], 1))
    out += [d.rot("y", 90).move(5.2, 0, -1.3), flat_bar([(4.9, -5.6), (4.1, -6.4), (0, -6.6), (-3.8, -5.2), (-5.4, -2.4), (-5.5, .9)], 1.1, .14, m, 40, [(0, 1.5), (.25, .9), (.75, .9), (1, 1.)], k=5)]
    a = np.linspace(0, 2 * np.pi, 41)[:-1]
    out += [tube(np.stack([5.2 - .022 * R * R + 0 * a, R * np.sin(a), -1.3 - R * np.cos(a)], 1), .17, 6, m, closed=True, caps=False), finial("button", .7, m, (-5.4, 0, 0), (-1, 0, 0))]
    return out, 5.2


def stick(grip="wood #4a2f1c", metal=IRON, L=11., r=(1.15, 1.35), ferrule=1.6, wrap=None, end=None, swell=1.12, bend=0., pitch=.35):
    """plain round or oval handle with a ferrule: bush knives, sickles, tools, hatchets; wrap: cord or rattan, end: metal cap or an animal from beast()"""
    x1 = 4.6
    x0 = x1 - L
    a, b = r
    g = Stem([(x0, -bend, a * swell, b * swell), (x0 + 1, -bend * .8, a * swell * 1.03, b * swell * 1.03), (x0 + L * .45, -bend * .1, a * .97, b * .97), (x1 - 1.5, 0, a, b), (x1, 0, a * .9, b * .9)])
    out = [g.skin(grip, 0, 1, 24, 22, 0, (.6, .15))]
    if ferrule:
        out.append(g.collar(metal, g.cm(-ferrule), 1, MOUNT["lip"]))
    if wrap:
        out.append(g.wrap(wrap, .16, g.cm(-ferrule - .2), pitch=pitch, h=pitch * .32, seg=20, n=5))
    if end in ("lion", "tiger", "dragon", "horse", "eagle", "parrot", "ram"):
        out.append(beast(end, 4.6, grip).rot("z", 180).rot("x", 180).move(x0 + .5, 0, -bend))
    elif end:
        out.append(g.skin(metal, -.005, g.cm(1.6), 6, 22, .08, (.55, .05)))
    return out, x1


def knuckles(metal=fine("brass", .4, .5), kind=1918):
    """trench knife: brass knuckle grip with finger holes and a pointed nut, or 1917 with a studded wooden-grip bow"""
    if kind == 1918:
        o = curve([(-6.0, 1.3), (0, 1.55), (5.0, 1.3), (5.0, 1.3), (5.2, -3.0), (4.6, -4.2), (3.2, -3.75), (2.2, -4.35), (1.0, -3.85), (0, -4.35), (-1.2, -3.85), (-2.2, -4.35), (-3.6, -3.8), (-5.0, -4.2), (-5.9, -3.0), (-6.0, 1.3)], 110)[:-1]
        c = np.linspace(0, 2 * np.pi, 25)[:-1]
        H = [np.stack([x + 1.02 * np.cos(c), -2.05 + 1.12 * np.sin(c)], 1) for x in (3.55, 1.1, -1.35, -3.85)]
        out = [plate(o, 1.9, metal, H, .32), turned(metal, [(0, 1.0), (.5, 1.05), (.7, .8), (1.0, .85), (1.9, .25), (2.1, 0)], 8).rot("z", 180).move(-5.8)]
        return out, 5.0
    p, x = stick("wood #4b2d1b", IRON, 11, (1.2, 1.4), 1.2)
    s = flat_bar([(4.7, 1.2), (4.8, -2.5), (3.6, -4.6), (0, -4.9), (-4, -4.4), (-5.9, -2.2), (-6.2, .8)], 1.25, .13, IRON, 50, k=5)
    P = np.array([(q, y, z) for q, z in ((3.4, -4.7), (1.5, -4.95), (-.5, -4.95), (-2.5, -4.75), (-4.3, -4.1)) for y in (-.55, .55)])
    spikes = [finial("spike", .42, IRON, a, (0, 0, -1), 4).scale((1, 1, .55), a) for a in P]
    return p + [s] + spikes, x


def gauche(metal=STEEL_M):
    return rapier(metal, "cup")


# ---------------------------------------------------------------- scabbards and whole swords
HANG = {}                                                        # filled by the last scabbard, quiver or case made: its Stem and the places of the rings


def sheath(B, cover="leather #1c1511", fit=BRASS, gap=.32, thick=.34, k=2.5, mouth=(4.5, "lip"), chape=(9, "lip"), end="dome", rings=(), ring=.9, zones=(), wraps=(), seam=True, over=1.2, lines=0, line_mat=None, t1=1., out=.09,
           widen=None, cord=None, seam_mat="linen #a08c66", studs=None, hang=90):
    """Scabbard round a Blade. mouth and chape = (length, kind of MOUNT) or None; end: dome, ball, bud, drag (cavalry), square;
    rings: distances from the mouth in cm where a band with a ring sits; zones = [(from cm, to cm, material, height), ...] of other cover
    (velvet, metal sleeves, tooled leather); wraps = [(from, to, material, pitch, shape), ...]; lines: raised lines along the sides;
    widen = table of extra half height along it; cord = material of a cord wound under the mouth; hang: side of the rings, 90 back, -90 edge (shashka)"""
    R = B.rows(gap, thick, over=over, k=k, t1=t1)
    if widen:
        q = np.linspace(0, 1, len(R))
        R = [(r[0], r[1], r[2], r[3] + e, r[4]) for r, e in zip(R, table(list(widen), q))]
    S = Stem(R)
    c = lambda d: S.cm(d)
    HANG.update(stem=S, at=[S.surf(np.array([c(d)]), hang, out + .3)[0][0] for d in rings], shift=np.zeros(3))
    out_ = [S.skin(cover, 0, 1, 44, 28, 0, (.08, .5 if end != "square" else .12))]
    for a, b, m, h in zones:
        out_.append(S.skin(m, c(a), c(b), 24, 28, h, (min(.12, h * 1.5), min(.12, h * 1.5))))
    if mouth:
        out_.append(S.collar(fit, 0, c(mouth[0]), [(p, q * out / .1) for p, q in MOUNT[mouth[1]]], 28, 6))
    if chape:
        l = chape[0]
        out_ += [S.skin(fit, c(-l), 1, 16, 28, out, (.05, .5 if end != "square" else .15)), S.collar(fit, c(-l), c(-l + .7), MOUNT["round"], 28)]
        if len(chape) > 2:                                       # tongue of the chape pointing up the scabbard
            for sd in (0, 180):
                out_.append(S.strap(fit, c(-l - chape[2]), c(-l + .3), sd, .9, .1, 8))
    P, T, _ = S.at(np.array([1.]))
    p, t = np.array([P[0, 0], 0, P[0, 1]]), np.array([T[0, 0], 0, T[0, 1]])
    if end in ("ball", "bud", "acorn", "onion", "button"):
        out_.append(finial(end, .62 if end == "ball" else .5, fit, p - t * .1, t))
    elif end == "drag":
        a, b = S.surf(np.linspace(c(-8), .998, 14), -90, .28)[0], S.surf(np.linspace(.995, c(-2.5), 6), 90, .22)[0]
        q = curve(np.concatenate([a, [p + t * .75], b]), 40)
        out_.append(bar(q, .42, .30, fit, np.array([0, 1., 0]), 3, 10, 40, [(0, .5), (.2, 1), (.85, 1), (1, .5)]))
    for d in rings:
        a, b = c(d - .55), c(d + .55)
        out_.append(S.collar(fit, a, b, [(0, out + .02), (.12, out + .12), (.3, out + .04), (.7, out + .04), (.88, out + .12), (1, out + .02)], 28))
        q, n = S.surf(np.array([(a + b) / 2]), hang, out + .02)
        out_.append(carrier(q[0], fit, ring, n[0]))
    for a, b, m, pit, sh in wraps:
        out_.append(S.wrap(m, c(a), c(b), pitch=pit, h=pit * .3, shape=sh, seg=24, n=5))
    if cord:
        out_.append(S.wrap(cord, c(6), c(11), pitch=.55, h=.24, seg=24, n=5))
    if seam:
        t = np.linspace(c((mouth[0] if mouth else 0) + .5), c(-(chape[0] if chape else 0) - .8), 90)
        out_.append(stitch(*S.surf(t, -90, .015), seam_mat, .55, .045))
    if lines:
        t = np.linspace(c((mouth[0] if mouth else 0) + .4), c(-(chape[0] if chape else 0) - .6), 60)
        for a in np.linspace(-52, 52, lines):
            for sd in (0, 180):
                P, N = S.surf(t, sd + a, .02)
                out_.append(tube(P, .06, 5, line_mat or cover))
    if studs:
        t = np.arange(c(mouth[0] + 1.2 if mouth else 1), c(-(chape[0] if chape else 0) - 1), studs[1] / S.L)
        out_.append(S.studs(studs[0], np.repeat(t, 2), np.tile([0, 180.], len(t)), studs[2] if len(studs) > 2 else .2, .5))
    return join(out_)


def saya(B, cover="lacquer #15110f", horn=HORN, cord="silk #2a2c33", fit=None):
    """Japanese scabbard: lacquer, horn mouth, cord knob and knotted cord"""
    S = Stem(B.rows(.42, .52, over=1.6, k=2.15))
    HANG.update(stem=S, at=[], shift=np.zeros(3))
    out = [S.skin(cover, 0, 1, 60, 30, 0, (.08, .35)), S.collar(horn, 0, S.cm(1.0), [(0, .02), (.3, .08), (.8, .08), (1, .02)]), S.skin(horn if fit is None else fit, S.cm(-2.2), 1, 6, 30, .05, (.05, .4))]
    t = S.cm(9)
    q, n = S.surf(np.array([t]), 0, 0)
    out.append(plate(curve([(-1.6, 0), (-1.1, .75), (0, 1.0), (1.1, .75), (1.6, 0), (0, -.3), (-1.6, 0)], 30)[:-1], .75, horn, bevel=.12, plane="xy").move(q[0]))
    if cord:
        out.append(S.wrap(cord, S.cm(9.8), S.cm(13), pitch=.42, h=.22, seg=24, n=5))
        a = q[0] + (0, .7, 0)
        out += [rope([a + (.2, -.3, -.4), a + (1.0, .2, -1.6), a + (3.5, .3, -3.2), a + (8, .1, -3.4), a + (13, .2, -2.8)], .22, 3, mat=cord), rope([a + (.2, -.3, .3), a + (2, .3, -1.0), a + (5, .4, -2.6), a + (9, .4, -4.4), a + (12, .3, -5.0)], .22, 3, mat=cord)]
    return join(out)


def kris_sheath(B, wood="wood #6a3d1f", sleeve=ornate("brass", size=3)):
    """boat-shaped wooden mouth piece and an embossed metal sleeve"""
    L = B.L
    o = curve([(1.4, -7.6), (3.0, -6.6), (5.4, -3.5), (6.0, 0), (5.4, 4.2), (4.4, 7.0), (3.6, 9.4), (1.6, 10.2), (.2, 9.0), (.4, 6.6), (.9, 3.0), (.7, 0), (.5, -3.4), (.0, -5.8), (.2, -7.4), (1.4, -7.6)], 90)[:-1]
    top = plate(o, 3.0, wood, bevel=.85, seg=4)
    S = HANG["stem"] = Stem([(4.0, 0, 1.15, 2.0, 2.3), (8, 0, 1.05, 1.8, 2.3), (L * .6, 0, 1.0, 1.65, 2.3), (L - 1, 0, .9, 1.45, 2.3), (L + 1.5, 0, .75, 1.1, 2.2)])
    return join([top, S.skin(sleeve, 0, 1, 40, 28, 0, (.1, .7)), S.collar(sleeve, .03, .09, MOUNT["beads"])])


def sword(blade, hilt, look="old", sheath_=None, scabbard=False, dz=0., cut=None, more=None, hkw=None, skw=None, turn=0.):
    """blade = arguments of Blade, look = name in STEEL or (name, options), hilt = function, sheath_ = function or arguments of sheath();
    scabbard: False = bare blade, True = in its scabbard, "only" = the empty scabbard at the same place; dz: height of the blade against the grip"""
    B = Blade(**blade)
    p, x = hilt(**(hkw or {})) if scabbard != "only" else ([], hilt(**(hkw or {}))[1])
    m = steel(look) if isinstance(look, str) else steel(look[0], **look[1])
    if not scabbard:
        b = B.part(m)
        b = cut(b, B) if cut else b
        p = p + [(b.rot("y", turn) if turn else b).move(x - .3, 0, dz)]
        if more:
            p.append(more(B, m).move(x, 0, dz))
    elif sheath_ is not None or skw:
        fn, kw = sheath_ if isinstance(sheath_, tuple) else (sheath, sheath_ or {})
        HANG.update(stem=None, at=[])
        p = p + [fn(B, **{**kw, **(skw or {})}).move(x + .05, 0, dz)]
        HANG["shift"] = np.array([x + .05, 0, dz])
    return join(p)


# ---------------------------------------------------------------- the table. Swords: b blade, h hilt with options, look, s scabbard
S_ = dict
IRON_SHEATH = S_(cover=fine("steel", .42, .4), fit=fine("steel", .36), mouth=(3.2, "lip"), chape=None, end="drag", rings=(8, 34), ring=1.7, gap=.35, thick=.42, seam=False, k=2.7)


def _akan_cut(p, B):
    """openings near the hilt"""
    a = np.linspace(0, 2 * np.pi, 25)[:-1]
    o = plate(np.stack([13 + .8 * np.cos(a), .45 * np.sin(a) + .3], 1), 4, "steel")
    for x in (4.2, 8.4):
        o = o + plate([(x, -.9), (x + 1.3, -.9), (x + 2.4, 0.2), (x + 1.3, 1.3), (x, 1.3), (x + .9, .2)], 4, "steel")
    return pierce(p, o)


def _horns(p, B):
    """crescent end"""
    a = np.linspace(0, 2 * np.pi, 41)[:-1]
    return pierce(p, plate(np.stack([B.L + 3.4 + 5.6 * np.cos(a), 5.0 * np.sin(a)], 1), 6, "steel"))


def _ganja(B, m):
    o = curve([(-.3, 3.3), (-.3, 3.3), (.5, 3.2), (1.0, 1.6), (.9, 0), (1.2, -1.8), (1.4, -3.4), (.9, -4.9), (.9, -4.9), (.1, -4.2), (-.3, -2.4), (-.3, 0), (-.3, 3.3)], 50)[:-1]
    return join([plate(o, 1.05, m, bevel=.12), torus((2.2, 0, -3.4), .75, .2, m, (0, 1, 0), 18, 7)])


def _rings(n, y=.0, r=.8):
    def fn(B, m):
        k = np.linspace(.35, .85, n)
        q = np.stack([np.interp(k, B.s, B.B[:, j]) for j in (0, 1)], 1)
        return join([torus((a, 0, b + r * .45), r, .13, BRASS, (.35, 1, 0), 18, 7) for a, b in q])
    return fn


SWORDS = dict(
    # South Asia and Iran
    talwar=S_(b=S_(L=78, w=[(0, 3.3), (.6, 3.1), (.85, 2.9), (1, 2.6)], t=[(0, .6), (1, .28)], bend=[(0, 0), (.3, 4), (1, 44)], tip=(9, .9, 1.7), bevel=.3), look="wootz", h=(tulwar, {}), s=S_(cover="leather #2c1911", fit=KOFT_S, mouth=(5, "beads"), chape=(6, "lip", 2), end="button", rings=(8, 22))),
    firangi=S_(b=S_(L=86, w=[(0, 3.6), (1, 3.0)], t=[(0, .5), (1, .3)], tip=(7, .5, 1.6), sec="lens", edges=2, fuller=[(.4, .4, .5, 0, .5), (.6, .4, .5, 0, .5)]), h=(firangi, {}), s=S_(cover="velvet #5a1518", fit=KOFT, rings=(9, 26))),
    khanda=S_(b=S_(L=80, w=[(0, 4.4), (.3, 4.1), (.8, 5.6), (1, 5.6)], t=[(0, .55), (1, .3)], tip=(4, .5, 2.2), sec="lens", edges=2, bevel=.4), h=(firangi, S_(metal=KOFT_S)), s=S_(cover="velvet #3c1a3a", fit=KOFT_S, rings=(9, 26))),
    pata=S_(b=S_(L=92, w=[(0, 3.5), (1, 2.8)], t=[(0, .5), (1, .3)], tip=(7, .5, 1.6), sec="lens", edges=2, fuller=[(.5, .9, .45, 0, .55)]), h=(pata, {}), s=S_(cover="velvet #5a1518", fit=KOFT)),
    khyber=S_(b=S_(L=57, w=[(0, 5.6), (.08, 5.0), (.5, 3.6), (.88, 1.7), (1, 1.4)], t=[(0, .7), (1, .3)], tip=(9, .97, 1.15), spine=(.75, 1.15), bevel=.4), dz=-.75, h=(khyber, {}), s=S_(cover="leather #15110f", fit=ornate("brass", size=2.4), mouth=(6, "ribs"), chape=(12, "lip", 2), end="ball", thick=.42)),
    shamshir=S_(b=S_(L=83, w=[(0, 3.0), (.7, 2.6), (1, 1.9)], t=[(0, .55), (1, .25)], bend=[(0, 0), (.35, 8), (.7, 38), (1, 62)], tip=(12, .95, 1.4), bevel=.25), look="wootz", h=(shamshir, {}), s=S_(cover="leather #19130f", fit=KOFT, mouth=(4, "lip"), chape=(12, "lip", 3), rings=(9, 27))),
    pesh_kabz=S_(b=S_(L=29, w=[(0, 4.2), (.08, 3.0), (.6, 1.5), (1, .9)], t=[(0, .9), (1, .5)], tip=(5, .8, 1.1), spine=(.5, 1.2), bend=[(0, 0), (1, 8)], bevel=.3), look="wootz", h=(slab, S_(line="pesh", grip=IVORY, metal=KOFT, tang=KOFT, bolster=(1.6, .1, "lip"), pins=())), s=S_(cover="velvet #174034", fit=KOFT, mouth=(4, "lip"), chape=(5, "lip"), end="bud")),
    khanjar=S_(b=S_(L=24, w=[(0, 4.0), (.5, 3.4), (1, 2.4)], t=[(0, .8), (1, .45)], bend=[(0, -6), (.5, 14), (1, 52)], tip=(10, .5, 1.25), sec="diamond", edges=2, bevel=.3), look="wootz", h=(slab, S_(line=[(-6.2, 0, 1.2, 2.6, 2.4), (-5.4, 0, 1.3, 2.4, 2.4), (-3.4, 0, .95, 1.35), (0, 0, .9, 1.15), (2.6, 0, 1.0, 1.5), (4.3, 0, 1.15, 2.5, 2.4)], grip="horn #2b2018", metal=EMBOSS, tang=EMBOSS, pins=(.14, .8), pin=(EMBOSS, .5), strip=.6)), s=S_(cover="leather #3d2114", fit=EMBOSS, mouth=(4, "beads"), chape=(7, "beads"), end="onion", thick=.5, gap=.6)),
    jambiya=S_(b=S_(L=20, w=[(0, 4.6), (.5, 3.6), (1, 2.4)], t=[(0, .9), (1, .4)], bend=[(0, 0), (.45, 18), (1, 78)], tip=(9, .5, 1.25), sec="diamond", edges=2, bevel=.3), h=(slab, S_(line=[(-6.0, 0, 1.3, 3.0, 2.4), (-5.2, 0, 1.35, 2.7, 2.4), (-3.2, 0, 1.0, 1.3), (0, 0, .95, 1.1), (2.6, 0, 1.0, 1.4), (4.3, 0, 1.2, 2.7, 2.4)], grip="horn #4d3623", metal=EMBOSS, pins=(.12, .5, .86), pin=(EMBOSS, .55), strip=0)), s=S_(cover=EMBOSS, fit=EMBOSS, mouth=(5, "beads"), chape=(5, "beads"), end="ball", thick=.7, gap=.7, seam=False)),
    kukri=S_(b=S_(edge=[(0, -1.6), (3, -1.2), (3, -1.2), (10, -2.0), (17, -4.9), (24, -7.0), (30, -7.0), (35, -5.2)], back=[(0, 1.5), (8, 1.8), (13, 1.1), (13, 1.1), (20, -1.6), (28, -4.0), (35, -5.2)], t=[(0, .95), (.6, .75), (1, .3)], bevel=.55), look="satin", h=(slab, S_(line="kukri", grip="horn #1f1a17", metal=BRASS, tang=BRASS, pins=(), bolster=(1.3, .1, "lip"), cap=(.7, .1), strip=0)), s=S_(cover="leather #15110f", fit=BRASS, mouth=None, chape=(5, "lip"), end="ball", thick=.7, gap=.6)),
    # Ottoman, Arab, African
    kilij=S_(b=S_(L=75, w=[(0, 3.5), (.66, 3.3), (.74, 4.0), (.86, 3.9), (1, 3.3)], t=[(0, .6), (1, .28)], bend=[(0, 0), (.55, 12), (1, 46)], tip=(10, .8, 1.5), spine=(.5, .9), false_edge=.74), look="wootz", h=(pala, {}), s=S_(cover="leather #17120f", fit=EMBOSS, mouth=(7, "lip"), chape=(16, "lip"), rings=(10, 30))),
    pala=S_(b=S_(L=66, w=[(0, 3.9), (.5, 4.0), (.74, 5.4), (.88, 5.2), (1, 4.4)], t=[(0, .65), (1, .28)], bend=[(0, 0), (.45, 5), (.75, 28), (1, 52)], tip=(9, .85, 1.5), spine=(.65, 1.05), false_edge=.72), look=("wootz", S_(gold=.42)), h=(pala, S_(grip="horn #54402b", metal=GOLD, tang=GOLD)), s=S_(cover="velvet #651a1e", fit=GOLD, mouth=(8, "beads"), chape=(18, "lip"), rings=(11, 30), widen=[(0, 0), (.6, .2), (1, 0)])),
    yatagan=S_(b=S_(L=60, w=[(0, 3.4), (.4, 2.9), (.75, 3.3), (1, 2.8)], t=[(0, .6), (1, .3)], bend=[(0, 2), (.35, -13), (.7, -3), (1, 12)], tip=(8, .9, 1.6), spine=(.5, .85)), look=("old", S_(gold=.55)), h=(yatagan, {}), s=S_(cover="leather #1c1512", fit=EMBOSS, mouth=(9, "beads"), chape=(12, "beads", 3), end="bud")),
    nimcha=S_(b=S_(L=80, w=[(0, 3.3), (.7, 3.0), (1, 2.6)], t=[(0, .55), (1, .28)], bend=[(0, 0), (.4, 5), (1, 28)], tip=(8, .9, 1.7), fuller=[(.82, .32, .6, 0, .85), (.68, .32, .6, 0, .85)]), h=(nimcha, {}), s=S_(cover="leather #131010", fit=EMBOSS, mouth=(3, "lip"), zones=[(3, 13, "velvet #7a1a1c", .06), (38, 70, ornate("gold", "#141113", size=4), .05)], rings=(13.5, 34), chape=(8, "lip"), end="button")),
    kattara=S_(b=S_(L=82, w=[(0, 4.3), (.8, 3.9), (1, 3.6)], t=[(0, .45), (1, .25)], tip=(4.5, .5, 2.), sec="lens", edges=2, fuller=[(.5, .4, .5, 0, .42), (.34, .4, .5, 0, .38), (.66, .4, .5, 0, .38)]), h=(kattara, {}), s=S_(cover="leather #5d2618", fit=EMBOSS, mouth=(3, "beads"), chape=(4, "lip"), rings=(9, 24), lines=5, end="square")),
    takouba=S_(b=S_(L=78, w=[(0, 4.6), (1, 3.9)], t=[(0, .45), (1, .25)], tip=(8, .5, 1.8), sec="lens", edges=2, fuller=[(.5, .5, .5, 0, .6), (.33, .45, .5, 0, .5), (.67, .45, .5, 0, .5)]), look="dark", h=(takouba, {}), s=S_(cover=carved("#6a2418", "bl_chip", 7, .5, .55, "#2a1712"), fit=BRASS, mouth=(6, "ribs"), chape=(14, "ribs"), rings=(9, 21), end="square", widen=[(0, .1), (.8, .1), (.92, .5), (1, 1.0)])),
    kaskara=S_(b=S_(L=90, w=[(0, 5.0), (1, 4.2)], t=[(0, .45), (1, .25)], tip=(9, .5, 1.8), sec="lens", edges=2, fuller=[(.5, 1.5, .35, 0, .6)]), look="dark", h=(kaskara, {}), s=S_(cover="leather #4a2516", fit="leather #2c1610", mouth=(5, "lip"), chape=None, end="square", rings=(), widen=[(0, .2), (.8, .1), (.9, .8), (.96, 1.6), (1, 1.0)], lines=3)),
    shotel=S_(b=S_(L=90, w=[(0, 2.9), (.5, 3.1), (.85, 2.7), (1, 2.1)], t=[(0, .55), (1, .35)], bend=[(0, 0), (.25, 3), (.6, 48), (1, 118)], tip=(15, .5, 1.25), sec="diamond", edges=2, bevel=.25), look="dark", h=(spool, {}), s=S_(cover="leather #5b2919", fit="leather #3a190f", mouth=(3, "lip"), chape=(5, "lip"), wraps=[(10, 12, "leather #7a3a22", .5, "strip"), (30, 32, "leather #7a3a22", .5, "strip")])),
    gurade=S_(b=S_(L=80, w=[(0, 3.3), (1, 2.7)], t=[(0, .6), (1, .3)], bend=[(0, 0), (.4, 8), (1, 40)], tip=(9, .85, 1.6), fuller=[(.7, .9, .5, 0, .8)]), h=(slab, S_(line="nimcha", grip="horn #221b16", metal=SILVER, guard=S_(lo=4, hi=4, ends="ball", r=.5, bow=.6, lang=(1.8, 3, .8), th=2.1), bow=[(4.5, -1.2), (4.1, -3.4), (2.5, -4.6), (-.5, -4.8), (-3.4, -4.3), (-5.0, -3.3), (-5.35, -2.4)])), s=S_(cover="velvet #6a1a1c", fit=EMBOSS, mouth=(7, "beads"), chape=(14, "beads"), rings=(9, 26), end="ball")),
    akrafena=S_(b=S_(L=50, w=[(0, 3.4), (.25, 4.6), (.7, 8.2), (.9, 8.6), (1, 8.0)], t=[(0, .6), (1, .28)], bend=[(0, 0), (1, 24)], tip=(5, .95, 1.8), sec="flat", bevel=.35), look=("dark", S_(black=.85)), h=(akrafena, {}), cut=_akan_cut),
    afena=S_(b=S_(L=46, w=[(0, 3.0), (.3, 3.8), (.75, 6.6), (.9, 6.4), (1, 5)], t=[(0, .6), (1, .28)], bend=[(0, 0), (1, 34)], tip=(7, .85, 1.6), bevel=.35), look="dark", h=(akrafena, S_(end="lion")), s=S_(cover=cowhide("#b98a4c", "#2a1a10", .3, .12), fit=GOLD, mouth=(4, "beads"), chape=(5, "beads"), seam=False)),
    lunda=S_(b=S_(L=52, w=[(0, 5.4), (.12, 4.8), (.72, 7.4), (.88, 6.6), (1, 5)], t=[(0, .6), (1, .3)], tip=(10, .5, 1.45), sec="lens", edges=2, bevel=.5, fuller=[(.5, .5, .5, .05, .8), (.40, .3, .5, .05, .7), (.60, .3, .5, .05, .7)]), look="dark", h=(congo, {}), s=S_(cover=carved("#4a2a18", "bl_chip", 9, .9), fit="rope #8a6a3c", mouth=None, chape=None, wraps=[(3, 7, "rope #a08050", .45, "cord"), (40, 44, "rope #a08050", .45, "cord")], end="square", seam=False, thick=.7, gap=.7)),
    ikakalaka=S_(b=S_(L=46, w=[(0, 7.0), (.12, 5.0), (.45, 5.2), (.8, 8.4), (.97, 13), (1, 13)], t=[(0, .6), (1, .3)], tip=(1.5, .5, 2.2), sec="lens", edges=2, bevel=.5, fuller=[(.5, .5, .5, 0, .8), (.38, .35, .5, 0, .8), (.62, .35, .5, 0, .8)]), look="dark", h=(congo, S_(metal=BRASS)), cut=_horns),
    ngulu=S_(b=S_(edge=[(0, -1.7), (10, -1.8), (17, -3.4), (17, -3.4), (20, -1.2), (24, 3.4), (30, 6.8), (37, 7.6), (43, 5.2), (45, 1.6)], back=[(0, 1.7), (9, 2.4), (15, 5.2), (22, 10.4), (31, 13.6), (40, 13.0), (47, 8.4), (47.5, 3.0), (45, 1.6)], t=[(0, .6), (1, .3)], bevel=.5, sec="flat"), look="dark", h=(congo, {})),
    seme=S_(b=S_(L=50, w=[(0, 2.2), (.4, 2.8), (.78, 5.0), (.9, 4.4), (1, 3)], t=[(0, .6), (1, .35)], tip=(9, .5, 1.5), sec="diamond", edges=2, bevel=.3), look="dark", h=(stick, S_(grip="leather #5a2016", metal=IRON, L=11, r=(1.1, 1.3), wrap="leather #5a2016", swell=1.25)), s=S_(cover="leather #8c1f1a", fit="leather #6a1612", mouth=(2, "lip"), chape=None)),
    machete=S_(b=S_(L=54, w=[(0, 4.2), (.75, 5.6), (1, 5.4)], t=[(0, .32), (1, .2)], tip=(8, .8, 1.9), sec="flat", bevel=.5), look="dark", h=(slab, S_(line="machete", grip="wood #3a2416", metal=BRASS, tang=IRON, pins=(.24, .46, .66, .86), strip=.32)), s=S_(cover="leather #4b2d1a", fit="leather #38200f", mouth=(4, "lip"), chape=(3, "lip"), end="square", thick=.3, studs=(BRASS, 5, .25))),
    panga=S_(b=S_(L=44, w=[(0, 4.0), (.4, 5.0), (.8, 7.6), (.92, 7.4), (1, 6)], t=[(0, .4), (1, .22)], tip=(7, .97, 1.5), sec="flat", bevel=.6), look="forged", h=(stick, S_(grip="oldwood", metal=IRON, wrap=None))),
    bush_knife=S_(b=S_(L=40, w=[(0, 3.6), (.7, 6.4), (1, 6)], t=[(0, .4), (1, .22)], tip=(6, .7, 1.9), sec="flat", bevel=.55), look="forged", h=(stick, S_(grip="wood #4c3220", metal=IRON, wrap="rope #7a5f38", L=13))),
    # East and Southeast Asia
    katana=S_(b=S_(L=71, w=[(0, 3.1), (.96, 2.25), (1, 2.25)], t=[(0, .72), (1, .5)], bend=[(0, 0), (1, 12)], tip=(3.6, 1., 1.9), sec="ridge", bevel=.05), look="hamon", h=(katana_hilt, {}), s=(saya, {})),
    wakizashi=S_(b=S_(L=47, w=[(0, 2.9), (1, 2.2)], t=[(0, .68), (1, .5)], bend=[(0, 0), (1, 9)], tip=(3.4, 1., 1.9), sec="ridge", bevel=.05), look="hamon", h=(katana_hilt, S_(L=15.5, r=(1.05, 1.5))), s=(saya, S_(cord=None))),
    tanto=S_(b=S_(L=26, w=[(0, 2.6), (1, 2.1)], t=[(0, .6), (1, .4)], bend=[(0, 0), (1, 3)], tip=(4, 1., 1.8), bevel=.05), look="hamon", h=(katana_hilt, S_(L=11, r=(1., 1.4), guard=tsuba(r=2.7, holes=None))), s=(saya, S_(cord=None))),
    gunto=S_(b=S_(L=66, w=[(0, 3.0), (1, 2.2)], t=[(0, .7), (1, .5)], bend=[(0, 0), (1, 11)], tip=(3.4, 1., 1.9), sec="ridge", bevel=.05), look="hamon", h=(katana_hilt, S_(L=23, ito="cotton #5a4a30", metal=BRASS, guard=tsuba("mokko", 3.9, .5, BRASS, None))), s=S_(cover="paint #4a4630", fit=BRASS, gap=.42, thick=.5, k=2.2, mouth=(1.2, "lip"), chape=(4, "lip"), rings=(8,), end="dome", seam=False)),
    dao=S_(b=S_(L=72, w=[(0, 3.7), (.7, 3.5), (1, 2.9)], t=[(0, .75), (1, .3)], bend=[(0, 0), (.45, 6), (1, 28)], tip=(9, .85, 1.6), fuller=[(.80, .5, .55, 0, .8), (.66, .4, .5, 0, .7)]), h=(dao_hilt, {}), s=S_(cover="ornate_ray", fit=ornate("brass", size=2.4), mouth=(6, "lip"), chape=(8, "lip"), rings=(9, 26))),
    niuweidao=S_(b=S_(L=66, w=[(0, 3.8), (.5, 4.8), (.8, 7.4), (.9, 7.2), (1, 6)], t=[(0, .6), (1, .22)], bend=[(0, 0), (.5, 3), (1, 26)], tip=(10, .97, 1.6), bevel=.5), look="dark", h=(dao_hilt, S_(sash="cotton #a3231d", cord="cotton #7c1c18"))),
    dadao=S_(b=S_(L=54, w=[(0, 4.8), (.5, 6.2), (.86, 9.0), (1, 9)], t=[(0, .8), (1, .28)], bend=[(0, 0), (1, 7)], tip=(9, 1., 1.3), bevel=.7, fuller=[(.86, .5, .5, 0, .6)]), look="dark", h=(dao_hilt, S_(L=24, cord="cotton #8a7a5c", guard="s", pommel="ring", cant=1.0, sash="cotton #a8221c", wrap="plain")), s=S_(cover="canvas #6b6a4a", fit="leather #3a2415", mouth=(3, "lip"), chape=None, end="square", thick=.25)),
    jian=S_(b=S_(L=74, w=[(0, 3.3), (1, 2.3)], t=[(0, .75), (1, .4)], tip=(6, .5, 1.3), sec="diamond", edges=2, bevel=.2), look="bright", h=(jian_hilt, {}), s=S_(cover="ornate_ray", fit=ornate("brass", size=2.4), mouth=(6, "lip"), chape=(8, "lip"), rings=(9, 26))),
    guom=S_(b=S_(L=62, w=[(0, 3.0), (1, 2.7)], t=[(0, .6), (1, .3)], bend=[(0, 0), (1, 16)], tip=(6, .95, 1.6), fuller=[(.75, .5, .5, 0, .7)]), h=(dao_hilt, S_(L=20, cord="silk #6a2a22", metal=ornate("brass", size=2), wrap="plain", cant=.6)), s=S_(cover="lacquer #5a1512", fit=ornate("silver", size=2.4), mouth=(5, "beads"), chape=(6, "beads"), seam=False, zones=[(28, 33, ornate("silver", size=2.4), .08)])),
    kris=S_(b=S_(L=38, w=[(0, 6.6), (.05, 5.0), (.13, 2.9), (.5, 2.3), (.9, 1.8), (1, 1.5)], t=[(0, .95), (.2, .7), (1, .3)], wave=(11, .72), tip=(6, .5, 1.25), sec="diamond", edges=2, bevel=.2, rows=110), look="pamor", h=(kris_hilt, {}), s=(kris_sheath, {}), more=_ganja),
    golok=S_(b=S_(L=38, w=[(0, 3.6), (.6, 5.0), (.85, 5.4), (1, 4)], t=[(0, .6), (1, .3)], bend=[(0, 0), (1, 8)], tip=(8, .9, 1.6), bevel=.5), look="dark", h=(stick, S_(grip="wood #3a2114", metal=fine("brass", .4), end="parrot", L=12)), s=S_(cover="wood #5b3a22", fit="wood #38200f", mouth=(4, "lip"), chape=None, end="square", seam=False, thick=.8, gap=.7, wraps=[(12, 14, "rope #a58a55", .35, "cord"), (24, 26, "rope #a58a55", .35, "cord")])),
    klewang=S_(b=S_(L=54, w=[(0, 3.2), (.7, 4.8), (.88, 5.2), (1, 4)], t=[(0, .55), (1, .28)], bend=[(0, 0), (1, 6)], tip=(8, .3, 1.7), bevel=.45), look="dark", h=(stick, S_(grip="horn #241c17", metal=EMBOSS, end="dragon", L=12))),
    bolo=S_(b=S_(L=40, w=[(0, 3.0), (.3, 3.6), (.72, 6.4), (.88, 5.6), (1, 4)], t=[(0, .55), (1, .28)], tip=(10, .75, 1.5), bevel=.5), look="dark", h=(stick, S_(grip="horn #3b2b1e", metal=BRASS, L=12, bend=.8, swell=1.25, wrap=None)), s=S_(cover="wood #6a4526", fit="rope #a58a55", mouth=None, chape=None, end="square", seam=False, thick=.7, gap=.6, wraps=[(3, 6, "rope #a58a55", .35, "cord"), (18, 20, "rope #a58a55", .35, "cord"), (33, 36, "rope #a58a55", .35, "cord")])),
    # Europe and America
    rapier=S_(b=S_(L=104, w=[(0, 2.2), (.6, 1.7), (1, 1.1)], t=[(0, .6), (1, .4)], tip=(6, .5, 1.3), sec="diamond", edges=2, bevel=.2, fuller=[(.5, .5, .5, 0, .25)]), look="bright", h=(rapier, {}), s=S_(cover="leather #17120f", fit=STEEL_M, mouth=(3, "lip"), chape=(6, "lip"), end="button", gap=.25, thick=.28)),
    rapier_swept=S_(b=S_(L=102, w=[(0, 2.6), (.6, 2.0), (1, 1.3)], t=[(0, .6), (1, .4)], tip=(6, .5, 1.3), sec="diamond", edges=2, bevel=.2, fuller=[(.5, .6, .5, 0, .3)]), look="bright", h=(rapier, S_(kind="swept")), s=S_(cover="leather #17120f", fit=STEEL_M, mouth=(3, "lip"), chape=(6, "lip"), end="button", gap=.25, thick=.28)),
    smallsword=S_(b=S_(L=80, w=[(0, 2.2), (.25, 1.5), (1, .8)], t=[(0, .75), (1, .4)], tip=(5, .5, 1.2), sec="hollow", edges=2, bevel=.1), look=("bright", S_(blue=.0)), h=(smallsword, {}), s=S_(cover="leather #131010", fit=SILVER, mouth=(5, "lip"), chape=(8, "lip"), end="button", gap=.22, thick=.25, rings=(2.5, 14))),
    mortuary=S_(b=S_(L=86, w=[(0, 3.5), (1, 2.7)], t=[(0, .5), (1, .3)], tip=(6, .5, 1.6), sec="lens", edges=2, fuller=[(.4, .35, .5, 0, .3), (.6, .35, .5, 0, .3)]), h=(basket, S_(kind="mortuary")), s=S_(cover="leather #1d1510", fit=IRON, mouth=(3, "lip"), chape=(7, "lip"), end="button")),
    basket_hilt=S_(b=S_(L=84, w=[(0, 3.9), (1, 3.1)], t=[(0, .5), (1, .3)], tip=(7, .5, 1.6), sec="lens", edges=2, fuller=[(.5, .35, .5, 0, .6), (.35, .3, .5, 0, .4), (.65, .3, .5, 0, .4)]), h=(basket, {}), s=S_(cover="leather #161110", fit=BRASS, mouth=(4, "lip"), chape=(8, "lip"), end="button")),
    sabre_1796=S_(b=S_(L=83, w=[(0, 3.8), (.8, 4.0), (1, 4.1)], t=[(0, .85), (1, .25)], bend=[(0, 0), (.3, 4), (1, 32)], tip=(6.5, .93, 1.9), fuller=[(.60, 2.0, .6, 0, .84)]), look="satin", h=(sabre, S_(metal=fine("steel", .4), guard="stirrup", lang=(4.4, 1.0))), s=IRON_SHEATH),
    sabre_an11=S_(b=S_(L=87, w=[(0, 3.6), (.8, 3.4), (1, 3.1)], t=[(0, .85), (1, .3)], bend=[(0, 0), (.3, 4), (1, 26)], tip=(7, .9, 1.8), fuller=[(.58, 1.7, .6, 0, .85), (.88, .35, .5, 0, .8)]), look="satin", h=(sabre, S_(branches=2, lang=(3.2, .9))), s=IRON_SHEATH),
    pallasch_an13=S_(b=S_(L=96, w=[(0, 3.7), (.8, 3.2), (1, 2.9)], t=[(0, .85), (1, .35)], tip=(7, .6, 1.6), fuller=[(.36, 1.0, .6, 0, .9), (.72, 1.0, .6, 0, .9)]), look="satin", h=(sabre, S_(branches=3)), s=IRON_SHEATH),
    pallasch=S_(b=S_(L=90, w=[(0, 3.9), (1, 3.3)], t=[(0, .8), (1, .35)], tip=(7, .8, 1.7), fuller=[(.55, 1.8, .6, 0, .86)]), look="satin", h=(sabre, S_(metal=fine("steel", .4), guard="bowl", bowl=(-70, 70))), s=IRON_SHEATH),
    pallasch_eagle=S_(b=S_(L=90, w=[(0, 3.9), (1, 3.3)], t=[(0, .8), (1, .35)], tip=(7, .8, 1.7), fuller=[(.55, 1.8, .6, 0, .86)]), h=(sabre, S_(head="eagle", branches=3)), s=S_(cover="leather #161110", fit=BRASS, mouth=(9, "lip"), chape=(16, "lip"), rings=(7, 30), end="drag")),
    sabre_hussar=S_(b=S_(L=82, w=[(0, 3.6), (.8, 3.5), (1, 3.2)], t=[(0, .8), (1, .28)], bend=[(0, 0), (.3, 5), (1, 36)], tip=(8, .9, 1.7), fuller=[(.62, 1.6, .6, 0, .82)]), h=(sabre, S_(guard="stirrup", lang=(4.0, .8), width=.55)), s=S_(cover="leather #15110f", fit=BRASS, mouth=(12, "lip"), chape=(30, "lip"), rings=(9, 34), zones=[(24, 40, BRASS, .1)], end="drag", thick=.5, gap=.5)),
    szabla=S_(b=S_(L=84, w=[(0, 3.3), (.7, 3.2), (.8, 3.5), (1, 3.0)], t=[(0, .8), (1, .28)], bend=[(0, 0), (.3, 4), (1, 40)], tip=(9, .85, 1.6), fuller=[(.7, 1.0, .6, 0, .72)], false_edge=.76), h=(slab, S_(line="pala", grip="leather #17120f", metal=BRASS, tang=BRASS, guard=S_(lo=5, hi=6, ends="ball", r=.55, lang=(3, 4.5, .8), th=2.1), bow=[(4.5, -1.5), (4.3, -4.2), (3.0, -5.2), (-2, -5.4), (-5.3, -4.2), (-6.0, -3.2)], pins=(.6,))), s=S_(cover="leather #17120f", fit=BRASS, mouth=(8, "lip"), chape=(14, "lip"), rings=(6, 28), end="drag")),
    shashka=S_(b=S_(L=80, w=[(0, 3.3), (.8, 3.1), (1, 2.8)], t=[(0, .6), (1, .3)], bend=[(0, 0), (1, 17)], tip=(8, .9, 1.7), fuller=[(.80, .45, .6, 0, .85), (.62, .8, .5, 0, .85)]), h=(shashka, {}), s=S_(cover="leather #14100e", fit=ornate("silver", "#141414", size=2.0), mouth=(9, "lip"), chape=(9, "lip"), rings=(6, 24), end="button")),
    shashka_1881=S_(b=S_(L=86, w=[(0, 3.4), (1, 3.0)], t=[(0, .75), (1, .3)], bend=[(0, 0), (1, 17)], tip=(8, .85, 1.7), fuller=[(.66, 1.5, .6, 0, .84)]), look="satin", h=(sabre, S_(grip="wood #3a2114", guard="stirrup", width=.5, back=0, pitch=1.0)), s=S_(cover="leather #14100e", fit=BRASS, mouth=(5, "lip"), chape=(8, "lip"), rings=(9, 30), end="dome")),
    sabre_1860=S_(b=S_(L=88, w=[(0, 2.7), (.8, 2.5), (1, 2.2)], t=[(0, .8), (1, .3)], bend=[(0, 0), (1, 20)], tip=(7, .9, 1.8), fuller=[(.60, 1.1, .6, 0, .84), (.88, .3, .5, 0, .75)]), look="satin", h=(sabre, S_(branches=2)), s=IRON_SHEATH),
    sabre_1908=S_(b=S_(L=89, w=[(0, 2.5), (1, 1.7)], t=[(0, .9), (1, .45)], tip=(5, .6, 1.4), fuller=[(.5, .8, .6, 0, .75)], bevel=.2), look="satin", h=(sabre, S_(metal=fine("steel", .45), grip="horn #2a1d14", guard="bowl", bowl=(-88, 88), back=.7, quill=None)), s={**IRON_SHEATH, "cover": "leather #6b4526"}),
    cutlass=S_(b=S_(L=68, w=[(0, 3.9), (1, 3.5)], t=[(0, .7), (1, .3)], bend=[(0, 0), (1, 6)], tip=(8, .75, 1.7), fuller=[(.7, .8, .4, 0, .8)]), look="dark", h=(shell_hilt, {}), s=S_(cover="leather #17120f", fit=BRASS, mouth=(5, "lip"), chape=(7, "lip"), end="button")),
    briquet=S_(b=S_(L=60, w=[(0, 3.7), (1, 3.3)], t=[(0, .8), (1, .3)], bend=[(0, 0), (1, 14)], tip=(7, .85, 1.8), bevel=.3), look="satin", h=(briquet, {}), s=S_(cover="leather #131010", fit=BRASS, mouth=(5, "lip"), chape=(8, "lip"), end="button")),
    espada_ancha=S_(b=S_(L=50, w=[(0, 4.0), (1, 3.6)], t=[(0, .55), (1, .3)], bend=[(0, 0), (1, 5)], tip=(9, .8, 1.6), fuller=[(.8, .5, .5, 0, .7)]), look="dark", h=(slab, S_(line="shashka", grip="horn #2a1f18", metal=IRON, tang=IRON, bow=[(4.4, -1.0), (4.3, -3.6), (3.0, -4.8), (-1, -5.0), (-4.6, -4.3), (-6.9, -2.2)], guard=S_(lo=2.5, hi=3.0, ends="ball", r=.6, lang=(1, 3, .9), th=1.9))), s=S_(cover=carved("#5a3018", "bl_scroll", 6, .5, .6), fit="leather #38200f", mouth=(4, "lip"), chape=(4, "lip"))),
    # knives and daggers
    bowie=S_(b=S_(edge=[(0, -1.7), (0, -1.7), (4, -1.9), (14, -2.0), (20, -1.4), (25, 1.0)], back=[(0, 1.9), (15, 1.9), (15, 1.9), (18, 1.2), (22, .9), (25, 1.0)], t=[(0, .55), (1, .3)], bevel=.5), look="old", h=(slab, S_(line="straight", grip="bone #b9a274", metal=BRASS, tang=STEEL_M, guard=S_(lo=3.4, hi=3.4, w=.8, t=.3, ends="ball", r=.45, mid=1.3), pins=(.25, .5, .75), cap=(.8, .06))), s=S_(cover="leather #5a3620", fit=BRASS, mouth=(3, "lip"), chape=(3, "lip"), end="button", studs=(BRASS, 3, .2))),
    facon=S_(b=S_(L=32, w=[(0, 3.2), (.7, 2.7), (1, 2)], t=[(0, .5), (1, .3)], tip=(8, .8, 1.5), bevel=.35), look="bright", h=(stick, S_(grip=ornate("silver", size=2), metal=ornate("gold", size=2), L=11.5, r=(.9, 1.3), ferrule=1.4, end="cap", swell=1.05)), s=S_(cover=ornate("silver", size=2.4), fit=ornate("gold", size=2), mouth=(3, "beads"), chape=(4, "beads"), end="ball", seam=False)),
    corvo=S_(b=S_(edge=[(0, -1.6), (8, -1.7), (14, -2.8), (18, -5.6), (19.4, -8.6)], back=[(0, 1.6), (8, 1.7), (15, .9), (19.6, -1.8), (21, -5), (19.4, -8.6)], t=[(0, .5), (1, .3)], bevel=.4), h=(slab, S_(line="knife", grip="horn #2b2019", metal=BRASS, tang=BRASS, bolster=(1.2, .1, "lip"))), s=S_(cover="leather #4a2a18", fit=BRASS, mouth=(3, "lip"), chape=None)),
    tlingit_dagger=S_(b=S_(L=36, w=[(0, 3.0), (.12, 5.0), (.6, 4.0), (1, 2.4)], t=[(0, .8), (1, .4)], tip=(9, .5, 1.35), sec="diamond", edges=2, bevel=.3, fuller=[(.32, .5, .4, .06, .7), (.68, .5, .4, .06, .7)]), look=("old", S_(patina=.6)), h=(stick, S_(grip="leather #6d5238", metal=fine("copper", .4, .5), L=10.5, r=(.95, 1.25), wrap="leather #6d5238", ferrule=1.2)),
                    more=lambda B, m: join([Blade(15, [(0, 2.8), (.2, 4.8), (1, 2.6)], [(0, .8), (1, .4)], tip=(7, .5, 1.35), sec="diamond", edges=2, bevel=.3, fuller=[(.32, .5, .4, .06, .6), (.68, .5, .4, .06, .6)]).part(m).rot("z", 180).move(-10.4)])),
    plains_knife=S_(b=S_(L=19, w=[(0, 3.2), (.6, 3.0), (1, 2.4)], t=[(0, .35), (1, .22)], tip=(6, .85, 1.6), sec="flat", bevel=.5), look="dark", h=(slab, S_(line="straight", grip="wood #4d2f1c", metal=BRASS, tang=IRON, pins=(.2, .5, .8), strip=.3)), s=S_(cover="leather #8c6a42", fit="leather #6f4d2c", mouth=(3, "lip"), chape=None, thick=.3, gap=.6, end="square", studs=(BRASS, 1.5, .22))),
    kindjal=S_(b=S_(L=40, w=[(0, 4.6), (.75, 4.0), (1, 3)], t=[(0, .7), (1, .4)], tip=(12, .5, 1.3), sec="lens", edges=2, fuller=[(.36, .9, .6, 0, .7), (.70, .5, .5, 0, .6)]), h=(slab, S_(line=[(-6.2, 0, .8, 1.3), (-5.2, 0, .95, 2.0), (-3.6, 0, .8, 1.2), (0, 0, .8, 1.05), (2.6, 0, .85, 1.3), (4.4, 0, .95, 2.4)], grip=HORN, metal=ornate("silver", "#141414", size=2), tang=ornate("silver", "#141414", size=2), pins=(.16, .85), pin=(ornate("silver", "#141414", size=2), .6), strip=.4)), s=S_(cover="leather #14100e", fit=ornate("silver", "#141414", size=2), mouth=(6, "lip"), chape=(9, "lip"), end="ball", rings=(4,))),
    trench_knife=S_(b=S_(L=17, w=[(0, 2.3), (.7, 2.2), (1, 1.6)], t=[(0, .5), (1, .35)], tip=(5, .5, 1.4), sec="diamond", edges=2, bevel=.3), look="blued", h=(knuckles, {}), s=S_(cover="paint #39402c", fit=IRON, mouth=(1.5, "lip"), chape=None, seam=False)),
    trench_knife_1917=S_(b=S_(L=22, w=[(0, 1.5), (1, .7)], t=[(0, 1.4), (1, .6)], tip=(4, .5, 1.1), sec="diamond", edges=2, bevel=.05), look="blued", h=(knuckles, S_(kind=1917)), s=S_(cover="leather #5c3d22", fit=IRON, mouth=(2, "lip"), chape=(2, "lip"))),
    fighting_knife=S_(b=S_(edge=[(0, -1.45), (12, -1.5), (15.5, -.9), (18, .5)], back=[(0, 1.45), (11, 1.45), (11, 1.45), (13.5, .8), (18, .5)], t=[(0, .42), (1, .3)], bevel=.45, fuller=[(.68, .4, .5, 0, .5)]), look="park", h=(stick, S_(grip="leather #5a3820", metal=fine("park", .5), L=11.4, r=(1.1, 1.4), ferrule=.5, end="cap", wrap=None)), s=S_(cover="leather #7a5230", fit="leather #5c3a20", mouth=(3, "lip"), chape=None, end="square", studs=(BRASS, 2.5, .15))),
    commando_dagger=S_(b=S_(L=17.5, w=[(0, 2.2), (.6, 1.9), (1, 1.2)], t=[(0, .6), (1, .35)], tip=(8, .5, 1.25), sec="diamond", edges=2, bevel=.1), look="blued", h=(slab, S_(line=[(-6.4, 0, .75, .75), (-5.6, 0, .72, .72), (-2.0, 0, 1.0, 1.0), (1.0, 0, 1.08, 1.08), (4.3, 0, .72, .72)], grip=fine("brass", .5, .6), metal=fine("park", .5), strip=0, pins=(), guard=S_(lo=2.6, hi=2.6, w=.7, t=.22, ends=None, mid=1.1, tip=1.))), s=S_(cover="leather #4a2d1a", fit=BRASS, mouth=(2, "lip"), chape=(2, "lip"), end="button")),
    puukko=S_(b=S_(L=11, w=[(0, 2.1), (1, 1.9)], t=[(0, .4), (1, .3)], tip=(4, .95, 1.6), sec="flat", bevel=.8), look="satin", h=(stick, S_(grip="birch", metal=BRASS, L=11, r=(1.0, 1.35), ferrule=.8, end="cap", swell=1.08)), s=S_(cover="leather #4a2d1a", fit="leather #38200f", mouth=(3, "lip"), chape=None)),
    bayonet_98=S_(b=S_(L=25, w=[(0, 2.5), (1, 2.3)], t=[(0, .5), (1, .3)], tip=(5, .8, 1.7), fuller=[(.6, .8, .5, 0, .75)]), look="blued", h=(slab, S_(line="straight", grip="wood #4a2f1c", metal=fine("blued", .4), tang=fine("blued", .4), pins=(.35, .7), guard=S_(lo=1.8, hi=2.8, w=.8, t=.32, ends=None, mid=1.1, tip=1.), cap=(1.6, .05), strip=.5)), s=S_(cover=fine("blued", .45), fit=fine("blued", .45), mouth=(1.2, "lip"), chape=None, end="ball", seam=False)),
)


# ---------------------------------------------------------------- feathers, fur, flags, bells
def plume(l=22., w=5., mat="feather #e6dfce tip=#2a201a", bend=.12, base=.2, n=12, twist=0.):
    """one feather along +X from the origin, bent towards -Z"""
    t = np.linspace(0, 1, n)
    h = w / 2 * table([(0, .02), (base * .7, .03), (base * 1.15, .55), (.5, 1), (.82, .9), (1, .12)], t)
    v = np.linspace(-1, 1, 5)
    c, s_ = np.cos(np.radians(twist) * t)[:, None], np.sin(np.radians(twist) * t)[:, None]
    y, z = v[None] * h[:, None], .10 * np.abs(v)[None] * h[:, None]
    P = np.stack([(l * t)[:, None] - np.abs(v)[None] * h[:, None] * .30 * t[:, None], y * c - z * s_, y * s_ + z * c - (bend * l * t ** 2)[:, None]], -1)
    a = picture_uv(grid(P, mat=mat, uv=np.stack(np.broadcast_arrays(t[:, None], v[None]), -1)))
    q = np.stack([l * t * .985, 0 * t, .04 - bend * l * t ** 2], 1)
    return a + tube(q, .10 * (1 - .8 * t) + .012, 5, "horn #cbbf9f")


def feathers(P, D, l=22., w=5., mat="feather #e6dfce tip=#2a201a", bend=.12, seed=0, tie="leather #7a4a2a", up=(0, 0, 1)):
    """feathers at points P in directions D (each a little different), tied with a thong"""
    g, out = np.random.default_rng(seed), []
    for p, d in zip(np.asarray(P, float), np.asarray(D, float)):
        d = d / np.linalg.norm(d) + g.normal(0, .06, 3)
        q = plume(l * g.uniform(.86, 1.06), w * g.uniform(.9, 1.08), mat, bend * g.uniform(.3, 1.6), twist=g.uniform(-25, 25)).rot("x", g.uniform(-30, 30))
        out.append(q.aim(p, p + d, up if abs(d @ np.asarray(up, float)) < .95 * np.linalg.norm(d) else (1, 0, 0)))
        out.append(tube([p - d * .3, p + d * 1.8], [.22, .17], 6, tie))
    return join(out)


def fur(S, x0, x1, mat="hair #4a2f1c", l=2.4, n=500, r=.05, lean=-.9, seed=0, out=0., down=(-1, 0, 0), droop=.25, a=None, base=True):
    """hair round a Stem between two places (cm along x): otter and dog skin, goat hair rings, horsehair tufts"""
    g = np.random.default_rng(seed)
    t0, t1 = S.x(x0), S.x(x1)
    t, ang = g.uniform(t0, t1, n), g.uniform(*(a or (0, 360)), n)
    P, N = S.surf(t, ang, out)
    _, T, _ = S.at(t)
    D = N + lean * np.stack([T[:, 0], 0 * t, T[:, 1]], 1)
    p = strands(P, D, l, r, droop, mat, 5, .22, .12, seed, down)
    return p + S.skin(mat, t0, t1, 6, 14, out + .06, (.05, .05)) if base else p


def pennon(hoist=32., fly=62., kind="swallow", top="wool #b3231f", low="wool #e6e0d2", wave=1., droop=.3, seed=0, n=30, m=8, notch=.36, ties=3):
    """lance flag: hoist along +X from the origin, flying to +Z, falling to -X. kind: swallow, point, square, tails (long streamers)"""
    g = np.random.default_rng(seed)
    ph = g.uniform(0, 6, 3)
    u = np.linspace(0, 1, n)[:, None]
    out = []
    for a, b, c in ((.5, 1., top), (0., .5, low)):
        v = np.linspace(a, b, m)[None]
        k = np.abs(2 * v - 1)
        f = dict(swallow=1 - notch * (1 - k), point=1 - .97 * k, square=1 + 0 * k, tails=1 - .75 * (1 - k))[kind]
        q = u * f * fly
        s_ = q / fly
        x = v * hoist * (1 - .10 * s_) - droop * fly * .5 * s_ ** 1.5 + .05 * hoist * s_
        y = wave * fly * (.040 * np.sin(s_ * 8 + v * 1.4 + ph[0]) * s_ ** .6 + .016 * np.sin(s_ * 17 + v * 3 + ph[1]) * s_ + .02 * np.sin(v * 6 + ph[2]) * s_)
        z = 1.6 + q * (1 - .10 * droop) * (1 - .04 * wave)
        out.append(grid(np.stack(np.broadcast_arrays(x, y, z), -1), mat=c).solid(.12, 0))
    e = np.linspace(0, hoist, 3)
    out.append(tube(np.stack([e, 0 * e, 0 * e + 1.65], 1), .22, 6, low if kind == "point" else top))
    for x in np.linspace(hoist * .06, hoist * .94, ties):
        out.append(torus((x, 0, .1), 1.7, .16, "cotton #cfc6ae", (1, 0, 0), 18, 6))
    return join(out)


def bell(r=1.1, mat=BRASS, kind="round"):
    """jingle or open bell hanging from the origin towards -Z"""
    if kind == "round":
        a = turned(mat, [(0, .15 * r), (.15 * r, .25 * r)] + [((1.2 - math.cos(q)) * r, math.sin(q) * r) for q in np.linspace(.45, 2.75, 9)] + [(2.1 * r, .1 * r), (1.9 * r, 0)], 16).rot("y", 90)
        return a + tube([(-.6 * r, 0, -2.18 * r), (0, 0, -2.24 * r), (.6 * r, 0, -2.18 * r)], .11 * r, 5, "plain #0d0b08") + torus((0, 0, .1 * r), .22 * r, .07 * r, mat, (0, 1, 0), 12, 5)
    a = turned(mat, [(0, .2 * r), (.15 * r, .55 * r), (.5 * r, .7 * r), (1.4 * r, .85 * r), (1.9 * r, 1.15 * r), (2.0 * r, 1.15 * r), (1.9 * r, 1.0 * r), (1.3 * r, .7 * r), (.5 * r, .5 * r), (.3 * r, 0)], 18).rot("y", 90)
    return a + tube([(0, 0, -.6 * r), (0, 0, -2.1 * r)], [.08 * r, .2 * r], 6, mat) + torus((0, 0, .1 * r), .24 * r, .08 * r, mat, (0, 1, 0), 12, 5)


# ---------------------------------------------------------------- shafts and spears
def pole(L=200., grip=108., r=1.25, wood="ash", tip_r=None, nodes=0, rough=0., wraps=(), bands=(), paint=(), butt=("shoe", IRON, 7), seg=14, seed=0, sag=0., k=2.):
    """shaft along +X, the fist at the origin, `grip` cm from its lower end. nodes: distance of bamboo knots; rough: natural crooked stick;
    wraps = [(from x, to x, material, pitch, shape)], bands = [(x, width, material, kind of MOUNT)], paint = [(from x, to x, material)],
    butt = (shoe, spike, cap, ball or knob; material; length). Gives (parts, stem)"""
    r1 = tip_r or r
    x = np.linspace(-grip, L - grip, 24)
    f = (x + grip) / L
    g = np.random.default_rng(seed)
    z = -sag * 4 * f * (1 - f)
    rr = r + (r1 - r) * f
    if rough:
        w = lambda q: np.interp(f, np.linspace(0, 1, q), g.normal(0, 1, q))
        z, rr = z + rough * r * (w(9) * .55 + w(17) * .2) * np.minimum(1, 6 * f * (1 - f) + .1), rr * (1 + rough * .10 * w(13))
    rows, ts = [(a, b, c, None, k) for a, b, c in zip(x, z, rr)], 24
    if nodes:
        q = np.arange(-grip + nodes * .4, L - grip - 1, nodes) + g.normal(0, nodes * .06, int(np.ceil((L - 1 - nodes * .4) / nodes)))
        rows = [(-grip, 0, r)]
        for c in q:
            v = r + (r1 - r) * (c + grip) / L
            rows += [(c + d, 0, v * e) for d, e in ((-1.2, .985), (-.45, 1.03), (-.16, 1.13), (0, 1.03), (.18, 1.15), (.5, 1.04), (1.4, .985))]
        rows = [a for a in rows if a[0] < L - grip - .1] + [(L - grip, 0, r1)]
    S = Stem(rows, 420 if nodes else 200)
    if nodes:
        ts = np.r_[(np.array([a[0] for a in rows]) + grip) / L, np.linspace(0, 1, 30)]
    out = [S.skin(wood, 0, 1, ts, seg, 0, (.12, .12))]
    X = S.x
    out += [S.skin(m, X(a), X(b), max(3, int(abs(b - a) / 8)), seg, .025, (.03, .03)) for a, b, m in paint]
    for a, b, m, p, sh in wraps:
        out.append(S.wrap(m, X(a), X(b), pitch=p, h=p * .30, shape=sh, seg=14, n=4))
    for a, w, m, kd in bands:
        out.append(S.collar(m, X(a - w / 2), X(a + w / 2), MOUNT[kd], 18))
    if butt:
        kd, m, l = butt
        v, x0 = rr[0], -grip
        if kd == "shoe":
            out.append(turned(m, [(-l * .45, 0), (-l * .43, v * .35), (-l * .1, v * .95), (0, v + .16), (l * .5, v + .2), (l * .55, v + .32), (l * .62, v + .32), (l * .66, v - .1)], 16).move(x0))
        elif kd == "spike":
            out.append(turned(m, [(-l, 0), (-l * .97, .12), (-l * .3, v * .62), (-.6, v * .85), (0, v + .2), (l * .28, v + .22), (l * .3, v + .34), (l * .34, v + .34), (l * .36, v - .1)], 14).move(x0))
        elif kd == "cap":
            out.append(turned(m, [(-.25, 0), (-.25, v * .8), (0, v + .16), (l, v + .16), (l + .1, v - .1)], 16).move(x0))
        elif kd == "ball":
            out.append(finial("ball", v * 1.55, m, (x0 + .6, 0, z[0]), (-1, 0, 0)))
        elif kd == "knob":
            out.append(turned(m, [(-l * .5, 0), (-l * .46, v * .8), (-l * .2, v * 1.5), (l * .1, v * 1.6), (l * .5, v * 1.15), (l * .62, v * .9)], 16).move(x0))
    return out, S


LEAF = dict(leaf=[(0, .30), (.10, .62), (.28, 1), (.62, .70), (1, .20)], broad=[(0, .35), (.06, .80), (.2, 1), (.6, .78), (1, .3)], long=[(0, .45), (.08, .85), (.3, 1), (.8, .8), (1, .4)], shovel=[(0, .75), (.05, 1), (.3, .82), (.7, .55), (1, .22)],
            spike=[(0, 1), (.5, .8), (1, .35)], barbed=[(0, .22), (.02, .5), (.10, 1), (.45, .62), (1, .22)], tongue=[(0, .6), (.4, .8), (.72, 1), (.9, .85), (1, .5)])


def spearhead(L=22., w=4., t=.8, shape="leaf", sec="diamond", look="old", metal=IRON, socket=9., r=1.25, neck=.55, rib=.5, bevel=.25, lugs=None, collar=None, barbs=0, tip=None, rod=0., fuller=(), cut=None, ball_=0., pin=True):
    """head with its socket, socket mouth at x = 0. shape: name in LEAF or a table of widths; lugs = (half span, x) side bars; rod: length of a thin iron neck between
    socket and blade; barbs: pairs of hooks on the neck; collar: MOUNT ring on the mouth; ball_: radius of a stop ball under the blade"""
    B = Blade(L, [(a, b * w) for a, b in (LEAF[shape] if isinstance(shape, str) else shape)], [(0, t), (.7, t * .75), (1, t * .5)], tip=tip or (L * .22, .5, 1.25), sec=sec, edges=2, bevel=bevel, fuller=fuller, rows=30)
    m = steel(look) if isinstance(look, str) else steel(look[0], **look[1])
    b = B.part(m)
    b = cut(b, B) if cut else b
    x = socket + rod
    e = [(x + L * rib, .10), (x + L * rib + .3, 0)] if rib else [(x + .8, neck * .6), (x + .9, 0)]
    mid = [(socket, neck * 1.05), (x - .5, neck)] if rod else []
    out = [turned(metal, [(-.05, r - .2), (-.05, r + .20), (.12, r + .26), (socket * .55, r * .55 + neck * .55 + .1)] + mid + [(x + .3, neck * .95)] + e, 18), b.move(x - .2)]
    if collar:
        out.append(turned(metal, [(p * 1.6 - .1, r + .1 + q * 1.4) for p, q in [(0, 0)] + MOUNT[collar] + [(1, 0)]], 18))
    if ball_:
        out.append(ball(ball_, metal, 18, (.85, 1, 1)).move(x - ball_ * .5))
    if pin:
        out.append(rivets([(socket * .28, s_ * (r + .10), 0) for s_ in (1, -1)], .28, metal, [(0, s_, 0) for s_ in (1, -1)], .6))
    if lugs:
        out.append(cross(lugs[1], lugs[0], lugs[0], metal, .42, .38, lugs[2] if len(lugs) > 2 else "ball", .55, bow=lugs[3] if len(lugs) > 3 else 1.2, mid=1.4))
    for k in range(barbs):
        q = socket + rod * (.25 + .6 * k / max(barbs - 1, 1))
        for s_ in (1, -1):
            out.append(tube([(q, 0, 0), (q - .5, 0, s_ * .7), (q - 2.0, 0, s_ * 1.5)], [.28, .22, .03], 6, metal))
    return join(out)


def spear(L=200., grip=108., r=1.25, wood="ash", head=None, butt=("shoe", IRON, 7), look="old", metal=IRON, tip_r=None, langets=0, tuft=None, flag=None, loop=None, lash=None, more=None, nodes=0, rough=0., wraps=(), bands=(), paint=(), seed=0, seg=14, sag=0.):
    """any pole weapon. L: whole length, grip: from the butt to the fist (foot spears 108, pikes 130, lances 60-95: see the guide).
    head: arguments of spearhead() or a function(r, metal, look) -> part from x = 0; langets: length of the side straps;
    tuft = arguments of fur() without places (l, mat, n); flag = arguments of pennon(); loop: material of an arm sling;
    lash = (length, material) binding over the joint; more = function(stem, x of the socket mouth) -> part"""
    r1 = tip_r or r
    h = None
    if head is not None:
        h = head(r=r1, metal=metal, look=look) if callable(head) else spearhead(**{**dict(r=r1, metal=metal, look=look), **head})
    hl = h.size()[1][0] if h is not None else 0
    xm = L - grip - hl
    out, S = pole(xm + grip + (getattr(head, "through", .7) if h is not None else 0), grip, r, wood, tip_r, nodes, rough, wraps, bands, paint, butt, seg, seed, sag)
    if h is not None:
        out.append(h.move(xm))
    if langets:
        for a in (0, 180):
            t = np.linspace(S.x(xm - langets), S.x(xm + .4), 3)
            out.append(S.strap(metal, t[0], t[-1], a, min(1.7, r1 * 1.25), .15, 14))
            q = np.linspace(S.x(xm - langets + 1.5), S.x(xm - 2), max(2, int(langets / 11)))
            out.append(S.studs(metal, q, a, .26, .5, .15))
    if lash:
        out.append(S.wrap(lash[1], S.x(xm - lash[0] * .6), min(S.x(xm + lash[0] * .4), .995), pitch=.42, h=.22, seg=14, n=4, out=.12))
    if tuft:
        t = dict(tuft)
        x = t.pop("x", -1.5)
        out.append(fur(S, xm + x - .8, xm + x + .8, **{**dict(l=14, n=170, r=.055, lean=-2.6, droop=.8), **t}))
        out.append(S.collar(t.get("knot", metal), S.x(xm + x + .6), S.x(xm + x + 1.5), MOUNT["round"], 16))
    if flag:
        fl = pennon(**flag)
        out.append(fl.move(xm - 3 - fl.size()[1][0] * 0 - flag.get("hoist", 32.)))
    if loop:
        t = np.linspace(0, 2 * np.pi, 30)
        c = np.stack([2 + 9 * np.sin(t) * .7 - 9 * (1 - np.cos(t)) * .5, 1.2 + r + 1.2 * np.sin(t / 2) ** 2, -7 * (1 - np.cos(t)) * .5 - r * .2], 1)
        out.append(sweep(c[:-1], ring(8, .75, ry=.13, k=3), loop, closed=True, up=(0, 1, 0)))
        out += [S.wrap(loop, S.x(-8), S.x(9), pitch=1.0, h=.12, shape="strip", seg=14)]
    if more:
        out.append(more(S, xm))
    return join(out)


# ---------------------------------------------------------------- special heads: function(r, metal, look) -> part, socket mouth at x = 0
def _st(look):
    return steel(look) if isinstance(look, str) else steel(look[0], **look[1])


def halberd_head(r=1.4, metal=IRON, look="old", style="crescent", spike=27., axe_=12.5, holes=True):
    """style: crescent (17th/18th century sergeant's halberd), straight (older, with a long spike)"""
    m = _st(look)
    out = [turned(metal, [(-.05, r - .2), (-.05, r + .22), (13, r + .1), (14, r + .5), (15, r + .5), (15.6, .9), (17, 1.0), (18, .5), (18.2, 0)], 8)]
    out.append(Blade(spike, [(0, 1.8), (.10, 3.0), (.3, 2.5), (1, .7)], [(0, 1.3), (1, .5)], tip=(7, .5, 1.2), sec="diamond", edges=2, bevel=.1, rows=30).part(m).move(16.4))
    a = axe_
    if style == "crescent":
        E, B, w = [(-2.4, -a - 1.6), (1.2, -a + .8), (6.5, -a + 1.9), (11.8, -a + .8), (15.4, -a - 1.6)], [(4.0, -1.1), (6.5, -1.1), (9.0, -1.1)], 1.6
    else:
        E, B, w = [(-.6, -a), (6, -a + .4), (13, -a - .8)], [(2.5, -1.1), (6.5, -1.1), (10.5, -1.1)], .8
    b = Blade(edge=E, back=B, t=[(0, .75), (1, .75)], sec="wedge", bevel=.7, waist=w, rows=26).part(m)
    if holes:
        c = np.linspace(0, 2 * np.pi, 17)[:-1]
        b = pierce(b, join([plate(np.stack([x + .55 * np.cos(c), z + .55 * np.sin(c)], 1), 4, metal) for x, z in ((6.5, -5.6), (5.4, -4.4), (7.6, -4.4))]))
    out.append(b)
    out.append(Blade(edge=[(3.6, 1.1), (3.2, 4.0), (1.0, 8.0), (-1.4, 10.4)], back=[(9.4, 1.1), (8.0, 4.0), (4.2, 7.6), (-1.4, 10.4)], t=[(0, .8), (1, .4)], sec="diamond", edges=2, bevel=.4, rows=20).part(m))
    out.append(rivets([(x, s_ * (r + .15), 0) for x in (2, 12) for s_ in (1, -1)], .4, metal, [(0, s_, 0) for _ in range(2) for s_ in (1, -1)], .6))
    return join(out)


def partisan_head(r=1.4, metal=ornate("gold", "#23242a", size=3), look=("bright", S_(gold=.55)), L=34., w=8.5, wings=True):
    m = _st(look)
    out = [turned(metal, [(-.05, r - .2), (-.05, r + .25), (1, r + .3), (6, r), (7, r + .5), (8, r + .6), (9, r + .3), (10.5, 1.1), (11, .9), (16, .3), (16.2, 0)], 20)]
    out.append(Blade(L, [(0, w * .55), (.06, w * .8), (.2, w), (.55, w * .6), (1, w * .15)], [(0, 1.0), (1, .45)], tip=(8, .5, 1.2), sec="diamond", edges=2, bevel=.35, rows=34).part(m).move(9.6))
    if wings:
        for s_ in (1, -1):
            out.append(Blade(edge=[(10.2, s_ * 1.4), (10.0, s_ * 4.0), (11.2, s_ * 6.4), (14.6, s_ * 8.2)], back=[(13.4, s_ * 1.4), (12.6, s_ * 4.0), (13.0, s_ * 5.6), (14.6, s_ * 8.2)], t=.7, sec="diamond", edges=2, bevel=.25, rows=18).part(m))
    return join(out)


def tines(r=1.3, metal=IRON, look="old", n=3, L=26., span=16., socket=9., barb=True, flat=False, base=2.5, k=.48, mid=1.15):
    """trident, tiger fork, pitchfork (n = 2 to 4, barb=False), trishula"""
    m = _st(look) if flat else metal
    out = [turned(metal, [(-.05, r - .2), (-.05, r + .22), (.3, r + .28), (socket * .5, r * .9), (socket, .8), (socket + 1.5, .75), (socket + 2, 0)], 16)]
    zs = np.linspace(-span / 2, span / 2, n)
    for z in zs:
        c = abs(z) < 1e-6
        l = L * (mid if c else 1)
        P = [(socket - 1, 0, 0), (socket + l, 0, 0)] if c else [(socket - .5, 0, 0), (socket + base * .3, 0, z * .45), (socket + base, 0, z * .86), (socket + base * 2.4, 0, z), (socket + l, 0, z * 1.02)]
        t = np.linspace(0, 1, 16)
        out.append(tube(curve(P, 16), k * (1 - .88 * np.clip((t - .72) / .28, 0, 1)) + .01, 8, m))
        if barb:
            q = socket + l
            out.append(Blade(edge=[(q - 6.2, z - 1.5), (q - 3.5, z - .9), (q + 1.5, z)], back=[(q - 6.2, z + 1.5), (q - 3.5, z + .9), (q + 1.5, z)], t=[(0, .5), (1, .3)], sec="diamond", edges=2, bevel=.2, rows=14).part(_st(look)))
    return join(out)


def guandao_head(r=1.6, metal=ornate("brass", size=3), look="old", L=54., w=11.):
    """broad curved Chinese blade from a dragon's mouth, with a back hook"""
    m = _st(look)
    B = Blade(edge=[(0, -2.0), (4, -3.2), (16, -5.6), (32, -6.4), (44, -3.6), (52, 2.0), (55, 6.0)], back=[(0, 2.0), (8, 2.8), (17, 3.6), (17, 3.6), (30, 3.0), (42, 4.0), (50, 5.6), (55, 6.0)], t=[(0, 1.0), (1, .35)], bevel=.9, fuller=[(.84, .5, .4, .05, .7)], rows=40)
    hook = Blade(edge=[(17.5, 3.2), (18.5, 5.4), (16.2, 8.6)], back=[(24, 3.0), (21.5, 5.0), (16.2, 8.6)], t=.8, sec="flat", bevel=.4, rows=14)
    a = np.linspace(0, 2 * np.pi, 21)[:-1]
    return join([turned(metal, [(-.05, r - .2), (-.05, r + .25), (1, r + .4), (2, r + .2), (6, r + .25), (6.8, 3.0), (7.4, 3.0), (7.8, 1.6), (9, 1.5), (9.2, 0)], 24), beast("dragon", 7.5, metal).move(7.2, 0, 0),
                 join([B.part(m), hook.part(m), torus((9.5, 0, 5.6), .6, .13, metal, (0, 1, 0), 14, 6)]).move(12.5, 0, 0)])


def pole_blade(r=1.4, metal=IRON, look="old", blade=None, collar=ornate("brass", size=2), guard=0., sleeve=8., dz=0.):
    """single-edged blade set into the shaft: naginata, glaive, podao, war scythe. blade = arguments of Blade; guard: radius of a small disc"""
    B = Blade(**{**dict(L=45, w=[(0, 3.0), (.7, 3.4), (1, 3)], t=.8, bend=[(0, 0), (.5, 6), (1, 30)], tip=(6, .95, 1.8)), **(blade or {})})
    out = [B.part(_st(look)).move(sleeve - 1, 0, dz), turned(collar, [(-.05, r - .1), (-.05, r + .14), (.5, r + .2), (.8, r + .1), (sleeve - .8, r + .06), (sleeve - .5, r + .18), (sleeve, r + .18), (sleeve + .1, 0)], 18)]
    if guard:
        out.append(tsuba("mokko", guard, .4, collar, None).move(sleeve * .55))
    return join(out)


def ji_head(r=1.4, metal=IRON, look="old"):
    """Chinese halberd: spear blade with a crescent on two bars"""
    m = _st(look)
    out = [spearhead(26, 4.4, 1.0, "leaf", look=look, metal=metal, socket=16, r=r, rib=.4)]
    out.append(Blade(edge=[(-1.5, -9.0), (2.0, -12.6), (10.5, -14.6), (19.0, -12.6), (22.5, -9.0)], back=[(-1.5, -9.0), (4.5, -9.6), (10.5, -9.2), (16.5, -9.6), (22.5, -9.0)], t=.8, bevel=.8, rows=34).part(m))
    for x in (6.5, 14.5):
        out.append(bar([(x, 0, -.4), (x, 0, -5), (x, 0, -9.8)], .55, .7, metal, (1, 0, 0), taper=[(0, 1.2), (.5, .8), (1, 1.2)]))
    return join(out)


def berdysh_head(r=1.5, metal=IRON, look="old", L=72.):
    """long crescent axe of the Russian streltsy; its lower end is nailed to the shaft"""
    k = L / 72
    E = [(-40, -1.7), (-36, -3.9), (-24, -9.4), (-8, -12.6), (8, -12.6), (22, -9.0), (32, -3.0)]
    B = [(-40, -1.2), (-33, -2.0), (-24, -3.9), (-8, -4.6), (5, -3.6), (17, -1.8), (32, -3.0)]
    b = Blade(edge=[(x * k, z) for x, z in E], back=[(x * k, z) for x, z in B], t=[(0, .4), (.5, .8), (1, .35)], bevel=1.1, rows=50).part(_st(look))
    c = np.linspace(0, 2 * np.pi, 15)[:-1]
    b = pierce(b, join([plate(np.stack([x + .32 * np.cos(c), -5.9 + .10 * abs(x) * .3 + .32 * np.sin(c)], 1), 4, metal) for x in np.arange(-22, 15, 4.)]))
    eye = Stem([(-3.6, 0, r + .30, r + .34), (3.6, 0, r + .30, r + .34)])
    out = [b.move(18, 0, 0), eye.skin(metal, 0, 1, 6, 18, 0, (.1, .1)).move(18), plate([(-3.4, -4.6), (3.4, -4.6), (3.0, -.5), (-3.0, -.5)], 1.5, metal, bevel=.2).move(18),
           rivets([(18 + x, s_ * (r + .3), 0) for x in (-2, 2) for s_ in (1, -1)], .4, metal, [(0, s_, 0) for _ in range(2) for s_ in (1, -1)], .6)]
    strap = Stem([(-24, 0, r + .06), (-21, 0, r + .06)])
    out += [strap.skin(metal, 0, 1, 3, 18, .08, (.05, .05)), rivets([(-22.5, 0, r)], .35, metal, [(0, 0, 1)], .6)]
    return join(out)


berdysh_head.through = 22.5                                     # the shaft runs on through the eye


def wooden_blade(r=1.6, metal=None, look=None, wood="wood #7a5230", L=34., w=11., n=9, stone=OBSIDIAN):
    """Mexica tepoztopilli: wide wooden head set with obsidian blades"""
    B = Blade(L, [(0, r * 1.7), (.12, w * .8), (.35, w), (.7, w * .75), (1, w * .25)], 2.6, tip=(8, .5, 1.5), sec="flat", edges=2, bevel=1.0, rows=26)
    return B.part(wood) + flakes(B, n, stone)


def flakes(B, n=9, stone=OBSIDIAN, l=None, d=1.7, s0=.08, s1=.94, sides=(0, 1), seed=0):
    """prismatic stone blades set edge to edge along both sides of a wooden Blade"""
    g, out = np.random.default_rng(seed), []
    for side in sides:
        Q = B.B if side else B.E
        q = np.linspace(s0, s1, n + 1)
        for a, b in zip(q[:-1], q[1:]):
            f = lambda v: np.array([np.interp(v, B.s, Q[:, 0]), np.interp(v, B.s, Q[:, 1])])
            p0, p1, c = f(a + (b - a) * .04), f(b - (b - a) * .04), np.array([np.interp((a + b) / 2, B.s, B.C[:, j]) for j in (0, 1)])
            nrm = (p0 + p1) / 2 - c
            nrm /= np.linalg.norm(nrm)
            e = d * g.uniform(.85, 1.15)
            o = Blade(edge=[p0 + nrm * e * .72, (p0 + p1) / 2 + nrm * e * g.uniform(.95, 1.1), p1 + nrm * e * .72], back=[p0 - nrm * .8, (p0 + p1) / 2 - nrm * .8, p1 - nrm * .8], t=.55, sec="wedge", bevel=.55, rows=6)
            out.append(o.part(stone))
    return join(out)


# ---------------------------------------------------------------- axes, clubs, maces
AXE = dict(                                                      # edge, root at the eye (haft along x, head middle at x = 0), waist, thickness at the eye, length and thickness of the eye
    felling=([(-3.8, -12.6), (0, -13.4), (4.6, -12.8)], [(-2.0, -1.6), (0, -1.6), (2.0, -1.6)], .35, 2.4, 5.2, .55),
    topor=([(-8.0, -12.6), (-1.5, -14.2), (4.0, -13.8)], [(-2.0, -1.6), (0, -1.6), (2.2, -1.6)], 1.3, 2.2, 5.6, .5),
    bearded=([(-10.5, -11.0), (-3, -12.8), (3.4, -12.6)], [(-1.8, -1.5), (0, -1.5), (2.0, -1.5)], 1.6, 2.0, 5.0, .5),
    hatchet=([(-4.4, -9.4), (-.6, -10.2), (2.8, -9.8)], [(-1.7, -1.5), (0, -1.5), (1.7, -1.5)], .45, 2.0, 4.2, .45),
    tomahawk=([(-3.6, -10.6), (0, -11.4), (3.6, -10.6)], [(-1.3, -1.5), (0, -1.5), (1.3, -1.5)], .85, 1.8, 3.4, .45),
    fokos=([(-2.8, -8.4), (0, -8.9), (2.8, -8.4)], [(-1.1, -1.4), (0, -1.4), (1.1, -1.4)], .45, 1.6, 3.0, .4),
    tabar=([(-9.5, -7.0), (-6.5, -11.2), (0, -13.2), (6.5, -11.2), (9.5, -7.0)], [(-1.5, -1.4), (0, -1.4), (1.5, -1.4)], 2.7, 1.8, 6.0, .4),
    ono=([(-5.2, -12.0), (0, -13.6), (5.2, -12.0)], [(-1.8, -1.5), (0, -1.5), (1.8, -1.5)], 1.5, 2.0, 5.0, .5),
    boarding=([(-6.0, -13.0), (0, -14.0), (6.0, -13.0)], [(-2.0, -1.5), (0, -1.5), (2.0, -1.5)], 1.0, 2.2, 5.0, .5),
    zulu=([(-10.5, -8.4), (-6.5, -12.6), (0, -14.4), (6.5, -12.6), (10.5, -8.4)], [(-1.1, -1.2), (0, -1.2), (1.1, -1.2)], 5.2, .9, 0, 0),
    pick=([(-3.0, -20.0), (-1.4, -11.0), (-.9, -1.4)], [(-3.0, -20.0), (1.4, -11.0), (1.6, -1.4)], 0, 1.6, 4.0, .45))


def haft(L=70., grip=8., r=(1.15, 1.6), wood="ash", bow=0., knob=1.25, wraps=(), bands=(), seg=16, square=2.4, tip=.95, fawn=0.):
    """handle of an axe or mace, fist at the origin. bow: slight S-curve; knob: swelling of the butt; fawn: butt turned down. Gives (parts, stem)"""
    a, b = r
    x0, x1 = -grip, L - grip
    f = lambda q: x0 + (x1 - x0) * q
    S = Stem([(x0, -fawn, a * knob, b * knob, square), (x0 + 2.2, -fawn * .55, a * (knob + 1) / 2, b * (knob + 1) / 2, square), (x0 + 6, -fawn * .1, a, b, square), (f(.45), bow, a, b, square), (f(.8), bow * .2, a, b, square), (x1, 0, a * tip, b * tip, square)])
    out = [S.skin(wood, 0, 1, 40, seg, 0, (.35, .2))]
    for p, q, m, w, sh in wraps:
        out.append(S.wrap(m, S.x(p), S.x(q), pitch=w, h=w * .28, shape=sh, seg=16, n=4))
    for p, w, m, kd in bands:
        out.append(S.collar(m, S.x(p - w / 2), S.x(p + w / 2), MOUNT[kd], 20))
    return out, S


def axe(kind="felling", L=75., grip=8., r=(1.15, 1.6), wood="ash", look="old", metal=IRON, poll=None, size=1., bow=0., knob=1.25, wraps=(), bands=(), fawn=0., studs=None, thong=None, over=1.0, tail=None, square=2.4):
    """kind: name in AXE; L: length of the haft, grip: from the butt to the fist (one-handed 8, two-handed 28); poll: hammer, spike, pipe or beak on the back;
    studs = (material, radius, spacing) of tacks along the haft; thong: material of a wrist loop; tail = function(stem) -> part"""
    E, I, waist, t, el, eh = AXE[kind]
    out, S = haft(L, grip, r, wood, bow, knob, wraps, bands, fawn=fawn, square=square)
    k, xh = size, L - grip - over - el * size / 2
    z0 = r[1] + eh * .3
    q = lambda P: [(x * k, z * k if j else z * k) for j, (x, z) in enumerate(P)]
    I = [(x * k, -z0 if abs(z) < 2 else z * k) for x, z in I]
    E = [(x * k, -z0 if abs(z) < 2 else z * k) for x, z in q(E)]
    m = _st(look)
    out.append(Blade(edge=E, back=I, t=[(0, t * k), (1, t * k)], sec="wedge" if kind != "pick" else "diamond", edges=1 if kind != "pick" else 2, bevel=.8 * k, waist=waist * k, rows=26).part(m).move(xh))
    if el:
        out.append(S.collar(metal, S.x(xh - el * k / 2), S.x(xh + el * k / 2), [(0, eh), (.12, eh + .08), (.88, eh + .08), (1, eh)], 22))
    zb = r[1] + eh * .6
    if poll == "hammer":
        h = Stem([(0, 0, 1.15 * k, 1.35 * k, 3.4), (2.2 * k, 0, 1.0 * k, 1.15 * k, 3.4), (3.2 * k, 0, 1.25 * k, 1.4 * k, 3.4)])
        out.append(h.skin(metal, 0, 1, 8, 20, 0, (.05, .22)).rot("y", -90).move(xh, 0, zb - .4))
    elif poll in ("spike", "beak"):
        E2 = [(1.3, 0), (.7, 4), (-1.4 if poll == "spike" else -5, 10.5)]
        out.append(Blade(edge=[(-1.4, 0), (-1.2, 4), E2[2]], back=E2, t=[(0, 1.5 * k), (1, .5)], sec="diamond", edges=2, bevel=.5, rows=16).part(m).move(xh, 0, zb - .3))
    elif poll == "pipe":
        out.append(turned(metal, [(0, .75), (1.4, .7), (1.9, 1.2), (2.2, 1.05), (3.4, 1.35), (4.8, 1.25), (5.4, 1.35), (5.6, 1.2), (5.2, .95), (3.0, .7), (3.0, 0)], 20).rot("y", -90).move(xh, 0, zb - .4))
    if studs:
        x = np.arange(-grip + 9, L - grip - el - 5, studs[2])
        out.append(S.studs(studs[0], np.repeat([S.x(a) for a in x], 2), np.tile([0, 180.], len(x)), studs[1], .5))
    if thong:
        out.append(wrist_loop((-grip + 2.0, 0, -fawn * .5), thong))
    if tail:
        out.append(tail(S))
    return join(out)


def wrist_loop(at, mat="leather #4a2a18", l=13., w=.35):
    a = np.asarray(at, float)
    P = curve([a, a + (-1.2, .6, -l * .3), a + (-1.6, 1.2, -l * .75), a + (-.8, .2, -l), a + (0, -1.0, -l * .7), a + (.2, -.5, -l * .25), a], 34)
    return sweep(P, ring(8, w, ry=.12, k=3), mat, up=(1, 0, 0), caps=True)


def orb(x, r, r0=1.0, l=1.):
    """Stem rows of a ball of radius r at x, coming out of a bar of radius r0"""
    q = np.array([-.93, -.75, -.5, -.2, .1, .4, .7, .88])
    return [(x + d * r * l, 0, max(r * math.sqrt(1 - d * d), r0 if d < 0 else 0)) for d in q]


CLUBS = dict(                                                    # rows from the butt to the end
    knobkerrie=[(-9, 0, 1.25), (-7, 0, 1.0), (10, 0, .95), (40, 0, 1.1)] + orb(49, 3.4, 1.25),
    rungu=[(-9, 0, 1.15), (-7, 0, .9), (12, 0, .9), (30, 0, 1.1), (36, 0, 1.6)] + orb(41, 2.6, 1.9, 1.15),
    shillelagh=[(-9, 0, 1.3), (10, .5, 1.35), (30, -.4, 1.5), (44, .3, 1.7), (50, 0, 2.6), (54, 0, 3.3), (58, .3, 3.0), (60, .3, 2.0)],
    cudgel=[(-10, 0, 1.6), (-8, 0, 1.5), (8, .3, 1.7), (30, -.3, 2.3), (50, 0, 3.2), (62, .2, 3.7), (67, .2, 3.2)],
    truncheon=[(-7, 0, 1.35), (-6, 0, 1.5), (-5, 0, 1.25), (4.5, 0, 1.3), (6, 0, 1.75), (7, 0, 1.6), (20, 0, 1.75), (34, 0, 1.8)],
    shokpar=[(-12, 0, 1.4), (0, 0, 1.4), (25, 0, 1.7), (42, 0, 2.6), (52, 0, 4.0), (60, 0, 4.5), (66, 0, 3.6)],
    macana=[(-14, 0, 1.4, 1.5), (0, 0, 1.4, 1.6), (15, 0, 1.3, 2.0, 2.6), (50, 0, 1.2, 3.6, 3), (78, 0, 1.0, 4.3, 3), (84, 0, .9, 3.6, 3)])


def club(rows="knobkerrie", wood="wood #3b2215", wraps=(), bands=(), studs=None, thong=None, seg=20, n=70, ends=(.5, 1.2), relief=None, carve=None):
    """club of one piece; rows: name in CLUBS or a list; studs = (material, radius, from x, to x, rings, per ring); carve = (from x, to x, material)"""
    S = Stem(CLUBS[rows] if isinstance(rows, str) else rows)
    out = [S.skin(wood, 0, 1, n, seg, 0, ends, relief)]
    for a, b, m, p, sh in wraps:
        out.append(S.wrap(m, S.x(a), S.x(b), pitch=p, h=p * .28, shape=sh, seg=16, n=4))
    for x, w, m, kd in bands:
        out.append(S.collar(m, S.x(x - w / 2), S.x(x + w / 2), MOUNT[kd], 22))
    if carve:
        out.append(S.skin(carve[2], S.x(carve[0]), S.x(carve[1]), 20, seg, .03, (.03, .03)))
    if studs:
        m, r, a, b, k, c = studs
        t, q = np.meshgrid([S.x(v) for v in np.linspace(a, b, k)], np.arange(c) * 360. / c, indexing="ij")
        q = q + (np.arange(k) % 2)[:, None] * 180. / c
        out.append(S.studs(m, t.ravel(), q.ravel(), r, .8))
    if thong:
        out.append(wrist_loop((S.P[0, 0] + 1.6, 0, 0), thong))
    return join(out)


def flat_club(kind="mere", mat="jade #2f4d3c", L=36., w=9.5, t=2.0, thong="leather #cdbf9f", carve=None, look=None):
    """Maori hand clubs: mere, patu (whalebone, wood), kotiate (lobed), wahaika (hooked); grip at the origin"""
    W = [(0, .50), (.05, .52), (.085, .36), (.22, .34), (.45, .62), (.78, 1), (.93, .93), (1, .8)]
    B = Blade(L, [(a, b * w) for a, b in W], [(0, t * 1.1), (.25, t), (1, t * .75)], tip=(L * .14, .5, 2.1), sec="lens", edges=2, bevel=.5, rows=50)
    p = B.part(mat).move(-7.5)
    c = np.linspace(0, 2 * np.pi, 25)[:-1]
    disc = lambda x, z, r: plate(np.stack([x + r * np.cos(c), z + r * np.sin(c)], 1), 8, mat)
    if kind == "kotiate":
        p = pierce(p, join([disc(L * .60 - 7.5, s_ * w * .50, w * .16) for s_ in (1, -1)]))
    elif kind == "wahaika":
        p = pierce(p, disc(L * .62 - 7.5, w * .62, w * .40))
    p = pierce(p, disc(-5.6, 0, .32))
    out = [p]
    for x in (-7.0, -4.6):
        out.append(join([tube([(x, y, -w * .2), (x, y, w * .2)], .13, 5, mat) for y in (-t * .52, t * .52)]))
    if carve:
        out.append(beast("parrot", 4.5, carve).rot("y", -70).move(L * .30 - 7.5, 0, w * .26))
    if thong:
        out.append(wrist_loop((-5.6, .3, 0), thong, 15, .28))
    return join(out)


def macuahuitl(wood="oak #7b5a38", L=84., w=8.2, stone=OBSIDIAN, n=7, thong="leather #5a3520"):
    """flat oak sword edged with obsidian"""
    B = Blade(L - 14, [(0, 3.4), (.05, 4.6), (.12, w), (.95, w * 1.04), (1, w)], [(0, 2.6), (.15, 2.1), (1, 1.9)], tip=(2.2, .5, 2.4), sec="flat", edges=2, bevel=.9, rows=30)
    S = Stem([(-11, 0, 1.6, 2.1), (-9.5, 0, 1.45, 1.8), (0, 0, 1.4, 1.65), (5.5, 0, 1.35, 1.75)])
    out = [B.part(wood).move(4.4), flakes(B, n, stone, s0=.13, s1=.965).move(4.4), S.skin(wood, 0, 1, 14, 18, 0, (.6, .1)), S.wrap("cotton #8c2a20", S.x(-7), S.x(4), pitch=.5, h=.14, seg=18, n=4), wrist_loop((-9.8, 0, 0), thong)]
    for x in (18, 32, 46, 60):                                   # painted bands
        out.append(plate([(x, -2.6), (x + 5, 0), (x, 2.6), (x + 1.4, 0)], 2.14, "paint #7e2a1e wear=.6", bevel=.03))
    return join(out)


def ball_club(wood="wood #5c3a22", L=62., r=4.2, spike=True, tack=BRASS, feather=True):
    """curved wooden war club of the Woodlands and Plains with a ball held in the end"""
    k = L / 62
    rows = [(-9 * k, .6, .9, 1.9, 2.8), (-4 * k, .1, .85, 1.5, 2.8), (10 * k, .2, .9, 1.7, 2.8), (28 * k, .8, 1.1, 2.3, 2.6), (40 * k, .6, 1.4, 2.6, 2.3), (47 * k, -1.6, 1.9, 2.3), (51 * k, -5.2, 2.6, 2.4), (51.5 * k, -7.2, 2.4, 2.2)]
    S = Stem(rows)
    out = [S.skin(wood, 0, 1, 50, 20, 0, (.5, .5)), ball(r, wood, 26).move(51.2 * k, 0, -8.6)]
    if spike:
        out.append(Blade(6, [(0, 1.6), (1, .3)], [(0, 1.2), (1, .4)], tip=(2, .5, 1.1), sec="diamond", edges=2, bevel=.1, rows=16).part(steel("dark")).rot("y", 90).move(51.2 * k, 0, -8.2 - r))
    if tack:
        t = np.linspace(.30, .72, 9)
        out.append(S.studs(tack, np.repeat(t, 2), np.tile([0, 180.], 9), .32, .5))
    if feather:
        out.append(feathers([(-8, 0, -.6)] * 2, [(-.6, .4, -1), (-.4, -.4, -1)], 17, 3.6))
    out.append(wrist_loop((-7.5 * k, 0, 0), "leather #6b4a2c"))
    return join(out)


def gunstock_club(wood="wood #6a3c20", blade_=True, tack=BRASS):
    """gun-shaped war club of the Plains with a steel blade at the elbow"""
    B = Blade(edge=[(-10, -1.8), (-2, -1.6), (12, -2.0), (28, -3.8), (38, -5.4), (46, -3.4), (62, 7.6)], back=[(-10, 1.7), (0, 1.7), (14, 1.9), (28, 1.6), (36, 1.8), (43, 4.4), (57, 14.6)], t=[(0, 2.2), (1, 2.6)], sec="flat", edges=2, bevel=.45, rows=60)
    out = [B.part(wood)]
    if blade_:
        out.append(Blade(15, [(0, 4.2), (.5, 4.4), (1, 2)], .5, tip=(8, .5, 1.3), sec="flat", edges=2, bevel=.7, rows=20).part(steel("dark")).rot("y", 78).move(38, 0, -3.6))
    if tack:
        s_ = np.linspace(.22, .95, 22)
        for q in (.24, .76):
            P = np.stack([np.interp(s_, B.s, B.E[:, j]) + (np.interp(s_, B.s, B.B[:, j]) - np.interp(s_, B.s, B.E[:, j])) * q for j in (0, 1)], 1)
            for y in (1, -1):
                out.append(rivets(np.stack([P[:, 0], 0 * s_ + y * 1.12, P[:, 1]], 1), .3, tack, np.tile([0., y, 0], (22, 1)), .5))
    return join(out + [wrist_loop((-8.5, 0, 0), "leather #6b4a2c"), feathers([(-9, 0, -.8)] * 2, [(-.7, .3, -1), (-.5, -.4, -1)], 18, 3.8)])


def mace(kind="flanged", L=62., grip=8., metal=STEEL_M, wood=None, r=1.05, n=7, R=4.4, wrap_="leather #2b1a12", pommel=True):
    """kind: flanged (pernach, bozdogan), ball (fluted gurz), star (Andean stone star), spiked (morning star), ram (bull-headed gurz), lotus"""
    out, S = haft(L, grip, (r, r), wood or metal, 0, 1.0, [(-5.5, 6.5, wrap_, .7, "strip")] if wrap_ else (), [(-6.2, 1.2, metal, "round"), (7.2, 1.2, metal, "round"), (L * .52 - grip, 1.6, metal, "beads")] if not wood else (), square=2)
    x = L - grip
    if pommel:
        out.append(finial("button" if wood else "urn", 1.25, metal, (-grip + .3, 0, 0), (-1, 0, 0), 18))
    if kind == "flanged":
        o = np.array([(-1.0, .6), (.6, R * .55), (3.6, R), (4.6, R), (7.4, R * .52), (9.6, .6)])
        f = plate(np.concatenate([o, [(9.6, 0), (-1, 0)]]), .42, metal, bevel=.10)
        out += [f.rot("x", 360. * k / n) for k in range(n)]
        out += [turned(metal, [(-1.6, r), (-1.2, r + .5), (-.6, r + .5), (0, r + .2), (8.6, r + .1), (9.6, r + .5), (10.2, r + .4), (10.6, .7), (11.6, .55), (12.6, 0)], 18)]
        for q in range(-2 - n, 0):
            out[q] = out[q].move(x - 9)
    elif kind == "ball":
        c = Stem([(x - 3, 0, r * 1.1)] + orb(x + 2, R, r * 1.1))
        out += [c.skin(metal, 0, 1, 34, 56, 0, (.1, R * .28), lambda t, a: .05 * R * (np.abs(np.cos(np.radians(a * 5))) ** .6 - 1) * np.sin(np.pi * np.clip(t * 1.1 - .1, 0, 1)) ** .4), S.collar(metal, S.x(x - 5), S.x(x - 3), MOUNT["beads"]), finial("bud", .55, metal, (x + 2 + R * .93, 0, 0))]
    elif kind == "star":
        a = np.linspace(0, 2 * np.pi, 13)[:-1]
        rr = np.where(np.arange(12) % 2 == 0, R * 1.35, R * .72)
        c = np.linspace(0, 2 * np.pi, 21)[:-1]
        out.append(plate(np.stack([rr * np.cos(a), rr * np.sin(a)], 1), 3.4, metal, [np.stack([np.cos(c), np.sin(c)], 1) * r * .97], .75, "yz", seg=3).move(x - 3.2))
        out.append(S.wrap("rope #9a7a4a", S.x(x - 8.5), S.x(x - 5.2), pitch=.45, h=.25, seg=16, n=4, out=.05))
    elif kind == "spiked":
        out.append(ball(R * .82, metal, 26).move(x))
        g = [(1, 0, 0)] + [(math.sin(e) * 1., math.cos(e) * math.cos(b), math.cos(e) * math.sin(b)) for e, c, o in ((.75, 5, 0), (0, 8, .4), (-.75, 5, .2)) for b in np.arange(c) * 2 * np.pi / c + o]
        out += [finial("spike", .62, metal, np.array(d) * R * .78 + (x, 0, 0), d, 4).scale(1.0) for d in g]
    elif kind == "ram":
        out += [beast("ram", 11, metal).rot("y", 90).move(x - 1, 0, -.4), S.collar(metal, S.x(x - 3.4), S.x(x - .6), MOUNT["beads"])]
    return join(out)


# ---------------------------------------------------------------- Maori long clubs, tools, whips and slings
KORU = carved("#7a4826", "bl_koru", 7.5, 1.6, .42, "#1d0f07")
PAUA = "plain #2f8f8a rough=.15 coat=.7"


def taiaha(wood="wood #5b3218", L=155., hair="hair #d8d0bd", red="feather #8f1f18"):
    """long club: flat blade below, carved head with a tongue and paua eyes, collar of dog hair and red feathers on top"""
    S = Stem([(-78, 0, .50, 2.6, 2.6), (-70, 0, .72, 3.5, 2.6), (-50, 0, .95, 2.9, 2.4), (-25, 0, 1.25, 1.9), (0, 0, 1.3, 1.5), (35, 0, 1.25, 1.45), (48, 0, 1.3, 1.55), (54, 0, 1.75, 1.9), (59, 0, 1.6, 1.9), (61, 0, 1.0, 1.7), (68, 0, .75, 2.4), (74, 0, .6, 2.0), (77, 0, .35, .6)], 300)
    out = [S.skin(wood, 0, S.x(50), 40, 22, 0, (.4, .05)), S.skin(KORU, S.x(49.5), 1, 40, 26, .02, (.05, .2))]
    for y in (1, -1):
        for x, z in ((56.6, .85), (56.6, -.85)):
            out += [torus((x, y * 1.62, z), .62, .16, KORU, (0, 1, 0), 16, 6), ball(.52, PAUA, 14, (1, .35, 1)).move(x, y * 1.62, z)]
        out += [tube([(59.4, y * 1.35, -1.2), (59.9, y * 1.5, 0), (59.4, y * 1.35, 1.2)], .2, 6, KORU)]
    q = curve([(61, 0), (66, .9), (72, .3), (76, 0)], 20)
    for y in (1, -1):
        out.append(tube(np.stack([q[:, 0], y * (.86 - .012 * (q[:, 0] - 61) ** 1.3), q[:, 1]], 1), .13, 5, KORU))
    a = np.radians(np.arange(16) * 22.5)
    N = np.stack([0 * a - .9, np.cos(a), np.sin(a)], 1)
    out.append(feathers(np.stack([0 * a + 48.5, 1.3 * np.cos(a), 1.5 * np.sin(a)], 1), N - (.9, 0, 0), 5.5, 1.9, red, .1, 2, "rope #a98f5f"))
    out.append(fur(S, 41, 46.5, hair, 7.5, 420, .045, -2.2, 3, down=(-1, 0, 0), droop=.8, base=False))
    out.append(S.wrap("rope #a98f5f", S.x(45.8), S.x(49.2), pitch=.32, h=.14, seg=18, n=4))
    return join(out)


def tewhatewha(wood="wood #5b3218", L=148.):
    """axe-shaped long club with a bunch of feathers under the head and a carved figure on the shaft"""
    S = Stem([(-74, 0, .25, .3), (-68, 0, .8, .9), (-40, 0, 1.2, 1.35), (0, 0, 1.3, 1.5), (45, 0, 1.2, 1.5), (54, 0, 1.05, 1.6), (62, 0, .72, 1.3), (70, 0, .3, .8)], 260)
    B = Blade(edge=[(50, -1.2), (54, -2.4), (58, -8.6), (62.5, -12.2), (69, -12.4), (74, -7.5)], back=[(50, 1.2), (55, 1.6), (60, 1.9), (66, 2.0), (71, 1.4), (75, -1.0)], t=[(0, 1.9), (1, 1.4)], sec="lens", edges=2, bevel=.5, rows=30)
    out = [S.skin(wood, 0, 1, 44, 20, 0, (.1, .2)), B.part(wood), S.skin(KORU, S.x(-34), S.x(-24), 14, 22, .10, (.3, .3))]
    for y in (1, -1):
        out += [ball(.42, PAUA, 12, (1, .4, 1)).move(-29, y * 1.36, z) for z in (.55, -.55)]
    P = np.array([(58.5, .4, -8.0)] * 9)
    D = np.stack([-1.6 + 0 * np.arange(9), np.linspace(-.5, .5, 9), np.linspace(-.9, -.1, 9)], 1)
    return join(out + [feathers(P, D, 17, 3.4, "feather #3a2c20 tip=#d8cdb4", .15, 3), ball(.8, "rope #a98f5f", 12).move(58.5, .4, -8)])


def pouwhenua(wood="wood #4e2b16", L=150.):
    S = Stem([(-75, 0, .3, .35), (-66, 0, .9, 1.0), (-30, 0, 1.25, 1.4), (-22, 0, 1.55, 1.7), (-14, 0, 1.25, 1.4), (0, 0, 1.3, 1.45), (30, 0, 1.15, 1.8), (58, 0, .85, 3.9, 2.5), (70, 0, .6, 4.1, 2.5), (75, 0, .4, 2.6, 2.4)], 260)
    out = [S.skin(wood, 0, 1, 60, 24, 0, (.1, .3)), S.skin(KORU, S.x(-29), S.x(-15), 16, 24, .05, (.05, .05))]
    return join(out + [ball(.45, PAUA, 12, (1, .4, 1)).move(-22, y * 1.6, z) for y in (1, -1) for z in (.6, -.6)])


def whip(kind="nagaika", handle="leather #2c1a10", thong="leather #3a2314", L=None, metal=BRASS, down=(0, 0, -1)):
    """nagaika (Cossack, Kazakh kamcha), sjambok (hide rod), bullwhip or arriador (long plaited, hanging in a loop)"""
    d = np.asarray(down, float)
    if kind == "sjambok":
        n = L or 100.
        S = Stem([(-7, 0, 1.25), (-5, 0, 1.05), (6, 0, 1.0), (n * .4, 1.5, .8), (n * .7, .5, .5), (n - 7, -4, .2)])
        return join([S.skin(thong, 0, 1, 40, 12, 0, (.5, .1)), S.wrap(handle, S.x(-5), S.x(6), pitch=.6, h=.12, seg=16, n=4), wrist_loop((-6, 0, 0), handle)])
    hl = dict(nagaika=26., bullwhip=24., arriador=32.)[kind]
    S = Stem([(-7, 0, 1.3), (-5.8, 0, 1.05), (0, 0, 1.1), (hl - 8, 0, .95), (hl - 7, 0, .95)])
    out = [S.skin(handle, 0, 1, 12, 16, 0, (.5, .1)), S.wrap(handle, .06, .97, pitch=.55, h=.12, seg=16, n=4), S.collar(metal, 0.0, .06, MOUNT["round"], 18), S.collar(metal, .94, 1., MOUNT["round"], 18)]
    a = np.array([hl - 7., 0, 0])
    n = L or dict(nagaika=48., bullwhip=190., arriador=150.)[kind]
    if kind == "nagaika":
        P = curve([a, a + (3.5, 0, -1.0), a + (6.5, .5, -8), a + (6.0, 0, -n * .5), a + (7.5, -.6, -n)], 60)
        out += [braid(P, 1.7 * np.linspace(1, .8, 60), 4, 3.2, .30, thong), sweep(P[-1] + np.outer(np.linspace(0, 1, 6), (0, 0, -5.5)), ring(8, 1.1, ry=.18, k=4), thong, up=(0, 1, 0))]
    else:
        g = n / 4
        P = curve([a, a + (4, 0, -1.5), a + (9, 1, -g * .8), a + (2, 2, -g * 1.5), a + (-12, 1, -g * .9), a + (-10, -1, -g * .35), a + (0, -2, -g * .5), a + (7, -1.5, -g * 1.2), a + (3, 0, -g * 1.75), a + (-3, .8, -g * 2.1)], 150)
        out.append(braid(P, np.linspace(1.5, .5, 150), 4, 3.0, .30, thong))
    return join(out)


def sling(cord="rope #b9a07a", pouch="leather #6b4527", l=62., stone=True, band="wool #8f2a20"):
    """plaited sling hanging from the hand with a stone in the pouch"""
    out = []
    for s_ in (1, -1):
        P = curve([(1.2, 0, .6), (0, s_ * .3, -1.5), (.6, s_ * 1.3, -l * .4), (0, s_ * 2.6, -l * .8), (0, s_ * 3.4, -l + 1)], 60)
        out.append(braid(P, .62, 3, 1.5, .33, cord, 6))
    u, v = np.linspace(-1, 1, 15), np.linspace(-1, 1, 9)
    w = 2.9 * np.cos(u * 1.35) ** .7 + .2
    P = np.stack(np.broadcast_arrays(v[None] * w[:, None], (u * 3.6)[:, None], (-l - 2.4 + 2.6 * np.abs(u) ** 1.8)[:, None] + 1.1 * v[None] ** 2), -1)
    out.append(grid(P, mat=pouch).solid(.22, 0))
    if stone:
        out.append(ball(2.0, "stone #8b857a", 18, (1.15, .95, .85)).move(0, 0, -l - .6))
    if band:
        out.append(join([braid(np.stack([0 * u, 0 * u + s_ * 1.2, np.linspace(-l * .38, -l * .30, 15)], 1), .8, 3, 1.5, .33, band, 6) for s_ in (1, -1)]))
    return join(out)


def bolas(n=3, l=68., cord="leather #8a6340", ball_="leather #4d3220", r=2.7, seed=0, swing=0.):
    """boleadoras hanging from the hand; swing: degrees the balls fly out towards +X"""
    g, out = np.random.default_rng(seed), []
    for k in range(n):
        a = 2 * np.pi * k / n + .4
        m = l * (1 if k else .8)
        P = curve([(0, 0, .4), (.5 * np.cos(a), .5 * np.sin(a), -2), (2.2 * np.cos(a), 2.0 * np.sin(a), -m * .5), (3.0 * np.cos(a), 3.0 * np.sin(a), -m)], 60)
        e = P[-1] - (0, 0, r * .95)
        q = [braid(P, .6, 3, 1.6, .34, cord, 6), ball(r, ball_, 22).move(*e), torus(e, r * 1.0, .10, cord, (1, .2, 0), 30, 6), torus(e, r * 1.0, .10, cord, (0, .3, 1), 30, 6), turned(cord, [(-.6, .3), (0, .75), (.5, .8), (1.0, .4)], 12).rot("y", 90).move(P[-1] + (0, 0, .5))]
        q = join(q)
        out.append(q.rot("y", -swing * (1 + .12 * k)) if swing else q)
    return join(out + [braid(np.array([(0, .2, 3 - i * .4) for i in range(14)], float), .8, 3, 1.5, .35, cord, 6)])


def chain_flail(L=118., metal=IRON, wood="ash", grip=30., swing=(1.2, 0, -1), striker=42., links=14., spikes=True):
    """two-handed war flail"""
    out, S = pole(L, grip, 1.5, wood, butt=None, bands=[(L - grip - 3, 5, metal, "lip")])
    a = np.array([L - grip + .8, 0, 0])
    d = np.asarray(swing, float) / np.linalg.norm(swing)
    b = a + d * links
    out += [torus(a, .8, .28, metal, (0, 1, 0), 16, 8), chain([a, a + d * links * .5 + (0, .4, 0), b], .55, .2, metal)]
    q = Stem([(0, 0, 1.3), (2, 0, 1.7), (striker * .8, 0, 2.2), (striker, 0, 2.0)])
    k = [q.skin(wood, 0, 1, 14, 14, 0, (.4, .4))] + [q.collar(metal, t, t + .07, MOUNT["lip"], 18) for t in (.02, .45, .9)]
    if spikes:
        k += [finial("spike", .55, metal, p, n_, 4) for p, n_ in zip(*q.surf(np.repeat([.25, .35, .62, .72, .82], 4), np.tile([0, 90, 180, 270.], 5) + np.repeat([0, 45, 0, 45, 0], 4)))]
    return join(out + [join(k).aim(b, b + d, (0, 1, 0))])


def held_chain(l=110., r=.8, wire=.22, metal=fine("steel", .45, .7), kind="round", hold=.5):
    """chain gripped at `hold` of its length, both ends hanging"""
    a, b = l * hold, l * (1 - hold)
    P = curve([(-3, .6, -a), (-1.5, .8, -a * .5), (0, .8, -2), (.6, .2, .6), (.8, -.6, -1.6), (2.4, -.8, -b * .5), (3.5, -.4, -b)], 80)
    return chain(P, r, wire, metal, kind)


def lasso(rope_="rope #a58a5c", coils=5, R=17., r=.45):
    """coiled rope hanging from the fist"""
    out = []
    for k in range(coils):
        t = np.linspace(0, 2 * np.pi, 60)
        q = R * (1 + .06 * k)
        out.append(rope(np.stack([q * .66 * np.sin(t) * (1 - .12 * np.cos(t)), 1.1 * np.sin(t + k) + .7 * (k - coils / 2), .8 - q * (1 - np.cos(t))], 1), r, 3, mat=rope_))
    return join(out)


def tongs(metal=IRON, L=78., grip=24.):
    """blacksmith's tongs"""
    out = []
    j = L * .72 - grip
    for s_ in (1, -1):
        P = curve([(-grip, 0, s_ * 2.4), (-grip + 3, 0, s_ * 2.1), (j - 12, 0, s_ * 1.3), (j - 3, 0, s_ * 1.0), (j + 1, 0, -s_ * .6), (j + 5, 0, -s_ * 2.8), (j + 11, 0, -s_ * 2.6), (j + 17, 0, -s_ * .7), (L - grip, 0, -s_ * .55)], 60)
        k = np.interp(np.linspace(0, 1, 60), [0, .5, .62, .7, 1], [.75, .8, 1.25, 1.15, .95])
        out.append(sweep(P, ring(10, .62, ry=.62, k=3), metal, up=(0, 1, 0), scale=np.stack([k, k * .85], 1)).move(0, s_ * .28))
    return join(out + [turned(metal, [(-1.2, 0), (-1.15, .9), (-.9, 1.1), (.9, 1.1), (1.15, .9), (1.2, 0)], 14).rot("z", 90).move(j - .8, 0, .1)])


def crook(wood="wood #5a3d26", L=150., grip=100., r=1.3):
    """shepherd's staff with a hook"""
    t = np.linspace(0, 1, 26)
    a = np.radians(-90 + 235 * t)
    x = L - grip - 11
    H = np.stack([x + 6.2 * (1 + np.sin(a)), 0 * t, -6.2 + 6.2 * np.cos(a) - 6.2 * 0], 1)
    H = np.stack([x + 6.2 * np.sin(np.pi * 1.25 * t), 0 * t, 6.2 * (1 - np.cos(np.pi * 1.25 * t))], 1)
    S = np.concatenate([np.stack([np.linspace(-grip, x - .5, 30), 0 * np.arange(30.), .3 * np.sin(np.linspace(0, 9, 30))], 1), H])
    return lengthwise(tube(S, np.interp(np.linspace(0, 1, len(S)), [0, .1, .6, 1], [r, r * .95, r, r * .8]), 14, wood))


# pole weapons, axes, clubs: name: (function, its arguments)
HIDE_LASH, RED, WHITE = "leather #8a6a45", "wool #a3211c", "wool #e2dccd"
LACQ, LACQ_R = "lacquer #17120f", "lacquer #6d1712"


def _quills(n=9, a=20., b=110., l=24., w=5.5, mat="feather #e9e3d4 tip=#231a14", side=90, strip=RED, seed=0, drop=1.):
    """row of feathers on a cloth strip along the back of a lance"""
    def fn(S, xm):
        x = np.linspace(xm - b, xm - a, n)
        P, N = S.surf(np.array([S.x(q) for q in x]), side, .3)
        D = N * .8 + np.array([-1.1 * drop, 0, 0])
        out = [feathers(P, D, l, w, mat, .10, seed, "leather #7a4a2a", (0, 1, 0))]
        if strip:
            t = np.linspace(S.x(xm - b - 4), S.x(xm - a + 4), 60)
            p, m = S.surf(t, side, .05)
            y = np.array([0, .33, .66, 1.])
            w_ = (3.4 + .7 * np.sin(t * 90) + .4 * np.sin(t * 210))[:, None]
            G = p[:, None] + m[:, None] * (w_ * y[None])[..., None] + np.array([0, 1., 0]) * (.5 * np.sin(t[:, None] * 160 + y[None] * 2) * y[None])[..., None]
            out.append(grid(G, mat=strip).solid(.14, 0))
        return join(out)
    return fn


def _bells(n=5, r=1.3, x=-6., mat=BRASS, tail=RED):
    """bells and a cloth tuft hanging under the head"""
    def fn(S, xm):
        out = []
        for k in range(n):
            a = k * 360. / n + 20
            p, m = S.surf(np.array([S.x(xm + x)]), a, .5)
            q = p[0] + m[0] * r * .7
            out += [bell(r, mat).rot("y", 90).move(q), torus((xm + x, 0, 0), S.at(S.x(xm + x))[2][0] + .35, .22, mat, (1, 0, 0), 18, 6)]
        if tail:
            out.append(tassel((xm + x - 2, 0, 1.2), 13, 1.0, tail, down=(-1, 0, .25), n=70))
        return join(out)
    return fn


def _side_blades(S, xm):
    """cross blades of a jumonji yari"""
    out = []
    for s_ in (1, -1):
        out.append(Blade(edge=[(9.0, s_ * .8), (10.2, s_ * 5), (13.6, s_ * 9.5)], back=[(12.4, s_ * .8), (12.2, s_ * 5), (13.6, s_ * 9.5)], t=[(0, 1.2), (1, .5)], sec="diamond", edges=2, bevel=.3, rows=18).part(steel("hamon", hamon=.3)))
    return join(out).move(xm)


def _cut_bamboo(r=2., metal=None, look=None, L=16.):
    """obliquely cut, fire-hardened end of a bamboo spear"""
    q = turned("bamboo #b39a5e", [(-.1, r * .9), (0, r), (L, r * .96), (L, r * .70), (1.5, r * .70), (1.5, 0)], 20)
    b = plate([(L * .12, r * 1.3), (L * 1.3, r * 1.3), (L * 1.3, -r * 1.02), (L * .98, -r * 1.02)], 20, "bamboo #cdb87e")
    return q.cut(b)


def _butt_blade(L=34., w=2.2):
    def fn(S, xm):
        g = S.P[0, 0]
        return join([turned(IRON, [(-L, 0), (-L * .98, .12), (-L * .6, w * .22), (-3, w * .26), (0, S.W[0, 0] + .2), (3, S.W[0, 0] + .22), (3.1, 0)], 12).move(g)])
    return fn


def _spears():
    ash, dark = "ash #a3855a", "wood #3b2618"
    hs = "leather #6b4a2c"
    big = dict(shape="broad", w=7, L=34, t=1.1, socket=12)
    return dict(
        # Europe
        pike=(spear, S_(L=490, grip=130, r=1.75, tip_r=1.25, wood=ash, head=dict(L=15, w=2.8, t=1.0, socket=7), langets=55, butt=("shoe", IRON, 9), seg=12)),
        half_pike=(spear, S_(L=230, grip=108, r=1.45, wood=dark, head=dict(L=22, w=4.6, shape="broad", lugs=(4.0, 6, "ball")), langets=22, tuft=dict(mat="silk #8d1c1c", l=7, n=130))),
        spontoon=(spear, S_(L=215, r=1.5, wood=dark, head=dict(L=26, w=7.4, t=.9, shape="broad", socket=13, collar="beads", lugs=(6.2, 10, "bud", .4)), look="satin", langets=26, butt=("spike", IRON, 12))),
        partisan=(spear, S_(L=220, r=1.55, wood=dark, head=partisan_head, look=("bright", S_(gold=.55)), metal=ornate("gold", "#23242a", size=3), langets=30, tuft=dict(mat="silk #b38a3c", l=9, n=200))),
        halberd=(spear, S_(L=212, r=1.6, wood=ash, head=halberd_head, langets=38, butt=("spike", IRON, 10))),
        halberd_straight=(spear, S_(L=225, r=1.65, wood=ash, head=lambda **k: halberd_head(**k, style="straight", spike=42), langets=45)),
        glaive=(spear, S_(L=235, r=1.6, wood=dark, langets=30, head=lambda **k: pole_blade(**k, blade=dict(L=52, w=[(0, 4.4), (.6, 6.6), (1, 5)], t=.9, bend=[(0, 0), (1, 16)], tip=(12, .95, 1.6), bevel=.8), collar=IRON, sleeve=9))),
        berdysh=(spear, S_(L=172, grip=62, r=1.6, wood=ash, head=berdysh_head, butt=("shoe", IRON, 8))),
        rogatina=(spear, S_(L=190, r=1.8, wood="birch #a8895a", rough=.25, head=dict(big, L=36, w=7.4, lugs=(5.5, 9, None, 0)), langets=24, wraps=[(-14, -8, hs, .8, "strip"), (4, 10, hs, .8, "strip"), (22, 28, hs, .8, "strip")])),
        war_scythe=(spear, S_(L=225, r=1.7, wood=ash, rough=.15, look="dark", head=lambda **k: pole_blade(**k, blade=dict(L=66, w=[(0, 6.5), (.5, 5.6), (1, 3)], t=.45, bend=[(0, 0), (1, -26)], tip=(16, .95, 1.4), sec="flat", spine=(.5, .8), bevel=.9), collar=IRON, sleeve=12))),
        pitchfork=(spear, S_(L=175, r=1.5, wood=ash, rough=.15, butt=None, head=lambda **k: tines(**k, n=3, L=24, span=15, barb=False))),
        uhlan_lance=(spear, S_(L=275, grip=95, r=1.6, wood=dark, head=dict(L=20, w=2.2, t=1.6, shape="spike", socket=10, ball_=1.7, bevel=.1), langets=45, butt=("shoe", IRON, 13), loop="leather #e0d9c8", flag=dict(top="wool #e6e0d2", low="wool #1c1a1a", hoist=34, fly=66))),
        steel_lance=(spear, S_(L=320, grip=105, r=1.55, wood="paint #4a4a3a metal=.4", head=dict(L=13, w=1.7, t=1.5, shape="spike", socket=14, bevel=.1), butt=("shoe", IRON, 10), loop="leather #5a3a22", flag=dict(top="wool #e6e0d2", low="wool #1c1a1a", hoist=36, fly=72))),
        cossack_pike=(spear, S_(L=300, grip=100, r=1.6, wood="paint #6d1f1a wear=.6", head=dict(L=14, w=2.6, shape="spike", socket=9), langets=18, butt=None, loop="leather #2a1a12")),
        # Americas
        cuera_lance=(spear, S_(L=250, grip=80, r=1.6, wood="pine #9a7a4c", head=dict(L=26, w=5, socket=10, lugs=(5, 7, None, 1.2)), langets=26, loop=hs)),
        llanero_lance=(spear, S_(L=330, grip=95, r=1.45, tip_r=1.2, wood="wood #3a2415", rough=.12, head=dict(L=30, w=3.4, shape="long", socket=11), butt=("cap", IRON, 4), wraps=[(-10, 10, "leather #6b4a2c", 1.0, "strip")])),
        gaucho_lance=(spear, S_(L=350, grip=95, r=1.6, tip_r=1.2, wood="bamboo #a78c50", nodes=30, head=dict(L=26, w=3, shape="long", socket=8, lugs=(4, 5, None, 3.0)), lash=(26, "leather #7a5a38"), butt=None, flag=dict(kind="tails", top="wool #a3211c", low="wool #a3211c", hoist=20, fly=60))),
        mapuche_lance=(spear, S_(L=470, grip=130, r=1.65, tip_r=1.25, wood="bamboo #8f7443", nodes=33, head=dict(L=26, w=2.8, t=.8, shape="long", socket=5, rib=0), lash=(24, "leather #8a6a45"), butt=None, tuft=dict(mat="feather #3a322b", x=-14, l=13, n=120, r=.11), look="dark")),
        comanche_lance=(spear, S_(L=425, grip=120, r=1.6, tip_r=1.35, wood="ash #9a7c50", rough=.12, head=dict(L=62, w=2.9, t=.6, shape="long", sec="lens", socket=6, rib=0, tip=(9, .5, 1.5)), lash=(18, "leather #b08d62"), butt=None, more=_quills(10, 26, 130, 25), wraps=[(-14, 14, "wool #22335a", 1.4, "strip")])),
        lakota_lance=(spear, S_(L=230, r=1.4, wood="ash #9a7c50", rough=.12, head=dict(L=20, w=3.8, t=.6, sec="flat", socket=4, rib=0), lash=(16, "leather #b08d62"), butt=("spike", IRON, 7), look="dark", more=lambda S, xm: join([_quills(8, 20, 96, 24, strip=None)(S, xm), fur(S, xm - 100, xm - 16, "hair #3d2718", 2.2, 900, droop=.4)]))),
        rejon=(spear, S_(L=205, r=1.5, wood="wood #5a3c24", rough=.2, head=dict(L=34, w=3.2, shape="long", socket=12, rib=.7), langets=16)),
        tlingit_spear=(spear, S_(L=220, r=1.4, wood="wood #6a4326", head=dict(L=38, w=5.4, shape="long", socket=4, rib=.8, look="old"), lash=(14, "leather #6d5238"), butt=None, more=lambda S, xm: fur(S, xm - 24, xm - 17, "hair #2a1c12", 5, 300))),
        inca_halberd=(spear, S_(L=180, r=1.6, wood="wood #3b2415", butt=("cap", fine("copper", .4, .5), 3), more=lambda S, xm: join([mace("star", metal=fine("oldbronze", .5, .5), R=5.2, wood="wood #3b2415", L=14, grip=0, r=1.55, wrap_=None, pommel=False).move(xm - 26), fur(S, xm - 34, xm - 30, "feather #8f1f18", 7, 160, r=.14)]),
                             head=lambda **k: join([spearhead(16, 3.6, 1.0, "spike", metal=fine("oldbronze", .5, .5), look=("dark", S_(c="#8a6b3c")), socket=8, r=1.6)]))),
        tepoztopilli=(spear, S_(L=195, r=1.55, wood="oak #7a5a38", butt=None, head=wooden_blade, lash=(12, "rope #8f2a20"))),
        obsidian_spear=(spear, S_(L=200, r=1.3, wood="ash #9a7c50", rough=.1, butt=None, head=lambda **k: spearhead(16, 4.8, 1.0, "leaf", "lens", ("park", S_(c="#15181b")), HIDE_LASH, 3, 1.2, rib=0, bevel=.6), lash=(12, "leather #b08d62"), tuft=dict(mat="feather #9c2a1c", x=-9, l=9, n=120, r=.12))),
        # Middle East, India, Central Asia
        neyze=(spear, S_(L=300, grip=90, r=1.5, tip_r=1.2, wood="bamboo #a0814a", nodes=28, head=dict(L=22, w=3.4, look="wootz", metal=KOFT, socket=12, collar="beads"), butt=("shoe", KOFT, 9), tuft=dict(mat="silk #7c1c1e", l=9, n=200))),
        rumh=(spear, S_(L=370, grip=110, r=1.5, tip_r=1.15, wood="bamboo #a8894f", nodes=30, head=dict(L=20, w=3.0, socket=16, collar="round"), butt=("spike", IRON, 14), more=lambda S, xm: join([fur(S, xm - 9 - 34 * k, xm - 4 - 34 * k, "feather #1c1816", 6.5, 260, r=.12, seed=k, base=False) for k in (0, 1)]))),
        harba=(spear, S_(L=165, grip=75, r=1.35, wood=dark, head=dict(L=28, w=5, shape="long", socket=13, collar="beads", metal=EMBOSS), butt=("spike", IRON, 14), bands=[(20, 2, EMBOSS, "beads"), (-22, 2, EMBOSS, "beads")])),
        barcha=(spear, S_(L=380, grip=115, r=1.75, tip_r=1.35, wood="bamboo #a98c52", nodes=30, head=dict(L=20, w=2.6, t=1.5, shape="spike", socket=12, collar="round"), butt=("ball", IRON, 3), tuft=dict(mat="silk #a5281c", l=11, n=200))),
        bamboo_lance=(spear, S_(L=280, grip=95, r=1.65, tip_r=1.35, wood="bamboo #b0935a", nodes=26, head=dict(L=15, w=1.9, t=1.7, shape="spike", socket=8, bevel=.1), butt=("cap", IRON, 5), loop="leather #5a3a22", flag=dict(top="wool #a5211c", low="wool #e6e0d2", hoist=30, fly=58))),
        ballam=(spear, S_(L=185, r=1.35, wood="bamboo #a1834b", nodes=24, head=dict(L=22, w=4.2, socket=10), butt=("spike", IRON, 9))),
        bell_spear=(spear, S_(L=175, r=1.35, wood="bamboo #a1834b", nodes=24, head=dict(L=18, w=4.0, socket=9), butt=("spike", IRON, 7), more=_bells())),
        trishula=(spear, S_(L=190, r=1.4, wood=dark, look="old", head=lambda **k: tines(**k, n=3, L=20, span=15, k=.7, base=4), butt=("spike", BRASS, 8), metal=BRASS, tuft=dict(mat="silk #c26a1c", l=8, n=120))),
        naiza=(spear, S_(L=350, grip=105, r=1.7, tip_r=1.35, wood="birch #8a6a42", rough=.08, head=dict(L=22, w=2.8, t=1.4, shape="long", socket=12, collar="round"), butt=("shoe", IRON, 8), tuft=dict(mat="hair #1a1513", x=-4, l=34, n=420, r=.05, lean=-4), loop="leather #4a2a18")),
        # Africa
        ethiopian=(spear, S_(L=205, r=1.15, wood="wood #6a4627", rough=.08, head=dict(L=29, w=4.6, t=.7, shape="long", socket=14, rib=.8, sec="lens"), butt=("spike", IRON, 16), bands=[(0, 1.4, fine("copper", .4), "beads")], wraps=[(52, 60, fine("copper", .4), .3, "cord")])),
        iklwa=(spear, S_(L=124, grip=42, r=1.2, wood="wood #4b2e1a", head=dict(L=36, w=5.8, t=.7, shape="long", socket=1.5, rod=7, neck=.45, rib=.85, sec="lens"), lash=(20, "leather #5c4030"), butt=("knob", "wood #4b2e1a", 4), look="old")),
        isijula=(spear, S_(L=160, grip=80, r=1.0, wood="wood #5a3a20", head=dict(L=14, w=3.4, t=.6, socket=1.5, rod=22, neck=.42, rib=.6), lash=(12, "leather #5c4030"), butt=("knob", "wood #5a3a20", 2.5))),
        maasai=(spear, S_(L=126, grip=18, r=1.45, wood="wood #3a2415", head=dict(L=82, w=3.9, t=.9, shape=[(0, .5), (.1, .75), (.5, .9), (.85, 1), (1, .6)], socket=9, rib=.95, neck=.8, sec="diamond"), butt=None, more=_butt_blade(64, 2.4), look="satin")),
        hausa_spear=(spear, S_(L=195, r=1.2, wood="wood #5a3a20", rough=.06, head=dict(L=15, w=3.8, shape="barbed", socket=8, rod=26, neck=.5, barbs=4), butt=("spike", IRON, 14), wraps=[(20, 30, "leather #6a2418", .8, "strip")])),
        lifida_lance=(spear, S_(L=300, grip=90, r=1.6, tip_r=1.35, wood="wood #5a3a20", head=dict(L=44, w=6.2, t=.9, shape="long", socket=16, rib=.85, collar="beads", sec="lens", metal=IRON), butt=("spike", IRON, 12), wraps=[(-16, 16, "leather #6a2418", 1.0, "strip")], tuft=dict(mat="leather #7c1f1a", x=-3, l=15, n=70, r=.12), look="satin")),
        lunda_spear=(spear, S_(L=180, r=1.25, wood="wood #3a2415", head=dict(L=30, w=7.2, t=.7, socket=11, rib=.8, sec="lens", shape="broad"), butt=("spike", IRON, 18), wraps=[(28, 40, fine("copper", .3), .28, "cord"), (-30, -20, fine("brass", .35), .28, "cord")], look="dark")),
        swahili_spear=(spear, S_(L=175, r=1.2, wood="wood #4a2e1a", head=dict(L=34, w=5.2, t=.7, shape="long", socket=12, rib=.8, sec="lens"), butt=("spike", IRON, 14), wraps=[(30, 38, fine("brass", .35), .28, "cord")])),
        # East Asia
        yari=(spear, S_(L=300, r=1.6, wood=LACQ, look="hamon", metal=GOLD, head=dict(L=26, w=2.6, t=1.7, shape="long", socket=4, rib=0, bevel=.05), butt=("cap", IRON, 6), bands=[(150, 2.0, GOLD, "beads")], wraps=[(110, 150, LACQ_R, .5, "cord")])),
        nagae_yari=(spear, S_(L=440, grip=130, r=1.8, tip_r=1.5, wood=LACQ, look="hamon", metal=IRON, head=dict(L=18, w=2.6, t=1.5, shape="long", socket=4, rib=0, bevel=.05), butt=("cap", IRON, 6), wraps=[(240, 280, LACQ_R, .5, "cord")])),
        jumonji_yari=(spear, S_(L=270, r=1.6, wood=LACQ, look="hamon", metal=GOLD, head=dict(L=30, w=2.6, t=1.6, shape="long", socket=4, rib=0, bevel=.05), butt=("cap", IRON, 6), more=_side_blades, wraps=[(90, 125, LACQ_R, .5, "cord")])),
        naginata=(spear, S_(L=215, r=1.55, wood=LACQ, look="hamon", head=lambda **k: pole_blade(**k, blade=dict(L=45, w=[(0, 2.9), (.7, 3.5), (1, 3)], t=.75, bend=[(0, 0), (.45, 4), (1, 34)], tip=(5, 1., 1.9), sec="ridge", bevel=.05), collar=ornate("gold", "#1c1a18", size=2), guard=3.0), butt=("cap", IRON, 5), wraps=[(40, 62, LACQ_R, .5, "cord")])),
        takeyari=(spear, S_(L=225, r=2.0, wood="bamboo #a99a5a", nodes=27, head=_cut_bamboo, butt=None, wraps=[(-6, 8, "rope #b09a68", .5, "cord")])),
        qiang=(spear, S_(L=235, r=1.55, tip_r=1.2, wood="wood #b9985f", rough=.05, head=dict(L=17, w=3.4, shape="leaf", socket=9), butt=("cap", IRON, 4), tuft=dict(mat="hair #a31f18", x=-1.5, l=17, n=420, r=.05))),
        ji=(spear, S_(L=235, r=1.55, wood="lacquer #5d1512", head=ji_head, butt=("shoe", BRASS, 9), tuft=dict(mat="hair #a31f18", l=11, n=260, r=.05))),
        guandao=(spear, S_(L=225, grip=95, r=1.75, wood="lacquer #5d1512", head=guandao_head, metal=ornate("brass", size=3), butt=("spike", BRASS, 13), more=lambda S, xm: tassel((xm + 21.6, 0, 5.2), 16, .9, "silk #a31f18", down=(-1, 0, .1), n=110))),
        podao=(spear, S_(L=175, grip=60, r=1.55, wood="wood #4a2a18", look="dark", head=lambda **k: pole_blade(**k, blade=dict(L=56, w=[(0, 4.4), (.6, 6.4), (.9, 7.6), (1, 7)], t=.75, bend=[(0, 0), (1, 18)], tip=(10, .97, 1.6), bevel=.8), collar=IRON, guard=3.8), butt=("cap", IRON, 4), wraps=[(-40, 40, "cotton #6d5a40", .6, "cord")])),
        tiger_fork=(spear, S_(L=235, r=1.7, wood="wood #7a5a36", head=lambda **k: tines(**k, n=3, L=26, span=24, k=.8, base=6, mid=1.25), butt=("shoe", IRON, 7))),
        # throwing and plain sticks
        javelin=(spear, S_(L=150, grip=70, r=.95, wood=ash, head=dict(L=12, w=2.4, socket=6), butt=None)),
        jerid=(spear, S_(L=95, grip=42, r=.95, wood="wood #4a2a18", head=dict(L=16, w=2.0, t=1.0, shape="spike", metal=KOFT_S, socket=9), butt=("shoe", KOFT_S, 6))),
        staff=(spear, S_(L=175, grip=110, r=1.55, wood="wood #6b4a2c", rough=.35, butt=("cap", IRON, 3))),
        lathi=(spear, S_(L=180, grip=110, r=1.65, wood="bamboo #a98a4c", nodes=22, butt=("cap", IRON, 4), bands=[(60, 2, IRON, "lip"), (-60, 2, IRON, "lip")], head=lambda **k: turned(IRON, [(-.05, 1.5), (0, 1.85), (4.5, 1.8), (5, 1.4), (5.1, 0)], 16))),
        bell_staff=(spear, S_(L=170, grip=100, r=1.4, wood="bamboo #a98a4c", nodes=24, head=dict(L=12, w=2.6, socket=7), butt=("cap", IRON, 3), more=_bells(6, 1.4, -8))),
        shoulder_pole=(spear, S_(L=165, grip=82, r=2.2, wood="bamboo #a98a4c", nodes=26, butt=None, sag=5)),
        uurga=(spear, S_(L=420, grip=120, r=1.5, tip_r=.8, wood="birch #a08254", rough=.08, butt=None, more=lambda S, xm: rope(curve([(xm - 60, 0, 0), (xm - 20, 0, 9), (xm + 8, 1, 14), (xm + 26, 2, 4), (xm + 12, 1, -6), (xm - 2, 0, -.5)], 90), .4, 3, mat="rope #6a5236"))),
        crook=(crook, S_()),
        taiaha=(taiaha, S_()), tewhatewha=(tewhatewha, S_()), pouwhenua=(pouwhenua, S_()),
        # axes and picks
        axe=(axe, S_(L=80, grip=28, fawn=2.2, bow=.9)),
        topor=(axe, S_(kind="topor", L=70, grip=22, fawn=1.2, wood="birch #a8895a")),
        bearded_axe=(axe, S_(kind="bearded", L=72, grip=14, wood="ash")),
        hatchet=(axe, S_(kind="hatchet", L=38, grip=8, fawn=1.2, bow=.5, poll="hammer")),
        boarding_axe=(axe, S_(kind="boarding", L=52, grip=9, poll="spike", wood="ash", look="dark")),
        fokos=(axe, S_(kind="fokos", L=92, grip=26, r=(1.0, 1.15), poll="hammer", metal=BRASS, wood="wood #6a3d1f", studs=(BRASS, .25, 6), wraps=[(38, 46, fine("brass"), .3, "cord")])),
        tabar=(axe, S_(kind="tabar", L=68, grip=9, r=(1.0, 1.0), wood=KOFT, metal=KOFT, look=("wootz", S_(gold=.0)), poll="hammer", bands=[(-7, 1.6, GOLD, "beads"), (8, 1.4, GOLD, "round"), (30, 1.4, GOLD, "round")], square=2)),
        ono=(axe, S_(kind="ono", L=130, grip=45, wood="wood #4a2a18", r=(1.4, 1.8))),
        zaghnal=(axe, S_(kind="pick", L=62, grip=9, r=(1.0, 1.1), wood=KOFT_S, metal=KOFT_S, look="wootz", square=2, bands=[(-7, 1.6, SILVER, "beads"), (8, 1.4, SILVER, "round")])),
        tomahawk=(axe, S_(kind="tomahawk", L=48, grip=9, r=(1.05, 1.35), poll="spike", look="dark", thong="leather #6b4a2c", wood="wood #6a4526")),
        pipe_tomahawk=(axe, S_(kind="tomahawk", L=52, grip=9, r=(1.05, 1.3), poll="pipe", wood="wood #7a4a28", studs=(BRASS, .28, 2.4), wraps=[(16, 20, fine("brass"), .3, "cord")], tail=lambda S: feathers([(-7, 0, -1)] * 3, [(-.6, .5, -1), (-.4, 0, -1), (-.6, -.5, -1)], 20, 4.4))),
        zulu_axe=(axe, S_(kind="zulu", L=72, grip=12, r=(1.05, 1.05), knob=1.3, wood="wood #3b2215", look="old", square=2, over=2.4, tail=lambda S: join([Stem(orb(S.P[-1, 0] - 2.2, 2.5, 1.1)).skin("wood #3b2215", 0, 1, 20, 20, 0, (.1, .8)), S.wrap(fine("brass", .35), S.x(20), S.x(32), pitch=.3, h=.09, seg=16, n=4)]))),
        nsapo=(axe, S_(kind="tabar", L=42, grip=10, r=(1.3, 1.3), knob=1.5, wood=fine("copper", .35, .5), metal=fine("copper", .35, .5), look="dark", square=2, tail=lambda S: join([Stem(orb(S.P[-1, 0] - .6, 3.0, 1.4)).skin("wood #2e1b12", 0, 1, 20, 22, 0, (.1, .9))] + [tube([(S.P[-1, 0] - 5 + x, y * .5, -1.2), (S.P[-1, 0] - 5 + x * 1.7, y * .9, -4.6), (S.P[-1, 0] - 5 + x * 2.2, 0, -9)], .32, 7, IRON) for x in (-2.2, 2.2) for y in (1, -1)]))),
        # clubs and maces
        knobkerrie=(club, S_(wraps=[(-6, 6, fine("copper", .4), .3, "cord")], thong="leather #5a3520")),
        rungu=(club, S_(rows="rungu", wood="wood #2e1a10")),
        shillelagh=(club, S_(rows="shillelagh", wood="wood #2c1a12", relief=lambda t, a: .22 * np.maximum(0, np.sin(t * 41 + a * .035) * np.cos(t * 23 - a * .052) - .55) * 2, thong="leather #3a2415")),
        cudgel=(club, S_(rows="cudgel", wood="oldwood #7a6248", relief=lambda t, a: .3 * np.maximum(0, np.sin(t * 31 + a * .035) * np.cos(t * 17 - a * .052) - .5) * 2)),
        truncheon=(club, S_(rows="truncheon", wood="wood #2a1810", thong="leather #1d1511", relief=lambda t, a: -.08 * np.exp(-((t * 34) % 1 - .5) ** 2 / .03) * ((t > .06) & (t < .28)))),
        shokpar=(club, S_(rows="shokpar", wood="wood #5a3a22", studs=(IRON, .55, 38, 63, 6, 8), bands=[(35, 1.6, IRON, "lip")], thong="leather #3a2415", wraps=[(-10, 6, "leather #3a2314", .9, "strip")])),
        macana=(club, S_(rows="macana", wood="wood #2c1a10", wraps=[(-12, 8, "cotton #b9a27a", .5, "cord")], thong="cotton #a03a2a", carve=(16, 30, carved("#2c1a10", "bl_chip", 7)))),
        macuahuitl=(macuahuitl, S_()),
        patu=(flat_club, S_(kind="patu", mat="wood #4a2a16", L=37, w=9.5, t=2.0)), mere=(flat_club, S_()),
        kotiate=(flat_club, S_(kind="kotiate", mat="wood #5b3218", L=36, w=12, t=1.8, carve=KORU)), wahaika=(flat_club, S_(kind="wahaika", mat="bone #d2c5a4", L=38, w=11, t=1.7, carve="bone #c5b691")),
        ball_club=(ball_club, S_()), gunstock_club=(gunstock_club, S_()),
        mace=(mace, S_()), bozdogan=(mace, S_(metal=KOFT, n=8, R=4.0, wrap_="velvet #5a1518")), gurz=(mace, S_(kind="ram", metal=KOFT_S, L=70)), ball_mace=(mace, S_(kind="ball", metal=ornate("silver", size=3), wood="wood #4a2a18")),
        star_mace=(mace, S_(kind="star", metal="stone #6f6a60", wood="wood #6b4526", L=72, R=4.6, wrap_="cotton #9a3a26", pommel=False)), morning_star=(mace, S_(kind="spiked", metal=IRON, wood="ash", L=80, grip=14, r=1.4, R=5)),
        # chains, whips, slings, tools
        flail=(chain_flail, S_()), nagaika=(whip, S_()), sjambok=(whip, S_(kind="sjambok")), bullwhip=(whip, S_(kind="bullwhip")), arriador=(whip, S_(kind="arriador", handle="wood #5a3a20", metal=SILVER)),
        sling=(sling, S_()), bolas=(bolas, S_()), chain=(held_chain, S_()), bicycle_chain=(held_chain, S_(r=.42, wire=.16, l=140, kind="flat", metal=fine("steel", .5, .9))), lasso=(lasso, S_()), tongs=(tongs, S_()))


ARMS = _spears()


# ---------------------------------------------------------------- shields
class Shield:
    """Body of a shield: x = towards the hand (from the elbow), z = up, y = towards the enemy; the middle of the rim plane is the origin.
    dome = [(u, height in cm)], u 0 middle .. 1 rim; outline: None = round with radius R, (half width, half height, boxiness: < 2 pointed, 4 nearly
    a rectangle) or points [(x, z), ...] round the middle; bow: how far the side edges bend back; warp: unevenness of a hide; coil: width of a cane coil."""

    def __init__(self, R=22., dome=((0, 6.), (.5, 4.6), (1, 0)), t=.4, outline=None, bow=0., warp=0., coil=0., seed=0):
        self.t, self.bow, self.warp, self.coil, self.dome, self.seed = t, bow, warp, coil, np.asarray(dome, float), seed
        a = np.linspace(-180, 180, 721)
        if outline is None:
            r = np.full(721, float(R))
        elif np.isscalar(outline[0]):
            w, h, k = outline
            r = ((np.abs(np.cos(np.radians(a))) / w) ** k + (np.abs(np.sin(np.radians(a))) / h) ** k) ** (-1 / k)
        else:
            q = curve(list(outline) + [outline[0]], 900)
            b = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
            o = np.argsort(b)
            r = np.interp(a, b[o], np.hypot(q[o, 0], q[o, 1]), period=360)
        self._a, self._r = a, r
        self.W, self.H = np.abs(r * np.cos(np.radians(a))).max(), np.abs(r * np.sin(np.radians(a))).max()
        self.R = math.sqrt(self.W * self.H)

    def r(self, a):
        return np.interp((np.asarray(a, float) + 180) % 360 - 180, self._a, self._r)

    def y(self, x, z):
        u = np.hypot(x, z) / self.r(np.degrees(np.arctan2(z, x)))
        d = self.dome
        h = table(d, u) + np.maximum(u - 1, 0) * (d[-1, 1] - d[-2, 1]) / (d[-1, 0] - d[-2, 0]) - self.bow * (x / self.W) ** 2
        if self.warp:
            f = 9. / self.R
            h = h + self.warp * (np.sin(x * f + self.seed) * np.cos(z * f * .8 + 1.3 * self.seed) + .6 * np.sin(z * f * 1.7 + x * f * .6 + 2 * self.seed)) * np.minimum(1, u * 1.4) ** 2
        return h

    def on(self, x, z, out=0., back=False):
        """points and normals at x, z on the front or the back, lifted by out"""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        e = .08
        N = np.stack([self.y(x - e, z) - self.y(x + e, z), np.full(x.shape, 2 * e), self.y(x, z - e) - self.y(x, z + e)], -1)
        N = N / np.linalg.norm(N, axis=-1, keepdims=True)
        P, o = np.stack([x, self.y(x, z), z], -1), np.asarray(out, float)
        o = o[..., None] if o.ndim else o
        return (P - N * (self.t + o), -N) if back else (P + N * o, N)

    def p(self, u, a, out=0., back=False):
        """the same at radius u (0..1) and angle a (degrees, 0 = towards the hand, 90 = up)"""
        u, a = np.broadcast_arrays(np.asarray(u, float), np.asarray(a, float))
        q = np.radians(a)
        r = self.r(a) * u
        return self.on(r * np.cos(q), r * np.sin(q), out, back)

    def shell(self, front, back=None, n=22, m=96, picture=False, coils=None):
        """the body with a rounded edge; picture: front material uses a 0..1 uv (painted())"""
        c = self.coil if coils is None else coils
        k = max(1, int(round(self.R / c))) if c else 0
        us = np.arange(k * 4 + 1) / (k * 4.) if c else np.linspace(0, 1, n)
        A = np.arange(m) * 360. / m
        ph = np.radians([25, 50, 75, 90])
        out = []
        for bk, mt in ((False, front), (True, back or front)):
            u = us if not (bk and c) else np.arange(k * 3 + 1) / (k * 3.)
            u = np.maximum(u, .03)
            P, N = self.p(u[:, None], A[None], 0., bk)
            if c:
                P = P + N * (c * .24 * np.abs(np.sin(np.pi * u * k)) ** .7)[:, None, None]
            E = P[-1] - self.p(.98, A, 0., bk)[0]
            E = E / np.linalg.norm(E, axis=1, keepdims=True)
            h = self.t / 2
            P = np.concatenate([P, (P[-1] + E * h * np.sin(ph)[:, None, None] - N[-1] * h * (1 - np.cos(ph))[:, None, None])])
            Q = np.concatenate([P, P[:, :1]], 1)
            if picture and not bk:
                uv = np.stack([.5 - Q[..., 0] / (2 * self.W), .5 + Q[..., 2] / (2 * self.H)], -1)
            elif c:
                uv = np.stack(np.broadcast_arrays(np.radians(np.r_[A, 360.])[None] * self.R * .6, np.r_[u, 1 + ph * .01][:, None] * k * 1.8), -1)
            else:
                uv = np.stack([Q[..., 2], Q[..., 0]], -1)
            g = grid(P, True, mt, uv=uv, flip=bk)
            o = Part(P[0], [tuple(range(m))[::1 if bk else -1]], mat=mt)       # small lid in the middle
            o.uv = uv[0, o.lv]
            g = g + o
            out.append(picture_uv(g) if picture and not bk else g)
        return join(out)

    def patch(self, mat, u0, u1, a0=0., a1=360., h=.08, out=0., n=4, m=None, sink=.25, prof=None, e=.05, back=False):
        """a layer on the surface between two radii (numbers or functions of the angle) and two angles; prof: heights across it [(0..1, cm)]"""
        full = a1 - a0 >= 359.9
        m = m or max(6, int((a1 - a0) * math.pi / 180 * self.R / 1.1))
        f = lambda q, w: np.concatenate([[(0, -sink), (0, h * .55)], [(v, 1.) for v in np.linspace(w, 1 - w, q)], [(1, h * .55), (1, -sink)]])
        A = np.linspace(a0, a1, m, endpoint=not full)
        cols = np.c_[np.linspace(0, 1, m, endpoint=False), np.ones(m)] if full else f(m, min(.2, e / max(.1, math.radians(a1 - a0) * self.R * .6)))
        w0, w1 = (v if callable(v) else (lambda q, v=v: np.full(q.shape, float(v))) for v in (u0, u1))
        A = a0 + (a1 - a0) * cols[:, 0]
        U0, U1 = w0(A), w1(A)
        rows = f(n, min(.2, e / max(.05, np.mean(np.abs(U1 - U0)) * self.R)))
        hr = np.where(rows[:, 1] == 1., table(prof, rows[:, 0]) if prof is not None else h, rows[:, 1])
        if prof is not None:
            hr[[1, -2]] = np.minimum(table(prof, np.array([0., 1.])), h)
        H = np.broadcast_to(hr[:, None], (len(rows), len(cols))).copy()
        if not full:
            c = np.where(cols[:, 1] == 1., 1e9, cols[:, 1])
            H = np.minimum(H, c[None])
        P, _ = self.p(U0[None] + (U1 - U0)[None] * rows[:, :1], A[None], out + H, back)
        return grid(P, full, mat, flip=back)

    def pad(self, mat, corners, h=.12, n=6, m=6, out=0., sink=.2, e=.06, back=False, round_=0.):
        """four-cornered piece on the surface, corners (x, z) in order; round_: how much it swells in the middle (a cushion)"""
        a, b, c, d = np.asarray(corners, float)
        L = np.linalg.norm(b - a) + 1e-6, np.linalg.norm(d - a) + 1e-6
        g = lambda q, l: np.r_[0, 0, np.linspace(min(.2, e / l), 1 - min(.2, e / l), q), 1, 1]
        u, v = g(m, L[0]), g(n, L[1])
        hh = lambda q: np.r_[-sink, h * .55, np.full(q, 9.), h * .55, -sink]
        U, V = np.meshgrid(u, v)
        H = np.minimum(np.minimum(hh(m)[None], hh(n)[:, None]), h + round_ * ((4 * U * (1 - U)) * (4 * V * (1 - V))) ** .5)
        X = (1 - V)[..., None] * ((1 - U)[..., None] * a + U[..., None] * b) + V[..., None] * ((1 - U)[..., None] * d + U[..., None] * c)
        P, _ = self.on(X[..., 0], X[..., 1], out + H, back)
        s = np.cross(b - a, d - a) > 0
        return grid(P, mat=mat, flip=bool(s) != back)

    def line(self, mat, pts, w=.8, h=.25, out=0., k=2.4, closed=False, n=None, seg=8, back=False, kind="strap"):
        """strap or cord along points (x, z) on the surface"""
        q = np.asarray(pts, float)
        n = n or max(4, int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / 1.2))
        q = curve([tuple(a) for a in q], n) if len(q) > 2 else q[0] + (q[1] - q[0]) * np.linspace(0, 1, n)[:, None]
        P, N = self.on(q[:, 0], q[:, 1], out + h * .3, back)
        if kind == "rope":
            return rope(P, h * .6, 3, mat=mat)
        if kind == "braid":
            return braid(P, w, 3, w * 2.4, .36, mat, 6)
        return lengthwise(sweep(P, ring(seg, w / 2, ry=h / 2, k=k), mat, up=N, closed=closed))

    def edge(self, mat, r=.45, ry=None, m=150, out=0., kind="roll", k=2.):
        """border: roll (bead), whip (cord wound round it)"""
        A = np.arange(m) * 360. / m
        P, N = self.p(1., A, -self.t / 2 + out)
        E = P - self.p(.98, A, -self.t / 2 + out)[0]
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        p = lengthwise(sweep(P + E * self.t * .3, ring(10, ry or r, ry=r, k=k), mat, up=N, closed=True))
        if kind == "whip":
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1))]
            t = np.linspace(0, s[-1], int(s[-1] / .42 * 7))
            g = lambda V: np.stack([np.interp(t, s, np.r_[V, V[:1]][:, j]) for j in range(3)], 1)
            q = 2 * np.pi * t / .85
            a, b = (ry or r) + .10, r + .10
            return p + tube(g(P + E * self.t * .3) + g(E) * (np.cos(q) * a)[:, None] + g(N) * (np.sin(q) * b)[:, None], .13, 5, mat, caps=False)
        return p

    def clips(self, mat, n=60, w=.9, l=1.5, h=.09):
        """strips of sheet metal folded over the edge"""
        out = []
        for a in np.arange(n) * 360. / n:
            P, N = self.p([1 - l / self.R, 1 - .5 * l / self.R, 1.], a, h)
            Q, M = self.p([1., 1 - .5 * l / self.R, 1 - l / self.R], a, h, True)
            E = P[-1] - P[-2]
            E = E / np.linalg.norm(E)
            q = np.concatenate([P[:2], [P[2]], [(P[2] + Q[0]) / 2 + E * (self.t * .5 + h)], [Q[0]], Q[1:]])
            U = np.concatenate([N[:3], [E], M])
            out.append(sweep(q, ring(8, w / 2, ry=h / 2, k=5), mat, up=U))
        return join(out)

    def studs(self, mat, u, n, r=.35, h=.55, a0=0., back=False):
        P, N = self.p(u, a0 + np.arange(n) * 360. / n, 0., back)
        return rivets(P, r, mat, N, h)

    def boss(self, mat, u=0., a=0., r=2.2, h=1.6, kind="dome", petals=0, knob=.2, base=None):
        P, N = self.p(max(u, 1e-3), a)
        return point(umbo(r, h, mat, kind, petals, knob, base, min(.5, self.t * .8)), P, N)

    # grips on the back. hand = (x, z) of the fist, gap = from the middle of the fist to the back of the shield
    def _bar(self, hand, gap, dz, x=0.):
        b, m = self.on(hand[0] + x, hand[1] + dz, 0., True)
        return b, m, self.on(*hand, 0., True)[0][1] - gap

    def cushion(self, cloth="velvet #7a1a1c", cord=None, s=6.4, hand=(0, 0), gap=4.8, metal=BRASS, h=1.0):
        """Indian and Persian: square pad for the knuckles and two cords held together in the fist"""
        x, z = hand
        out = [self.pad(cloth, [(x - s, z - s), (x + s, z - s), (x + s, z + s), (x - s, z + s)], .5, 9, 9, 0, .1, .5, True, h)]
        c = [(x - s, z - s), (x + s, z - s), (x + s, z + s), (x - s, z + s), (x - s, z - s)]
        for a, b in zip(c[:-1], c[1:]):
            out.append(self.line(metal if isinstance(metal, str) else BRASS, [a, b], .5, .45, .15, back=True, kind="rope"))
        for q in (-1, 1):
            P = []
            for dz, sx, f in ((8.2, 3.6, 0), (5.4, 2.0, .62), (2.6, .72, .97), (0, .62, 1.), (-2.6, .72, .97), (-5.4, 2.0, .62), (-8.2, 3.6, 0)):
                b, m, y = self._bar(hand, gap, dz, q * sx)
                P.append((x + q * sx, b[1] - .7 + (y - b[1] + .7) * f, z + dz))
            P = curve(P, 30)
            out.append(rope(P, .62, 3, 5, 7, cord or cloth))
            for i, d in ((0, 1), (-1, -1)):
                b, m = self.on(x + q * 3.6, z + d * 8.4, 0., True)
                out += [torus(b + m * 1.0, .75, .14, metal, (1, 0, 0), 18, 6), point(umbo(.9, .3, metal, "dome", 0, 0), b, m)]
        return join(out)

    def straps(self, mat="leather #4a2f1c", hand=(0, 0), gap=3.6, reach=22., w=3.0, arm=9.5, pad_=None, metal=IRON, buckle=False):
        """European way: one strap for the hand, a wide one for the forearm (reach = distance between them)"""
        out = []
        for x, hz, g, wd in ((hand[0], 5.6, gap, w * .85), (hand[0] - reach, 7.0, arm, w * 1.35)):
            yb = self.on(x, hand[1], 0., True)[0][1]
            P, U = [], []
            for q in np.linspace(-1, 1, 17):
                b, m = self.on(x, hand[1] + q * hz * (1.0 if abs(q) < .99 else 1.0), 0., True)
                f = max(0., 1 - abs(q) ** 3.2)
                P.append((x, b[1] - .22 + (yb - g - b[1] + .22) * f, hand[1] + q * hz))
            for q in (-1.35, 1.35):
                b, m = self.on(x, hand[1] + q * hz, .16, True)
                P.insert(0 if q < 0 else len(P), tuple(b))
                out.append(rivets([self.on(x + d, hand[1] + q * hz * .92, .28, True)[0] for d in (-wd * .28, wd * .28)], .38, metal, [m, m]))
            P = np.array(P)
            out.append(sweep(P, ring(12, .22, ry=wd / 2, k=3.4), mat, up=(1, 0, 0)))
        if pad_:
            x0, x1 = hand[0] - reach * 1.15, hand[0] - reach * .25
            out.append(self.pad(pad_, [(x0, hand[1] - 5), (x1, hand[1] - 5), (x1, hand[1] + 5), (x0, hand[1] + 5)], .4, 8, 10, 0, .1, .4, True, .8))
        return join(out)

    def handle(self, mat="leather #4a2f1c", hand=(0, 0), gap=4.0, l=8.5, r=.8, kind="loop", metal=IRON):
        """one upright handle in the middle: loop of leather or bar of wood with feet"""
        P = []
        n = 21
        for q in np.linspace(-1, 1, n):
            b, m, y = self._bar(hand, gap, q * l)
            f = 1 - abs(q) ** (2.6 if kind == "loop" else 5)
            P.append((hand[0], b[1] - .1 + (y - b[1] + .1) * f, hand[1] + q * l))
        P, t = np.array(P), np.linspace(-1, 1, n)
        rr = r * (1 + (.35 * np.abs(t) ** 4 if kind == "loop" else .12 * np.cos(t * 3.1) + .5 * np.abs(t) ** 6))
        p = lengthwise(sweep(P, ring(12, 1, k=2.2), mat, up=(1, 0, 0), scale=np.stack([rr * .85, rr], 1)))
        out = [p]
        for q in (-1, 1):
            if kind == "loop":
                out.append(self.pad(mat, [(hand[0] + a, hand[1] + q * (l + b)) for a, b in ((-1.7, -1.2), (1.7, -1.2), (1.7, 2.2), (-1.7, 2.2))][::q], .22, 4, 4, back=True))
            for d in (-.9, .9):
                b, m = self.on(hand[0] + d, hand[1] + q * (l + (1.4 if kind == "loop" else .2)), .2 if kind == "loop" else 0, True)
                out.append(rivets([b], .34, metal, [m]))
        return join(out)

    def stick(self, mat="wood #6b4a2c", z0=-60., z1=78., r=1.05, hand=(0, 0), gap=2.9, tie="leather #8a6a45", ties=(-.8, -.45, -.2, .2, .45, .8)):
        """long stick down the back, held in the middle: the hide shields of southern and eastern Africa"""
        z = np.linspace(z0, z1, 60)
        yb = self.on(0 * z + hand[0], np.clip(z, -self.H, self.H), 0., True)[0][:, 1]
        y0 = self.on(*hand, 0., True)[0][1] - gap
        f = np.exp(-((z - hand[1]) / 13.) ** 4)
        y = np.minimum(yb - r * 1.02, 1e9) * (1 - f) + y0 * f
        k = np.ones(9) / 9.
        y = np.convolve(np.pad(y, 4, "edge"), k, "valid")
        out = [lengthwise(tube(np.stack([0 * z + hand[0], y, z], 1), r * (1 - .18 * (z - z0) / (z1 - z0)), 12, mat))]
        for q in ties:
            a = hand[1] + q * self.H
            i = np.argmin(np.abs(z - a))
            b, m = self.on(hand[0], a, 0., True)
            c = np.array([hand[0], y[i], a])
            t = np.linspace(0, np.pi, 13)
            o = np.stack([hand[0] + np.cos(t) * r * 1.35, c[1] - np.sin(t) * r * 1.25, 0 * t + a], 1)
            o = np.concatenate([[(hand[0] + r * 1.9, b[1] + .1, a)], o, [(hand[0] - r * 1.9, b[1] + .1, a)]])
            out.append(sweep(o, ring(8, .14, ry=1.0, k=3), tie, up=(0, 0, 1)))
        return join(out), y

    def lace(self, mat, u=.72, n=24, cord="leather #6b4a2c"):
        """soft cover drawn over the edge and gathered on the back with a thong"""
        f = lambda a: u + .018 * np.sin(np.radians(np.asarray(a)) * n)
        a = np.arange(n) * 360. / n
        P, N = self.p(u + .035, a + 90. / n, .24, True)
        Q, M = self.p(u - .015, a + 270. / n, .10, True)
        z = np.stack([P + N * .1, Q], 1).reshape(-1, 3)
        c = [self.p(u + .035, b, .34, True)[0] for b in np.linspace(0, 360, 100)]
        return join([self.patch(mat, f, 1.0, h=.22, m=n * 8, n=8, back=True), tube(np.concatenate([z, z[:1]]), .2, 6, cord), tube(np.array(c), .22, 6, cord)])

    def feathers(self, mat="feather #e6dfce tip=#2a201a", a0=200., a1=340., n=16, l=22., w=5., strip=RED, u=.98, down=.75, seed=0, sw=3.2):
        """feathers hanging from the border, sewn to a cloth strip"""
        a = np.linspace(a0, a1, n)
        P, N = self.p(u, a, .15)
        q = np.radians(a)
        E = np.stack([np.cos(q), .25 + 0 * q, np.sin(q)], 1)
        D = E * (1 - down) + np.array([0, .10, -1.]) * down
        out = [feathers(P + N * .2, D, l, w, mat, .10, seed, "leather #7a4a2a", (0, 1, 0))]
        if strip:
            out.append(self.patch(strip, u - sw / self.R, u + .02, a0 - 4, a1 + 4, .16, .02, 4))
        return join(out)

    def finish(self, parts, hand=(0, 0), gap=4.6):
        """moves the fist to the origin"""
        b = self.on(*hand, 0., True)[0]
        return join(parts).move(-hand[0], gap - b[1], -hand[1])


def umbo(r=2.2, h=1.6, mat=BRASS, kind="dome", petals=0, knob=.2, base=None, sink=.5):
    """boss standing on the origin, along +X. kind: dome cone step spike"""
    q = np.linspace(0, np.pi / 2, 9)
    top = dict(dome=[(.12 + h * math.sin(a), r * max(.02, math.cos(a))) for a in q[1:]], cone=[(.12 + h * (1 - math.cos(a)) ** .8, r * max(.02, 1 - math.sin(a) ** 1.0 * .98)) for a in q[1:]],
               step=[(.12 + h * .45, r * .96), (.12 + h * .5, r * .70), (.12 + h * .55, r * .62), (.12 + h * .85, r * .5), (.12 + h, r * .02)],
               spike=[(.12 + h * .10, r * .9), (.12 + h * .22, r * .55), (.12 + h * .34, r * .32), (.12 + h * .7, r * .16), (.12 + h, r * .02)])[kind]
    out = [turned(mat, [(-sink, r * 1.26), (.02, r * 1.26), (.09, r * 1.18), (.12, r * 1.0)] + top, 26, .03)]
    if knob:
        out.append(finial("bud", r * knob, mat, (h + .02, 0, 0), (1, 0, 0), 12))
    if petals:
        a = np.linspace(0, 2 * np.pi, petals * 8, endpoint=False)
        rr = r * (1.34 + .30 * np.abs(np.sin(a * petals / 2)) ** .6)
        out.append(plate(np.stack([rr * np.cos(a), rr * np.sin(a)], 1), sink + .07, base or mat, bevel=.04, plane="yz").move(.035 - sink / 2))
    return join(out)


def shield(front="leather #2a1d15", back=None, R=22., dome=((0, 6.), (.5, 4.6), (1, 0)), t=.4, outline=None, bow=0., warp=0., coil=0., picture=False, rim=("leather #1b1411", .45), rings=(), studs=(), bosses=(),
           grip=("cushion", {}), hand=(0, 0), gap=4.6, more=None, n=22, m=96, seed=0):
    """rim = (material, radius, more arguments of Shield.edge); rings = [(u, width, height, material)]; studs = [(u, number, radius, material)];
    bosses = [(u, number, first angle, radius, height, material, more arguments of umbo)]; grip = (cushion | straps | handle | stick, its arguments);
    hand: place of the fist behind the shield; gap: fist to shield; more = function(Shield) giving further parts"""
    S = Shield(R, dome, t, outline, bow, warp, coil, seed)
    out = [S.shell(front, back, n, m, picture)]
    if rim:
        out.append(S.edge(rim[0], rim[1], **(rim[2] if len(rim) > 2 else {})))
    for u, w, h, mt in rings:
        out.append(S.patch(mt, u - w / 2 / S.R, u + w / 2 / S.R, h=h, prof=[(0, h * .35), (.3, h), (.7, h), (1, h * .35)], n=6))
    for u, k, r, mt in studs:
        out.append(S.studs(mt, u, k, r))
    for b in bosses:
        u, k, a0, r, h, mt = b[:6]
        out += [S.boss(mt, u, a0 + i * 360. / k, r, h, **(b[6] if len(b) > 6 else {})) for i in range(k)]
    if grip:
        g = getattr(S, grip[0])(hand=hand, gap=gap, **grip[1])
        out.append(g[0] if isinstance(g, tuple) else g)
    if more:
        out.append(more(S))
    return S.finish(out, hand, gap)


# special parts of single shields
def _gasha(S):
    """silver plates of an Ethiopian parade shield"""
    P, F = ornate("silver", "#17110d", "bl_pierce", 6.2, 1.6, .12, uv=True), fine("silver", .34, .4)
    saw = lambda u, d, k: (lambda a: u + d * np.abs((np.asarray(a) * k / 360.) % 1 - .5) * 2)
    out = [S.clips(F, 60, 1.15, 1.7), S.patch(F, .855, .925, h=.10, n=5), S.studs(F, .89, 40, .30, .6)]
    for k in range(16):
        a = k * 22.5
        out.append(S.patch(P, .565, .835, a - 7.6, a + 7.6, .10, n=8, m=8))
    out += [S.studs(F, .70, 16, .30, .6), S.patch(P, saw(.435, -.045, 34), .53, h=.10, m=34 * 4, n=5), S.studs(F, .505, 24, .22, .6),
            S.patch(P, saw(.325, -.035, 26), .385, h=.10, m=26 * 4, n=4), S.studs(F, .37, 12, .22, .6), S.patch(P, .10, saw(.20, .055, 18), h=.10, m=18 * 4, n=6), S.boss(F, 0, 0, 2.5, 1.5, "dome", 0, 0)]
    for a in (14, -14, 166, 194):
        out.append(S.boss(F, .345, a, 1.9, 1.35, "dome", 0, 0))
    return join(out)


def _zulu(spot, z=(-70., 82.), n=9, x=4.6, tail="hair #5a4526"):
    """two rows of strips laced through slits, stick with a fur tuft"""
    def fn(S):
        out, p = [], S.H * 1.52 / n / 2
        for s in (-1, 1):
            for k in range(-n, n + 1):
                c = k * p
                if abs(c) > S.H * .80 or abs(k) == 0:
                    continue
                q = [(s * (x - 1.9), c - p * .29), (s * (x + 1.9), c - p * .29), (s * (x + 1.9), c + p * .29), (s * (x - 1.9), c + p * .29)]
                out += [S.pad(spot, q, .16, 3, 4), S.pad(spot, q, .16, 3, 3, back=True)]
                for d in (-2.05, 2.05):
                    out.append(S.line("plain #120d0a rough=.9", [(s * x + d, c - p * .34), (s * x + d, c + p * .34)], .22, .10))
        k, y = S.stick("wood #6b4a2c", *z, gap=2.9)
        T = Stem([(0, 0, .9), (6, 0, 1.0), (13, 0, .8), (17, 0, .3)])
        out += [k, fur(T, .3, 15.5, tail, 3.4, 420, .055, -.8, 2, droop=.3).rot("y", -90).move(0, y[-1], z[1] - 15)]
        return join(out)
    return fn


def _sokoto(S):
    """raised thongs on the stitched leather shield: seams, lattice with bosses, crosses, middle square"""
    L, D, W = "leather #8a5a34 wear=.5", "leather #2c1a12", S.W
    out = []
    for z in (-15.5, 17.5):
        out.append(S.line(D, [(-S.r(180) * .985, z), (S.r(0) * .985, z)], 2.6, .45, k=4))
        for e in (-.95, .95):
            P, N = S.on(np.linspace(-W * .95, W * .95, 60), z + e, .24)
            out.append(stitch(P, N, "leather #c9a878", 1.5, .10))
    zz = lambda x0, x1, z0, z1, k: [(x0 + (x1 - x0) * (i % 2), z0 + (z1 - z0) * i / k) for i in range(k + 1)]
    corner = lambda q: [p for a in q for p in (a, a)][1:-1]
    for s in (-1, 1):                                            # two columns of crossing thongs with bosses in the lozenges
        for i in (0, 1):
            q = zz(s * 10.5, s * 21.5, -14, 16, 4)
            out.append(S.line(L, corner([(s * 32 - a, b) if i else (a, b) for a, b in q]), .75, .42))
        for z in (-10.2, -2.8, 4.8, 12.2):
            out.append(S.boss(IRON, *_polar(S, s * 16, z), 1.0, .5, "dome", 0, 0))
    q = [(-7, -6.5), (7, -6.5), (7, 8), (-7, 8), (-7, -6.5)]
    out += [S.pad(D, q[:4], .22, 5, 5), S.line(L, corner(q), .7, .45)]
    for z in (-31, 33):
        out += [S.line(D, [(-7, z), (7, z)], 1.0, .4), S.line(D, [(0, z - 6), (0, z + 6)], 1.0, .4, .05)]
    for z0, z1 in ((-49, -42),):
        out += [S.line(L, corner([(-W * .88 + (W * 1.76) * i / 9, z0 if i % 2 else z1) for i in range(10)]), .7, .4), S.line(L, [(-W * .9, z1 + 1.4), (W * .9, z1 + 1.4)], .8, .4)]
    a = np.linspace(22, 158, 15)
    q = [S.r(b) * (.80 if i % 2 else .94) * np.array([math.cos(math.radians(b)), math.sin(math.radians(b))]) for i, b in enumerate(a)]
    out.append(S.line(L, corner([tuple(v) for v in q]), .7, .4))
    z = -S.H + .8                                                # stick that stiffens the lower edge
    out.append(lengthwise(tube([S.on(x, z, .2)[0] for x in np.linspace(-W - 1.5, W + 1.5, 9)], 1.0, 10, "wood #6b4a2c")))
    return join(out)


def _polar(S, x, z):
    a = math.degrees(math.atan2(z, x))
    return math.hypot(x, z) / S.r(a), a


def _tassels(at, mat="silk #a3211c", l=10., cord=3.):
    def fn(S):
        return join([tassel(S.on(x, z, .1)[0], l, .8, mat, cord=cord, down=(0, .25, -1)) for x, z in at])
    return fn


def _madu(S):
    """two blackbuck horns behind a small steel shield"""
    out = []
    for s in (-1, 1):
        t = np.linspace(0, 1, 150)
        w = t * 2 * np.pi * 2.6
        P = np.stack([s * 1.0 + 1.5 * t * np.sin(w) * (1 - .3 * t), -2.6 - S.t + 1.0 * np.cos(w) * t, s * (2 + 47 * t)], 1)
        r = 1.75 * (1 - .78 * t) * (1 + .07 * np.sin(t * 2 * np.pi * 30) * (t < .8))
        out += [lengthwise(tube(P, r, 12, "horn #2a211b")), point(turned(STEEL_M, [(-2.5, .62), (0, .60), (.3, .66), (.8, .5), (4.5, .05)], 12), P[-1], P[-1] - P[-4])]
    for z in (-3.5, 3.5):
        out.append(torus((0, -2.4 - S.t, z), 2.6, .3, STEEL_M, (0, 0, 1), 24, 8))
    out.append(lengthwise(tube([(0, -4.4, -6), (0, -5.6, -3), (0, -5.8, 0), (0, -5.6, 3), (0, -4.4, 6)], .7, 10, "leather #4a2318")))
    return join(out)


def _targe(S):
    """nails and tooled lines of a Highland targe"""
    N, out = fine("brass", .32, .4), []
    for u, k in ((.93, 56), (.70, 42), (.27, 18)):
        out.append(S.studs(N, u, k, .36, .6))
    for k in range(6):
        P, M = S.p(np.linspace(.36, .62, 5), k * 60)
        out += [rivets(P, .32, N, M, .6), S.patch("leather #59341d", .37, .62, k * 60 + 12, k * 60 + 48, .14, n=6, m=10), S.boss(N, .49, k * 60 + 30, 1.3, .7, "dome", 0, 0)]
    return join(out)


def _scallop(S, mat, n=10):
    return S.patch(mat, .06, lambda a: .30 + .035 * np.abs(np.sin(np.radians(np.asarray(a)) * n / 2)), h=.14, m=n * 10, n=6)


def _adarga():
    """outline of two overlapping ovals"""
    a = np.radians(np.linspace(0, 360, 73)[:-1])
    r = [max((d * 11 * math.cos(t) * 32 ** 2 + 18 * 32 * math.sqrt(max(0, 18 ** 2 * math.sin(t) ** 2 + 32 ** 2 * math.cos(t) ** 2 - (11 * math.sin(t)) ** 2))) / (32 ** 2 * math.cos(t) ** 2 + 18 ** 2 * math.sin(t) ** 2) for d in (-1, 1)) for t in a]
    return [(p * math.cos(t), p * math.sin(t)) for p, t in zip(r, a)]


def _shields():
    lac, koft = "lacquer #17120f", ornate("gold", "#1b1c20", size=4)
    hide, buff = "leather #3a2a1e rough=.6", "suede #b79a6b"
    dh = [(0, 7.6), (.35, 6.6), (.7, 4.0), (.92, 1.0), (1, .5)]
    zl = "leather #c9b48f"
    cone = [(0, 11.5), (.08, 11.0), (.14, 9.4), (.26, 8.4), (.40, 7.0), (.55, 4.6), (.85, .8), (.93, .3), (1, .9)]
    b4 = lambda m, r=2.0, u=.40, **k: (u, 4, 45, r, r * .75, m, {**dict(petals=8), **k})
    plains = lambda p, **k: {**S_(front=painted(p, .75, bumpy=.5), back="leather #b08f5e", picture=True, R=22, dome=[(0, 4.5), (.5, 3.6), (1, 0)], t=.8, warp=.18, rim=(buff, .6), grip=("straps", dict(mat=buff, arm=8.0, w=2.4, metal="leather #7a5a38")),
                                  hand=(9, 0), gap=4.2, more=lambda S: join([S.feathers(l=20, n=15), S.lace(buff)])), **k}
    return dict(
        dhal=S_(front=painted("bl_mughal", .30, bumpy=.05, metal=1), back="velvet #5d1719", picture=True, R=22, dome=dh, t=.28, rim=(GOLD, .42), bosses=[b4(GOLD)], rings=[(.955, .5, .16, GOLD)], more=lambda S: S.studs(GOLD, .905, 48, .2)),
        dhal_steel=S_(front=fine("steel", .34, .35), back="velvet #274034", R=20, dome=dh, t=.25, rim=(BRASS, .4), bosses=[b4(BRASS, 1.9)], rings=[(.93, 1.7, .10, koft), (.80, .3, .14, BRASS)], more=lambda S: S.patch(koft, .03, lambda a: .19 + .06 * np.abs(np.sin(np.radians(np.asarray(a)) * 6)), h=.10, m=96, n=6)),
        dhal_hide=S_(front="lacquer #1c1310 rough=.3", back="leather #6b4026", R=24, dome=[(0, 6.6), (.5, 5.0), (.85, 1.6), (.94, .9), (1, 1.6)], t=.7, rim=None, bosses=[b4(BRASS, 2.1, .42), (.42, 1, 90, 1.6, 1.0, BRASS, dict(kind="step"))], rings=[(.80, .35, .14, GOLD), (.85, .35, .14, GOLD)]),
        sipar=S_(front=painted("bl_sipar", .32, bumpy=.10, metal=1), back="silk #6d1b1e", picture=True, R=21.5, dome=[(0, 8.6), (.3, 7.6), (.65, 4.6), (.9, 1.2), (1, .4)], t=.25, rim=(GOLD, .4), rings=[(.80, .35, .12, GOLD)], bosses=[b4(KOFT, 1.9, .47, kind="dome")]),
        kalkan=S_(front=painted("bl_kalkan", .62, bumpy=.5), back="leather #6d3320", picture=True, R=30, dome=[(0, 9.5), (.25, 8.0), (.6, 4.8), (1, 0)], t=1.0, coil=1.0, rim=("leather #4a1f18", .7), bosses=[(0, 1, 0, 6.6, 4.0, KOFT_S, dict(petals=12, knob=.16, base=fine("steel", .36)))], studs=[(.265, 12, .28, SILVER)]),
        lathial_shield=S_(front="lacquer #1a1411 rough=.42", back=cane("#8f6a3c"), R=20, dome=[(0, 6.5), (.5, 4.6), (1, 0)], t=.8, coil=1.25, rim=("leather #241812", .55, dict(kind="whip")), bosses=[(0, 1, 0, 2.6, 1.8, IRON), (.52, 4, 45, 1.6, 1.0, IRON)], grip=("cushion", dict(cloth="cotton #8a2a22"))),
        madu=S_(front=fine("steel", .34, .3), back=fine("steel", .5, .6), R=10, dome=[(0, 3.6), (.5, 2.8), (1, 0)], t=.25, rim=(BRASS, .3), bosses=[(.52, 4, 45, .9, .6, BRASS, dict(petals=6))], grip=None, gap=5.6, more=_madu),
        turs=S_(front="leather #2a2019 rough=.42 grain=.4", R=15, dome=[(0, 6.4), (.07, 6.1), (.13, 4.4), (.30, 4.0), (.34, 4.5), (.38, 4.0), (.55, 2.6), (.59, 3.0), (.63, 2.4), (.84, .7), (.93, 1.5), (1, 3.4)], t=.6, rim=None, n=60, studs=[(.46, 16, .3, BRASS), (.75, 24, .3, BRASS)], bosses=[(0, 1, 0, 1.1, .8, BRASS)], grip=("handle", dict(mat="leather #4a2f1c", l=6, r=.75))),
        gasha=S_(front="leather #17110d rough=.62", back="leather #6b4a30", R=24.5, dome=cone, t=.7, n=40, rim=("leather #17110d", .5), grip=("handle", dict(mat="leather #7a3d22", l=7.5)), more=_gasha),
        gasha_plain=S_(front="leather #2a1f18 rough=.7", back="leather #6b4a30", R=24.5, dome=cone, t=.8, n=40, rim=("leather #2a1f18", .55), rings=[(u, .8, .18, "leather #2a1f18") for u in (.26, .42, .58, .74)], studs=[(.89, 30, .32, BRASS)], bosses=[(0, 1, 0, 1.8, 1.2, BRASS)], grip=("handle", dict(mat="leather #7a3d22", l=7.5))),
        beja_shield=S_(front="leather #8a6a45 rough=.75", R=26, dome=[(0, 10), (.10, 9.4), (.2, 5.4), (.5, 3.4), (.9, .4), (1, 1.4)], t=.8, n=34, warp=.15, rim=None, grip=("handle", dict(l=7.5)), more=lambda S: join([S.line("leather #5a3a22", [(q * 21, 0), (q * 8, 0)], 1.2, .4, .12) for q in (-1, 1)])),
        # Africa: hide with hair, leather, wood, cane
        zulu_shield=S_(front=cowhide("#e4dccb", "#2a1d15", .42, 2.6), back="suede #b79c74 dirt=.2", outline=(34, 60, 1.78), R=0, dome=[(0, 1.6), (.6, 1.1), (1, 0)], bow=2.4, warp=.35, t=.55, rim=None, grip=None, gap=2.9, n=26, m=110, more=_zulu("leather #3a281c")),
        zulu_shield_black=S_(front=cowhide("#1d1713", "#2c211a", .5, 2.6), back="suede #a98c64 dirt=.2", outline=(34, 60, 1.78), R=0, dome=[(0, 1.6), (.6, 1.1), (1, 0)], bow=2.4, warp=.35, t=.55, rim=None, grip=None, gap=2.9, n=26, m=110, seed=2, more=_zulu(zl)),
        zulu_shield_small=S_(front=cowhide("#e4dccb", "#5a2f1c", .55, 1.8, seed=3), back="suede #b79c74 dirt=.2", outline=(24, 44, 1.8), R=0, dome=[(0, 1.4), (.6, 1.0), (1, 0)], bow=1.8, warp=.28, t=.5, rim=None, grip=None, gap=2.9, n=24, m=100, seed=3, more=_zulu("leather #4a2f1c", (-50, 60), 7, 3.9)),
        ngoni_shield=S_(front=cowhide("#dccfb6", "#3a2318", .5, 1.6, .5, 5), back="suede #b79c74 dirt=.2", outline=(22, 38, 1.9), R=0, dome=[(0, 1.4), (.6, 1.0), (1, 0)], bow=2.2, warp=.3, t=.5, rim=None, grip=None, gap=2.9, n=24, m=100, seed=5, more=_zulu(zl, (-46, 54), 6, 3.7, "hair #2a1c14")),
        maasai_shield=S_(front=painted("bl_maasai", .7, bumpy=.5), back="suede #9a7a52 dirt=.2", picture=True, outline=(27, 48, 2.0), R=0, dome=[(0, 5.5), (.15, 3.6), (.6, 2.2), (1, 0)], bow=6.5, warp=.2, t=.7, rim=("leather #7a5a38", .7, dict(kind="whip")), grip=None, gap=3.2, m=110, more=lambda S: S.stick("wood #5a3a22", -47, 47, 1.2, gap=3.2)[0]),
        sokoto_shield=S_(front="leather #7d5232 scale=2 grain=.7", back="leather #a98a5c", outline=[(29, -54), (29, -54), (30, -20), (30, 14), (26, 38), (12, 53), (0, 56), (-12, 53), (-26, 38), (-30, 14), (-30, -20), (-29, -54), (-29, -54)], R=0, dome=[(0, 2.4), (.6, 1.6), (1, 0)], bow=4.0, t=.9, warp=.15,
                 rim=("leather #5b3520", .75, dict(kind="whip")), grip=("handle", dict(mat="leather #5b3520", l=9)), n=26, m=130, more=_sokoto),
        tuareg_shield=S_(front="leather #d9cdb0 dirt=.5 scale=2 grain=.6", back="leather #cbb98f", outline=[(27, -50), (27, -50), (31, -20), (31, 15), (28, 46), (28, 46), (10, 52), (-10, 52), (-28, 46), (-28, 46), (-31, 15), (-31, -20), (-27, -50), (-27, -50)], R=0, dome=[(0, 2.2), (.6, 1.4), (1, 0)], bow=4.0, t=.6, warp=.25, seed=4,
                  rim=("leather #a98a5c", .5), grip=("handle", dict(l=9)), n=26, m=130, more=lambda S: join([S.line("leather #6d2a1c", [(0, -34), (0, 40)], 1.0, .26), S.line("leather #6d2a1c", [(-9, 14), (9, 14)], 1.0, .26), S.line("leather #3a5a3a", [(-6, 20), (6, 20)], .8, .26), S.line("leather #3a5a3a", [(-6, 8), (6, 8)], .8, .26), S.boss(BRASS, .27, 90, 1.6, .5, "step", 0, 0), S.studs(BRASS, .93, 36, .3)])),
        lunda_shield=S_(front=carved("#4a2d1a", "bl_chip", 13, 1.2, .5, "#1a100a"), back="wood #5b3a22", outline=(21, 46, 3.4), R=0, dome=[(0, 3.2), (.12, 2.2), (.5, 1.6), (1, 0)], bow=5.5, t=1.5, rim=("wood #2e1b10", .9), grip=("handle", dict(mat="wood #4a2d1a", kind="bar", l=9, r=1.1)), gap=4.4, m=120, n=26,
                 rings=[(.86, 1.6, .35, "wood #2e1b10")], bosses=[(0, 1, 0, 3.4, 2.4, fine("copper", .4, .5), dict(kind="cone"))], studs=[(.93, 46, .34, fine("brass", .35, .5))]),
        congo_shield=S_(front=painted("bl_congo", .6, bumpy=.6), back=cane("#a57e48"), picture=True, outline=(18, 56, 2.7), R=0, dome=[(0, 2.4), (.6, 1.6), (1, 0)], bow=4.5, t=1.0, rim=(cane("#6b4a28"), .9, dict(kind="whip")), grip=("handle", dict(mat="wood #4a2d1a", kind="bar", l=9, r=1.1)), m=120, n=30,
                 more=lambda S: join([S.line("wood #4a2d1a", [(x, -S.H * .8), (x, S.H * .8)], 1.3, 1.1, back=True) for x in (-9, 9)] + [S.pad("wood #3a2213", [(-3.2, -7), (3.2, -7), (3.2, 7), (-3.2, 7)], .5, 6, 5, round_=1.6)])),
        # East Asia
        tiger_shield=S_(front=painted("bl_tiger", .58, bumpy=.5), back=cane("#a98146"), picture=True, R=38, dome=[(0, 14.5), (.10, 14.0), (.22, 11.4), (.45, 7.0), (.8, 2.0), (1, 0)], t=1.2, coil=1.45, m=110, rim=(cane("#8a6434"), .95, dict(kind="whip")), grip=("straps", dict(mat=cane("#8a6434"), arm=10, w=2.6)), hand=(12, 0), gap=5.0),
        tengpai=S_(front=cane("#b58a4c"), back=cane("#a98146"), R=38, dome=[(0, 14.5), (.10, 14.0), (.22, 11.4), (.45, 7.0), (.8, 2.0), (1, 0)], t=1.2, coil=1.45, m=110, rim=(cane("#7d5a2e"), .95, dict(kind="whip")), grip=("straps", dict(mat=cane("#8a6434"), arm=10, w=2.6)), hand=(12, 0), gap=5.0),
        tameng=S_(front=cane("#8a5f30"), back=cane("#a98146"), R=24, dome=[(0, 7.0), (.5, 5.0), (1, 0)], t=1.0, coil=1.2, rim=(BRASS, .5), bosses=[(0, 1, 0, 3.6, 2.4, BRASS, dict(petals=8)), (.62, 6, 0, 1.5, .8, BRASS)], grip=("cushion", dict(cloth="cotton #6d1d1c")), gap=4.8),
        # Americas
        lakota_shield=plains("bl_lakota"), kiowa_shield=plains("bl_kiowa", more=lambda S: join([S.feathers("feather #3a2c22 tip=#e6dfce", 190, 350, 20, 18, 4.4, "wool #22335a"), S.lace(buff)])),
        comanche_shield=plains("bl_comanche", R=23, more=lambda S: join([S.feathers("feather #4a3424 tip=#cbb893", 0, 340, 26, 17, 4.2, "wool #a3211c", down=.35, seed=4), S.lace(buff)])),
        chimalli=S_(front=painted("bl_fret", .8, bumpy=.7), back=cane("#b99a5c"), picture=True, R=26, dome=[(0, 1.8), (1, 0)], t=1.0, rim=("leather #7a4a2a", .7), hand=(9, 0), gap=3.8, grip=("straps", dict(arm=8.5, w=2.2)),
                    more=lambda S: join([S.feathers("feather #c9a23c", 0, 356, 90, 5.5, 2.0, None, .97, 0.0, 3), S.feathers("feather #2f7a52 tip=#1c3a2a", 205, 335, 26, 26, 3.6, "feather #a3211c", .95, .8, 5, 2.0)])),
        cuera_shield=S_(front=painted("bl_crest", .62, bumpy=.6), back="suede #9c7a4c dirt=.2", picture=True, outline=(26, 30, 2.1), R=0, dome=[(0, 4.4), (.6, 3.0), (1, 0)], t=.9, warp=.12, rim=("leather #3a2417", .7, dict(kind="whip")), grip=("straps", dict(arm=9)), hand=(9, 0), gap=4.0),
        adarga=S_(front="leather #a98556 scale=2 grain=.7", back="suede #9c7a4c dirt=.2", outline=_adarga(), R=0, dome=[(0, 3.8), (.6, 2.6), (1, 0)], t=.7, warp=.2, m=140, rim=("leather #6b4526", .55), grip=("straps", dict(arm=9)), hand=(9, 0), gap=4.0,
                  more=lambda S: join([S.line("leather #6b4526", [(0, -26), (0, 26)], .8, .3), _tassels([(-6, 6), (6, 6), (-6, -6), (6, -6)], "silk #8d1c1c", 7, 1.5)(S)] + [S.patch("leather #8a6438", .84, .86, h=.12)])),
        # Europe
        targe=S_(front="leather #4a2a18 scale=2 grain=.7", back="suede #a98a5c dirt=.2", R=25, dome=[(0, 1.6), (.8, 1.2), (1, 0)], t=1.3, rim=("leather #3a2012", .75), grip=("straps", dict(arm=9.5)), hand=(10, 0), gap=4.0, bosses=[(0, 1, 0, 3.2, 2.0, fine("brass", .32, .4), dict(petals=10, knob=.3))], rings=[(.80, .8, .16, "leather #59341d")], more=_targe),
        rotella=S_(front=fine("steel", .33, .25), back="leather #5a2a1c", R=28, dome=[(0, 8.5), (.2, 7.4), (.6, 4.4), (.93, .7), (1, .2)], t=.3, rim=(fine("steel", .33, .2), .55), rings=[(.88, 2.8, .12, ornate("steel", "#33312f", size=4)), (.60, 1.8, .12, ornate("steel", "#33312f", size=4))], studs=[(.955, 36, .4, BRASS)],
                   bosses=[(0, 1, 0, 3.0, 5.0, fine("steel", .33, .2), dict(kind="spike", petals=8, knob=0))], grip=("straps", dict(arm=10, pad_="velvet #6d1d1c")), hand=(11, 0), gap=4.2, more=lambda S: join([S.patch(ornate("steel", "#33312f", size=4), .25, .53, k * 60 - 9, k * 60 + 9, .12, n=8) for k in range(6)])),
        buckler=S_(front=fine("steel", .36, .35), back="leather #4a2a1c", R=16, dome=[(0, 2.6), (.8, 1.4), (1, 0)], t=.3, rim=(fine("steel", .36, .3), .45), rings=[(.68, .7, .2, fine("steel", .36, .3))], studs=[(.85, 16, .35, BRASS)], bosses=[(0, 1, 0, 5.4, 4.6, fine("steel", .34, .3), dict(knob=.14))], grip=("handle", dict(mat="wood #4a2d1a", kind="bar", l=7, r=1.1)), gap=1.6))


SHIELDS = _shields()


# ---------------------------------------------------------------- bows
def gilt(ground="#5a1714", art="bl_scroll", size=4.0, kind="lacquer", gold="#d6a648", wear=.25, uv=False):
    """gold painting or embroidery on lacquer, leather, velvet or silk: bows, quivers, bow cases"""
    name = "gilt %s %s size=%s %s %s wear=%s uv=%s" % (ground, art, size, kind, gold, wear, uv)

    def fn(nm):
        n = mat.Net(nm)
        g, c = mat.rgb(ground), mat.rgb(gold)
        rough, sheen, coat = dict(lacquer=(.30, 0, .5), leather=(.55, 0, .05), velvet=(.92, .7, 0), silk=(.55, .35, 0))[kind]
        k = n.ramp(image(n, art, n.uv(13.46 / size)) if uv else image(n, art, n.rest(13.46 / size), box=True), .35, .6)
        a, w = n.noise(3, 6, .7), n.math("MULTIPLY", n.ramp(n.noise(5, 5, .7, seed=4), .5, .75), wear)
        m = n.math("MULTIPLY", k, n.math("SUBTRACT", 1, w), clamp=True)
        col = n.mix(m, n.mix(n.ramp(a, .3, .7), mat.shade(g, .7), mat.shade(g, 1.25)), n.mix(n.ramp(a, .3, .7), mat.shade(c, .8), mat.shade(c, 1.1)))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .6), col, mat.shade(g, .25))
        return n.finish(mat.grime(n, col, .25), n.math("ADD", rough, n.math("MULTIPLY", m, .36 - rough)), n.math("MULTIPLY", m, .85),
                        n.bump(m, .25, .02, n.bump(n.noise(60, 3, .6), .12, .01)), Coat_Weight=coat, Coat_Roughness=.15, Sheen_Weight=sheen)
    return own(name, fn)


def bark(c="#a3653a", streak="#26160d", amount=.5):
    """birch bark laid over Manchu and Siberian bows and arrow cases: short dark dashes across the length"""
    def fn(nm):
        n = mat.Net(nm)
        k = mat.rgb(c)
        a, d = n.noise(2.2, 5, .6), n.noise(1, 2, .4, vec=n.uv((62, 9)))
        col = n.mix(n.ramp(a, .3, .7), mat.shade(k, .7), mat.shade(k, 1.3))
        m = n.ramp(d, .70 - .16 * amount, .74 - .16 * amount)
        col = n.mix(n.math("MULTIPLY", m, .85), col, mat.rgb(streak))
        col = n.mix(n.math("MULTIPLY", n.ramp(n.attr("cav", "Fac"), .02, .4), .6), col, mat.shade(k, .2))
        return n.finish(mat.grime(n, col, .3), .42, 0, n.bump(m, -.25, .02), Coat_Weight=.35, Coat_Roughness=.2)
    return own("bark %s %s %s" % (c, streak, amount), fn)


class Bow:
    """Shape of a bow in the XZ plane: it shoots towards +X, limbs up and down, string on the -X side, fist at the origin.
    limb = [(x, z), ...] of the STRUNG upper limb from the grip to the tip; lower: the same for the lower limb where it differs (z also positive).
    draw = cm the string is pulled back (the limbs bend, the string keeps its length); work = where along the limb it bends;
    nock = cm from the tip to the string; bridge = (place 0..1, height) of string bridges at the knees; lift = height of the arrow over the fist."""

    def __init__(self, limb, lower=None, w=1.6, t=1.2, k=2.4, draw=0., work=((0, .1), (.2, .6), (.5, 1), (.72, .4), (.82, 0), (1, 0)), nock=1.6, bridge=None, lift=5.2, string_r=.17):
        self.w, self.t, self.k, self.nock, self.bridge, self.lift, self.r, self.pull = w, t, k, nock, bridge, lift, string_r, None
        self.H = []
        for q in (limb, lower if lower is not None else limb):
            P = curve(q, 121)
            l = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
            d = np.gradient(P, axis=0)
            c = np.cumsum(table(work, np.linspace(0, 1, 121)))
            self.H.append(dict(p0=P[0], L=l, a=np.arctan2(d[:, 0], d[:, 1]), B=(c - c[0]) / (c[-1] - c[0])))
        self.s = np.linspace(0, 1, 121)
        self.set(0.)
        q = self.path()
        self.S0 = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        self.x0 = float(np.interp(lift, q[:, 1], q[:, 0]))      # string at rest beside the arrow
        if draw:
            self.pull, lo, hi = np.array([self.x0 - draw, lift]), 0., 3.
            for _ in range(34):
                b = (lo + hi) / 2
                self.set(b)
                q = self.path()
                lo, hi = (b, hi) if np.linalg.norm(np.diff(q, axis=0), axis=1).sum() > self.S0 else (lo, b)
        self.Q = self.path()

    def set(self, b):
        self.P, self.N = [], []
        for h, sg in zip(self.H, (1, -1)):
            a = h["a"] - b * h["B"]
            v = np.stack([np.sin(a), np.cos(a)], 1)
            P = h["p0"] + np.concatenate([[[0, 0]], np.cumsum((v[1:] + v[:-1]) / 2, 0)]) * h["L"] / 120
            self.P.append(P * (1, sg))
            self.N.append(np.stack([-np.cos(a), np.sin(a)], 1) * (1, sg))                  # towards the string

    def path(self):
        """the taut string from the lower to the upper nock: it lies on the belly wherever the limb stands in its way"""
        A = []
        for h, P, N in zip(self.H, self.P, self.N):
            m = self.s <= 1 - (self.nock + .8) / h["L"]
            A.append((P + N * (table(self.t, self.s) + self.r)[:, None])[m])
            if self.bridge:
                i = int(round(self.bridge[0] * 120))
                A.append((P[i] + N[i] * (table(self.t, self.bridge[0]) + self.bridge[1] + self.r))[None])
        top = [q[-1][1] for q in A[::2 if self.bridge else 1]]
        A = np.concatenate(A)
        A = A[(A[:, 1] <= top[0] + 1e-6) & (A[:, 1] >= top[1] - 1e-6)]                     # nothing beyond the nocks
        if self.pull is not None:
            A = np.concatenate([A, self.pull[None]])
        A = A[np.argsort(A[:, 1], kind="stable")]
        h = []
        for p in A:
            while len(h) > 1 and (p[0] - h[-2][0]) * (h[-1][1] - h[-2][1]) - (p[1] - h[-2][1]) * (h[-1][0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return np.array(h)

    def stem(self, n=64):
        """the whole bow as one Stem from the lower to the upper tip (angle 90 = belly)"""
        s = np.linspace(0, 1, n)
        f = lambda P: np.stack([np.interp(s, self.s, P[:, j]) for j in (0, 1)], 1)
        U, D = f(self.P[0]), f(self.P[1])
        w, t, k = table(self.w, s), table(self.t, s), table(self.k, s)
        rows = [(D[i, 0], D[i, 1], w[i], t[i], k[i]) for i in range(n - 1, 0, -1)]
        if np.linalg.norm(U[0] - D[0]) > .02:
            rows.append((D[0, 0], D[0, 1], w[0], t[0], k[0]))
        return Stem(rows + [(U[i, 0], U[i, 1], w[i], t[i], k[i]) for i in range(n)], 500)


VANE = dict(low=[(0, .7), (.06, 1), (.3, .85), (.7, .45), (1, .0)], parabolic=[(0, .25), (.08, .8), (.25, 1), (.5, .9), (.8, .45), (1, 0)], long=[(0, .35), (.05, .85), (.2, 1), (.7, .9), (.92, .5), (1, 0)],
            shield=[(0, .1), (.03, .9), (.15, 1), (.5, .72), (1, 0)], round=[(0, 0), (.15, .8), (.5, 1), (.85, .8), (1, 0)])


def arrowhead(kind="bodkin", mat=IRON, size=1.):
    """small heads from x = 0 (end of the shaft) forward: bodkin leaf broad barbed trade fork whistle blunt stone wood"""
    k = size
    B = lambda L, w, t, **a: Blade(L * k, w if not np.isscalar(w) else w * k, t * k, rows=16, **{**dict(sec="diamond", edges=2, bevel=.2, tip=(L * k * .5, .5, 1.25)), **a}).part(steel("old"))
    neck = lambda l=2.4: turned(mat, [(-1.6 * k, .52), (-1.4 * k, .58), (.2, .50), (.5 * k, .34 * k), (l * k, .26 * k)], 8)
    if kind == "bodkin":
        return turned(mat, [(-1.4, .55), (0, .56), (.9 * k, .42 * k), (1.3 * k, .60 * k), (6.5 * k, 0)], 4)
    if kind == "leaf":
        return neck() + B(6.5, [(0, .5 * k), (.35, 2.0 * k), (1, .8 * k)], .45).move(1.6 * k)
    if kind == "broad":
        return neck() + B(8.5, [(0, .6 * k), (.3, 3.2 * k), (1, 1.2 * k)], .45).move(1.6 * k)
    if kind == "barbed":
        o = [(0, .28), (-2.6, 1.55), (-2.2, 1.65), (5.4, 0)]
        return neck(3.2) + plate([(a * k + 2.6 * k, b * k) for a, b in o] + [(a * k + 2.6 * k, -b * k) for a, b in o[::-1][1:]], .28 * k, "iron rough=.5", bevel=.07)
    if kind == "trade":
        o = [(-1.8, .35), (-1.5, .45), (-1.2, .35), (-.6, .4), (0, 1.0), (5.8, 0)]
        return plate([(a * k + 1.2, b * k) for a, b in o] + [(a * k + 1.2, -b * k) for a, b in o[::-1][1:]], .2 * k, "iron rough=.55", bevel=.05)
    if kind == "fork":
        a = np.radians(np.linspace(-68, 68, 9))
        o = np.concatenate([np.stack([4.6 - 2.4 * np.cos(a * 1.05), 2.6 * np.sin(a)], 1), np.stack([5.4 - 1.9 * np.cos(a[::-1]) , 2.55 * np.sin(a[::-1])], 1)]) * k
        return neck(2.8) + plate(o, .3 * k, "iron rough=.5", bevel=.06)
    if kind == "whistle":
        b = turned("horn #c9b58c", [(-1.5, .55), (-.6, .8), (1.2, 1.5), (3.2, 1.75), (4.6, 1.25), (5.0, .5)], 12)
        return b + join([ball(.32, "plain #0d0b08", 8).move(3.9, 1.35 * math.cos(q), 1.35 * math.sin(q)) for q in np.arange(4) * np.pi / 2]) + arrowhead("leaf", mat, size * .9).move(5.0)
    if kind == "stone":
        return Blade(4.6 * k, [(0, 1.3 * k), (.3, 2.0 * k), (1, .8 * k)], .55 * k, rows=14, sec="lens", edges=2, bevel=.5, tip=(3 * k, .5, 1.3)).part("stone #3a3a3c") + turned(HIDE_LASH, [(-2.2, .5), (-2, .62), (.3, .62), (.5, .4)], 8)
    if kind == "blunt":
        return turned("wood #6b4a2c", [(-1, .5), (0, .7), (1.6, 1.25), (2.0, 1.2), (2.1, 0)], 10)
    return turned("wood #4a2f1a", [(-.5, .46), (0, .62), (1, .60), (11 * k, 0)], 8)                                     # a hardwood point


def arrow(L=78., r=.42, shaft="birch #c8ab78", vane=(13., 1.5, 3, 2.8), shape="parabolic", feather="feather #d9d2c2", cock=None, nock="bulb", nock_mat=None, head="bodkin", head_mat=IRON, head_size=1.,
          crest=(), bind="silk #7a1c1c", turn=0., seg=8, low=False):
    """arrow along +X, nock at the origin. vane = (length, height, number, distance from the nock), shape = name in VANE; cock: colour of one odd feather;
    crest = [(from x, to x, material)]; nock: bulb (Asia), horn, self; low: plain and light, for full quivers"""
    l, h, m, x0 = vane
    out = [lengthwise(tube([(0, 0, 0), (L * .3, 0, 0), (L * .7, 0, 0), (L - 1, 0, 0), (L, 0, 0)], [r, r, r * 1.04, r, r * .9], seg, shaft))]
    nm = nock_mat or shaft
    if nock == "bulb":
        out.append(turned(nm, [(-.75, r * .9), (-.6, r * 1.25), (0, r * 1.45), (.9, r * 1.3), (2.0, r * 1.04)], seg))
    else:
        out.append(turned(nm, [(-.5, r * 1.02), (-.3, r * 1.1), (1.6, r * 1.1), (1.9, r)], seg))
    if not low:
        e = 2 * (1.34 if nock == "bulb" else 1.1) * r + .03
        out.append(box(.62, .22, e, "plain #0c0907").move(-.43 if nock == "bulb" else -.20))                             # slot for the string
    n = 5 if low else 9
    t = np.linspace(0, 1, n)
    y = table(VANE[shape], t) * h
    v = np.array([0, 1.]) if low else np.array([0, .5, 1])
    for i in range(m):
        ph = math.radians(turn + i * 360 / m + (90 if m == 3 else 0 if m == 2 else 45))
        a = ph + .10 * t[:, None] * np.ones_like(v) + .10 * v ** 2                                                     # a little twist and curl
        q = r * .9 + y[:, None] * v[None]
        P = np.stack([x0 + (t * l)[:, None] - .35 * y[:, None] * v[None] * (t[:, None] > .02), np.cos(a) * q, np.sin(a) * q], -1)
        g = picture_uv(grid(P, mat=(cock if cock and i == 0 else feather), uv=np.stack(np.broadcast_arrays(t[:, None] * (l / 7. if "bars=" in feather else .6), v[None]), -1)))
        out.append(g if low else g.solid(.05, 0))
    if bind:
        out += [lengthwise(tube([(x0 - .9, 0, 0), (x0 + .5, 0, 0)], r * 1.12, seg, bind)), lengthwise(tube([(x0 + l - .7, 0, 0), (x0 + l + 1.2, 0, 0)], [r * 1.14, r * 1.02], seg, bind))]
    out += [lengthwise(tube([(a, 0, 0), (b, 0, 0)], r * 1.035, seg, mt)) for a, b, mt in crest]
    if head:
        out.append(arrowhead(head, head_mat, head_size).move(L))
    return join(out)


def bow(limb, back="ash #b08d5a", belly=None, handle=("leather #3a2116", 5.2, "cord"), string="linen #d9d0b8", serving="silk #7a1c1c", tips=None, bands=(), wraps=(), plates=(), hair=None, arrow_=None, hand=1, seg=14, rows=110, relief=None, more=None, **kw):
    """a finished bow, strung, or drawn with draw = cm. limb, lower, w, t, k, draw, work, nock, bridge, lift: see class Bow. back and belly: materials (horn belly, painted back);
    handle = (material, half length, cord | strip | plain, thickness); tips = (material, length) on both ends; bands = [(cm from the middle, width, material, kind of MOUNT)] and
    wraps = [(from cm, to cm, material, pitch, shape)] on both limbs; plates = [(from cm, to cm, material)] cover pieces; hair = material of a tuft on the upper tip;
    arrow_ = name in ARROWS or arguments of arrow(): laid on the string; hand = 1: arrow on the left side (European), -1: right side (thumb ring archers)"""
    B = Bow(limb, **kw)
    S = B.stem()
    L, n0 = S.L, B.nock
    i = int(np.nonzero(S.P[:, 1] >= 0)[0][0])
    zz = lambda c: float(np.clip((S.s[i] + c) / L, 0, 1))        # cm along the bow from the fist
    groove = lambda t, a: -.32 * np.minimum(1., table(B.t, 1.)) * (np.exp(-((t * L - n0) / .28) ** 2) + np.exp(-(((1 - t) * L - n0) / .28) ** 2))
    rel = groove if relief is None else (lambda t, a: groove(t, a) + relief(t, a))
    ts = np.unique(np.r_[np.linspace(0, 1, rows), [(n0 + d) / L for d in (-.5, -.25, 0, .25, .5)], [1 - (n0 + d) / L for d in (-.5, -.25, 0, .25, .5)]])
    p = S.skin(back, 0, 1, ts, seg, 0, (.35, .35), rel)
    if belly:
        j = np.arange(len(p.mi)) % seg
        p = p.mat(belly, (np.sin(np.radians((j + .5) * 360 / seg)) > .15) & (np.arange(len(p.mi)) < len(p.mi) - 2))
    out = [p]
    if tips:
        m, l = tips
        out += [S.skin(m, a, b, np.unique(np.clip(ts, a, b)), seg, .035, (.35, .05) if a == 0 else (.05, .35), rel) for a, b in ((0, l / L), (1 - l / L, 1))]
    for c, w, m, kd in bands:
        out += [S.collar(m, zz(q) - w / 2 / L, zz(q) + w / 2 / L, MOUNT[kd], seg) for q in (c, -c)]
    for a, b, m, pt, sh in wraps:
        out += [S.wrap(m, *sorted((zz(q * a), zz(q * b))), pitch=pt, h=pt * .28, shape=sh, seg=seg, n=4) for q in (1, -1)]
    for a, b, m in plates:
        out += [S.skin(m, *sorted((zz(q * a), zz(q * b))), 14, seg, .04, (.05, .05)) for q in (1, -1)]
    if handle:
        m, l, sh = handle[:3]
        h = handle[3] if len(handle) > 3 else .12
        out.append(S.skin(m, zz(-l), zz(l), 12, seg, h, (.12, .12)) if sh == "plain" else S.wrap(m, zz(-l), zz(l), pitch=dict(cord=.32, strip=1.5, flat=.9)[sh], h=h, shape=sh, seg=seg, n=5))
    if B.bridge:                                                 # little saddles of horn under the string
        for sg in (1, -1):
            t = zz(sg * B.bridge[0] * B.H[0 if sg > 0 else 1]["L"])
            P, N = S.surf(t, 90)
            _, T, W = S.at(t)
            h = B.bridge[1]
            b = grid([[(x * q, y * (W[0] * 1.02 if e < .5 else .55 + .25 * e), e * h) for x, y in ring(12, 1., k=3)] for e, q in ((-.4, 1.7), (0, 1.7), (.35, 1.0), (.75, .8), (1, .9))], True, "horn #d8c79c", True)
            out.append(b.xf(np.stack([[T[0], 0, T[1]], np.cross(N, [T[0], 0, T[1]]), N], 1)).move(*P))
    r, Q = B.r, B.Q
    q = np.stack([Q[:, 0], 0 * Q[:, 0], Q[:, 1]], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.unique(np.r_[s, np.linspace(0, s[-1], 40)])
    q = np.stack([np.interp(at, s, q[:, j]) for j in range(3)], 1)
    out.append(lengthwise(tube(q, r, 7, string)))
    c = np.interp(B.pull[1] if B.pull is not None else B.lift, q[:, 2], at)
    f = lambda a: np.stack([np.interp(a, at, q[:, j]) for j in range(3)], 1)
    out.append(lengthwise(tube(f(np.unique(np.r_[np.linspace(c - 6, c + 6, 14), at[(at > c - 6) & (at < c + 6)]])), r * 1.45, 8, serving)))
    for e, sg in ((0, 1), (1, -1)):                              # loops round the tips and the bound ends of the string
        ph = np.linspace(0, 360, 19)[:-1]
        t = (n0 + .55 + .75 * np.sin(np.radians(ph))) / L
        P, _ = S.surf(t if e == 0 else 1 - t, ph, r * .75)
        out.append(tube(P, r, 7, string, closed=True, caps=False))
        out.append(lengthwise(tube(f(np.linspace(0, 4.5, 6) if e == 0 else s[-1] - np.linspace(0, 4.5, 6)), [r * 1.75, r * 1.7, r * 1.6, r * 1.5, r * 1.35, r], 8, string)))
    if hair:
        P, _ = S.surf(np.full(26, 1 - .4 / L), np.arange(26) * 360 / 26., -.1)
        out.append(strands(P, np.tile([.3, 0, 1.], (26, 1)), (7, 11), .05, .8, hair, 6, .25, .12, 3))
    if arrow_:
        a = arrow(**(ARROWS[arrow_] if isinstance(arrow_, str) else arrow_))
        x = B.pull[0] if B.pull is not None else B.x0
        wg = float(S.at(zz(B.lift))[2][0]) + (handle[3] if handle and len(handle) > 3 else .1) + .5
        out.append(a.aim((x, 0, B.lift), (0, hand * wg, B.lift)))
    if more:
        out.append(more(S, B))
    return join(out)


def _composite(limb, back, belly="horn #1a1613", tip="bone #cfc19a", **k):
    return {**S_(limb=limb, back=back, belly=belly, tips=(tip, 4.5), k=2.6, w=[(0, 1.3), (.07, 1.3), (.13, 1.65), (.45, 1.75), (.62, 1.35), (.72, .85), (.88, .62), (1, .5)],
                 t=[(0, 1.55), (.07, 1.35), (.13, .85), (.4, .55), (.58, .55), (.68, .8), (.78, .95), (.9, .75), (1, .5)], string="silk #d8cdb0", hand=-1), **k}


def _selfbow(limb, back, **k):
    return {**S_(limb=limb, back=back, w=[(0, 1.45), (.1, 1.5), (.5, 1.25), (1, .6)], t=[(0, 1.6), (.1, 1.45), (.5, 1.2), (1, .55)], k=2.2, work=[(0, .15), (.1, .6), (.5, 1), (1, .5)], nock=1.8), **k}


SINEW = "leather #c9b48a rough=.45"
BOWS = dict(
    turkish_bow=_composite([(0, 0), (.3, 5), (.9, 10), (.2, 18), (-4.0, 28.5), (-10.5, 37), (-15.2, 42.5), (-17.2, 47), (-17.0, 52), (-16.0, 56)], gilt("#17110e", size=5), handle=("leather #6d1c18", 5, "plain", .16), bands=[(6.0, .8, GOLD, "round"), (30, .5, GOLD, "plain")]),
    persian_bow=_composite([(0, 0), (.3, 6), (.9, 12), (0, 22), (-4.8, 34), (-11.5, 44), (-16.5, 50.5), (-18, 56), (-17, 61), (-15, 65)], gilt("#5a1512", size=5), handle=(gilt("#1b2a24", size=3), 5.5, "plain", .16), bands=[(6.5, .8, GOLD, "beads")]),
    crab_bow=_composite([(0, 0), (.8, 5), (1.8, 10), (1.2, 18), (-3.5, 27.5), (-11, 34.5), (-17, 39), (-20, 44), (-19.5, 49.5), (-17, 55)], gilt("#134032", size=4.5), gilt("#6a1a14", size=4.5), GOLD, handle=(gilt("#c9b27c", gold="#8a1f18", size=3), 5, "plain", .2), bands=[(5.8, 1.0, GOLD, "beads"), (33, .6, GOLD, "plain")]),
    manchu_bow=_composite([(0, 0), (.4, 6), (.2, 14), (-3.0, 29), (-9.6, 45), (-15.8, 56), (-18.0, 61.5), (-16.6, 67.5), (-12.2, 77.5), (-8.8, 85)], bark(), "horn #14110f", "horn #17120f", w=[(0, 1.5), (.07, 1.5), (.14, 2.1), (.5, 2.1), (.66, 1.5), (.74, 1.0), (.9, .8), (1, .7)],
                          t=[(0, 1.8), (.07, 1.6), (.14, 1.0), (.45, .7), (.62, .75), (.70, 1.2), (.78, 1.35), (.92, 1.05), (1, .7)], bridge=(.70, 1.5), string_r=.26, handle=("leather #c9b89a", 5.5, "plain", .22), string="silk #e4dcc6", serving="silk #e8e2d0",
                          wraps=[(56, 59.5, "silk #e4dcc6", .3, "cord"), (64, 67, "silk #e4dcc6", .3, "cord")]),
    kazakh_bow=_composite([(0, 0), (.4, 6), (.4, 12), (-2.5, 24), (-8.4, 36.5), (-13.8, 45), (-16.0, 50.5), (-15.2, 56), (-12.4, 64)], "leather #5b3822 rough=.4 coat=.2", "horn #2a211b", "horn #c9b78e", bridge=(.71, .9), handle=("birch #b58f5e", 5, "plain", .2), wraps=[(39.5, 43, SINEW, .3, "cord"), (6, 8.5, SINEW, .3, "cord")]),
    solon_bow=_composite([(0, 0), (.3, 6), (.1, 14), (-2.6, 28), (-8.8, 43), (-15.0, 54), (-17.2, 59.5), (-16.0, 65), (-12.6, 74), (-10, 80)], bark("#8f6238", amount=.8), "wood #a5814f", "wood #7a5a38", w=[(0, 1.4), (.14, 1.9), (.5, 1.9), (.68, 1.3), (.76, .95), (1, .75)], bridge=(.70, 1.2), string_r=.22,
                         string="leather #cdbb94", serving="leather #b59b6c", handle=(bark("#b0703c", amount=.3), 5.5, "strip", .1), wraps=[(53, 57, SINEW, .3, "cord")]),
    longbow=_selfbow([(0, 0), (0, 9), (-1.2, 28), (-4.8, 52), (-10.5, 74), (-15.5, 89), (-16.2, 91.5)], "wood #a86a35", w=[(0, 1.75), (.5, 1.55), (1, .65)], t=[(0, 1.75), (.5, 1.45), (1, .6)], tips=("horn #2a2019", 3.2), handle=("linen #6b2a1e", 5.5, "cord", .1), string="linen #cdbf98"),
    yumi=_selfbow([(0, 0), (-.6, 14), (-4.2, 42), (-10.5, 74), (-15.6, 104), (-16.9, 124), (-15.6, 139), (-13.2, 149)], "lacquer #15100e", lower=[(0, 0), (-1.6, 14), (-6.6, 33), (-12.5, 51), (-15.4, 62), (-15.2, 69), (-13.8, 74)], w=[(0, 1.45), (.5, 1.4), (1, .9)], t=[(0, 1.2), (.5, 1.05), (1, .8)], k=3.4,
                  tips=("lacquer #6d1712", 5), handle=("leather #6b3a2a", 7, "strip", .12), string="linen #d8c9a0", hand=-1, wraps=[(a, a + 2.2, cane("#c9a261"), .45, "flat") for a in (16, 27, 38, 49, 60)], nock=2.2),
    plains_bow=_selfbow([(0, 0), (1.2, 5), (2.0, 11), (1.0, 21), (-3.6, 34), (-9.4, 45), (-12.6, 51.5), (-13.2, 56)], "ash #b98d54", w=[(0, 1.35), (.08, 1.4), (.2, 1.85), (.6, 1.55), (1, .75)], t=[(0, 1.4), (.1, 1.2), (.25, .95), (.6, .8), (1, .5)], k=2.8, string=SINEW, serving=SINEW, hair="hair #a5402c",
                        handle=("suede #a98556", 5.5, "strip", .1), wraps=[(16, 18.5, "wool #a3211c", .4, "cord"), (33, 35.5, SINEW, .3, "cord"), (50, 52.5, SINEW, .3, "cord")]),
    hausa_bow=_selfbow([(0, 0), (0, 8), (-1.4, 22), (-5.6, 42), (-11.6, 58), (-15.0, 67), (-14.6, 72)], "wood #6b4122", string="leather #9a7a4c", serving="leather #6b4a2c", handle=("leather #7a2a1c", 6, "strip", .1), wraps=[(24, 27, "leather #3a2114", .5, "strip"), (48, 51, "leather #3a2114", .5, "strip"), (62, 64, "leather #7a2a1c", .4, "cord")]),
    asante_bow=_selfbow([(0, 0), (-.2, 8), (-1.8, 22), (-6.0, 41), (-11.8, 56), (-14.5, 62.5)], "wood #3b2415", string="rope #a58d62", serving="leather #5a3a22", handle=("leather #2a1a12", 5, "strip", .1), wraps=[(30, 32.5, fine("brass", .35, .5), .3, "cord"), (44, 46, "leather #c9b48f", .5, "strip")]),
    lunda_bow=_selfbow([(0, 0), (-.2, 10), (-1.8, 28), (-6.4, 52), (-12.6, 70), (-16.4, 79)], "wood #4b2e1a", string="leather #a98a5c", serving="leather #7a5a38", handle=("leather #9a8358 scale=2 grain=.8", 6, "strip", .1), wraps=[(20, 23, fine("copper", .35, .5), .28, "cord"), (70, 74, "leather #6b4a2c", .5, "strip")], nock=2.4),
    tupi_bow=_selfbow([(0, 0), (-.2, 12), (-2, 38), (-7.5, 70), (-13.5, 93), (-16, 102)], "wood #2b1a10", w=[(0, 1.5), (.6, 1.3), (1, .5)], string="rope #b9a57c", serving="cotton #cfc09a", handle=("cotton #b9a27a", 7, "cord", .1), wraps=[(26, 36, "cotton #b9a27a", .4, "cord"), (64, 70, "cotton #8f2a1c", .4, "cord")], hair="feather #c9a23c"))
ARROWS = dict(
    turkish_arrow=S_(L=70, r=.38, shaft="pine #c49a5c", vane=(11, 1.25, 3, 2.6), feather="feather #d9cdb0 tip=#6b5136", nock_mat="horn #6d1c18", crest=[(14.6, 15.8, "gold"), (16.2, 16.6, "paint #1d3a5a")], head="bodkin"),
    mughal_arrow=S_(L=78, r=.40, shaft="bamboo #c9a864", vane=(13, 1.4, 4, 3), feather="feather #3a2c20 tip=#d8cdb0", nock_mat="paint #a3231c", crest=[(17.0, 18.6, "gold"), (19, 21, "paint #1f5a3a"), (21.2, 21.6, "gold")], head="leaf"),
    manchu_arrow=S_(L=92, r=.50, shaft="birch #d0b07a", vane=(24, 1.9, 3, 5), shape="long", feather="feather #7d7468 bars=#2b2420", nock_mat="paint #8f2a1e", crest=[(1.6, 4.0, bark("#b0703c"))], head="leaf", head_size=1.3, bind="silk #1d2a3a"),
    whistling_arrow=S_(L=95, r=.52, shaft="birch #d0b07a", vane=(24, 2.0, 3, 5), shape="long", feather="feather #cfc6b4 bars=#4a3a2c", nock_mat="paint #8f2a1e", head="whistle", bind="silk #7a1c1c"),
    kazakh_arrow=S_(L=80, r=.44, shaft="birch #bd9a63", vane=(16, 1.6, 3, 3.4), shape="long", feather="feather #5a4a3a tip=#d2c6ac", head="fork", crest=[(20.5, 21.5, "paint #a3231c")]),
    english_arrow=S_(L=76, r=.48, shaft="ash #c4a068", vane=(18, 1.6, 3, 3), shape="low", feather="feather #ddd8cc", cock="feather #8a8378", nock="horn", nock_mat="horn #2a2019", bind="linen #7a2a1c", head="bodkin"),
    ya=S_(L=88, r=.42, shaft="bamboo #c9a85c", vane=(15, 1.4, 3, 6), shape="long", feather="feather #d8d2c2 bars=#2a211c", nock="horn", nock_mat="horn #1d1814", bind="silk #7a1c1c", crest=[(22.4, 23.0, "lacquer #17120f")], head="bodkin", head_size=1.2),
    plains_arrow=S_(L=66, r=.40, shaft="wood #b08a55", vane=(17, 1.5, 3, 2.2), shape="low", feather="feather #4a3a2c tip=#d8cdb2", nock="self", bind=SINEW, crest=[(20.0, 21.2, "paint #a3231c"), (21.8, 22.4, "paint #1f3a6a"), (2.0, 19.5, "paint #b5a07a")], head="trade"),
    hausa_arrow=S_(L=72, r=.40, shaft="bamboo #b99a5c", vane=(0.1, .01, 2, 3), feather="feather #3a2c20", nock="self", bind="linen #3a2417", head="barbed"),
    lunda_arrow=S_(L=80, r=.42, shaft="bamboo #a98a50", vane=(8, 1.3, 2, 3), feather="feather #2c2119", nock="self", bind="linen #3a2417", head="barbed", head_size=.9),
    tupi_arrow=S_(L=140, r=.45, shaft="bamboo #c4a662", vane=(16, 2.0, 2, 3), feather="feather #b3301f tip=#d8a02c", nock="self", bind="cotton #2a1a12", head="wood", head_size=1.6),
    stone_arrow=S_(L=68, r=.42, shaft="wood #a5814f", vane=(14, 1.5, 3, 2.4), shape="low", feather="feather #6d5a44", nock="self", bind=SINEW, head="stone"),
    bolt=S_(L=33, r=.62, shaft="ash #b08d5a", vane=(9, 1.2, 2, 2.2), shape="low", feather="leather #c9b48f", nock="self", bind=None, head="bodkin", head_size=1.1),
    bamboo_bolt=S_(L=36, r=.32, shaft="bamboo #b59a5c", vane=(5, 1.2, 2, 2), shape="shield", feather="straw #b09355", nock="self", bind=None, head="wood", head_size=.6))


# ---------------------------------------------------------------- crossbows (space of a gun: trigger hand at the origin, shooting to +X, top +Z)
def crossbow(stock=((-27, -.6, 1.7, 2.3, 2.6), (-20, -.2, 1.6, 2.2, 2.6), (0, 0, 1.55, 1.9, 2.8), (14, .2, 1.9, 2.3, 3), (40, .5, 1.5, 1.7, 3), (45, .5, 1.4, 1.6, 3)), wood="walnut", limb=((0, 0), (0, 4), (-1.5, 14), (-4.8, 24), (-9.3, 32.5)), prod="steel", w=((0, 1.6), (1, .8)), t=((0, .60), (1, .35)),
             at=41., nut=13., spanned=True, bolt_="bolt", string="linen #c9b98f", trigger=((-1, -1.9), (-4, -3.2), (-14, -4.6), (-20, -4.4)), stirrup=True, bridle="rope #8a6f48", inlay="bone", metal=IRON, magazine=None, k=2.6, sink=.9, more=None):
    """stock = rows of a Stem (x, z, half width, half height, boxiness); limb, w, t: the bow as in class Bow; at: place of the bow, nut: of the string catch (x);
    sink: how deep the middle of the bow sits below the top of the stock; trigger = points (x, z) of the lever; stirrup, bridle (cords that tie the bow on), inlay: material of the band along the top; magazine = material: Chinese repeating crossbow"""
    S = Stem(stock)
    top = lambda x: float(S.at(S.x(x))[0][1] + S.at(S.x(x))[2][1])
    out = [lengthwise(S.skin(wood, 0, 1, 30, 20, 0, (.5, .2)))]
    kw = dict(w=list(w), t=list(t), k=k, nock=1.0, lift=0., string_r=.24, work=((0, .3), (.3, 1), (1, .8)))
    rest = Bow(limb, **kw)
    draw = at - .4 + rest.x0 - nut if spanned else 0.
    b = bow(limb, prod, None, None, string, "linen #6b5a3a", draw=draw, rows=50, **kw)
    zs = top(at) - sink
    out.append(b.rot("x", -90).move(at, 0, zs))
    if bridle:
        for s in (1, -1):
            for q in (0, .5, 1.):
                y = s * (1.9 + q * .8)
                P = path([(at + 1.1, y, zs + 1.2), (at + .4, y, zs + 3.1), (at - 5 - q, s * 1.0, zs + 1.6), (at - 6 - q, s * 1.75, zs), (at - 5 - q, s * 1.2, zs - 1.8), (at + .4, y, zs - .8)], 26, True)
                out.append(tube(P, .26, 7, bridle, closed=True, caps=False))
    if inlay:
        out.append(S.strap(inlay, S.x(nut + 3), S.x(at - 7), 90, .9, .06, 12))
        out += [S.strap(inlay, S.x(a), S.x(c), s, .5, .05, 10) for s in (0, 180) for a, c in ((-22, -6), (8, at - 9))]
    zt = top(nut)
    out.append(turned("bone #d8cba6", [(-1.25, 0), (-1.25, 1.5), (1.25, 1.5), (1.25, 0)], 22, .12).rot("z", 90).move(nut - 1.0, 0, zt - .7))
    out += [S.collar(metal, S.x(nut - 3.2), S.x(nut - 2.2), MOUNT["plain"], 20), S.collar(metal, S.x(nut + 1.6), S.x(nut + 2.6), MOUNT["plain"], 20)]
    if trigger:
        out.append(flat_bar(trigger, .38, .28, metal, 30, [(0, 1.2), (.8, .9), (1, 1.1)]))
    if stirrup:
        q = [(at + 1.5, y, zs + .9) for y in (1.5,)] + [(at + 6, 3.4, zs + .6), (at + 13, 4.6, zs + .4), (at + 15.5, 2.5, zs + .4), (at + 15.8, 0, zs + .4), (at + 15.5, -2.5, zs + .4), (at + 13, -4.6, zs + .4), (at + 6, -3.4, zs + .6), (at + 1.5, -1.5, zs + .9)]
        out.append(bar(q, .62, .26, metal, (0, 0, 1), 3, 10, 50))
    if spanned and bolt_ and not magazine:
        a = arrow(**{**ARROWS[bolt_], "turn": 90})
        out.append(a.move(nut + 1.4, 0, zt + .62))
    if magazine:
        z = zt + 8.2
        out += [box(21, 3.2, 14, magazine, .25).move(nut + 6, 0, z), box(21.6, 3.8, 1.2, wood, .2).move(nut + 6, 0, z + 7), box(21.6, 3.8, 1.2, wood, .2).move(nut + 6, 0, z - 7)]
        for s in (1, -1):
            out.append(flat_bar([(nut - 6, -1), (nut - 9, 9), (nut - 14, 18)], .32, .9, wood, 14).move(0, s * 2.4, 0))
            out += [finial("dome", .5, metal, (nut - 6, s * 2.6, -.8), (0, s, 0), 10), finial("dome", .5, metal, (nut - 1.8, s * 1.8, z - 4), (0, s, 0), 10)]
        out.append(lengthwise(tube([(nut - 14, -4.6, 18), (nut - 14, 0, 18.3), (nut - 14, 4.6, 18)], [.9, 1.05, .9], 12, wood)))
    if more:
        out.append(more(S))
    return join(out)


# ---------------------------------------------------------------- quivers and bow cases (space of a scabbard: mouth at the origin, body along +X, front edge -Z, outer side +Y)
def cup(S, cover, inner="leather #241710", wall=.35, deep=7., seg=30, n=26, end=1.2, relief=None, border=None):
    """open container over a Stem whose t = 0 is the mouth: outside, rim and inside in one skin; border = (material, width) of the strips along the two edges"""
    L = S.L
    q = np.linspace(0, np.pi / 2, 6)
    t = np.r_[deep / L, deep / L, np.linspace(deep / L, wall * .5 / L, 4)[1:], 0, 0, wall * .4 / L, np.linspace(wall * 1.2 / L, 1 - end / L, n), 1 - end / L * (1 - np.sin(q[1:]))]
    o = np.r_[-99, -wall, -wall, -wall, -wall, -wall * .75, -wall * .25, 0, np.zeros(n), -end * (1 - np.cos(q[1:]))]
    ph = np.arange(seg) * 360. / seg
    r = o[:, None] + (relief(t[:, None], ph[None]) * (np.arange(len(t)) > 6)[:, None] if relief else 0)
    P, _ = S.surf(t[:, None], ph[None], r)
    per = np.pi * S.at(.4)[2][:2].sum()
    g = grid(P, True, cover, uv=np.stack(np.broadcast_arrays((t * L)[:, None], np.arange(seg + 1)[None] / seg * per), -1))
    e = Part(P[-1], [tuple(range(seg))], mat=cover, smooth=False)
    e.uv = P[-1][:, 1:][e.lv]
    if border:
        mid = (np.arange(seg) + .5) * 360. / seg
        q, _ = S.surf(np.full(seg, .3), mid)
        c, _, w = S.at(np.array([.3]))
        d = w[:, 1] - np.linalg.norm((q - np.array([c[0, 0], 0, c[0, 1]]))[:, ::2], axis=1)
        g = g.mat(border[0], np.tile(d < border[1], len(t) - 1))
    return g.mat(inner, np.repeat(np.arange(len(t) - 1) < 5, seg)) + e


def sheaf(kind="turkish_arrow", n=14, stick=32., mouth=(6.5, 1.8), deep=16., fan=10., rows=2, seed=0, **kw):
    """arrows standing in a quiver whose mouth (half width, half depth) is at x = 0; stick: how far the nocks stand out, fan: degrees they spread"""
    g = np.random.default_rng(seed)
    a = arrow(**{**ARROWS[kind], "L": stick + deep, "head": None, "low": True, "seg": 6, **kw})
    out = []
    for i in range(n):
        r, m = i % rows, int(np.ceil(n / rows))
        c = ((i // rows + .5 + .25 * (r % 2)) / (m + .25)) * 2 - 1
        p = np.array([0, ((r + .5) / rows * 2 - 1) * mouth[1] * .7 + g.normal(0, .12), c * mouth[0] * .86 + g.normal(0, .15)])
        d = np.array([1, -.03 * (r - (rows - 1) / 2) + g.normal(0, .01), -math.tan(math.radians(fan * c + g.normal(0, .8)))])
        d /= np.linalg.norm(d)
        out.append(a.rot("x", g.uniform(0, 120)).aim(p - d * (stick + g.normal(0, .5)), p))
    return join(out)


def rosette(S, t, a, r, m, h=.5, petals=8, kind="dome", knob=.25):
    """boss or medallion on a Stem"""
    P, N = S.surf(np.array([t]), a)
    return point(umbo(r, h, m, kind, petals, knob), P[0], N[0])


def quiver(shape=((0, 0, 2.3, 8.6, 3.4), (10, .3, 2.2, 7.6, 3.4), (24, 1.2, 2.0, 6.4, 3.4), (36, 2.2, 1.7, 5.6, 3.2)), cover="leather #4a2517", arrows_=("turkish_arrow", 14), stick=32., fan=9., rows=2, slant=0., edge=GOLD, bands=(), wraps=(), bosses=(), studs=(), pocket=None, strap_=None,
           fringe=None, lid=None, relief=None, tie=None, inner="leather #241710", seed=0, seg=30, wall=.35, more=None):
    """shape = rows of a Stem from the mouth (x = 0) to the bottom: (x, z, half depth, half width, boxiness); arrows_ = (name in ARROWS, number) or None; stick, fan, rows: see sheaf();
    slant: the front edge is cut lower; edge: metal or leather piping; bands = [(from cm, to cm, material, kind of MOUNT)]; bosses = [(cm, angle, radius, material, petals)];
    studs = [(material, cm, number across)]; pocket = arguments of a smaller quiver in front; fringe = (material, length, number); lid = (material, length); strap_ = material: carrying strap for the back"""
    S = Stem(shape)
    L = S.L
    c = lambda d: S.cm(d)
    HANG.update(stem=S, at=[S.surf(np.array([q]), 90, .35)[0][0] for q in (c(3), .62)], shift=np.zeros(3))
    out = [cup(S, cover, inner, wall, min(8., L * .4), seg, 26, 1.0, relief)]
    if edge:
        out.append(S.collar(edge, 0, c(1.1), MOUNT["plain"], seg))
        if S.at(.3)[2][1] > S.at(.3)[2][0] * 1.4:
            for a in (90, -90):
                P, _ = S.surf(np.linspace(c(.8), 1, 24), a, .06)
                out.append(tube(P, .22, 7, edge))
    for a, b, m, kd in bands:
        out.append(S.collar(m, c(a), c(b), MOUNT[kd], seg, 4))
    for a, b, m, p, sh in wraps:
        out.append(S.wrap(m, c(a), c(b), pitch=p, h=p * .28, shape=sh, seg=20, n=4))
    for d, a, r, m, pt in bosses:
        out.append(rosette(S, c(d), a, r, m, .45, pt))
    for m, d, k in studs:
        out.append(S.studs(m, c(d), np.linspace(-62, 62, k), .28, .5))
    if pocket:
        q = {**S_(cover=cover, arrows_=None, edge=edge), **pocket}
        dx, dy = q.pop("dx", 9.), q.pop("dy", 2.4)
        out.append(quiver(**q).move(dx, dy, 0))
    if lid:
        T = Stem([(-lid[1], 0, S.W[0, 0] * .82 + .3, S.W[0, 1] * .82 + .3), (-lid[1] * .8, 0, S.W[0, 0] + .35, S.W[0, 1] + .35), (3.5, 0, S.W[0, 0] + .4, S.W[0, 1] + .4)])
        out += [T.skin(lid[0], 0, 1, 12, seg, 0, (1.2, .15)), T.collar(edge or lid[0], .80, .90, MOUNT["round"], seg)]
    if fringe:
        m, l, k = fringe
        P, N = S.surf(np.full(k, .985), np.arange(k) * 360. / k, -.1)
        out.append(strands(P, N * .3 + (1, 0, 0), (l * .8, l), .13, .25, m, 6, .06, .05, seed, (1, 0, -.1)))
    if strap_:
        P0, P1 = S.surf(c(4), 90, .2)[0], S.surf(c(L * .82), 90, .2)[0]
        out += [bar([P0 + (0, 0, -.3), P0 + (2, -.6, 1.8), (P0 + P1) / 2 + (0, -1.6, 4.0), P1 + (-2, -.6, 1.8), P1 + (0, 0, -.3)], 1.1, .16, strap_, (0, 0, 1), 3, 10, 40), S.collar(strap_, c(3), c(5), MOUNT["plain"], seg), S.collar(strap_, c(L * .82 - 1), c(L * .82 + 1), MOUNT["plain"], seg)]
    if slant:
        a = join(out)
        f = np.clip(1 - a.v[:, 0] / (L * .5), 0, 1.3) ** 2
        a.v[:, 0] = a.v[:, 0] - slant * a.v[:, 2] / S.W[0, 1] * f
        out = [a]
    if arrows_:
        out.append(sheaf(arrows_[0], arrows_[1], stick, (S.W[0, 1] - wall, S.W[0, 0] - wall), min(L * .6, 22), fan, rows, seed, **(arrows_[2] if len(arrows_) > 2 else {})))
    if more:
        out.append(more(S))
    return join(out)


def bowcase(bow_="manchu_bow", cover="leather #17110e", border="leather #6b3f22", metal=BRASS, u0=5., u1=62., pad=(2.0, 2.4), depth=(2.6, 1.7), studs=.9, boss=(1.9, 8), with_bow=True, ornament=None, slant=3.):
    """case for a strung bow; the lower limb is inside. bow_ = name in BOWS; u0, u1: from where to where along the bow (cm from the fist) it reaches; pad: room behind the back of the bow and beyond the string"""
    e = {k: v for k, v in BOWS[bow_].items() if k in ("limb", "lower", "w", "t", "k", "work", "nock", "bridge", "lift", "string_r")}
    B = Bow(**e)
    P, N = B.P[1], B.N[1]
    back = P - N * (table(B.t, B.s) + pad[0])[:, None]
    u = np.linspace(u0, u1, 18)
    m = np.arange(int(np.argmax(-P[:, 1] > u1 + 6)) or len(P))
    top = np.interp(u, -back[m][:, 1], back[m][:, 0])
    q = B.Q
    low = np.interp(-u, q[:, 1], q[:, 0]) - pad[1] * (1 - .5 * (u - u0) / (u1 - u0))
    f = (u - u0) / (u1 - u0)
    S = Stem([(a, (t + l) / 2, depth[0] + (depth[1] - depth[0]) * x, (t - l) / 2, 3.2) for a, t, l, x in zip(u, top, low, f)])
    out = [cup(S, cover, wall=.4, deep=6., n=34, end=1.4, seg=48, border=(border, 2.0)), S.collar(border, 0, S.cm(1.3), MOUNT["plain"], 48)]
    w = 2.0
    HANG.update(stem=S, at=[S.surf(np.array([S.cm(q)]), 90, .35)[0][0] for q in (2, 17)], shift=np.zeros(3))
    for a in (90, -90):
        pt, _ = S.surf(np.linspace(S.cm(.5), 1, 30), a, .05)
        out.append(lengthwise(tube(pt, .30, 8, border)))
        for sd in (0, 180):
            t = np.linspace(S.cm(1.5), .985, 60)
            h, zc = S.at(np.array([.3]))[2][0, 1], S.at(np.array([.3]))[0][0, 1]
            ph = np.linspace(0, 89, 60)
            q, _ = S.surf(np.full(60, .3), ph)
            ang = float(np.interp(w * .62, (h - np.abs(q[:, 2] - zc))[::-1], ph[::-1]))
            ang = ang * np.sign(a) if sd == 0 else 180 - ang * np.sign(a)
            if studs:
                tt = np.arange(S.cm(1.8), .985, studs / S.L)
                pp, nn = S.surf(tt, ang, .02)
                out.append(rivets(pp, .16, metal, nn, .6))
            else:
                out.append(stitch(*S.surf(t, ang, .015), "linen #c9b48a", .5, .04))
    if boss:
        out += [rosette(S, S.cm(7), a, boss[0], metal, .45, boss[1]) for a in (0, 180)]
    if ornament:
        out += [rosette(S, d / S.L, 0, r, m, .3, p) for d, r, m, p in ornament]
    a = join(out)
    if slant:
        a.v[:, 0] += slant * np.clip(1 - (a.v[:, 0] - u0) / 18, 0, 1.2) ** 2 * (a.v[:, 2] - S.P[0, 1]) / S.W[0, 1]
    if with_bow:
        b = make_cm(bow_)
        a = a + b.xf(np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float))
    return a


def plains_quiver(hide="suede #b3915f", n=9, fur_=None, bands=("wool #a3211c", "wool #22335a"), arrow_="plains_arrow", seed=0):
    """quiver and bow case of soft hide on one strap, with fringes; fur_ = material: otter or cougar skin with the hair on"""
    g = np.random.default_rng(seed)
    w = lambda n_, s: 1 + s * np.interp(np.linspace(0, 1, n_), np.linspace(0, 1, 6), g.normal(0, 1, 6))
    A = Stem([(x, z, r * .82 * a, r * a) for x, z, r, a in zip(np.linspace(0, 58, 9), np.linspace(0, 1.4, 9), np.linspace(5.6, 3.9, 9), w(9, .05))])
    C = Stem([(x, -7.6 + z, r * .72 * a, r * a) for x, z, r, a in zip(np.linspace(-6, 92, 12), np.linspace(-.8, 3.4, 12), np.linspace(4.3, 2.4, 12), w(12, .05))])
    out = [cup(A, hide, "suede #8a6a42", .3, 8, 24, 22, 1.2), cup(C, hide, "suede #8a6a42", .3, 8, 22, 30, 1.0)]
    for S, k in ((A, 26), (C, 18)):
        for x0, l in ((.985, 26), (.03, 11)):
            P, N = S.surf(np.full(k, x0), np.linspace(0, 360, k + 1)[:-1], -.05)
            out.append(strands(P, N * .5 + (.8 if x0 > .5 else .3, 0, -.6), (l * .75, l), .14, .75, hide, 7, .07, .06, seed + k, (.75, 0, -.65)))
        for i, b in enumerate(bands):
            out.append(S.collar(b, S.cm(4.5 + 2.2 * i), S.cm(6.5 + 2.2 * i), MOUNT["plain"], 24))
            out.append(S.collar(b, S.cm(-9.5 + 2.2 * i), S.cm(-7.5 + 2.2 * i), MOUNT["plain"], 24))
        if fur_:
            out.append(fur(S, S.P[0, 0] + 9, S.P[-1, 0] - 8, fur_, 1.8, 1500, .06, 1.1, seed, 0., (1, 0, -.3), .3))
    out += [torus((x, 0, -3.9), 2.1, .22, hide, (1, 0, 0), 20, 6) for x in (8, 40)]
    P = path([(3, -1.2, -1), (6, -4.0, 4.5), (24, -6.2, 9.5), (46, -4.0, 5.0), (52, -1.2, .5)], 40)
    out.append(bar(P, 1.9, .16, hide, (0, .5, 1), 3, 10, 40))
    out.append(sheaf(arrow_, n, 17., (4.6, 3.6), 16, 5, 3, seed))
    b = make_cm("plains_bow")
    out.append(b.xf(np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)).scale((1, .6, .22)).move(42, 0, -6.2))
    return join(out)


VELVET = lambda c, size=4.5: gilt(c, size=size, kind="velvet")
QUIVERS = dict(
    turkish_quiver=(quiver, S_(cover=VELVET("#5a1418"), arrows_=("turkish_arrow", 15), slant=2.6, bands=[(1.3, 4.2, EMBOSS, "lip")], bosses=[(13, 0, 2.2, GOLD, 10), (22, 0, 1.5, GOLD, 8), (29, 0, 1.0, GOLD, 8)])),
    persian_quiver=(quiver, S_(cover=gilt("#2a1a14", size=5, kind="leather"), arrows_=("mughal_arrow", 14), slant=2.2, bosses=[(12, 0, 1.9, KOFT, 8), (24, 0, 1.4, KOFT, 8)])),
    mughal_quiver=(quiver, S_(shape=((0, 0, 2.3, 8.2, 3.2), (12, .5, 2.2, 7.4, 3.2), (28, 1.6, 2.0, 6.0, 3.0), (40, 2.6, 1.6, 4.6, 2.6)), cover=VELVET("#123c33", 4), arrows_=("mughal_arrow", 16), slant=2.4, bands=[(1.3, 3.6, GOLD, "beads")], bosses=[(14, 0, 2.0, GOLD, 10), (25, 0, 1.4, GOLD, 8)])),
    qing_quiver=(quiver, S_(shape=((0, 0, 2.8, 11.5, 3.6), (8, 0, 2.7, 10.8, 3.6), (20, 0, 2.4, 9.6, 3.6), (30, 0, 2.0, 8.8, 3.4)), cover="leather #1a1310", arrows_=("manchu_arrow", 14), stick=46, fan=17, edge=BRASS, bosses=[(5, 0, 1.6, BRASS, 8), (5, 48, 1.3, BRASS, 6), (5, -48, 1.3, BRASS, 6), (23, 0, 2.2, BRASS, 10)],
                            pocket=dict(shape=((0, 0, 1.3, 8.6, 3.4), (8, 0, 1.2, 8.0, 3.4), (14.5, 0, 1.0, 7.2, 3.2)), edge=BRASS, dx=13.5, dy=3.2, arrows_=("whistling_arrow", 4), stick=34, fan=10, rows=1))),
    kazakh_quiver=(quiver, S_(shape=((0, 0, 3.0, 7.6, 3), (12, .4, 2.8, 6.6, 3), (34, 1.8, 2.8, 7.4, 3), (52, 3.0, 2.6, 8.6, 3)), cover="leather #4a2a18 scale=1.5 grain=.6", arrows_=("kazakh_arrow", 13), stick=26, fan=5, edge="leather #241710", bosses=[(9, 0, 1.7, SILVER, 8), (22, 0, 1.5, SILVER, 8), (40, 0, 2.4, SILVER, 10)], bands=[(1.3, 3.4, fine("silver", .34, .5), "lip")])),
    solon_quiver=(quiver, S_(shape=((0, 0, 3.4, 8.4, 3), (14, 0, 3.2, 8.0, 3), (40, 0, 2.8, 7.2, 3)), cover=bark("#a8754a", amount=.8), arrows_=("manchu_arrow", 11), stick=40, fan=10, edge="leather #5a3a22", bands=[(6, 8.4, "leather #5a3a22", "plain"), (30, 32.4, "leather #5a3a22", "plain")])),
    hausa_quiver=(quiver, S_(shape=((0, 0, 4.3, 4.3, 2.2), (20, .2, 4.1, 4.1, 2.2), (45, .4, 3.9, 3.9, 2.2), (62, .5, 3.4, 3.4, 2.2)), cover=carved("#5b2416", "bl_chip", 8, .7, .55, "#1d0f0a"), arrows_=("hausa_arrow", 15), stick=11, fan=2, rows=4, edge="leather #2a1711", bands=[(12, 15, "leather #2a1711", "lip"), (34, 37, "leather #2a1711", "lip"), (52, 55, "leather #2a1711", "lip")], strap_="leather #6b3a22", fringe=("leather #5b2416", 20, 40))),
    lunda_quiver=(quiver, S_(shape=((0, 0, 4.6, 4.6, 2.1), (25, 0, 4.4, 4.4, 2.1), (50, 0, 4.0, 4.0, 2.1)), cover=cowhide("#b99a68", "#4a3018", .35, .7), arrows_=("lunda_arrow", 11), stick=17, fan=3, rows=3, edge="leather #4a3018", wraps=[(3, 6, "rope #8a6a3c", .6, "cord"), (40, 43, "rope #8a6a3c", .6, "cord")], strap_="leather #5a3a22")),
    bamboo_quiver=(quiver, S_(shape=((0, 0, 3.4, 3.4, 2), (18, 0, 3.4, 3.4, 2), (18.6, 0, 3.6, 3.6, 2), (19.2, 0, 3.4, 3.4, 2), (40, 0, 3.4, 3.4, 2)), cover="bamboo #8f6f38", inner="bamboo #6b5128", arrows_=("bamboo_bolt", 10), stick=9, fan=3, rows=3, edge=None, wraps=[(1, 5, cane("#7a5a2e"), .6, "flat"), (30, 34, cane("#7a5a2e"), .6, "flat")], strap_="rope #7a6038")),
    arrow_bag=(quiver, S_(shape=((0, 0, 4.6, 5.4, 2.2), (12, 0, 4.2, 5.0, 2.2), (30, 0, 4.6, 5.8, 2.2), (55, 0, 3.6, 4.6, 2.2)), cover="linen #a8946b dirt=.4", inner="linen #6d5d40", arrows_=("english_arrow", 18), stick=26, fan=4, rows=4, edge="leather #5a3a22", bands=[(3, 5, "leather #5a3a22", "plain")])),
    bolt_quiver=(quiver, S_(shape=((0, 0, 2.8, 5.2, 3), (12, 0, 3.0, 5.8, 3), (28, 0, 3.4, 8.2, 3), (36, 0, 3.4, 8.8, 3)), cover="leather #3a2417", arrows_=("bolt", 10), stick=9, fan=3, edge="leather #6b4326", bands=[(2, 4, IRON, "lip"), (30, 32, IRON, "lip")])),
    plains_quiver=(plains_quiver, S_()), otter_quiver=(plains_quiver, S_(hide="suede #8a6238", fur_="hair #3a2416")),
    qing_bowcase=(bowcase, S_()), solon_bowcase=(bowcase, S_(bow_="solon_bow", cover="leather #2c2018", border="leather #7a5230", metal=IRON, u1=58)),
    turkish_bowcase=(bowcase, S_(bow_="turkish_bow", cover=VELVET("#5a1418"), border=gilt("#c9a24c", gold="#7a1c16", size=2.5, kind="leather"), metal=GOLD, u0=5, u1=43, studs=0, boss=(2.0, 10))),
    mughal_bowcase=(bowcase, S_(bow_="crab_bow", cover=VELVET("#123c33", 4), border=gilt("#c9a24c", gold="#7a1c16", size=2.5, kind="leather"), metal=GOLD, u0=5, u1=41, studs=0, boss=(2.0, 10))),
    persian_bowcase=(bowcase, S_(bow_="persian_bow", cover=gilt("#4a1a12", size=5, kind="leather"), border="leather #1b120d", metal=GOLD, u0=5, u1=50, studs=0)),
    kazakh_bowcase=(bowcase, S_(bow_="kazakh_bow", cover="leather #4a2a18 scale=1.5 grain=.6", border="leather #241710", metal=SILVER, u0=5, u1=49, studs=1.3)))
CROSSBOWS = dict(
    crossbow=S_(), hunting_crossbow=S_(wood="walnut", prod="blued", inlay="ivory", stirrup=False),
    montagnard_crossbow=S_(stock=((-33, .5, 2.5, 1.3, 2.4), (-29, .4, 2.4, 1.4, 2.4), (-20, .1, 1.5, 1.4, 2.4), (-8, 0, 1.3, 1.5, 2.4), (4, 0, 1.6, 1.9, 2.6), (12, 0, 1.5, 1.8, 2.6), (27, .1, 1.4, 1.6, 2.6), (31, .6, 1.6, 2.2, 2.6), (37, .6, 1.6, 2.2, 2.6), (41, .5, 1.2, 1.4, 2.4), (47, 1.0, .8, .9, 2.2), (50, 1.7, .5, .6, 2)), wood="wood #4a2d18", prod="wood #2f1d10", limb=((0, 0), (0, 6), (-1.4, 20), (-5.2, 37), (-11, 51)), w=((0, 1.6), (.5, 1.4), (1, .6)), t=((0, 1.1), (.6, .8), (1, .45)), k=2.2, at=34., nut=9.,
                           sink=1.5, spanned=True, bolt_="bamboo_bolt", string="rope #a58d5c", trigger=((7.6, -1.5), (6.6, -3.2), (4.6, -4.6), (2.6, -5.2)), stirrup=False, bridle=None, inlay=None, metal="bone #cdbb93"),
    repeating_crossbow=S_(stock=((-26, 0, 1.6, 1.5, 3), (0, 0, 1.6, 1.7, 3), (20, 0, 1.6, 1.7, 3), (36, 0, 1.4, 1.5, 3)), wood="wood #6b4326", prod="bamboo #8f7443", limb=((0, 0), (0, 5), (-1.5, 17), (-5.4, 29), (-11, 38)), w=((0, 1.5), (1, .7)), t=((0, 1.0), (1, .45)), at=32., nut=8., spanned=False, trigger=None, stirrup=False, bridle="rope #7a6038", inlay=None, magazine="wood #7a4e2c"))


def _shared(fn, kw):
    import inspect
    return {k: v for k, v in kw.items() if k in inspect.signature(fn).parameters}


def _sword(name, scabbard=False, look=None, **kw):
    """shortcuts: arguments of Blade, of the hilt function and of the scabbard may all be given by name"""
    e = SWORDS[name]
    fn, h = e["h"]
    sf, sk = e["s"] if isinstance(e.get("s"), tuple) else (sheath, dict(e.get("s") or {}))
    b, h, sk, used = dict(e["b"]), dict(h), dict(sk), set()
    for f, d in ((Blade.__init__, b), (fn, h), (sf, sk)):
        g = _shared(f, kw)
        d.update(g)
        used |= set(g)
    if "metal" in kw and "fit" not in kw and "fit" in _shared(sf, dict(fit=1)):
        sk["fit"] = kw["metal"]
    bad = set(kw) - used
    if bad:
        raise ValueError("%s: unknown option %s" % (name, ", ".join(bad)))
    if sk.get("cover") == "ornate_ray":
        sk["cover"] = shagreen()
    return sword(b, fn, look or e.get("look", "old"), (sf, sk) if e.get("s") else None, scabbard, e.get("dz", 0.), e.get("cut"), e.get("more"), h)


def shagreen(c="#2c4238"):
    """polished ray skin on Chinese scabbards: pale dots in green or black lacquer"""
    def fn(nm):
        n = mat.Net(nm)
        k = mat.rgb(c)
        v = n.ramp(n.voronoi(34), .18, .40, 1, 0)
        return n.finish(n.mix(v, mat.shade(k, .6), mat.toward(k, (.75, .74, .62), .55)), .22, 0, n.bump(v, .12, .01), Coat_Weight=.5, Coat_Roughness=.1)
    return own("shagreen " + c, fn)


ARMS.update(QUIVERS)
TABLES = dict(sword=SWORDS, shield=SHIELDS, bow=BOWS, arrow=ARROWS, crossbow=CROSSBOWS)


def make_cm(name, scabbard=False, **kw):
    """make() without the change to units"""
    if name in SWORDS:
        return _sword(name, scabbard, **kw)
    for fn, t in (shield, SHIELDS), (bow, BOWS), (arrow, ARROWS), (crossbow, CROSSBOWS):
        if name in t:
            return fn(**{**t[name], **kw})
    if name not in ARMS:
        raise KeyError("no weapon '%s'; known: %s" % (name, " ".join(names())))
    fn, d = ARMS[name]
    return fn(**{**d, **{k: ({**d[k], **v} if isinstance(v, dict) and isinstance(d.get(k), dict) else v) for k, v in kw.items()}})


def make(name, scabbard=False, **kw):
    """finished part in units, grip at the origin. scabbard: False, True (in it) or "only" (the empty one, for the belt).
    Further arguments change the table's values: make("talwar", L=85, metal=BRASS, cover="velvet #274a33"), make("pike", L=420, grip=100), make("turkish_bow", draw=45, arrow_="turkish_arrow")"""
    return units(make_cm(name, scabbard, **kw))


def names(kind=None):
    """all names; kind: "sword", "shield", "bow", "arrow", "crossbow" or a function name such as "spear", "axe", "club", "quiver", "bowcase" """
    return [n for k, d in TABLES.items() if kind in (None, k) for n in d] + [n for n, (f, _) in ARMS.items() if kind in (None, f.__name__)]


# ---------------------------------------------------------------- worn on the body (for Outfit.put: back on the plane x = 0, looking to +X, top +Z)
def buckle(w=2.4, h=3.0, metal=BRASS, tongue=True, r=.22):
    """frame buckle for a strap of the width w that runs along Z"""
    y, z = w / 2 + r, h / 2
    out = [tube(path([(0, y, -z), (0, y, z), (0, -y, z), (0, -y, -z)], 40, True), r, 8, metal, closed=True, caps=False), tube([(0, -y, -z * .1), (0, y, -z * .1)], r * .8, 8, metal)]
    if tongue:
        out.append(tube([(.05, 0, -z * .1), (r * 1.5, 0, z * .45), (r * 1.2, 0, z + r * .4)], [r * .8, r * .7, r * .4], 7, metal))
    return join(out)


def worn(name, carry="slings", side="L", angle=None, edge="down", drop=None, strap="leather #2a1a12", metal=BRASS, w=1.7, lean=3., gap=.3, belt=4.6, sheathed=True, buckles=True, bulge=.35, **kw):
    """a sword in its scabbard, a quiver or a bow case as it hangs from the belt: o.put(worn("talwar"), 90, "waist"), right side: worn("qing_quiver", side="R") at -90.
    carry: slings (two straps to the rings), frog (leather pocket), sash (pushed through it, nothing else), rings (only short hooks); angle: degrees below the horizontal the point looks;
    edge = "up" for katana and shashka; drop: how far the mouth is below the belt; lean: degrees the hilt leans away from the body; belt: height of the belt the loops go round; gap: how far the thing stands off the belt (its loops stay on it); bulge: how far the straps go outwards, e.g. over a sword that hangs behind them; sheathed = False: the empty scabbard"""
    A = dict(slings=62., frog=80., sash=40., rings=60.)[carry] if angle is None else angle
    up = edge == "up"
    if name in SWORDS:
        fn = SWORDS[name].get("s")
        if up and not isinstance(fn, tuple):
            kw = {"hang": -90, **kw}
        p = _sword(name, True if sheathed else "only", **kw)
    else:
        p = make_cm(name, **kw)
    S, sh = HANG["stem"], HANG["shift"]
    a, m, q = math.radians(A), 1 if side == "L" else -1, math.radians(lean)
    d = np.array([0, m * math.cos(a), -math.sin(a)])
    u = np.array([0, m * math.sin(a), math.cos(a)]) * (-1 if up else 1)
    T = np.array([[math.cos(q), 0, math.sin(q)], [0, 1, 0], [-math.sin(q), 0, math.cos(q)]]) @ np.stack([d, np.cross(u, d), u], 1)
    z0 = -(dict(slings=11., frog=7., sash=-5., rings=5.)[carry] if drop is None else drop)
    mouth = np.array([S.P[0, 0], 0, S.P[0, 1]]) + sh
    V, M = p.v @ T.T, T @ mouth
    near = np.linalg.norm(p.v - mouth, axis=1) < 26
    off = np.array([gap - V[near, 0].min(), -M[1], z0 - M[2]])
    out = [p.xf(T).move(*off)]
    b2 = belt / 2
    if carry in ("slings", "rings"):
        for r in [T @ (x + sh) + off for x in HANG["at"][:3]]:
            y = r[1] * .62 if carry == "slings" else r[1]
            out.append(bar([(.0, y, -b2 - .5), (.3, y, -b2), (.35, y, 0), (.3, y, b2), (.0, y, b2 + .5)], w / 2, .13, strap, (1, 0, 0), 3, 10, 16))
            e, top = r + (0, 0, 1.2), np.array([.45, y, -b2 + .3])
            mid = (top + e) / 2 + (bulge + .04 * np.linalg.norm(top - e), 0, 0)
            out.append(bar([top, mid, e + (.1, 0, .6), r + (.2, 0, .1), r + (-.25, 0, .5), e + (-.35, 0, 1.2)], w / 2, .12, strap, (1, 0, 0), 3, 10, 40))
            if carry == "slings" and buckles and np.linalg.norm(top - e) > 6:
                k = (top - e) / np.linalg.norm(top - e)
                x = np.cross((0, 1, 0), k)
                x = x / np.linalg.norm(x) * (1 if x[0] > 0 else -1)
                out.append(buckle(w + .3, w + .7, metal).xf(np.stack([x, np.cross(k, x), k], 1)).move(*(top + (mid - top) * .75 + x * .25)))
    elif carry == "frog":
        t0, t1 = S.cm(1.2), S.cm(6.6)
        out.append(join([S.skin(strap, t0, t1, 8, 28, .22, (.1, .1)), S.studs(metal, np.array([(t0 + t1) / 2]), np.array([180. if m > 0 else 0.]), .4, .5)]).move(*sh).xf(T).move(*off))
        c = [T @ (S.surf(np.array([t]), g, .1)[0][0] + sh) + off for t in (t0, t1) for g in (90, -90)]
        lo, hi = [sorted(v[1] for v in c[i:i + 2]) for i in (0, 2)], [np.mean([v[2] for v in c[i:i + 2]]) for i in (0, 2)]
        x = off[0] + (T @ mouth)[0] - S.at(np.array([t0]))[2][0, 0] - .15
        B = [[(px, py, pz) for py in np.linspace(ya, yb, 9)] for px, ya, yb, pz in ((.0, -2.3, 2.3, b2 + .5), (.35, -2.3, 2.3, b2), (.4, -2.3, 2.3, 0), (.4, -2.3, 2.3, -b2), (x, lo[0][0] - .3, lo[0][1] + .3, hi[0]), (x, lo[1][0] - .3, lo[1][1] + .3, hi[1]))]
        out.append(grid(np.array(B), mat=strap, smooth=True).solid(.26))
    return units(join(out))


# ---------------------------------------------------------------- in the hands
HOLDS = dict(                                                    # attachment point, turned?, place of the fist in the space of the point (units), the animations it was measured in
    sword=("WeaponPrimary", True, (0, 0, 0)),                    # Swordsman_ Okihtcitaw_ EagleWarrior_ Legion_ Slinger_ Samurai_ (both hands) Knight_ (riders) UnitMedium_Run_SwordAndShieldA
    spear=("WeaponPrimary", True, (-.5, -.1, 0)),                # Spearman_ Impi_ Immortal_
    pike=("WeaponPrimary", True, (-.2, -.1, 0)),                 # Pikeman_ Pikemen_
    axe=("WeaponPrimary", True, (0, 0, .5)),                     # Warrior_ (both hands) Berzerker_
    shield=("WeaponSecondary", False, (1.2, -.1, .4)),           # Swordsman_ Okihtcitaw_ EagleWarrior_ Legion_ Hoplite_
    spear_shield=("WeaponSecondary", False, (.6, .1, .2)),       # Spearman_ Immortal_
    impi_shield=("WeaponSecondary", False, (.2, -.1, .2)),       # Impi_
    knight_shield=("WeaponSecondary", False, (1.6, -1.7, 0)),    # Knight_
    left=("WeaponSecondary", True, (0, 0, .3)), crossbow=("WeaponPrimary", False, (.2, -.2, .2)),                  # a second weapon in the left hand
    bow=("WeaponPrimary", False, (.1, .1, .3)),                  # Archer_ (there the point is in the left hand)
    rider_bow=("WeaponSecondary", False, (.2, .1, .4)))          # Saka_HorseArcher_


def hold(f, part, how="sword", label=None, shift=(0, 0, 0)):
    """puts a part from make() into the hand of a Figure; how = name in HOLDS, shift in units in the space of the weapon point"""
    pt, turn, at = HOLDS[how]
    if turn:
        part = part.rot("y", -90)                                # the game's melee weapons run along +Z with the edge to +X
    return f.hold(part.move(np.add(at, shift)), pt, label or how)
